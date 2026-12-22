"""Random-access image reads from the stored ZIP shards used by SenseNova-SI-8M.

The public archives contain JPEG/PNG members with ``ZIP_STORED`` compression.
Reading them through a compact SQLite index avoids extracting ~2.9M files and
also avoids loading every ZIP central directory in every DataLoader worker.
"""

from __future__ import annotations

import glob
import io
import json
import os
import sqlite3
import struct
import threading
import zlib
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable


INDEX_SCHEMA_VERSION = 1
_LOCAL_FILE_HEADER = struct.Struct("<IHHHHHIIIHH")
_LOCAL_FILE_HEADER_SIGNATURE = 0x04034B50


def _normalize_member(member: str) -> str:
    value = str(member).replace("\\", "/")
    path = PurePosixPath(value)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError(f"unsafe ZIP member path: {member!r}")
    normalized = path.as_posix()
    if normalized in {"", "."}:
        raise ValueError(f"invalid ZIP member path: {member!r}")
    return normalized


def _batched(values: Iterable[tuple], size: int = 10_000):
    batch = []
    for value in values:
        batch.append(value)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def build_zip_stored_index(
    archive_glob: str,
    output_path: str | os.PathLike[str],
    *,
    progress: Callable[[str], None] | None = None,
    allow_external_archives: bool = False,
) -> dict:
    """Build one read-only lookup index for a set of stored ZIP archives.

    The index records each member's local-header offset, not its decoded data
    offset. Runtime readers parse the 30-byte local header with ``pread`` so
    archives with local extra fields remain correct without millions of small
    reads while building the index.
    """

    archives = [Path(value).resolve() for value in sorted(glob.glob(archive_glob))]
    if not archives:
        raise FileNotFoundError(f"no ZIP archives matched {archive_glob!r}")

    output = Path(output_path).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing index: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"temporary index already exists: {temporary}")

    connection = sqlite3.connect(temporary)
    total_entries = 0
    total_payload_bytes = 0
    try:
        connection.executescript(
            """
            PRAGMA page_size=32768;
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA temp_store=MEMORY;
            PRAGMA locking_mode=EXCLUSIVE;

            CREATE TABLE metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            ) WITHOUT ROWID;

            CREATE TABLE archives (
                archive_id INTEGER PRIMARY KEY,
                relative_path TEXT NOT NULL UNIQUE,
                size_bytes INTEGER NOT NULL,
                member_count INTEGER NOT NULL
            );

            CREATE TABLE entries (
                member TEXT PRIMARY KEY,
                archive_id INTEGER NOT NULL,
                header_offset INTEGER NOT NULL,
                size_bytes INTEGER NOT NULL,
                crc32 INTEGER NOT NULL
            ) WITHOUT ROWID;
            """
        )

        for archive_id, archive in enumerate(archives):
            try:
                relative_path = archive.relative_to(output.parent).as_posix()
            except ValueError as exc:
                if not allow_external_archives:
                    raise ValueError(
                        f"archive {archive} must be below index directory {output.parent}"
                    ) from exc
                # Joining a Path with an absolute RHS preserves the absolute
                # path, so the existing reader needs no schema change. Keep
                # this opt-in because relative archive references are portable.
                relative_path = str(archive)

            with zipfile.ZipFile(archive) as handle:
                members = [info for info in handle.infolist() if not info.is_dir()]
                for info in members:
                    if info.compress_type != zipfile.ZIP_STORED:
                        raise ValueError(
                            f"{archive.name}:{info.filename} is compressed; "
                            "the zero-copy stored-ZIP backend only accepts ZIP_STORED"
                        )
                    if info.flag_bits & 0x1:
                        raise ValueError(
                            f"{archive.name}:{info.filename} is encrypted"
                        )

                rows = (
                    (
                        _normalize_member(info.filename),
                        archive_id,
                        int(info.header_offset),
                        int(info.file_size),
                        int(info.CRC),
                    )
                    for info in members
                )
                for batch in _batched(rows):
                    connection.executemany(
                        "INSERT INTO entries VALUES (?, ?, ?, ?, ?)", batch
                    )

                member_count = len(members)
                payload_bytes = sum(int(info.file_size) for info in members)
                connection.execute(
                    "INSERT INTO archives VALUES (?, ?, ?, ?)",
                    (archive_id, relative_path, archive.stat().st_size, member_count),
                )
                total_entries += member_count
                total_payload_bytes += payload_bytes
                connection.commit()
                if progress is not None:
                    progress(
                        f"indexed {archive_id + 1}/{len(archives)} "
                        f"{archive.name}: {member_count} members"
                    )

        metadata = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "archive_count": len(archives),
            "entry_count": total_entries,
            "payload_bytes": total_payload_bytes,
        }
        connection.executemany(
            "INSERT INTO metadata VALUES (?, ?)",
            [(key, json.dumps(value)) for key, value in metadata.items()],
        )
        connection.commit()
        connection.execute("PRAGMA optimize")
        connection.close()
        os.replace(temporary, output)
        return metadata
    except BaseException:
        connection.close()
        if temporary.exists():
            temporary.unlink()
        raise


class ZipStoredImageStore:
    """Process-safe, lazy reader backed by a compact SQLite member index."""

    def __init__(
        self,
        index_path: str | os.PathLike[str],
        *,
        max_open_archives: int = 8,
        verify_crc: bool = False,
    ) -> None:
        self.index_path = Path(index_path).expanduser().resolve()
        self.max_open_archives = max(1, int(max_open_archives))
        self.verify_crc = bool(verify_crc)
        self._pid: int | None = None
        self._connection: sqlite3.Connection | None = None
        self._archives: dict[int, Path] = {}
        self._fds: OrderedDict[int, int] = OrderedDict()

    def _close_process_state(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()
        if self._connection is not None:
            try:
                self._connection.close()
            except sqlite3.Error:
                pass
        self._connection = None
        self._archives = {}

    def _ensure_process_state(self) -> None:
        pid = os.getpid()
        if self._pid == pid and self._connection is not None:
            return
        self._close_process_state()
        if not self.index_path.is_file():
            raise FileNotFoundError(f"ZIP image index not found: {self.index_path}")
        uri = f"{self.index_path.as_uri()}?mode=ro&immutable=1"
        connection = sqlite3.connect(uri, uri=True, check_same_thread=False)
        connection.execute("PRAGMA query_only=ON")
        row = connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()
        if row is None or int(json.loads(row[0])) != INDEX_SCHEMA_VERSION:
            connection.close()
            raise ValueError(f"unsupported ZIP image index: {self.index_path}")
        self._archives = {
            int(archive_id): (self.index_path.parent / relative_path).resolve()
            for archive_id, relative_path in connection.execute(
                "SELECT archive_id, relative_path FROM archives"
            )
        }
        self._connection = connection
        self._pid = pid

    def _archive_fd(self, archive_id: int) -> int:
        fd = self._fds.pop(archive_id, None)
        if fd is not None:
            self._fds[archive_id] = fd
            return fd
        archive = self._archives.get(archive_id)
        if archive is None:
            raise KeyError(f"archive id {archive_id} is absent from {self.index_path}")
        fd = os.open(archive, os.O_RDONLY)
        self._fds[archive_id] = fd
        while len(self._fds) > self.max_open_archives:
            _, old_fd = self._fds.popitem(last=False)
            os.close(old_fd)
        return fd

    def _entry_location(self, member: str) -> tuple[str, int, int, int, int]:
        self._ensure_process_state()
        normalized = _normalize_member(member)
        assert self._connection is not None
        row = self._connection.execute(
            "SELECT archive_id, header_offset, size_bytes, crc32 "
            "FROM entries WHERE member=?",
            (normalized,),
        ).fetchone()
        if row is None:
            raise FileNotFoundError(
                f"image {normalized!r} is absent from {self.index_path}"
            )
        archive_id, header_offset, size_bytes, expected_crc = map(int, row)
        fd = self._archive_fd(archive_id)
        header = os.pread(fd, _LOCAL_FILE_HEADER.size, header_offset)
        if len(header) != _LOCAL_FILE_HEADER.size:
            raise OSError(f"short ZIP local header for {normalized!r}")
        (
            signature,
            _version,
            flags,
            compression,
            _mtime,
            _mdate,
            _crc,
            _compressed_size,
            _uncompressed_size,
            filename_length,
            extra_length,
        ) = _LOCAL_FILE_HEADER.unpack(header)
        if signature != _LOCAL_FILE_HEADER_SIGNATURE:
            raise ValueError(f"invalid ZIP local header for {normalized!r}")
        if flags & 0x1 or compression != zipfile.ZIP_STORED:
            raise ValueError(f"unsupported ZIP entry flags for {normalized!r}")
        data_offset = (
            header_offset + _LOCAL_FILE_HEADER.size + filename_length + extra_length
        )
        return normalized, fd, data_offset, size_bytes, expected_crc

    def read_bytes(self, member: str) -> bytes:
        normalized, fd, data_offset, size_bytes, expected_crc = (
            self._entry_location(member)
        )
        payload = os.pread(fd, size_bytes, data_offset)
        if len(payload) != size_bytes:
            raise OSError(
                f"short ZIP payload for {normalized!r}: "
                f"expected {size_bytes}, got {len(payload)}"
            )
        if self.verify_crc and (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
            raise ValueError(f"CRC mismatch for {normalized!r}")
        return payload

    def image_size(self, member: str) -> tuple[int, int]:
        """Read only enough of a stored member to obtain ``(width, height)``.

        JPEG/PNG/WebP dimensions live near the beginning of the payload.  A
        progressive prefix read avoids decoding pixels or reading multi-MB
        files while building sampler cost metadata.  Unusual files fall back
        to a larger prefix, up to the complete payload, so this remains a
        correctness helper rather than a format-specific approximation.
        """

        from PIL import Image, UnidentifiedImageError

        normalized, fd, data_offset, size_bytes, _ = self._entry_location(member)
        if size_bytes <= 0:
            raise ValueError(f"empty image payload for {normalized!r}")
        # Image dimensions are normally available in the first few KiB
        # (PNG/WebP headers, or the JPEG SOF marker).  Starting at 64 KiB made
        # an offline scan of millions of stored members issue hundreds of GB
        # of avoidable random reads.  This remains exact: unusual JPEGs with a
        # large EXIF/ICC prefix are retried with geometrically larger reads,
        # up to the complete payload.
        prefix_size = min(size_bytes, 4 << 10)
        while True:
            payload = os.pread(fd, prefix_size, data_offset)
            if len(payload) != prefix_size:
                raise OSError(
                    f"short ZIP image prefix for {normalized!r}: "
                    f"expected {prefix_size}, got {len(payload)}"
                )
            try:
                with Image.open(io.BytesIO(payload)) as image:
                    width, height = image.size
                if int(width) <= 0 or int(height) <= 0:
                    raise ValueError(
                        f"invalid image dimensions for {normalized!r}: "
                        f"{width}x{height}"
                    )
                return int(width), int(height)
            except (OSError, UnidentifiedImageError):
                if prefix_size >= size_bytes:
                    raise
                prefix_size = min(size_bytes, prefix_size * 2)

    def open_pil(self, member: str):
        from PIL import Image

        with Image.open(io.BytesIO(self.read_bytes(member))) as image:
            result = image.convert("RGB")
            result.load()
        return result

    def close(self) -> None:
        self._close_process_state()
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(
            {
                "_pid": None,
                "_connection": None,
                "_archives": {},
                "_fds": OrderedDict(),
            }
        )
        return state

    def __del__(self):
        self._close_process_state()


_STORE_CACHE: dict[tuple[int, str], ZipStoredImageStore] = {}
_STORE_CACHE_LOCK = threading.Lock()


def get_zip_image_store(index_path: str | os.PathLike[str]) -> ZipStoredImageStore:
    key = (os.getpid(), str(Path(index_path).expanduser().resolve()))
    with _STORE_CACHE_LOCK:
        store = _STORE_CACHE.get(key)
        if store is None:
            store = ZipStoredImageStore(key[1])
            _STORE_CACHE[key] = store
        return store
