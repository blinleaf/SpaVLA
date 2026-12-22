"""Convert EmbSpatial base scenes into an inode-safe indexed source."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from .data_processor import _json_record_text_cost
from .vqa_catalog import load_and_validate_mix
from .vqa_source_builder import write_exposure_ordinals
from .zip_image_store import build_zip_stored_index


_UINT64 = struct.Struct("<Q")
_UINT16 = struct.Struct("<H")


def _file_sha256(path: Path, block_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def _image_extension(payload: bytes) -> str:
    if payload.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if payload.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if payload.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    raise ValueError("unsupported EmbSpatial embedded image format")


def build_embspatial_source(
    config_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    progress_every: int = 2_000,
) -> dict[str, Any]:
    config_path = Path(config_path).expanduser().resolve()
    config = load_and_validate_mix(config_path)
    source = config["sources"]["embspatial"]
    annotation = Path(source["annotation"]).expanduser().resolve()
    output = Path(
        output_dir or Path(config["output_root"]) / "sources" / "embspatial"
    ).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite completed source: {output}")
    if incomplete.exists():
        raise FileExistsError(
            f"incomplete source exists: {incomplete}; audit it before retrying"
        )
    incomplete.mkdir(parents=True)
    if not annotation.is_file():
        raise FileNotFoundError(annotation)

    with annotation.open("r", encoding="utf-8") as handle:
        scenes = json.load(handle)
    if not isinstance(scenes, list):
        raise ValueError("EmbSpatial annotation must contain a JSON list")

    targets = {str(key): int(value) for key, value in source["capabilities"].items()}
    counts: Counter[str] = Counter()
    scene_counts: Counter[str] = Counter()
    handles = {}
    archive_path = incomplete / "images.zip"
    try:
        for relation in targets:
            handles[relation] = (
                (incomplete / f"{relation}.unique.jsonl").open("wb", buffering=8 << 20),
                (incomplete / f"{relation}.unique.offsets.u64").open("wb", buffering=8 << 20),
                (incomplete / f"{relation}.unique.image_counts.u8").open("wb", buffering=8 << 20),
                (incomplete / f"{relation}.unique.text_costs.u16").open("wb", buffering=8 << 20),
            )

        with zipfile.ZipFile(
            archive_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True
        ) as archive:
            for scene_index, scene in enumerate(scenes):
                relation = str(scene.get("relation", "")).casefold()
                if relation not in targets:
                    raise ValueError(
                        f"unknown EmbSpatial relation {relation!r} at scene {scene_index}"
                    )
                scene_id = str(scene.get("question_id", f"scene_{scene_index}"))
                try:
                    image_payload = base64.b64decode(scene["image"], validate=True)
                except Exception as exc:
                    raise ValueError(f"invalid base64 image for {scene_id}") from exc
                member = f"images/{scene_id}{_image_extension(image_payload)}"
                archive.writestr(member, image_payload)
                questions = list(scene.get("questions") or [])
                if not questions:
                    raise ValueError(f"EmbSpatial scene {scene_id} has no questions")
                answer = str(scene.get("answer", "")).strip()
                if not answer:
                    raise ValueError(f"EmbSpatial scene {scene_id} has no answer")
                scene_counts[relation] += 1

                rows_handle, offsets_handle, images_handle, text_handle = handles[
                    relation
                ]
                for variant, question in enumerate(questions):
                    record = {
                        "id": f"{scene_id}:q{variant}",
                        "image": [member],
                        "conversations": [
                            {"from": "human", "value": f"<image>\n{question}"},
                            {"from": "gpt", "value": answer},
                        ],
                        "_spavla_source": "embspatial",
                        "_spavla_capability": relation,
                        "_spavla_base_scene": scene_id,
                    }
                    offset = rows_handle.tell()
                    payload = (
                        json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                        + "\n"
                    ).encode("utf-8")
                    rows_handle.write(payload)
                    offsets_handle.write(_UINT64.pack(offset))
                    images_handle.write(b"\x01")
                    text_handle.write(
                        _UINT16.pack(min(_json_record_text_cost(record), 65535))
                    )
                    counts[relation] += 1
                if progress_every and (scene_index + 1) % int(progress_every) == 0:
                    print(
                        f"[embspatial] scenes={scene_index + 1}/{len(scenes)} "
                        f"rows={sum(counts.values())}",
                        flush=True,
                    )

        for group in handles.values():
            for handle in group:
                handle.close()
        handles.clear()

        index_metadata = build_zip_stored_index(
            str(archive_path),
            incomplete / "images_zip_index.sqlite3",
            progress=lambda message: print(f"[embspatial] {message}", flush=True),
        )
        capabilities = {}
        for relation, target in targets.items():
            population = int(counts[relation])
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{config['seed']}\0embspatial\0{relation}".encode("utf-8")
                ).digest()[:8],
                "little",
            )
            exposure = incomplete / f"{relation}.exposure_ordinals.u32"
            exposure_sha = write_exposure_ordinals(
                exposure, population=population, count=target, seed=seed
            )
            capabilities[relation] = {
                "base_scenes": int(scene_counts[relation]),
                "unique_rows": population,
                "target_exposures": target,
                "oversample_factor": target / population,
                "selection_seed": seed,
                "exposure_ordinals": exposure.name,
                "exposure_ordinals_sha256": exposure_sha,
                "unique_jsonl": f"{relation}.unique.jsonl",
                "unique_offsets": f"{relation}.unique.offsets.u64",
                "unique_image_counts": f"{relation}.unique.image_counts.u8",
                "unique_text_costs": f"{relation}.unique.text_costs.u16",
            }

        manifest = {
            "schema_version": 1,
            "source": "embspatial",
            "reader": "indexed_qwen_jsonl",
            "source_annotation": str(annotation),
            "source_sha256": _file_sha256(annotation),
            "media_root": str(incomplete),
            "image_archive_index": "images_zip_index.sqlite3",
            "image_archive": archive_path.name,
            "image_archive_sha256": _file_sha256(archive_path),
            "image_archive_metadata": index_metadata,
            "base_scenes": len(scenes),
            "unique_rows": sum(counts.values()),
            "target_exposures": sum(targets.values()),
            "balance_unit": "base_scene_not_question_paraphrase",
            "capabilities": capabilities,
        }
        (incomplete / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        # media_root is relative to the final directory, not its temporary name.
        manifest["media_root"] = str(output)
        (incomplete / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(incomplete, output)
        return manifest
    except BaseException:
        for group in handles.values():
            for handle in group:
                try:
                    handle.close()
                except OSError:
                    pass
        raise
