"""Exact benchmark-contamination audit for the Stage-B VQA manifest.

Scene overlap is intentionally allowed.  A row is rejected only when the
ordered decoded image content *and* normalized question/answer are all equal.
The audit first matches Q/A, so training images are decoded only for the tiny
candidate set rather than hashing every image in a multi-million-row catalog.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .vqa_catalog import normalize_text, record_media, record_question_answer
from .zip_image_store import get_zip_image_store


def _rgb_digest(payload: bytes) -> bytes:
    with Image.open(io.BytesIO(payload)) as image:
        rgb = image.convert("RGB")
        rgb.load()
    digest = hashlib.sha256()
    digest.update(int(rgb.width).to_bytes(4, "little"))
    digest.update(int(rgb.height).to_bytes(4, "little"))
    digest.update(rgb.tobytes())
    return digest.digest()


def _qa_digest(question: str, answer: str) -> bytes:
    payload = json.dumps(
        [normalize_text(question), normalize_text(answer)],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _exact_key(question: str, answer: str, images: list[bytes]) -> bytes:
    payload = json.dumps(
        [
            [digest.hex() for digest in images],
            normalize_text(question),
            normalize_text(answer),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _choice_answer(answer: str, choices: list[str]) -> str | None:
    match = re.fullmatch(r"\s*\(?([A-Za-z])\)?\.?\s*", str(answer))
    if not match:
        return None
    index = ord(match.group(1).upper()) - ord("A")
    return str(choices[index]) if 0 <= index < len(choices) else None


def _answer_variants(answer: str, choices=None) -> list[str]:
    answers = [str(answer)]
    match = re.fullmatch(r"\s*\(?([A-Za-z])\)?\.?\s*", str(answer))
    if match:
        letter = match.group(1).upper()
        answers.extend((letter, f"({letter})", f"{letter}."))
    if choices:
        semantic = _choice_answer(str(answer), [str(item) for item in choices])
        if semantic:
            answers.append(semantic)
    return list(dict.fromkeys(answers))


def _qa_variants(question: str, answer: str, *, choices=None, prompt=None):
    questions = [str(question)]
    if prompt and normalize_text(prompt) != normalize_text(question):
        questions.append(str(prompt))
    variants = []
    seen = set()
    for q in questions:
        for a in _answer_variants(answer, choices):
            key = (normalize_text(q), normalize_text(a))
            if key not in seen:
                seen.add(key)
                variants.append((q, a))
    return variants


def _embedded_letter_answer(question: str, answer: str) -> str | None:
    """Resolve ``Options: A: ...`` prompts without changing the question."""

    match = re.fullmatch(r"\s*\(?([A-Za-z])\)?\.?\s*", str(answer))
    if not match or "options:" not in str(question).casefold():
        return None
    target = match.group(1).upper()
    options_text = re.split(r"options\s*:\s*", str(question), maxsplit=1, flags=re.I)
    if len(options_text) != 2:
        return None
    choices = {
        letter.upper(): value.strip()
        for letter, value in re.findall(
            r"(?:^|,\s*)([A-Za-z])\s*:\s*(.*?)(?=,\s*[A-Za-z]\s*:|$)",
            options_text[1],
        )
    }
    return choices.get(target)


def _payloads(value: Any) -> list[bytes]:
    values = value if isinstance(value, list) else [value]
    result = []
    for item in values:
        if isinstance(item, (bytes, bytearray, memoryview)):
            result.append(bytes(item))
        elif isinstance(item, dict) and item.get("bytes"):
            result.append(bytes(item["bytes"]))
        else:
            raise ValueError(f"benchmark image has no embedded bytes: {type(item)}")
    return result


def _read_beneath(root: Path, value: str | os.PathLike[str]) -> bytes:
    """Read a benchmark image without allowing a path to escape its bundle."""

    root = root.resolve()
    path = (root / value).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"benchmark image escapes bundle: {value}") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.read_bytes()


def _choice_prompts(question: str, choices: list[str]) -> list[str]:
    labels = [chr(ord("A") + index) for index in range(len(choices))]
    return [
        str(question)
        + "\nSelect from the following choices.\n"
        + "\n".join(
            f"({label}) {choice}" for label, choice in zip(labels, choices)
        ),
        str(question)
        + "\nOptions: "
        + ", ".join(
            f"{label}: {choice}" for label, choice in zip(labels, choices)
        ),
    ]


def _iter_parquet(root: Path, benchmark: str, pattern: str):
    for path in sorted(root.glob(pattern)):
        parquet = pq.ParquetFile(path)
        ordinal = 0
        for batch in parquet.iter_batches(batch_size=16):
            for row in batch.to_pylist():
                yield path, ordinal, row
                ordinal += 1


def _iter_benchmark_rows(root: Path, benchmark: str) -> Iterator[dict[str, Any]]:
    if benchmark == "CVBench":
        for path, ordinal, row in _iter_parquet(root, benchmark, "CV-Bench/test_*.parquet"):
            images = _payloads(row["image"])
            for question, answer in _qa_variants(
                row["question"], row["answer"],
                choices=row.get("choices"), prompt=row.get("prompt")
            ):
                yield {"id": f"{path.name}:{ordinal}", "question": question, "answer": answer, "images": images}
        return
    if benchmark == "MMSI":
        for path, ordinal, row in _iter_parquet(root, benchmark, "MMSI-Bench/*.parquet"):
            answers = [str(row["answer"])]
            semantic = _embedded_letter_answer(row["question"], row["answer"])
            if semantic and normalize_text(semantic) != normalize_text(row["answer"]):
                answers.append(semantic)
            for answer in answers:
                yield {"id": f"{path.name}:{ordinal}", "question": row["question"], "answer": answer, "images": _payloads(row["images"])}
        return
    if benchmark == "SAT":
        for path, ordinal, row in _iter_parquet(root, benchmark, "SAT/data/test-*.parquet"):
            for question, answer in _qa_variants(
                row["question"], row["correct_answer"], choices=row.get("answers")
            ):
                yield {"id": f"{path.name}:{ordinal}", "question": question, "answer": answer, "images": _payloads(row["image_bytes"])}
        return
    if benchmark == "SPAR":
        for path, ordinal, row in _iter_parquet(root, benchmark, "spar-bench/data/test-*.parquet"):
            yield {"id": f"{path.name}:{ordinal}", "question": row["question"], "answer": row["answer"], "images": _payloads(row["image"])}
        return
    if benchmark == "EmbSpatial":
        path = root / "EmbSpatial-Bench" / "embspatial_bench.json"
        for ordinal, row in enumerate(json.loads(path.read_text())):
            options = [str(item) for item in row["answer_options"]]
            raw_index = int(row["answer"])
            index = raw_index - 1 if 1 <= raw_index <= len(options) else raw_index
            answers = [str(row["answer"]), options[index]]
            images = [base64.b64decode(row["image"], validate=True)]
            for answer in dict.fromkeys(answers):
                yield {"id": str(row.get("question_id", ordinal)), "question": row["question"], "answer": answer, "images": images}
        return
    if benchmark == "MindCube":
        path = root / "MindCube" / "data" / "raw" / "MindCube_tinybench.jsonl"
        with path.open() as handle:
            for ordinal, line in enumerate(handle):
                if not line.strip():
                    continue
                row = json.loads(line)
                images = [(root / "MindCube" / "data" / value).read_bytes() for value in row["images"]]
                yield {"id": str(row.get("id", ordinal)), "question": row["question"], "answer": row["gt_answer"], "images": images}
        return
    if benchmark == "ViewSpatial":
        path = root / "ViewSpatial-Bench" / "ViewSpatial-Bench.json"
        for ordinal, row in enumerate(json.loads(path.read_text())):
            image_paths = row["image_path"] if isinstance(row["image_path"], list) else [row["image_path"]]
            images = [(root / value).read_bytes() for value in image_paths]
            answer = str(row["answer"])
            answer_text = re.sub(r"^\s*[A-Za-z][.)]\s*", "", answer)
            for question, variant in _qa_variants(row["question"], answer, prompt=(row["question"] + "\n" + str(row.get("choices", "")))):
                yield {"id": str(ordinal), "question": question, "answer": variant, "images": images}
            if normalize_text(answer_text) != normalize_text(answer):
                yield {"id": str(ordinal), "question": row["question"], "answer": answer_text, "images": images}
        return
    if benchmark == "BLINK":
        # Official test answers are deliberately published as ``hidden``.
        # Audit every option as a possible answer, which is stricter than an
        # exact true-answer check and prevents hidden labels becoming a gap.
        for split in ("test", "val"):
            pattern = f"BLINK/*/{split}-*.parquet"
            for path, ordinal, row in _iter_parquet(root, benchmark, pattern):
                choices = [str(value) for value in row.get("choices") or []]
                images = _payloads(
                    [
                        row[f"image_{index}"]
                        for index in range(1, 5)
                        if row.get(f"image_{index}") is not None
                    ]
                )
                raw_answer = str(row.get("answer", ""))
                answers = (
                    [chr(ord("A") + index) for index in range(len(choices))]
                    if normalize_text(raw_answer) == "hidden"
                    else [raw_answer]
                )
                seen = set()
                for answer in answers:
                    for question, variant in _qa_variants(
                        row["question"],
                        answer,
                        choices=choices,
                        prompt=row.get("prompt"),
                    ):
                        key = (normalize_text(question), normalize_text(variant))
                        if key in seen:
                            continue
                        seen.add(key)
                        yield {
                            "id": f"{path.parent.name}:{split}:{row.get('idx', ordinal)}",
                            "question": question,
                            "answer": variant,
                            "images": images,
                        }
        return
    if benchmark == "3DSRBench":
        benchmark_root = root / "3DSRBench"
        sources = (
            (
                "main",
                "3DSRBench/3dsrbench_v1-*.parquet",
                benchmark_root / "coco_images",
            ),
            (
                "synthetic",
                "3DSRBench/synthetic/data/test-*.parquet",
                benchmark_root / "synthetic" / "output_renders",
            ),
        )
        for source, pattern, image_root in sources:
            for path, ordinal, row in _iter_parquet(root, benchmark, pattern):
                choices = [
                    str(row[label])
                    for label in ("A", "B", "C", "D")
                    if row.get(label) not in (None, "")
                ]
                image_value = str(row["image_url"])
                if source == "main":
                    image_value = urlparse(image_value).path.lstrip("/")
                images = [_read_beneath(image_root, image_value)]
                prompts = [None, *_choice_prompts(row["question"], choices)]
                seen = set()
                for prompt in prompts:
                    for question, answer in _qa_variants(
                        row["question"],
                        row["answer"],
                        choices=choices,
                        prompt=prompt,
                    ):
                        key = (normalize_text(question), normalize_text(answer))
                        if key in seen:
                            continue
                        seen.add(key)
                        yield {
                            "id": f"{source}:{row.get('qid', row.get('index', ordinal))}",
                            "question": question,
                            "answer": answer,
                            "images": images,
                        }
        return
    raise KeyError(benchmark)


_BENCHMARK_PATHS = {
    "CVBench": "CV-Bench",
    "EmbSpatial": "EmbSpatial-Bench",
    "MindCube": "MindCube",
    "SAT": "SAT",
    "SPAR": "spar-bench",
    "ViewSpatial": "ViewSpatial-Bench",
    "MMSI": "MMSI-Bench",
    "BLINK": "BLINK",
    "3DSRBench": "3DSRBench",
}
_BENCHMARK_CATALOG_SCHEMA_VERSION = 3
_BENCHMARK_ADAPTER_POLICIES = {
    "BLINK": (
        "test_and_val; hidden test labels are conservatively expanded to all "
        "multiple-choice answers"
    ),
    "3DSRBench": "official COCO main test plus HSSD synthetic test",
}


def _benchmark_stat_snapshot(root: Path) -> dict[str, Any]:
    """Cheap immutability guard for reusing a just-built digest catalog."""

    digest = hashlib.sha256()
    files = 0
    for relative in _BENCHMARK_PATHS.values():
        benchmark_root = root / relative
        if not benchmark_root.exists():
            digest.update(f"missing\0{relative}\n".encode())
            continue
        for path in sorted(value for value in benchmark_root.rglob("*") if value.is_file()):
            stat = path.stat()
            relpath = path.relative_to(root).as_posix()
            digest.update(
                f"{relpath}\0{stat.st_size}\0{stat.st_mtime_ns}\0{stat.st_ctime_ns}\n".encode()
            )
            files += 1
    return {"file_count": files, "stat_digest_sha256": digest.hexdigest()}


def _write_benchmark_catalog_cache(
    path: Path,
    *,
    benchmark_root: Path,
    snapshot: dict[str, Any],
    qa_to_exact: dict[bytes, set[bytes]],
    ownership: dict[bytes, list[dict[str, str]]],
    report: dict[str, Any],
) -> None:
    if path.exists():
        raise FileExistsError(path)
    payload = {
        "schema_version": _BENCHMARK_CATALOG_SCHEMA_VERSION,
        "contract": "decoded_pixel_and_normalized_qa_digest_catalog",
        "benchmark_root": str(benchmark_root),
        "source_stat_snapshot": snapshot,
        "benchmarks": report,
        "qa_to_exact": {
            key.hex(): sorted(value.hex() for value in values)
            for key, values in qa_to_exact.items()
        },
        "ownership": {
            key.hex(): values for key, values in ownership.items()
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_or_build_benchmark_exact_catalog(
    root: str | os.PathLike[str],
    *,
    cache_path: str | os.PathLike[str] | None = None,
    progress: bool = False,
):
    root = Path(root).expanduser().resolve()
    cache = Path(cache_path).expanduser().resolve() if cache_path else None
    snapshot = _benchmark_stat_snapshot(root) if cache is not None else None
    if cache is not None and cache.exists():
        raw = json.loads(cache.read_text())
        if int(raw.get("schema_version", -1)) != _BENCHMARK_CATALOG_SCHEMA_VERSION:
            raise ValueError(f"stale benchmark catalog schema: {cache}")
        if Path(raw.get("benchmark_root", "")).expanduser().resolve() != root:
            raise ValueError(f"benchmark catalog belongs to another root: {cache}")
        if raw.get("source_stat_snapshot") != snapshot:
            raise ValueError(
                f"benchmark files changed after catalog creation; use a new cache path: {cache}"
            )
        qa_to_exact = {
            bytes.fromhex(key): {bytes.fromhex(value) for value in values}
            for key, values in raw["qa_to_exact"].items()
        }
        ownership = {
            bytes.fromhex(key): values for key, values in raw["ownership"].items()
        }
        if progress:
            print(f"[vqa-contamination] reused benchmark catalog {cache}", flush=True)
        return qa_to_exact, ownership, raw["benchmarks"], {
            "path": str(cache),
            "sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
            "reused": True,
            "source_stat_snapshot": snapshot,
        }

    qa_to_exact, ownership, report = build_benchmark_exact_catalog(
        root, progress=progress
    )
    cache_info = None
    if cache is not None:
        _write_benchmark_catalog_cache(
            cache,
            benchmark_root=root,
            snapshot=snapshot,
            qa_to_exact=qa_to_exact,
            ownership=ownership,
            report=report,
        )
        cache_info = {
            "path": str(cache),
            "sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
            "reused": False,
            "source_stat_snapshot": snapshot,
        }
    return qa_to_exact, ownership, report, cache_info


def build_benchmark_exact_catalog(
    root: str | os.PathLike[str], *, progress: bool = False
):
    root = Path(root).expanduser().resolve()
    qa_to_exact: dict[bytes, set[bytes]] = {}
    ownership: dict[bytes, list[dict[str, str]]] = {}
    report = {}
    # Benchmarks often ask several questions about one encoded image. Cache by
    # encoded-byte digest so we pay PIL RGB conversion once while still using
    # decoded pixels (not file bytes) in the actual contamination key.
    rgb_by_encoded_digest: dict[bytes, bytes] = {}
    implemented = set(_BENCHMARK_PATHS)
    for benchmark, relative in _BENCHMARK_PATHS.items():
        if not (root / relative).exists():
            report[benchmark] = {"status": "missing", "rows": 0}
            if progress:
                print(f"[vqa-contamination] benchmark={benchmark} status=missing", flush=True)
            continue
        if benchmark not in implemented:
            report[benchmark] = {"status": "adapter_missing", "rows": 0}
            if progress:
                print(
                    f"[vqa-contamination] benchmark={benchmark} status=adapter_missing",
                    flush=True,
                )
            continue
        rows = 0
        for row in _iter_benchmark_rows(root, benchmark):
            image_digests = []
            for payload in row["images"]:
                encoded = hashlib.sha256(payload).digest()
                digest = rgb_by_encoded_digest.get(encoded)
                if digest is None:
                    digest = _rgb_digest(payload)
                    rgb_by_encoded_digest[encoded] = digest
                image_digests.append(digest)
            qa = _qa_digest(row["question"], row["answer"])
            exact = _exact_key(row["question"], row["answer"], image_digests)
            qa_to_exact.setdefault(qa, set()).add(exact)
            ownership.setdefault(exact, []).append(
                {"benchmark": benchmark, "id": str(row["id"])}
            )
            rows += 1
        report[benchmark] = {
            "status": "indexed",
            "rows": rows,
            "cumulative_unique_encoded_images": len(rgb_by_encoded_digest),
            **(
                {"adapter_policy": _BENCHMARK_ADAPTER_POLICIES[benchmark]}
                if benchmark in _BENCHMARK_ADAPTER_POLICIES
                else {}
            ),
        }
        if progress:
            print(
                f"[vqa-contamination] benchmark={benchmark} status=indexed rows={rows}",
                flush=True,
            )
    return qa_to_exact, ownership, report


def _resolve(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


_AUDIT_QA_TO_EXACT: dict[bytes, set[bytes]] | None = None
_AUDIT_OWNERSHIP: dict[bytes, list[dict[str, str]]] | None = None


def _audit_capability(task: tuple[Any, ...]):
    """Audit one capability; benchmark catalogs are inherited by fork."""

    (
        capability,
        raw,
        manifest_root,
        default_media_root,
        default_image_index,
        progress_every,
    ) = task
    qa_to_exact = _AUDIT_QA_TO_EXACT
    ownership = _AUDIT_OWNERSHIP
    if qa_to_exact is None or ownership is None:
        raise RuntimeError("benchmark catalog was not initialized before audit worker")
    root = Path(manifest_root)
    exposure_path = _resolve(root, raw["exposure_ordinals"])
    offsets_path = _resolve(root, raw["unique_offsets"])
    rows_path = _resolve(root, raw["unique_jsonl"])
    if exposure_path is None or offsets_path is None or rows_path is None:
        raise ValueError(f"{capability} has an incomplete indexed-row contract")
    exposure = np.memmap(exposure_path, dtype="<u4", mode="r")
    selected = np.unique(exposure)
    offsets = np.memmap(offsets_path, dtype="<u8", mode="r")
    population = int(raw["unique_rows"])
    if len(offsets) != population:
        raise ValueError(
            f"{capability} has {len(offsets)} offsets for {population} unique rows"
        )
    selected_all = (
        len(selected) == population
        and population > 0
        and int(selected[0]) == 0
        and int(selected[-1]) == population - 1
    )
    selection_density = len(selected) / max(population, 1)
    media_root = _resolve(root, raw.get("media_root") or default_media_root)
    image_index = _resolve(
        root, raw.get("image_archive_index") or default_image_index
    )
    store = get_zip_image_store(image_index) if image_index else None
    local = Counter()
    leaks = []
    next_progress = int(progress_every) if progress_every else 0
    # A zero-buffer seek/readline per row made dense replay scans syscall-bound.
    # Full selections can stream; dense partial selections benefit from a large
    # buffer because sorted ordinals usually stay in it. Sparse SPAR selections
    # retain exact seeks so they do not pull multi-GB gaps into the page cache.
    buffering = 8 << 20 if selection_density >= 0.05 else 0
    with rows_path.open("rb", buffering=buffering) as rows:
        if selected_all:
            record_iterator = enumerate(rows)
        else:
            def selected_records():
                for value in selected:
                    ordinal = int(value)
                    rows.seek(int(offsets[ordinal]))
                    yield ordinal, rows.readline()

            record_iterator = selected_records()
        for ordinal, line in record_iterator:
            record = json.loads(line)
            question, answer = record_question_answer(record)
            qa = _qa_digest(question, answer)
            local["selected_unique_rows"] += 1
            if next_progress and local["selected_unique_rows"] >= next_progress:
                print(
                    "[vqa-contamination] "
                    f"pid={os.getpid()} capability={capability} "
                    f"selected_unique_rows={local['selected_unique_rows']}/{len(selected)} "
                    f"qa_candidates={local['qa_candidates']} "
                    f"exact_leaks={local['exact_leaks']}",
                    flush=True,
                )
                while next_progress <= local["selected_unique_rows"]:
                    next_progress += int(progress_every)
            if qa not in qa_to_exact:
                continue
            local["qa_candidates"] += 1
            image_digests = []
            for value in record_media(record, "image", "images"):
                payload = (
                    store.read_bytes(value)
                    if store is not None
                    else (
                        Path(value)
                        if Path(value).is_absolute()
                        else media_root / value
                    ).read_bytes()
                )
                image_digests.append(_rgb_digest(payload))
            exact = _exact_key(question, answer, image_digests)
            if exact in qa_to_exact[qa]:
                local["exact_leaks"] += 1
                leaks.append(
                    {
                        "capability": capability,
                        "ordinal": int(ordinal),
                        "benchmarks": ownership.get(exact, []),
                        "question": question,
                        "answer": answer,
                    }
                )
    if local["selected_unique_rows"] != len(selected):
        raise ValueError(
            f"{capability} scanned {local['selected_unique_rows']} rows, "
            f"expected {len(selected)} selected unique rows"
        )
    print(
        "[vqa-contamination] "
        f"capability={capability} complete selected_unique_rows={len(selected)} "
        f"qa_candidates={local['qa_candidates']} exact_leaks={local['exact_leaks']}",
        flush=True,
    )
    return capability, dict(local), leaks


def audit_final_manifest(
    manifest_path: str | os.PathLike[str],
    benchmark_root: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    progress_every: int = 0,
    workers: int = 1,
    benchmark_catalog_cache: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    if int(workers) <= 0:
        raise ValueError("workers must be positive")
    manifest_path = Path(manifest_path).expanduser().resolve()
    with manifest_path.open() as handle:
        manifest = json.load(handle)
    qa_to_exact, ownership, benchmark_report, cache_info = (
        load_or_build_benchmark_exact_catalog(
            benchmark_root,
            cache_path=benchmark_catalog_cache,
            progress=bool(progress_every),
        )
    )
    root = manifest_path.parent
    counters = Counter()
    leaks = []
    by_capability = {}
    tasks = []
    for capability, raw in manifest["capabilities"].items():
        target = int(raw["target_exposures"])
        if target == 0:
            continue
        tasks.append(
            (
                capability,
                dict(raw),
                str(root),
                manifest["media_root"],
                manifest.get("image_archive_index"),
                int(progress_every),
            )
        )

    global _AUDIT_QA_TO_EXACT, _AUDIT_OWNERSHIP
    _AUDIT_QA_TO_EXACT = qa_to_exact
    _AUDIT_OWNERSHIP = ownership
    worker_count = min(int(workers), len(tasks))
    if worker_count > 1:
        # Linux fork shares the read-only benchmark digest catalog copy-on-write;
        # passing it as a task would pickle it once per capability and defeat
        # both speed and memory efficiency.
        context = mp.get_context("fork")
        with context.Pool(worker_count) as pool:
            results = pool.map(_audit_capability, tasks)
    else:
        results = [_audit_capability(task) for task in tasks]
    _AUDIT_QA_TO_EXACT = None
    _AUDIT_OWNERSHIP = None
    for capability, local, capability_leaks in results:
        by_capability[capability] = dict(local)
        counters.update(local)
        leaks.extend(capability_leaks)

    missing_gates = [
        name
        for name, values in benchmark_report.items()
        if values["status"] != "indexed"
    ]
    report = {
        "schema_version": 1,
        "contract": "ordered_decoded_image_content_plus_normalized_question_answer",
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "benchmark_root": str(Path(benchmark_root).expanduser().resolve()),
        "benchmarks": benchmark_report,
        "benchmark_catalog_cache": cache_info,
        "missing_or_unimplemented_gates": missing_gates,
        "counts": dict(counters),
        "exact_leaks": leaks,
        "by_capability": by_capability,
        "passed_available_benchmarks": counters["exact_leaks"] == 0,
        "passed_all_requested_benchmarks": (
            counters["exact_leaks"] == 0 and not missing_gates
        ),
    }
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, output)
    return report


def _write_safe_cycles(
    path: Path,
    prefix: np.ndarray,
    pool: np.ndarray,
    target: int,
    seed: int,
) -> str:
    """Retain safe selected exposures, then refill only from that safe set."""

    prefix = np.asarray(prefix, dtype="<u4")[: int(target)]
    pool = np.unique(np.asarray(pool, dtype="<u4"))
    remaining = int(target) - len(prefix)
    if remaining > 0 and len(pool) == 0:
        raise ValueError(f"cannot safely refill {remaining} exposures from an empty pool")
    digest = hashlib.sha256()
    with path.open("wb", buffering=8 << 20) as handle:
        payload = prefix.tobytes()
        handle.write(payload)
        digest.update(payload)
        rng = np.random.default_rng(int(seed))
        while remaining:
            take = min(len(pool), remaining)
            chosen = pool[rng.permutation(len(pool))[:take]]
            payload = np.asarray(chosen, dtype="<u4").tobytes()
            handle.write(payload)
            digest.update(payload)
            remaining -= take
    return digest.hexdigest()


def sanitize_manifest_exposures(
    manifest_path: str | os.PathLike[str],
    contamination_report_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    mode: str,
) -> dict[str, Any]:
    """Remove exact benchmark rows without ever drawing an unaudited ordinal.

    ``drop`` is intended for legacy replay: matching exposures disappear and
    the final mix builder replaces the resulting source shortfall from the new
    catalogs. ``refill_from_audited_selection`` preserves each capability's
    target by cycling only over ordinals that were already selected and passed
    the exact-content audit. It deliberately does not sample an unselected row.
    """

    if mode not in {"drop", "refill_from_audited_selection"}:
        raise ValueError(f"unsupported contamination sanitation mode: {mode}")
    manifest_path = Path(manifest_path).expanduser().resolve()
    report_path = Path(contamination_report_path).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    incomplete = output.with_name(output.name + ".incomplete")
    if output.exists() or incomplete.exists():
        raise FileExistsError(output if output.exists() else incomplete)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    report = json.loads(report_path.read_text())
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if report.get("manifest_sha256") != manifest_sha:
        raise ValueError("contamination report does not fingerprint this manifest")
    if Path(report.get("manifest", "")).expanduser().resolve() != manifest_path:
        raise ValueError("contamination report points at a different manifest")

    leaks_by_capability: dict[str, set[int]] = {}
    for leak in report.get("exact_leaks", []):
        capability = str(leak["capability"])
        leaks_by_capability.setdefault(capability, set()).add(int(leak["ordinal"]))

    root = manifest_path.parent
    result = json.loads(json.dumps(manifest))
    incomplete.mkdir(parents=True)
    removed_unique = removed_exposures = 0
    try:
        for capability_index, (capability, raw) in enumerate(
            result["capabilities"].items()
        ):
            source_raw = manifest["capabilities"][capability]
            target = int(source_raw["target_exposures"])
            source_schedule = _resolve(root, source_raw["exposure_ordinals"])
            if source_schedule is None:
                raise ValueError(f"{capability} has no exposure schedule")
            exposure = np.fromfile(source_schedule, dtype="<u4")
            if len(exposure) != target:
                raise ValueError(
                    f"{capability} schedule has {len(exposure)} rows, expected {target}"
                )
            banned = np.asarray(
                sorted(leaks_by_capability.get(capability, ())), dtype="<u4"
            )
            if len(banned):
                if np.any(banned >= int(source_raw["unique_rows"])):
                    raise ValueError(f"{capability} contamination ordinal is out of range")
                safe_mask = ~np.isin(exposure, banned)
                present = set(int(value) for value in np.unique(exposure[~safe_mask]))
                if present != set(int(value) for value in banned):
                    raise ValueError(
                        f"{capability} report contains ordinals absent from its schedule"
                    )
            else:
                safe_mask = np.ones(len(exposure), dtype=bool)
            safe = exposure[safe_mask]
            removed_unique += len(banned)
            removed_exposures += len(exposure) - len(safe)

            schedule_name = (
                f"{capability_index:03d}-"
                f"{hashlib.sha256(capability.encode()).hexdigest()[:12]}.ordinals.u32"
            )
            schedule_path = incomplete / schedule_name
            flags_path = source_raw.get("unique_reasoning_flags")
            flags = None
            if flags_path:
                resolved_flags = _resolve(root, flags_path)
                if resolved_flags is None:
                    raise ValueError(f"{capability} reasoning flags are missing")
                flags = np.memmap(resolved_flags, dtype="u1", mode="r")

            if mode == "drop":
                safe.astype("<u4", copy=False).tofile(schedule_path)
                schedule_sha = hashlib.sha256(schedule_path.read_bytes()).hexdigest()
                new_target = len(safe)
                reasoning_target = int(flags[safe].sum()) if flags is not None else None
            else:
                new_target = target
                reasoning_key = (
                    "reasoning_exposures"
                    if "reasoning_exposures" in source_raw
                    else (
                        "selected_reasoning_exposures"
                        if "selected_reasoning_exposures" in source_raw
                        else None
                    )
                )
                seed = int(source_raw.get("selection_seed", 0)) ^ 0x5AFE20260830
                if reasoning_key is not None and flags is not None:
                    reasoning_target = int(source_raw[reasoning_key])
                    direct_target = target - reasoning_target
                    safe_reasoning = safe[flags[safe] != 0]
                    safe_direct = safe[flags[safe] == 0]
                    reasoning_path = incomplete / (schedule_name + ".reasoning")
                    direct_path = incomplete / (schedule_name + ".direct")
                    _write_safe_cycles(
                        reasoning_path,
                        safe_reasoning,
                        safe_reasoning,
                        reasoning_target,
                        seed ^ 0xA11CE,
                    )
                    _write_safe_cycles(
                        direct_path,
                        safe_direct,
                        safe_direct,
                        direct_target,
                        seed ^ 0xD1EEC7,
                    )
                    with schedule_path.open("wb") as handle:
                        handle.write(reasoning_path.read_bytes())
                        handle.write(direct_path.read_bytes())
                    reasoning_path.unlink()
                    direct_path.unlink()
                    schedule_sha = hashlib.sha256(schedule_path.read_bytes()).hexdigest()
                else:
                    reasoning_target = int(flags[safe].sum()) if flags is not None else None
                    schedule_sha = _write_safe_cycles(
                        schedule_path, safe, safe, target, seed
                    )

            raw["target_exposures"] = int(new_target)
            raw["exposure_ordinals"] = schedule_name
            raw["exposure_ordinals_sha256"] = schedule_sha
            if reasoning_target is not None:
                if "reasoning_exposures" in raw:
                    raw["reasoning_exposures"] = int(reasoning_target)
                if "selected_reasoning_exposures" in raw:
                    raw["selected_reasoning_exposures"] = int(reasoning_target)

            for key in (
                "unique_jsonl",
                "unique_offsets",
                "unique_image_counts",
                "unique_text_costs",
                "unique_reasoning_flags",
                "media_root",
                "image_archive_index",
            ):
                if source_raw.get(key):
                    raw[key] = str(_resolve(root, source_raw[key]))

        result["target_exposures"] = sum(
            int(raw["target_exposures"])
            for raw in result["capabilities"].values()
        )
        if "legacy_v4_unique_replay_exposures" in result:
            result["legacy_v4_unique_replay_exposures"] = sum(
                int(raw["target_exposures"])
                for raw in result["capabilities"].values()
                if raw.get("mix_role") == "legacy_v4_replay"
            )
        if "exposure_roles" in result:
            result["exposure_roles"] = {
                role: sum(
                    int(raw["target_exposures"])
                    for raw in result["capabilities"].values()
                    if raw.get("mix_role") == role
                )
                for role in result["exposure_roles"]
            }
        result["contamination_sanitization"] = {
            "contract": "remove_exact_benchmark_matches_from_selected_exposures",
            "mode": mode,
            "parent_manifest": str(manifest_path),
            "parent_manifest_sha256": manifest_sha,
            "contamination_report": str(report_path),
            "contamination_report_sha256": hashlib.sha256(
                report_path.read_bytes()
            ).hexdigest(),
            "reported_exact_leaks": len(report.get("exact_leaks", [])),
            "removed_unique_ordinals": removed_unique,
            "removed_exposures": removed_exposures,
            "refill_pool": (
                "only_nonleaking_ordinals_already_selected_and_audited"
                if mode == "refill_from_audited_selection"
                else None
            ),
        }
        (incomplete / "manifest.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(incomplete, output)
        return result
    except BaseException:
        raise
