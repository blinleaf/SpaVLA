"""
RoboInter LMDB annotation reader.

LMDB format:
  key: b"{id}_{view}"  (e.g. "3072_exterior_image_1_left")
  value: pickle dict {frame_idx(int): {
      "substask": str,           # e.g. "pick up the bowl on the sink"
      "primitive_skill": str,    # e.g. "pick"
      "instruction_add": str,    # global instruction
      "time_clip": [[start, end], ...],
      "object_box": [[x1,y1],[x2,y2]] | None,
      "placement_proposal": [[x1,y1],[x2,y2]] | None,
      "trace": ... | None,
      "gripper_box": ... | None,
      "contact_frame": int | None,
      "state_affordance": list[float] | None,
      "affordance_box": ... | None,
      "contact_points": ... | None,
      "segmentation": ... | None,
      "origin_shape": [W, H],
  }}
"""

import json
import pickle
from pathlib import Path
from threading import Lock
from typing import Iterator


DEFAULT_LMDB_PATH = Path(
    "data/annotations_bridge_fractal_droid/"
    "robointer_lmdb/Annotation_pure/annotations"
)
DEFAULT_QSHEET_PATH = Path(
    "data/annotations_bridge_fractal_droid/"
    "robointer_meta/RoboInter_Data_Qsheet.json"
)


# python-lmdb requires one Environment object per path inside a process.  The
# episode runner intentionally creates one loader per worker thread, so a
# per-reader lazy ``lmdb.open`` races and raises "environment is already open"
# as soon as workers > 1.  Share the read-only handle process-wide while each
# reader retains an explicit reference.  Transactions remain thread-local and
# are supported concurrently by LMDB.
_SHARED_ENVIRONMENTS: dict[str, dict[str, object]] = {}
_SHARED_ENVIRONMENTS_LOCK = Lock()


class RoboInterLMDBReader:
    """Lazy reader for RoboInter LMDB annotations.

    Usage:
        reader = RoboInterLMDBReader()
        entry = reader[b"3072_exterior_image_1_left"]
        segments = reader.get_segments("3072_exterior_image_1_left")
    """

    def __init__(
        self,
        lmdb_path: str | Path = DEFAULT_LMDB_PATH,
        qsheet_path: str | Path | None = DEFAULT_QSHEET_PATH,
    ):
        self.lmdb_path = Path(lmdb_path)
        self._env = None
        self._env_key: str | None = None
        self._env_lock = Lock()
        self._qsheet = None
        self._qsheet_path = Path(qsheet_path) if qsheet_path else None

    # ── LMDB access ────────────────────────────────────────────────────

    @property
    def env(self):
        if self._env is None:
            with self._env_lock:
                if self._env is None:
                    import lmdb
                    key = str(self.lmdb_path.expanduser().resolve())
                    with _SHARED_ENVIRONMENTS_LOCK:
                        shared = _SHARED_ENVIRONMENTS.get(key)
                        if shared is None:
                            shared = {
                                "env": lmdb.open(
                                    key,
                                    readonly=True,
                                    lock=False,
                                    readahead=False,
                                    meminit=False,
                                ),
                                "references": 0,
                            }
                            _SHARED_ENVIRONMENTS[key] = shared
                        shared["references"] = int(
                            shared["references"]
                        ) + 1
                        self._env = shared["env"]
                        self._env_key = key
        return self._env

    @property
    def num_entries(self) -> int:
        with self.env.begin() as txn:
            return txn.stat()["entries"]

    def get_raw(self, key: str | bytes) -> dict:
        """Get raw per-frame annotation dict for a given key."""
        if isinstance(key, str):
            key = key.encode()
        with self.env.begin() as txn:
            value = txn.get(key)
            if value is None:
                raise KeyError(f"Key not found: {key}")
            return pickle.loads(value)

    def keys(self, limit: int | None = None) -> list[str]:
        """Return all (or first `limit`) keys in the LMDB."""
        result = []
        with self.env.begin() as txn:
            cursor = txn.cursor()
            for key, _ in cursor:
                result.append(key.decode())
                if limit and len(result) >= limit:
                    break
        return result

    def iter_entries(
        self, limit: int | None = None
    ) -> Iterator[tuple[str, dict]]:
        """Iterate over (key, raw_annotation) pairs."""
        with self.env.begin() as txn:
            cursor = txn.cursor()
            for i, (key, value) in enumerate(cursor):
                if limit and i >= limit:
                    break
                yield key.decode(), pickle.loads(value)

    # ── QSheet metadata ────────────────────────────────────────────────

    @property
    def qsheet(self) -> dict:
        if self._qsheet is None:
            if self._qsheet_path and self._qsheet_path.exists():
                with open(self._qsheet_path) as f:
                    self._qsheet = json.load(f)
            else:
                self._qsheet = {}
        return self._qsheet

    def get_quality(self, key: str, field: str = "Q_substask") -> str | None:
        """Get quality rating for a key. Returns 'Primary'/'Secondary'/None."""
        entry = self.qsheet.get(key, {})
        return entry.get(field)

    def primary_keys(self) -> list[str]:
        """Return keys where Q_substask == 'Primary'."""
        return [k for k, v in self.qsheet.items() if v.get("Q_substask") == "Primary"]

    # ── Segment extraction ─────────────────────────────────────────────

    def get_segments(self, key: str) -> list[dict]:
        """Extract merged subtask segments from per-frame annotations.

        Returns: [{"start_frame": 0, "end_frame": 89,
                   "action_text": "pick up the bowl",
                   "primitive_skill": "pick"}, ...]
        """
        raw = self.get_raw(key)
        return self._merge_frames(raw)

    def get_instruction(self, key: str) -> str:
        """Get the global instruction for this entry."""
        raw = self.get_raw(key)
        first_frame = raw[min(raw.keys())]
        return first_frame.get("instruction_add", "")

    @staticmethod
    def _merge_frames(raw: dict) -> list[dict]:
        """Merge consecutive frames with the same subtask into segments."""
        if not raw:
            return []

        sorted_frames = sorted(raw.keys())
        segments = []
        cur_text = raw[sorted_frames[0]].get("substask", "")
        cur_prim = raw[sorted_frames[0]].get("primitive_skill", "")
        cur_start = sorted_frames[0]

        for fi in sorted_frames[1:]:
            text = raw[fi].get("substask", "")
            if text != cur_text:
                segments.append({
                    "start_frame": cur_start,
                    "end_frame": fi - 1,
                    "action_text": cur_text,
                    "primitive_skill": cur_prim,
                })
                cur_text = text
                cur_prim = raw[fi].get("primitive_skill", "")
                cur_start = fi

        segments.append({
            "start_frame": cur_start,
            "end_frame": sorted_frames[-1],
            "action_text": cur_text,
            "primitive_skill": cur_prim,
        })

        return segments

    def get_stats(self, keys: list[str] | None = None, limit: int = 1000) -> dict:
        """Compute summary stats over a set of entries.

        Returns dict with subtask_count distribution, primitive_skill counts, etc.
        """
        from collections import Counter

        if keys is None:
            keys = self.keys(limit=limit)
        else:
            keys = keys[:limit]

        subtask_counts = []
        frame_lengths = []
        primitive_counter = Counter()
        text_counter = Counter()
        multi_subtask = 0

        for key in keys:
            try:
                segments = self.get_segments(key)
            except Exception:
                continue

            subtask_counts.append(len(segments))
            if len(segments) > 1:
                multi_subtask += 1

            raw = self.get_raw(key)
            frame_lengths.append(len(raw))

            for seg in segments:
                text_counter[seg["action_text"]] += 1
                if seg["primitive_skill"]:
                    primitive_counter[seg["primitive_skill"]] += 1

        return {
            "num_entries": len(keys),
            "multi_subtask_entries": multi_subtask,
            "avg_subtasks": sum(subtask_counts) / len(subtask_counts) if subtask_counts else 0,
            "max_subtasks": max(subtask_counts, default=0),
            "avg_frames": sum(frame_lengths) / len(frame_lengths) if frame_lengths else 0,
            "primitive_skills": dict(primitive_counter.most_common()),
            "top_subtasks": dict(text_counter.most_common(20)),
        }

    def close(self):
        with self._env_lock:
            environment = self._env
            key = self._env_key
            self._env = None
            self._env_key = None
            if environment is None or key is None:
                return
            with _SHARED_ENVIRONMENTS_LOCK:
                shared = _SHARED_ENVIRONMENTS.get(key)
                if shared is None or shared.get("env") is not environment:
                    return
                references = int(shared["references"]) - 1
                if references > 0:
                    shared["references"] = references
                    return
                environment.close()
                _SHARED_ENVIRONMENTS.pop(key, None)

    def __del__(self):
        try:
            self.close()
        except Exception:
            # Module globals and extension objects may already be torn down at
            # interpreter exit. Explicit ``close`` still reports real errors.
            pass
