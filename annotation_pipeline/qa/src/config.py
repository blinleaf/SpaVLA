"""Paths, output directories, and model settings for spatial annotation."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
ANNO_ROOT = PACKAGE_ROOT.parent


def _env_path(name: str, default: Path | str) -> Path:
    """Read a path override without requiring the target to exist at import time."""
    return Path(os.getenv(name, str(default))).expanduser()


def _env_first(*names: str, default: str) -> str:
    """Return the first nonempty setting in priority order."""
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return default


def _env_path_first(*names: str, default: Path | str) -> Path:
    return Path(_env_first(*names, default=str(default))).expanduser()

# --- inputs ------------------------------------------------------------------
SCENE_GRAPH_RELEASE_DIR = _env_path(
    "SPATIAL_QA_SCENE_GRAPH_RELEASE_DIR",
    "graphs/bridge",
)
ANNOTATION_DIR = _env_path(
    "SPATIAL_QA_ANNOTATION_DIR", SCENE_GRAPH_RELEASE_DIR / "annotations"
)
MASK_DIR = _env_path("SPATIAL_QA_MASK_DIR", SCENE_GRAPH_RELEASE_DIR / "masks")

LEROBOT_DATASET_DIR = _env_path(
    "SPATIAL_QA_LEROBOT_DATASET_DIR",
    "data/bridge_orig_1.0.0_lerobot",
)
# May also be overridden with the old flat directory of ``episode_XXXXXX.mp4`` files.
RGB_VIDEO_DIR = _env_path(
    "SPATIAL_QA_RGB_VIDEO_DIR", LEROBOT_DATASET_DIR / "videos"
)
RGB_CAMERA = os.getenv("SPATIAL_QA_RGB_CAMERA", "image_0")

# The rulebook. Every instructional sentence the annotation path sends lives in this
# file; none of it lives in Python. See prompts.py.
PROMPT_FILE = _env_path(
    "SPATIAL_QA_PROMPT_FILE",
    ANNO_ROOT / "prompt" / "prompt-0904" / "prompt-0904-clean.json",
)

# --- outputs -----------------------------------------------------------------
OUTPUT_ROOT = _env_path_first(
    "SPATIAL_QA_V4_OUTPUT_ROOT",
    "SPATIAL_QA_OUTPUT_ROOT",
    default=ANNO_ROOT.parent / "output",
)
LATEST_LINK = OUTPUT_ROOT / "latest"


@dataclass(frozen=True)
class Layout:
    """Paths under the output directory for one run tag."""

    run_tag: str
    root: Path

    @property
    def instructions(self) -> Path:
        return self.root / "instructions"

    @property
    def visual(self) -> Path:
        return self.root / "visual"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def pipeline(self) -> Path:
        return self.root / "pipeline"

    @property
    def calls(self) -> Path:
        """Requests, replies, and usage for individual calls."""
        return self.pipeline / "calls"

    @property
    def translation(self) -> Path:
        return self.pipeline / "translation"

    def all_dirs(self) -> tuple[Path, ...]:
        return (
            self.root, self.instructions, self.visual, self.reports,
            self.pipeline, self.calls, self.translation,
        )

    def ensure(self) -> Layout:
        for directory in self.all_dirs():
            directory.mkdir(parents=True, exist_ok=True)
        return self


def default_run_tag() -> str:
    return f"{date.today():%Y-%m-%d}-output"


def resolve_run(tag: str | None = None) -> Layout:
    """``tag`` is a directory name under ``output/``; ``latest`` follows the symlink."""
    if tag in (None, ""):
        tag = default_run_tag()
    if tag == "latest":
        root = LATEST_LINK.resolve()
        return Layout(run_tag=root.name, root=root)
    return Layout(run_tag=tag, root=OUTPUT_ROOT / tag)


def existing_runs() -> list[str]:
    if not OUTPUT_ROOT.is_dir():
        return []
    return sorted(
        p.name for p in OUTPUT_ROOT.iterdir()
        if p.is_dir() and not p.is_symlink() and (p / "instructions").is_dir()
    )


def update_latest_link(layout: Layout) -> None:
    try:
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        if LATEST_LINK.is_symlink() or LATEST_LINK.exists():
            LATEST_LINK.unlink()
        LATEST_LINK.symlink_to(layout.root.name)
    except OSError:
        pass


# --- providers ---------------------------------------------------------------
DEFAULT_PROVIDER = os.getenv("SPATIAL_QA_PROVIDER", "openai-compatible")
SPATIAL_QA_API_KEY_ENV = "SPATIAL_QA_API_KEY"
OPENAI_COMPATIBLE_BASE_URL = os.getenv("SPATIAL_QA_API_BASE_URL", "")
OPENAI_COMPATIBLE_MODEL = os.getenv("SPATIAL_QA_MODEL", "")
OPENAI_COMPATIBLE_REASONING_EFFORT = os.getenv("SPATIAL_QA_REASONING_EFFORT", "low")

AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
AZURE_API_KEY_ENV = "AZURE_OPENAI_API_KEY"

TRANSLATE_PROVIDER = os.getenv("SPATIAL_QA_TRANSLATE_PROVIDER", DEFAULT_PROVIDER)
TRANSLATE_MODEL = os.getenv("SPATIAL_QA_TRANSLATE_MODEL") or None
TRANSLATE_REASONING_EFFORT = os.getenv("SPATIAL_QA_TRANSLATE_REASONING_EFFORT") or None
MAX_COMPLETION_TOKENS = int(_env_first("SPATIAL_QA_MAX_COMPLETION_TOKENS", default="16384"))
OPENAI_COMPATIBLE_TIMEOUT_S = float(_env_first("SPATIAL_QA_API_TIMEOUT_S", default="600"))


# --- episode paths -----------------------------------------------------------
_ANNOTATION_NAME = re.compile(r"^episode_(\d{6})_annotation\.json$")
_MASK_NAME = re.compile(r"^episode_(\d{6})_hybrid_scene_graph_masks\.npz$")


def _ids_in(directory: Path, pattern: str, name_re: re.Pattern[str]) -> set[int]:
    if not directory.is_dir():
        return set()
    ids: set[int] = set()
    for path in directory.glob(pattern):
        match = name_re.match(path.name)
        if match:
            ids.add(int(match.group(1)))
    return ids


def annotation_episode_ids() -> set[int]:
    """All release records, including episodes rejected by scene-graph QA."""
    return _ids_in(ANNOTATION_DIR, "episode_*_annotation.json", _ANNOTATION_NAME)


def mask_episode_ids() -> set[int]:
    """Episodes that passed scene-graph QA and therefore have publishable masks."""
    return _ids_in(
        MASK_DIR, "episode_*_hybrid_scene_graph_masks.npz", _MASK_NAME
    )


def episode_ids() -> list[int]:
    """Episodes safe to send downstream: a release JSON and mask cache both exist."""
    return sorted(annotation_episode_ids() & mask_episode_ids())


def annotation_path(episode_idx: int) -> Path:
    return ANNOTATION_DIR / f"episode_{episode_idx:06d}_annotation.json"


def mask_npz_path(episode_idx: int) -> Path:
    return MASK_DIR / f"episode_{episode_idx:06d}_hybrid_scene_graph_masks.npz"


def rgb_video_path(episode_idx: int) -> Path:
    filename = f"episode_{episode_idx:06d}.mp4"
    flat = RGB_VIDEO_DIR / filename
    if flat.is_file():
        return flat
    return (
        RGB_VIDEO_DIR
        / f"chunk-{episode_idx // 1000:03d}"
        / f"observation.images.{RGB_CAMERA}"
        / filename
    )


def input_errors(episodes: list[int] | tuple[int, ...] = ()) -> list[str]:
    """Human-readable preflight failures for roots plus the requested episodes."""
    errors: list[str] = []
    for label, path, kind in (
        ("annotation directory", ANNOTATION_DIR, "dir"),
        ("mask directory", MASK_DIR, "dir"),
        ("RGB video directory", RGB_VIDEO_DIR, "dir"),
        ("prompt file", PROMPT_FILE, "file"),
    ):
        exists = path.is_dir() if kind == "dir" else path.is_file()
        if not exists:
            errors.append(f"{label} not found: {path}")
    for episode_idx in episodes:
        for label, path in (
            ("annotation", annotation_path(episode_idx)),
            ("mask", mask_npz_path(episode_idx)),
            ("RGB video", rgb_video_path(episode_idx)),
        ):
            if not path.is_file():
                errors.append(f"episode {episode_idx}: {label} not found: {path}")
    return errors


# --- what survives of contract.py --------------------------------------------
# Bridge frames are 256x256. Badges and 2 px contours are illegible at that size once
# JPEG has been through them, so everything is drawn on a NEAREST upscale.
VISUAL_UPSCALE = 3

# Distinct badge colours, cycled by tag order. Chosen for contrast against the
# wooden-tabletop and stainless backgrounds that dominate Bridge footage.
BADGE_PALETTE = (
    (231, 76, 60), (52, 152, 219), (46, 204, 113), (241, 196, 15),
    (155, 89, 182), (26, 188, 156), (230, 126, 34), (149, 165, 166),
)

# task.md says the widowx gripper crossbar is about 10 cm. The exact figure is
# published per episode at metric_calibration.robot_cad.extent_knots_m; this is the
# fallback, measured identical on all 20 episodes of this sample.
GRIPPER_CROSSBAR_FALLBACK_M = 0.104569

_HAN_RANGE = re.compile(r"[㐀-鿿豈-﫿　-〿＀-￯]")


def assert_prompt_is_english(prompt: str, *, where: str) -> None:
    """Raise if an annotation-path prompt carries CJK text.

    Deliberately an exception rather than a flag: a prompt is built and sent in one
    breath, so there is no later stage that could act on a warning, and a run that
    silently reasons in two scripts is worse than a run that stops.

    The translation stage is exempt -- Chinese is its entire output -- and calls this
    on nothing.
    """
    found = _HAN_RANGE.findall(prompt or "")
    if found:
        sample = "".join(dict.fromkeys(found))[:40]
        raise ValueError(
            f"{where}: annotation prompt contains CJK characters ({sample!r}). "
            f"The annotation path is English end to end; Chinese is produced by the "
            f"separate translation pass. Find where this text entered and keep it out."
        )
