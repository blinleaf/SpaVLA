"""Canonical prompts shared by annotation generation and robot inference."""

from __future__ import annotations

import re


MOTION_FORMAT = (
    "Provide the robot arm motion in the following format:\n"
    "move_<right_or_left>:<meters>,move_<down_or_up>:<meters>,"
    "move_<forward_or_backward>:<meters>,roll_<left_or_right>:<degrees>,"
    "rotate_<down_or_up>:<degrees>,rotate_<left_or_right>:<degrees>,"
    "gripper:<open/closed/unchanged>\n"
    "- The first three values are in meters.\n"
    "- The next three values are in degrees.\n"
    "- The last value is the gripper state.\n"
    "- Use commas to separate each parameter.\n"
    "- Do not include any additional text.\n"
    "Example:move_left:0.15,move_down:0.06,move_forward:0,roll_left:0,"
    "rotate_down:0,rotate_right:15,gripper:closed"
)


# Type-2/3 annotations deliberately use concise natural language rather than
# the structured type-1 action syntax above.  Keep the prompt and answer
# contract next to each other: the old prompt requested ``move_left:...`` in
# meters while the stored assistant target was prose in centimeters.  That
# contradiction makes otherwise-correct labels look wrong to the LM loss.
NATURAL_REASONING_TEXT_CONTRACT = "natural_language_cm_v2"

# Versioned co-training contract used by the 2026-08-31 Bridge/Fractal export.
# Type-2/3 retain the exact natural-language centimeter contract above; only
# type-1 changes from a camera/action-format wrapper to the task instruction
# itself.  Keep this separate from ``prompt_type1`` because that function is
# also used to reproduce prompts for older checkpoints at inference time.
DIRECT_TYPE1_REASONING_TEXT_CONTRACT = "direct_type1_natural_language_cm_v3"

LEGACY_NATURAL_TYPE1_PREFIX = (
    "You are given one external (exocentric) robot camera view at the current "
    "timestep. What should the robot do next to "
)
LEGACY_NATURAL_TYPE1_SUFFIX = (
    "? Describe the motion in order: translation in centimeters, then rotation "
    "in degrees, then gripper action."
)

NATURAL_MOTION_RESPONSE_GUIDE = (
    "Answer with one concise natural-language command. Describe translation "
    "in centimeters, then rotation in degrees, then the gripper action. "
    "Mention only motion components that occurred; do not use structured "
    "key-value action syntax.\n"
    "Example: Move about 15 cm left and about 10 cm down; yaw left about 20 "
    "degrees; close the gripper."
)

NATURAL_DISTANCE_RESPONSE_GUIDE = (
    "Answer with one concise sentence in centimeters. If the displacement is "
    "below the motion threshold, answer exactly: Stay in place.\n"
    "Example: The gripper moved about 20 cm."
)

CAMERA_NAMES = {0: "wrist", 1: "exterior_1", 2: "exterior_2"}

_TYPE3_ANSWER_RE = re.compile(
    r"(?:Stay in place\.|The gripper moved about (?:[1-9][0-9]*|0) cm\.)\Z"
)
_GRIPPER_ENDINGS = (
    "open the gripper.",
    "close the gripper.",
    "keep the gripper open.",
    "keep the gripper closed.",
)


def prompt_type2(camera_idx: int | None = None) -> str:
    """Prompt for natural-language inverse motion from a frame pair."""

    if camera_idx is not None:
        cam = CAMERA_NAMES.get(camera_idx, f"camera_{camera_idx}")
        head = (
            f"You are given two robot camera views from the {cam} camera: "
            "one from the current timestep and one from a future timestep. "
            "Describe the robot arm's motion between these two timesteps."
        )
    else:
        head = (
            "You are given two external (exocentric) robot camera views: "
            "one from the current timestep and one from a future timestep. "
            "Describe the robot arm's motion between these two timesteps."
        )
    return f"{head}\n{NATURAL_MOTION_RESPONSE_GUIDE}"


def prompt_type3(camera_idx: int | None = None) -> str:
    """Prompt for natural-language gripper displacement from a frame pair."""

    cam = (
        CAMERA_NAMES.get(camera_idx, f"camera_{camera_idx}")
        if camera_idx is not None
        else "exterior"
    )
    head = (
        f"You are given two robot camera views from the {cam} camera: "
        "one from the current timestep and one from a future timestep. "
        "How far did the robot gripper move between these two timesteps?"
    )
    return f"{head}\n{NATURAL_DISTANCE_RESPONSE_GUIDE}"


def validate_natural_reasoning_conversation(
    task_type: int,
    prompt: str,
    answer: str,
) -> None:
    """Fail closed when a type-2/3 prompt contradicts its assistant target."""

    task_type = int(task_type)
    if task_type not in {2, 3}:
        raise ValueError(
            "natural reasoning conversation validation only supports task "
            f"types 2/3, got {task_type}"
        )
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"task type {task_type} has an empty prompt")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"task type {task_type} has an empty answer")

    if task_type == 2:
        if not prompt.endswith(NATURAL_MOTION_RESPONSE_GUIDE):
            raise ValueError(
                "task type 2 prompt does not declare the natural-language "
                "centimeter motion contract"
            )
        if any(token in prompt for token in ("move_<", "<meters>", "distance:")):
            raise ValueError(
                "task type 2 prompt still contains the legacy structured-action "
                "contract"
            )
        if ":" in answer or "move_" in answer:
            raise ValueError(
                "task type 2 answer uses structured syntax under a natural-language "
                "contract"
            )
        if not answer.endswith(_GRIPPER_ENDINGS):
            raise ValueError(
                "task type 2 answer must end with an explicit natural-language "
                "gripper command/state"
            )
        motion_text = answer.rsplit("; ", 1)[0]
        if motion_text == "Stay in place":
            return
        if "Move " in motion_text and " cm " not in motion_text:
            raise ValueError(
                "task type 2 translation is not expressed in centimeters"
            )
        rotation_words = ("roll ", "yaw ", "pitch ")
        if any(word in motion_text for word in rotation_words) and " degrees" not in motion_text:
            raise ValueError(
                "task type 2 rotation is not expressed in degrees"
            )
        if not (
            motion_text.startswith("Move ")
            or any(word in motion_text for word in rotation_words)
        ):
            raise ValueError(
                f"task type 2 answer has an unknown natural motion form: {answer!r}"
            )
        return

    if not prompt.endswith(NATURAL_DISTANCE_RESPONSE_GUIDE):
        raise ValueError(
            "task type 3 prompt does not declare the natural-language centimeter "
            "distance contract"
        )
    if any(token in prompt for token in ("distance:<", "<meters>")):
        raise ValueError(
            "task type 3 prompt still contains the legacy structured-distance "
            "contract"
        )
    if _TYPE3_ANSWER_RE.fullmatch(answer) is None:
        raise ValueError(
            f"task type 3 answer violates the natural centimeter contract: {answer!r}"
        )


def validate_direct_type1_instruction(prompt: str) -> None:
    """Validate that a type-1 action prompt is only the task instruction.

    The instruction may itself contain punctuation (including ``?`` in a URL),
    so validation rejects only the known wrapper/response-format language.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("task type 1 has an empty task instruction")
    if prompt != prompt.strip():
        raise ValueError("task type 1 instruction has leading/trailing whitespace")
    forbidden = (
        LEGACY_NATURAL_TYPE1_PREFIX,
        LEGACY_NATURAL_TYPE1_SUFFIX,
        "Provide the robot arm motion in the following format:",
        "move_<right_or_left>:<meters>",
    )
    if any(marker in prompt for marker in forbidden):
        raise ValueError(
            "task type 1 contains camera metadata or an action-answer format; "
            "expected the task instruction only"
        )


def extract_direct_type1_instruction(legacy_prompt: str) -> str:
    """Extract the task from the known legacy natural prompt.

    Both delimiters are matched exactly.  In particular, this deliberately does
    not split on ``?`` because some Bridge task strings are YouTube URLs.  Only
    outer whitespace from the source task field is normalized.
    """

    if not isinstance(legacy_prompt, str):
        raise TypeError("legacy type-1 prompt must be a string")
    if not legacy_prompt.startswith(LEGACY_NATURAL_TYPE1_PREFIX):
        raise ValueError("type-1 prompt does not have the known legacy prefix")
    if not legacy_prompt.endswith(LEGACY_NATURAL_TYPE1_SUFFIX):
        raise ValueError("type-1 prompt does not have the known legacy suffix")
    task = legacy_prompt[
        len(LEGACY_NATURAL_TYPE1_PREFIX) : -len(LEGACY_NATURAL_TYPE1_SUFFIX)
    ].strip()
    validate_direct_type1_instruction(task)
    return task


def prompt_type1_direct(task: str, n_cameras: int = 3) -> str:
    """Build a direct-instruction type-1 prompt for the v3 contract.

    ``n_cameras`` remains in the signature so callers can use the same prompt
    builder interface without adding camera-count text to the language input.
    """

    del n_cameras
    if not isinstance(task, str):
        raise TypeError("robot task instruction must be a string")
    task = task.strip()
    validate_direct_type1_instruction(task)
    return task


def prompt_type1(task: str, n_cameras: int = 3) -> str:
    """Build the action prompt used by the type-1 annotation set."""
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Bridge instruction must be a non-empty string")
    if n_cameras >= 3:
        head = (
            "You are given three robot camera views at the current timestep: "
            "one wrist-mounted (egocentric) view and two external (exocentric) "
            "views."
        )
    else:
        head = (
            "You are given one external (exocentric) robot camera view "
            "at the current timestep."
        )
    return f"{head} What should the robot do next to {task}?\n{MOTION_FORMAT}"
