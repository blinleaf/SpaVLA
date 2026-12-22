"""Command dispatcher for the visualization package."""

from __future__ import annotations

import argparse
import importlib
import sys


COMMANDS = {
    "object-masks": (
        "annotator.visualization.object_masks",
        "Per-frame object masks with metric dimensions",
    ),
    "scene-graph": (
        "annotator.visualization.scene_graph",
        "Object-only hybrid XYZ scene graph and reprojection video",
    ),
    "scene-reproj": (
        "annotator.visualization.scene_reprojection",
        "Focused calibration and OBB reprojection diagnostic",
    ),
    "static-scene-graph": (
        "annotator.visualization.static_scene_graph",
        "Multi-frame static metric scene graph and images",
    ),
}


def _build_parser() -> argparse.ArgumentParser:
    lines = [
        f"  {name:<20} {description}"
        for name, (_, description) in COMMANDS.items()
    ]
    return argparse.ArgumentParser(
        prog="python -m annotator.visualization",
        description="Unified visualization pipeline CLI.",
        epilog="commands:\n" + "\n".join(lines)
               + "\n\nUse '<command> --help' for command-specific options.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    if not arguments or arguments[0] in {"-h", "--help"}:
        parser.print_help()
        return 0

    command, command_arguments = arguments[0], arguments[1:]
    if command not in COMMANDS:
        parser.error(
            f"unknown command {command!r}; choose from {', '.join(COMMANDS)}",
        )
    module_name = COMMANDS[command][0]
    module = importlib.import_module(module_name)
    return module.main(command_arguments)


if __name__ == "__main__":
    main()
