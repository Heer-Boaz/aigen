from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, TextIO, get_args

from aigen.command_io import command_error_payload, dump_json
from aigen.generation.xpixel import (
    XPIXEL_DEFAULTS, XPIXEL_OUTLINES, Transparency, XPixelSettings, XPixelizer,
)
from aigen.progress import StatusReporter


def add_xpixel_options(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--outline", type=int, choices=tuple(XPIXEL_OUTLINES), default=XPIXEL_DEFAULTS.outline,
        help="XPixel outline strength (1 soft, 2 thin, 3 dark)",
    )
    command.add_argument(
        "--transparency", choices=get_args(Transparency), default=XPIXEL_DEFAULTS.transparency,
        help="XPixel mask. Auto follows the input, source reuses its alpha, rgba generates alpha, rgb is opaque.",
    )


def add_xpixel_command(subparsers: Any) -> None:
    command = subparsers.add_parser("pixel-art-xpixel", help="Draw a pixel grid with XPixel and FLUX.2 Klein 4B")
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--long-side", type=int, default=XPIXEL_DEFAULTS.long_side,
                         help="Requested long edge in pixels (12 to 96). XPixel rounds the grid.")
    command.add_argument("--seed", type=int, default=XPIXEL_DEFAULTS.seed)
    add_xpixel_options(command)


def run_xpixel_command(
    args: argparse.Namespace, stdout: TextIO, stderr: TextIO, *, progress: StatusReporter,
) -> int:
    try:
        settings = XPixelSettings(
            long_side=args.long_side, seed=args.seed, outline=args.outline, transparency=args.transparency,
        )
        source = args.input.expanduser().resolve(strict=True)
        output = args.output.expanduser().resolve()
        if output.suffix.lower() != ".png" or source == output:
            raise ValueError("Choose a separate .png output file for XPixel")
        output.parent.mkdir(parents=True, exist_ok=True)
        progress.phase("Load XPixel")
        with XPixelizer() as pixelizer:
            result = pixelizer.pixelize(source, output, settings)
    except (RuntimeError, ValueError, OSError) as error:
        dump_json(stderr, command_error_payload(error), pretty=True)
        return 1
    dump_json(stdout, {"input": str(source), "output": str(output), **result}, pretty=True)
    return 0
