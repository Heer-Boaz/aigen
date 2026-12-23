from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, TextIO

from aigen.command_io import dump_json, write_json
from aigen.models.downloads import (
    ModelDownloadError,
    download_models,
    load_download_manifest,
)
from aigen.models.storage import ModelStorageError, deduplicate_models, open_model_storage
from aigen.progress import StatusReporter


def add_model_commands(subparsers: Any) -> None:
    models = subparsers.add_parser("models", help="Model download and storage tools")
    model_subparsers = models.add_subparsers(dest="models_command", required=True)

    download = model_subparsers.add_parser(
        "download",
        help="Download Hugging Face model repos from a model download manifest",
    )
    download.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Model download manifest JSON",
    )
    deduplicate = model_subparsers.add_parser(
        "deduplicate", help="Replace identical model weights with hardlinks",
    )
    deduplicate.add_argument(
        "--paths", type=Path, nargs="+",
        help="Directories to scan; defaults to models-root. May include training runs.",
    )
    deduplicate.add_argument(
        "--min-size-mib", type=int, default=100,
        help="Minimum weight file size to scan (default: 100 MiB)",
    )
    for command in (download, deduplicate):
        command.add_argument(
            "--models-root", type=Path, required=True,
            help="Directory where downloaded model categories and the storage index are stored",
        )
        command.add_argument(
            "--output", type=Path,
            help="Optional JSON result path; defaults to stdout",
        )
        command.add_argument(
            "--dry-run", action="store_true", help="Show the plan without changing model files",
        )
        command.add_argument(
            "--compact", action="store_true", help="Write compact JSON",
        )


def run_model_command(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
    *,
    progress: StatusReporter,
) -> int:
    try:
        if args.models_command == "deduplicate":
            progress.phase("inspect duplicate model weights")
            with open_model_storage(args.models_root, save=not args.dry_run) as storage:
                payload = deduplicate_models(
                    storage, args.paths or [args.models_root],
                    min_bytes=args.min_size_mib * 1024 ** 2, dry_run=args.dry_run,
                )
        else:
            result = download_models(
                load_download_manifest(args.manifest),
                args.models_root,
                dry_run=args.dry_run,
                progress=progress,
            )
            payload = result.to_json()
    except ModelDownloadError as error:
        dump_json(stderr, error.to_json(), pretty=not args.compact)
        return 1
    except (ModelStorageError, OSError) as error:
        dump_json(stderr, {"status": "error", "error": type(error).__name__, "message": str(error)}, pretty=not args.compact)
        return 1
    if args.output:
        write_json(args.output, payload, pretty=not args.compact)
    else:
        dump_json(stdout, payload, pretty=not args.compact)
    return 0
