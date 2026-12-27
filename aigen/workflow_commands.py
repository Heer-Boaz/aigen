from __future__ import annotations

import argparse
import os
import signal
from pathlib import Path
from typing import Any, TextIO

from aigen.command_io import command_error_payload, dump_json
from aigen.manifest_io import ManifestIOError
from aigen.workflow_cache import WorkflowCacheError
from aigen.progress import StatusReporter
from aigen.runtime_profiles import PROJECT_ROOT
from aigen.workflow_compilation import (
    compile_workflow,
    compile_workflow_run,
)
from aigen.workflow_document_io import (
    load_workflow_document,
    save_workflow_document,
)
from aigen.workflow_execution import (
    WorkflowExecutionError,
    WorkflowInterrupted,
    execute_workflow,
    format_workflow_event,
)
from aigen.workflow_graph import WorkflowGraph
from aigen.workflow_saves import parse_saves, save_results, set_values
from aigen.workflow_templates import (
    animation_workflow_template, character_workflow_template, image_style_workflow_template, keyframed_video_workflow_template,
)


DEFAULT_WORKFLOW_RUNS_ROOT = PROJECT_ROOT / "runs" / "workflows"


def add_workflow_commands(subparsers: Any) -> None:
    command = subparsers.add_parser(
        "workflow",
        help="Create, validate, and execute visual workflows",
    )
    operations = command.add_subparsers(
        dest="workflow_operation",
        required=True,
    )

    new = operations.add_parser(
        "new",
        help="Write a new image, character, animation or keyframed-video workflow document",
    )
    new.add_argument("--output", type=Path, required=True)
    source = new.add_mutually_exclusive_group()
    source.add_argument("--template", choices=("image", "character", "video", "animation"), default="image")
    source.add_argument("--from", type=Path, dest="sprite_set", metavar="FIGURE.toml",
                        help="Write out the workflow of a sprite set, to look at it in the editor")

    validate = operations.add_parser(
        "validate",
        help="Validate a workflow document for execution",
    )
    validate.add_argument("--input", type=Path, required=True)
    validate.add_argument("--target", action="append", dest="targets", help="Execute only this node and its dependencies; repeat for multiple targets")

    run = operations.add_parser("run", help="Execute a workflow with exact-node resume")
    batch = operations.add_parser("batch", help="Run an image workflow with directory overrides")
    for parser in (run, batch):
        parser.add_argument("--input", type=Path, required=True, help="Workflow document, or the TOML file of a sprite set")
        parser.add_argument("--input-dir", type=Path, required=parser is batch)
        parser.add_argument("--output-dir", type=Path, required=parser is batch)
        parser.add_argument("--source", help="Image source node ID to bind to each file")
        parser.add_argument("--target", action="append", dest="targets", help="Execute only this node and its dependencies")
        parser.add_argument("--runs-root", type=Path, default=DEFAULT_WORKFLOW_RUNS_ROOT)
        parser.add_argument("--set", action="append", default=[], dest="settings", metavar="NODE.FIELD=VALUE",
                            help="Use another setting for this run; the document stays as it is")
    run.add_argument("--save", action="append", default=[], dest="saves", metavar="NODE[.OUTPUT]=PATH",
                     help="Write a result to this path, over an earlier file, and run only what it needs. Frames go "
                          "to a directory, .gif or .apng loop, .zip archive or image overview. A .json path takes the report")
    run.add_argument("--base-dir", type=Path, help=argparse.SUPPRESS)
    batch.set_defaults(run_id=None, base_dir=None, saves=[])
    run.add_argument("--run-id", help="Preassigned execution ID for a supervising caller")

    nodes = operations.add_parser("nodes", help="List the kinds of nodes, or describe some with their settings")
    nodes.add_argument("kinds", nargs="*", metavar="kind")


def _document(path: Path) -> WorkflowGraph:
    if path.suffix != ".toml":
        return load_workflow_document(path)
    from aigen.sprite_set import sprite_set_flow
    return sprite_set_flow(path).document


def run_workflow_command(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
    *,
    progress: StatusReporter,
) -> int:
    try:
        if args.workflow_operation == "nodes":
            from aigen.workflow_node_help import describe_nodes
            stdout.write(describe_nodes(args.kinds) + "\n")
            return 0
        if args.workflow_operation == "new":
            output = args.output.expanduser().resolve()
            if output.exists():
                raise WorkflowExecutionError(
                    f"workflow document already exists: {output}"
                )
            templates = {"image": image_style_workflow_template, "character": character_workflow_template,
                         "video": keyframed_video_workflow_template, "animation": animation_workflow_template}
            graph = _document(args.sprite_set.expanduser().resolve()) if args.sprite_set else templates[args.template]()
            save_workflow_document(graph, output)
            payload = {
                "status": "completed",
                "kind": "workflow-document",
                "path": output.as_posix(),
            }
        elif args.workflow_operation == "validate":
            path = args.input.expanduser().resolve()
            workflow = compile_workflow(_document(path), target_node_ids=args.targets, base_dir=path.parent)
            payload = {
                "status": "completed",
                "kind": "workflow-validation",
                "path": path.as_posix(),
                "workflow_digest": workflow.digest,
                "execution_order": list(workflow.execution_order),
            }
        elif args.workflow_operation in ("run", "batch"):
            from aigen.workflow_batch import bind_directories
            path = args.input.expanduser().resolve()
            graph = set_values(_document(path), args.settings)
            saves = parse_saves(graph, args.saves)
            targets = tuple(dict.fromkeys([*(args.targets or ()), *(port.node_id for port, _ in saves)])) or None
            if getattr(args, "input_dir", None) or getattr(args, "output_dir", None) or getattr(args, "source", None):
                graph, targets = bind_directories(
                    graph, targets, input_dir=args.input_dir, output_dir=args.output_dir, source=args.source,
                )
            workflow = compile_workflow_run(
                graph, target_node_ids=targets, base_dir=getattr(args, "base_dir", None) or path.parent,
            )
            forward_progress = os.environ.get("AIGEN_PROGRESS") == "json"

            def emit_event(event: dict[str, object]) -> None:
                if not forward_progress:
                    return
                stdout.write(format_workflow_event(event) + "\n")
                stdout.flush()

            def emit_node_progress(
                node_id: str,
                node_progress: dict[str, object],
            ) -> None:
                if not forward_progress:
                    return
                emit_event(
                    {
                        "node_id": node_id,
                        "node_kind": workflow.node(node_id).node.kind,
                        "status": "running",
                        "progress": node_progress,
                    }
                )

            previous_handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}

            def interrupt_workflow(
                _signum: int,
                _frame: object,
            ) -> None:
                raise WorkflowInterrupted("workflow interrupted")

            try:
                for signum in previous_handlers:
                    signal.signal(signum, interrupt_workflow)
                run_result = execute_workflow(
                    workflow,
                    runs_root=args.runs_root,
                    progress=progress,
                    event_sink=emit_event,
                    node_progress_sink=emit_node_progress,
                    run_id=args.run_id,
                )
                save_results(run_result.node_manifests, saves)
                payload = run_result.to_json()
                if saves:
                    del payload["nodes"], payload["outputs"]
                    payload["saved"] = [str(saved.expanduser().resolve()) for _, saved in saves]
                if args.workflow_operation == "batch":
                    images = next(iter(run_result.terminal_outputs.values()))["image"]
                    from aigen.workflow_artifacts import ImageBatchArtifact
                    exports = list(images.images) if isinstance(images, ImageBatchArtifact) else [Path(images.path).name]
                    payload.update(kind="workflow-batch", output_dir=str(args.output_dir.expanduser().resolve()),
                                   exports=exports)
                emit_event(
                    {
                        "kind": payload["kind"],
                        "status": payload["status"],
                        "run_dir": payload["run_dir"],
                        "result": payload["result"],
                    }
                )
            finally:
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)
        else:
            raise RuntimeError("unsupported workflow operation")
    except KeyboardInterrupt as error:
        dump_json(stderr, command_error_payload(WorkflowInterrupted(str(error) or "workflow interrupted")), pretty=True)
        return 130
    except (OSError, ValueError, ManifestIOError, WorkflowCacheError, WorkflowExecutionError) as error:
        dump_json(stderr, command_error_payload(error), pretty=True)
        return 1

    dump_json(stdout, payload, pretty=True)
    return 0
