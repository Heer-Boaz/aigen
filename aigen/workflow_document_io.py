from __future__ import annotations

from pathlib import Path

from aigen.manifest_io import atomic_write_json, read_json
from aigen.workflow_graph import WorkflowGraph


def load_workflow_document(path: Path) -> WorkflowGraph:
    payload = read_json(path, label="workflow document")
    if "workflow_id" not in payload:
        raise ValueError(f"workflow document is missing workflow_id: {path}")
    return WorkflowGraph.model_validate(payload)


def save_workflow_document(document: WorkflowGraph, path: Path) -> None:
    atomic_write_json(
        path,
        document.model_dump(mode="json"),
        sort_keys=False,
    )
