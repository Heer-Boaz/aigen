"""Write workflows as a short Python script. The result is an ordinary document for the editor.

    from aigen.workflow_script import Flow

    flow = Flow("Walk")
    sheet = flow.add("image-source", path="/art/walk.png")
    walk = flow.add("split-sprite-sheet", image=sheet, columns=4, rows=3, mode="components")
    small = flow.add("scale-frames", images=walk, factor=0.32)
    flow.run(save={small: "/tmp/walk.png"})
    flow.save("walk.json")

`aigen workflow nodes` lists the kinds with their inputs and settings.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re

from aigen.progress import SILENT_STATUS
from aigen.workflow_commands import DEFAULT_WORKFLOW_RUNS_ROOT
from aigen.workflow_compilation import compile_workflow_run
from aigen.workflow_document_io import save_workflow_document
from aigen.workflow_execution import WorkflowRunResult, execute_workflow
from aigen.workflow_graph import (
    NodeKind, NodePortRef, WorkflowConnection, WorkflowGraph, WorkflowNode, node_definition,
)
from aigen.workflow_layout import auto_layout_positions
from aigen.workflow_saves import save_results, with_settings
from aigen.workflow_templates import create_workflow_node


@dataclass(frozen=True)
class Step:
    """A node of a flow, or one output of it: `sam["cutout"]`."""

    node_id: str
    kind: NodeKind
    port: str | None = None

    def __getitem__(self, port: str) -> Step:
        return Step(self.node_id, self.kind, port)

    def output(self) -> NodePortRef:
        outputs = [output.name for output in node_definition(self.kind).outputs]
        if self.port is None and len(outputs) > 1:
            raise ValueError(f"{self.node_id} has several outputs, choose one: {', '.join(outputs)}")
        return NodePortRef(node_id=self.node_id, port=self.port or outputs[0])


class Flow:
    def __init__(self, name: str) -> None:
        self.name = name
        self._base_dir = Path.cwd()
        self._nodes: list[WorkflowNode] = []
        self._wires: list[WorkflowConnection] = []
        self._kinds: Counter[str] = Counter()

    def add(self, kind: str, id: str | None = None, *, title: str | None = None, **values: object) -> Step:
        """Values named after an input take a step, or a list of them; the others are settings."""
        kind = NodeKind(kind)
        self._kinds[kind] += 1
        node_id = id or (f"{kind}-{self._kinds[kind]}" if self._kinds[kind] > 1 else kind.value)
        node = create_workflow_node(kind, node_id=node_id, title=title)
        inputs = {port.name for port in node_definition(kind).inputs}
        self._nodes.append(with_settings(node, {name: value for name, value in values.items() if name not in inputs}))
        for port in values.keys() & inputs:
            sources = values[port]
            for order, source in enumerate([sources] if isinstance(sources, Step) else sources):
                self._wires.append(WorkflowConnection(
                    id=f"wire-{len(self._wires) + 1}", source=source.output(),
                    target=NodePortRef(node_id=node_id, port=port), order=order,
                ))
        return Step(node_id, kind)

    @property
    def document(self) -> WorkflowGraph:
        # The same name finds its earlier results again.
        slug = re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")
        graph = WorkflowGraph(workflow_id=f"script-{slug}", name=self.name, nodes=tuple(self._nodes),
                              connections=tuple(self._wires))
        places = auto_layout_positions(graph)
        return graph.model_copy(update={"nodes": tuple(
            node.model_copy(update={"layout": places[node.id]}) for node in graph.nodes)})

    def save(self, path: str | Path) -> None:
        target = Path(path).expanduser().resolve()
        save_workflow_document(self.document, target)
        self._base_dir = target.parent

    def run(self, *targets: Step, save: Mapping[Step, str | Path] | None = None,
            runs_root: Path = DEFAULT_WORKFLOW_RUNS_ROOT) -> WorkflowRunResult:
        """Resolve node paths from the saved document or, before saving, the creation directory."""
        wanted = [(step.output(), Path(path)) for step, path in (save or {}).items()]
        node_ids = list(dict.fromkeys([step.node_id for step in targets] + [port.node_id for port, _ in wanted]))
        result = execute_workflow(
            compile_workflow_run(self.document, target_node_ids=node_ids or None, base_dir=self._base_dir),
            runs_root=runs_root, progress=SILENT_STATUS,
        )
        save_results(result.node_manifests, wanted)
        return result
