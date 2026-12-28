from __future__ import annotations

import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import UnionType
from typing import Union, cast, get_args, get_origin

from pydantic import BaseModel, TypeAdapter, ValidationError

from aigen.generation.animegen_i2v import animegen_sampling_profile
from aigen.generation.image_edit import image_edit_backend_settings
from aigen.image_dimensions import parse_point
from aigen.workflow_graph import (
    AnimeGenI2VNode,
    FramePostprocessNode,
    ImageEditNode,
    CharacterEditNode,
    ComposeCanvasNode,
    ImageCollectionNode,
    ImageSelectionNode,
    ImageSelectionConfig,
    ImageResultReference,
    ImagePostprocessNode,
    NodeKind,
    NodeLayout,
    NodePortRef,
    WorkflowConnection,
    WorkflowGraph,
    WorkflowNode,
    node_definition,
)
from aigen.workflow_layout import (
    auto_layout_positions,
    collision_free_node_layout,
)
from aigen.workflow_templates import (
    create_workflow_node,
    postprocess_config_for_model,
)


DEFAULT_WORKFLOW_HISTORY_LIMIT = 128


@dataclass(frozen=True, slots=True)
class _WorkflowEditRecord:
    before: WorkflowGraph
    after: WorkflowGraph
    before_revision: int
    after_revision: int
    label: str


@dataclass(frozen=True, slots=True)
class WorkflowPropertyEdit:
    node_id: str | None
    field_name: str
    raw_value: object


class WorkflowPropertyEditError(ValueError):
    def __init__(
        self,
        edit: WorkflowPropertyEdit,
        error: ValidationError | ValueError,
    ) -> None:
        super().__init__(str(error))
        self.edit = edit


class WorkflowEditBuffer:
    """Owns one workflow document, its save revision and edit history."""

    def __init__(
        self,
        document: WorkflowGraph,
        *,
        document_path: Path | None = None,
        history_limit: int = DEFAULT_WORKFLOW_HISTORY_LIMIT,
    ) -> None:
        self._undo: deque[_WorkflowEditRecord] = deque(
            maxlen=history_limit
        )
        self._redo: deque[_WorkflowEditRecord] = deque(
            maxlen=history_limit
        )
        self._document = document
        self._document_path = document_path
        self._revision = 0
        self._next_revision = 1
        self._saved_revision = 0

    @property
    def document(self) -> WorkflowGraph:
        return self._document

    @property
    def document_path(self) -> Path | None:
        return self._document_path

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def dirty(self) -> bool:
        return self._revision != self._saved_revision

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_label(self) -> str | None:
        return self._undo[-1].label if self._undo else None

    @property
    def redo_label(self) -> str | None:
        return self._redo[-1].label if self._redo else None

    def replace_document(self, document: WorkflowGraph) -> None:
        self._reset(document, document_path=None)

    def load_document(
        self,
        document: WorkflowGraph,
        document_path: Path,
    ) -> None:
        self._reset(document, document_path=document_path)

    def mark_saved(self, document_path: Path) -> None:
        self._document_path = document_path
        self._saved_revision = self._revision

    def undo(self) -> bool:
        if not self._undo:
            return False
        record = self._undo.pop()
        self._redo.append(record)
        self._document = record.before
        self._revision = record.before_revision
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        record = self._redo.pop()
        self._undo.append(record)
        self._document = record.after
        self._revision = record.after_revision
        return True

    def rename_graph(self, name: str) -> bool:
        edit = WorkflowPropertyEdit(
            node_id=None,
            field_name="name",
            raw_value=name,
        )
        return self._commit(
            document_with_property_edit(self._document, edit),
            _property_edit_label(self._document, edit),
        )

    def add_node(
        self,
        kind: NodeKind,
        *,
        x: int,
        y: int,
    ) -> WorkflowNode:
        layout = collision_free_node_layout(
            self._document,
            kind,
            x=x,
            y=y,
        )
        node = create_workflow_node(
            kind,
            x=layout.x,
            y=layout.y,
        )
        document = _rebuild_graph(
            self._document,
            nodes=[*self._document.nodes, node],
        )
        self._commit(document, f"Add {node.title}")
        return node

    def delete_node(self, node_id: str) -> bool:
        removed = self._document.node(node_id)
        removed_connections = [
            connection
            for connection in self._document.connections
            if connection.source.node_id == node_id
            or connection.target.node_id == node_id
        ]
        affected_targets = {
            (connection.target.node_id, connection.target.port)
            for connection in removed_connections
            if connection.target.node_id != node_id
        }
        removed_connection_ids = {
            connection.id for connection in removed_connections
        }
        document = _rebuild_graph(
            self._document,
            nodes=[
                node
                for node in self._document.nodes
                if node.id != node_id
            ],
            connections=_normalized_connection_orders(
                [
                    connection
                    for connection in self._document.connections
                    if connection.id not in removed_connection_ids
                ],
                affected_targets,
            ),
        )
        return self._commit(document, f"Delete {removed.title}")

    def delete_connection(self, connection_id: str) -> bool:
        connection = _connection_by_id(
            self._document,
            connection_id,
        )
        document = _rebuild_graph(
            self._document,
            connections=_normalized_connection_orders(
                [
                    retained
                    for retained in self._document.connections
                    if retained.id != connection_id
                ],
                {
                    (
                        connection.target.node_id,
                        connection.target.port,
                    )
                },
            ),
        )
        return self._commit(
            document,
            (
                f"Disconnect {connection.source.node_id}."
                f"{connection.source.port}"
            ),
        )

    def connect_ports(
        self,
        source: NodePortRef,
        target: NodePortRef,
    ) -> WorkflowConnection:
        existing = next(
            (
                connection
                for connection in self._document.connections
                if connection.source == source
                and connection.target == target
            ),
            None,
        )
        if existing is not None:
            return existing

        target_node = self._document.node(target.node_id)
        target_port = node_definition(target_node.kind).input(target.port)
        if target_port is None:
            raise ValueError(
                f"unknown input {target.node_id}.{target.port}"
            )

        retained = [
            connection
            for connection in self._document.connections
            if target_port.multiple
            or connection.target != target
        ]
        order = (
            max(
                (
                    connection.order
                    for connection in retained
                    if connection.target == target
                ),
                default=-1,
            )
            + 1
            if target_port.multiple
            else 0
        )
        connection = WorkflowConnection(
            id=f"connection-{uuid.uuid4().hex}",
            source=source,
            target=target,
            order=order,
        )
        document = _rebuild_graph(
            self._document,
            connections=[*retained, connection],
        )
        self._commit(
            document,
            (
                f"Connect {source.node_id}.{source.port} to "
                f"{target.node_id}.{target.port}"
            ),
        )
        return connection

    def reconnect_connection(
        self,
        connection_id: str,
        source: NodePortRef,
        target: NodePortRef,
    ) -> WorkflowConnection:
        existing = _connection_by_id(self._document, connection_id)
        if existing.source == source and existing.target == target:
            return existing

        target_node = self._document.node(target.node_id)
        target_port = node_definition(target_node.kind).input(target.port)
        if target_port is None:
            raise ValueError(
                f"unknown input {target.node_id}.{target.port}"
            )

        retained = [
            connection
            for connection in self._document.connections
            if connection.id != connection_id
            and (
                target_port.multiple
                or connection.target != target
            )
        ]
        order = (
            existing.order
            if target_port.multiple and target == existing.target
            else (
                max(
                    (
                        connection.order
                        for connection in retained
                        if connection.target == target
                    ),
                    default=-1,
                )
                + 1
                if target_port.multiple
                else 0
            )
        )
        changed = WorkflowConnection(
            id=existing.id,
            source=source,
            target=target,
            order=order,
        )
        retained_ids = {
            connection.id
            for connection in retained
        }
        connections: list[WorkflowConnection] = []
        for connection in self._document.connections:
            if connection.id == connection_id:
                connections.append(changed)
            elif connection.id in retained_ids:
                connections.append(connection)
        document = _rebuild_graph(
            self._document,
            connections=_normalized_connection_orders(
                connections,
                {
                    (
                        existing.target.node_id,
                        existing.target.port,
                    ),
                    (target.node_id, target.port),
                },
            ),
        )
        self._commit(
            document,
            (
                f"Reconnect {existing.source.node_id}."
                f"{existing.source.port}"
            ),
        )
        return _connection_by_id(self._document, connection_id)

    def reorder_connection(
        self,
        connection_id: str,
        position: int,
    ) -> bool:
        selected = _connection_by_id(self._document, connection_id)
        siblings = _ordered_connection_siblings(
            self._document,
            selected,
        )
        source_index = siblings.index(selected)
        if not 0 <= position < len(siblings):
            raise ValueError(f"Input position must be between 1 and {len(siblings)}")
        if source_index == position:
            return False
        siblings.insert(position, siblings.pop(source_index))
        orders = {connection.id: index for index, connection in enumerate(siblings)}
        connections = [
            _connection_with_order(connection, orders[connection.id])
            if connection.id in orders else connection
            for connection in self._document.connections
        ]
        return self._commit(
            _rebuild_graph(
                self._document,
                connections=connections,
            ),
            "Reorder input connections",
        )

    def move_node(
        self,
        node_id: str,
        *,
        x: int,
        y: int,
    ) -> bool:
        node = self._document.node(node_id)
        changed = _replace_node(
            node,
            layout=NodeLayout(x=x, y=y),
        )
        return self._replace_node(changed, f"Move {node.title}")

    def auto_layout(self) -> bool:
        positions = auto_layout_positions(self._document)
        nodes = [
            _replace_node(node, layout=positions[node.id])
            for node in self._document.nodes
        ]
        return self._commit(
            _rebuild_graph(self._document, nodes=nodes),
            "Auto layout",
        )

    def update_node_title(self, node_id: str, title: str) -> bool:
        edit = WorkflowPropertyEdit(
            node_id=node_id,
            field_name="title",
            raw_value=title,
        )
        return self._commit(
            document_with_property_edit(self._document, edit),
            _property_edit_label(self._document, edit),
        )

    def create_image_variants(self, node_id: str, seeds: Sequence[int]) -> tuple[str, str]:
        original = self._document.node(node_id)
        if not isinstance(original, ImageEditNode):
            raise ValueError("select an Image edit node to create seed variants")
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("enter one or more distinct integer seeds")
        config = original.config.model_copy(update={"seed_mode": "fixed", "seed": seeds[0]})
        first = original.model_copy(update={"config": config})
        nodes = [first if node.id == node_id else node for node in self._document.nodes]
        variants = [first]
        wires = list(self._document.connections)
        incoming = [wire for wire in wires if wire.target.node_id == node_id]
        bottom = max(node.layout.y for node in nodes) + 16
        for index, seed in enumerate(seeds[1:]):
            variant = original.model_copy(update={
                "id": f"node-{uuid.uuid4().hex}", "title": f"{original.title[:135]} · seed {seed}"[:160],
                "layout": NodeLayout(x=original.layout.x, y=bottom + index * 16),
                "config": original.config.model_copy(update={"seed_mode": "fixed", "seed": seed}),
            })
            nodes.append(variant)
            variants.append(variant)
            wires.extend(wire.model_copy(update={
                "id": f"connection-{uuid.uuid4().hex}",
                "target": NodePortRef(node_id=variant.id, port=wire.target.port),
            }) for wire in incoming)
        right = max(node.layout.x for node in nodes) + 40
        collection = ImageCollectionNode(id=f"node-{uuid.uuid4().hex}", title="Image variants", layout=NodeLayout(x=right, y=original.layout.y))
        selection = ImageSelectionNode(id=f"node-{uuid.uuid4().hex}", title="Selected image", layout=NodeLayout(x=right + 40, y=original.layout.y))
        # Existing consumers continue from the saved choice; reference ordering is unchanged.
        wires = [wire.model_copy(update={"source": NodePortRef(node_id=selection.id, port="image")})
                 if wire.source.node_id == original.id else wire for wire in wires]
        wires.extend(WorkflowConnection(
            id=f"connection-{uuid.uuid4().hex}", source=NodePortRef(node_id=variant.id, port="image"),
            target=NodePortRef(node_id=collection.id, port="images"), order=index,
        ) for index, variant in enumerate(variants))
        wires.append(WorkflowConnection(
            id=f"connection-{uuid.uuid4().hex}", source=NodePortRef(node_id=collection.id, port="collection"),
            target=NodePortRef(node_id=selection.id, port="collection"),
        ))
        self._commit(_rebuild_graph(self._document, nodes=[*nodes, collection, selection], connections=wires), "Create seed variants")
        return collection.id, selection.id

    def select_image(self, node_id: str, reference: ImageResultReference) -> bool:
        node = self._document.node(node_id)
        if not isinstance(node, ImageSelectionNode):
            raise ValueError("image selection requires a Selected image node")
        return self._replace_node(node.model_copy(update={"config": ImageSelectionConfig(selected=reference)}), "Select image")

    def update_node_config(
        self,
        node_id: str,
        field_name: str,
        raw_value: object,
    ) -> bool:
        edit = WorkflowPropertyEdit(
            node_id=node_id,
            field_name=field_name,
            raw_value=raw_value,
        )
        return self._commit(
            document_with_property_edit(self._document, edit),
            _property_edit_label(self._document, edit),
        )

    def update_properties(
        self,
        edits: tuple[WorkflowPropertyEdit, ...],
    ) -> bool:
        document = self._document
        for edit in edits:
            try:
                document = document_with_property_edit(document, edit)
            except (ValidationError, ValueError) as error:
                raise WorkflowPropertyEditError(edit, error) from error
        return self._commit(
            document,
            (
                _property_edit_label(self._document, edits[0])
                if len(edits) == 1
                else "Edit workflow properties"
            ),
        )

    def _replace_node(
        self,
        changed: WorkflowNode,
        label: str,
    ) -> bool:
        document = _rebuild_graph(
            self._document,
            nodes=[
                changed if node.id == changed.id else node
                for node in self._document.nodes
            ],
        )
        return self._commit(document, label)

    def _commit(
        self,
        document: WorkflowGraph,
        label: str,
    ) -> bool:
        if document == self._document:
            return False

        revision = self._next_revision
        self._next_revision += 1
        self._undo.append(
            _WorkflowEditRecord(
                before=self._document,
                after=document,
                before_revision=self._revision,
                after_revision=revision,
                label=label,
            )
        )
        self._redo.clear()
        self._document = document
        self._revision = revision
        return True

    def _reset(
        self,
        document: WorkflowGraph,
        *,
        document_path: Path | None,
    ) -> None:
        self._document = document
        self._document_path = document_path
        self._revision = 0
        self._next_revision = 1
        self._saved_revision = 0
        self._undo.clear()
        self._redo.clear()


def document_with_property_edit(
    document: WorkflowGraph,
    edit: WorkflowPropertyEdit,
) -> WorkflowGraph:
    if edit.node_id is None:
        return WorkflowGraph(
            workflow_id=document.workflow_id,
            name=cast(str, edit.raw_value),
            nodes=document.nodes,
            connections=document.connections,
        )

    node = document.node(edit.node_id)
    if edit.field_name == "title":
        changed = _replace_node(
            node,
            title=cast(str, edit.raw_value),
        )
    else:
        changed = node_with_setting(node, edit.field_name, edit.raw_value)
        if changed is node:
            return document

    return _rebuild_graph(
        document,
        nodes=[
            changed if retained.id == changed.id else retained
            for retained in document.nodes
        ],
    )


def node_with_setting(node: WorkflowNode, field: str, raw_value: object) -> WorkflowNode:
    # The model selects the config type. Each individual type only accepts its own model names.
    if field == "model" and isinstance(node, (ImagePostprocessNode, FramePostprocessNode)):
        if raw_value == node.config.model:
            return node
        return _replace_node(node, config=postprocess_config_for_model(str(raw_value)))

    if isinstance(node, ComposeCanvasNode) and field.startswith("positions."):
        key = field.removeprefix("positions.")
        raw_value = {**node.config.positions, key: parse_point(str(raw_value), f"{node.id}.{field}")}
        field = "positions"
    fields = type(node.config).model_fields
    if field not in fields:
        raise ValueError(f"{node.kind} has no {field}. It has: {', '.join(fields) or 'no settings'}")
    value = _parse_config_value(raw_value, fields[field].annotation)
    if value == getattr(node.config, field):
        return node
    payload = node.config.model_dump(mode="python")
    payload[field] = value
    _apply_backend_defaults(node, field, value, payload)
    return _replace_node(node, config=type(node.config).model_validate(payload))


def _property_edit_label(
    document: WorkflowGraph,
    edit: WorkflowPropertyEdit,
) -> str:
    if edit.node_id is None:
        return "Rename workflow"
    node = document.node(edit.node_id)
    if edit.field_name == "title":
        return f"Rename {node.title}"
    return f"Edit {node.title} {edit.field_name}"


def _rebuild_graph(
    document: WorkflowGraph,
    *,
    nodes: list[WorkflowNode] | None = None,
    connections: list[WorkflowConnection] | None = None,
) -> WorkflowGraph:
    current = document.nodes if nodes is None else nodes
    if connections is not None and any(isinstance(node, ComposeCanvasNode) for node in current):
        before = _canvas_wires(document.connections)
        after = _canvas_wires(connections)
        current = [
            _update_layers(node, before.get(node.id, {}), after.get(node.id, {}))
            if isinstance(node, ComposeCanvasNode) and before.get(node.id) != after.get(node.id) else node
            for node in current
        ]
    return WorkflowGraph(
        workflow_id=document.workflow_id,
        name=document.name,
        nodes=current,
        connections=document.connections if connections is None else connections,
    )


def _canvas_wires(connections: Sequence[WorkflowConnection]) -> dict[str, dict[str, str]]:
    layers: dict[str, dict[str, str]] = {}
    for wire in connections:
        if wire.target.port == "layers":
            layers.setdefault(wire.target.node_id, {})[wire.id] = wire.source.layer_key
    return layers


def _update_layers(node: ComposeCanvasNode, before: dict[str, str], after: dict[str, str]) -> WorkflowNode:
    """Keep offsets and the measurement pair on reconnect. A reorder changes only wire order."""
    config = node.config
    renamed = {key: after.get(wire, "") for wire, key in before.items() if after.get(wire) != key}
    positions = {new_key: xy for key, xy in config.positions.items() if (new_key := renamed.get(key, key))}
    for wire, key in after.items():
        if wire not in before:
            positions.setdefault(key, (0, 0))
    left = renamed.get(config.check_left, config.check_left)
    right = renamed.get(config.check_right, config.check_right)
    if (config.check_left and not left) or (config.check_right and not right):
        left = right = ""
    return node.model_copy(update={"config": config.model_copy(update={
        "positions": positions, "check_left": left, "check_right": right,
    })})


def _replace_node(
    node: WorkflowNode,
    *,
    title: str | None = None,
    layout: NodeLayout | None = None,
    config: BaseModel | None = None,
) -> WorkflowNode:
    payload = node.model_dump(mode="python")
    if title is not None:
        payload["title"] = title
    if layout is not None:
        payload["layout"] = layout
    if config is not None:
        payload["config"] = config
    return type(node).model_validate(payload)


def _normalized_connection_orders(
    connections: list[WorkflowConnection],
    targets: set[tuple[str, str]],
) -> list[WorkflowConnection]:
    groups: dict[tuple[str, str], list[WorkflowConnection]] = {
        target: [] for target in targets
    }
    for connection in connections:
        target = (connection.target.node_id, connection.target.port)
        if target in groups:
            groups[target].append(connection)

    replacements: dict[str, WorkflowConnection] = {}
    for siblings in groups.values():
        siblings.sort(key=lambda connection: connection.order)
        for order, connection in enumerate(siblings):
            if connection.order != order:
                replacements[connection.id] = _connection_with_order(
                    connection,
                    order,
                )
    if not replacements:
        return connections
    return [
        replacements.get(connection.id, connection)
        for connection in connections
    ]


def _connection_with_order(
    connection: WorkflowConnection,
    order: int,
) -> WorkflowConnection:
    payload = connection.model_dump(mode="python")
    payload["order"] = order
    return WorkflowConnection.model_validate(payload)


def _connection_by_id(
    document: WorkflowGraph,
    connection_id: str,
) -> WorkflowConnection:
    return next(
        connection
        for connection in document.connections
        if connection.id == connection_id
    )


def _ordered_connection_siblings(
    document: WorkflowGraph,
    connection: WorkflowConnection,
) -> list[WorkflowConnection]:
    return sorted(
        (
            sibling
            for sibling in document.connections
            if sibling.target == connection.target
        ),
        key=lambda sibling: sibling.order,
    )


def _apply_backend_defaults(
    node: WorkflowNode,
    field_name: str,
    value: object,
    config_payload: dict[str, object],
) -> None:
    if isinstance(node, (ImageEditNode, CharacterEditNode)) and field_name == "backend":
        settings = image_edit_backend_settings(str(value))
        config_payload.update(
            steps=settings.steps,
            guidance=settings.guidance,
            strength=settings.strength,
            sampler=settings.sampler,
            scheduler=settings.scheduler,
        )
        if isinstance(node, CharacterEditNode) and value == "flux2-klein":
            config_payload.update(pose_mode="native", max_sequence_length=None, guidance_scale=None)
    elif (
        isinstance(node, AnimeGenI2VNode)
        and field_name == "sampling"
    ):
        config_payload["steps"] = animegen_sampling_profile(
            str(value)
        ).steps


def _parse_config_value(
    raw_value: object,
    annotation: object,
) -> object:
    if (
        raw_value == ""
        and get_origin(annotation) in {Union, UnionType}
        and type(None) in get_args(annotation)
    ):
        return None
    if get_origin(annotation) is dict and isinstance(raw_value, str):
        return TypeAdapter(annotation).validate_json(raw_value)
    return TypeAdapter(annotation).validate_python(raw_value)
