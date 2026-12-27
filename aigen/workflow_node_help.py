"""Describe the workflow nodes as text, from the definitions that the editor uses."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, get_args, get_origin

from aigen.generation.image_batch_postprocess import image_batch_postprocess_model_names
from aigen.workflow_graph import (
    FramePostprocessNode, ImagePostprocessNode, NodeKind, PortDefinition, WorkflowNode, node_definition,
)
from aigen.workflow_inspector import node_description, node_property_options
from aigen.workflow_templates import create_workflow_node, postprocess_config_for_model


def describe_nodes(kinds: Sequence[str]) -> str:
    if kinds:
        return "\n\n".join(_describe(create_workflow_node(NodeKind(kind), node_id=kind)) for kind in kinds)
    width = max(map(len, NodeKind))
    lines = []
    for kind in NodeKind:
        definition = node_definition(kind)
        inputs = ", ".join(map(_port_name, definition.inputs))
        outputs = ", ".join(port.name for port in definition.outputs)
        lines.append(f"{kind:{width}}  {f'{inputs} -> ' if inputs else ''}{outputs}")
    return "\n".join(lines)


def _port_name(port: PortDefinition) -> str:
    return (port.name if port.required else f"[{port.name}]") + ("..." if port.multiple else "")


def _describe(node: WorkflowNode) -> str:
    definition = node_definition(node.kind)
    lines = [f"{node.kind}: {definition.label}", *(f"  {line}" for line in node_description(node).splitlines() if line)]
    for title, ports in (("inputs", definition.inputs), ("outputs", definition.outputs)):
        if ports:
            lines.append(f"  {title}")
            lines += [f"    {_port_name(port) if ports is definition.inputs else port.name}: {' or '.join(port.artifact_types)}" for port in ports]
    if isinstance(node, (ImagePostprocessNode, FramePostprocessNode)):
        # Show the fields of each variant once, including models that share a schema.
        variants = {}
        for model in image_batch_postprocess_model_names():
            config = postprocess_config_for_model(model)
            variants.setdefault(type(config), []).append(config)
        for configs in variants.values():
            variant = node.model_copy(update={"config": configs[0]})
            lines.append("  model = " + " or ".join(repr(config.model) for config in configs))
            lines.extend(_settings(variant, skip_model=True))
    elif type(node.config).model_fields:
        lines.append("  settings")
        lines.extend(_settings(node))
    return "\n".join(lines)


def _settings(node: WorkflowNode, *, skip_model: bool = False) -> list[str]:
    lines = []
    for name, field in type(node.config).model_fields.items():
        if skip_model and name == "model":
            continue
        value = getattr(node.config, name)
        options = node_property_options(node, name)
        if options is not None:
            choices = [option for _, option in options]
        elif get_origin(field.annotation) is Literal:
            choices = list(get_args(field.annotation))
        else:
            choices = []
        lines.append(f"    {name} = {value!r}" + (f"  ({', '.join(map(str, choices))})" if choices else ""))
    return lines
