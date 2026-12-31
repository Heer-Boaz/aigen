from __future__ import annotations

from pathlib import Path

from textual import on
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import Collapsible, Input, Label, Select, Static, TextArea

from aigen.generation.animegen_i2v import (
    ANIMEGEN_PRECISIONS,
    ANIMEGEN_SAMPLINGS,
)
from aigen.generation.xpixel import XPIXEL_OUTLINES
from aigen.generation.image_batch_postprocess import (
    image_batch_postprocess_model_names,
)
from aigen.generation.image_edit import (
    IMAGE_EDIT_BACKENDS,
    image_edit_backend_settings,
)
from aigen.workflow_edit_buffer import WorkflowPropertyEdit
from aigen.workflow_property_schema import primary_fields
from aigen.workflow_graph import (
    AnimeGenI2VNode,
    FramePostprocessNode,
    XPixelConfig,
    ImagesToFramesNode, InspectSpriteSheetNode, SplitSpriteSheetNode, FitFramesNode,
    PackSpriteSheetNode, InspectFramesNode, CompareFramesNode, CheckFootingNode, CompareAnimationsNode, ComparisonGridNode,
    SpriteLineupNode, AnimationGridNode,
    CutOutFramesNode, ScaleFramesNode, TurnFramesNode, NudgeFramesNode, MatchFrameColorsNode,
    RefineFramesNode, TransferDetailsNode, SelectVariantsNode, MakePaletteNode,
    ApplyPaletteNode, OverlayPartNode, TrimFramesNode, PickFramesNode, TimeFramesNode, ExportFramesNode, ExportGifNode,
    ImageEditNode,
    LoraSourceNode,
    CharacterEditNode,
    BindMaskNode, SamSegmentNode, CharacterRefineNode,
    ImageSelectionNode,
    ImagePostprocessNode, ImageSourceNode, ImageExportNode,
    AlphaThresholdNode, RemoveBackgroundNode, ColorTransferNode, ResizeNode, PaletteReductionNode,
    ComposeCanvasNode, OptimalSeamNode,
    VosrPostprocessConfig,
    WorkflowGraph,
    WorkflowNode,
    node_definition,
    Ltx23Node, HunyuanI2VNode, PositionedKeyframeNode, AudioSourceNode, AssembleVideoNode,
)
from aigen.generation.ltx23_settings import LTX23_MODEL_TYPES, LTX23_SOLVERS, LTX23_PHASES
from aigen.generation.hunyuanvideo15 import HUNYUANVIDEO15_STEPS
from aigen.workflow_property_widgets import (
    PROPERTY_ROW_MIN_WIDTH,
    PropertyInput,
    PropertyRow,
    PropertyTextArea,
)


class ConnectionOrderSelect(Select[int]):
    def __init__(self, connection_id: str, position: int, count: int) -> None:
        super().__init__(
            [(f"Position {index + 1}", index) for index in range(count)],
            value=position,
            allow_blank=False,
            compact=True,
            id="workflow-input-order",
        )
        self.connection_id = connection_id
        self.position = position


def _canvas_layers(document: WorkflowGraph, node_id: str | None) -> tuple[tuple[str, str], ...]:
    if node_id is None or not isinstance(document.node(node_id), ComposeCanvasNode):
        return ()
    sources = {node.id: node for node in document.nodes}
    layers = []
    for wire in document.incoming_connections()[node_id].get("layers", ()):
        source = sources[wire.source.node_id]
        name = source.title
        if isinstance(source, ImageSourceNode) and source.config.path and name == node_definition(source.kind).label:
            name = Path(source.config.path).name
        if wire.source.port != "image":
            name += f".{wire.source.port}"
        layers.append((f"{wire.order + 1}. {name}", wire.source.layer_key))
    return tuple(layers)


def _position_text(node: ComposeCanvasNode, key: str) -> str:
    position = node.config.positions.get(key)
    return f"{position[0]} {position[1]}" if position is not None else ""


class WorkflowInspector(VerticalScroll):
    class DraftsChanged(Message):
        def __init__(self, modified: bool) -> None:
            super().__init__()
            self.modified = modified

    DEFAULT_CSS = """
    WorkflowInspector {
        width: 2fr;
        min-width: 0;
        height: 1fr;
        border: solid #5b496d;
        background: #1c1724;
        padding: 0 1;
        scrollbar-size-vertical: 1;
    }

    WorkflowInspector Collapsible { padding: 0; border: none; margin: 1 0 0 0; }
    WorkflowInspector Collapsible Contents { padding: 0 0 0 1; }

    WorkflowInspector .workflow-inspector-heading {
        height: 1;
        text-style: bold;
        color: #d8c5eb;
    }

    WorkflowInspector .workflow-inspector-kind {
        height: 1;
        color: #9e8cad;
        margin-bottom: 1;
    }

    WorkflowInspector .workflow-inspector-empty {
        color: #9e8cad;
        height: auto;
    }
    """

    def __init__(
        self,
        document: WorkflowGraph,
        selected_node_id: str | None,
        selected_connection_id: str | None,
        *,
        id: str | None = None,
    ) -> None:
        super().__init__(id=id)
        self.document = document
        self._node_id = selected_node_id
        self._connection_id = selected_connection_id
        self._layers = _canvas_layers(document, selected_node_id)
        self._draft_editors: set[PropertyInput | PropertyTextArea] = set()

    @property
    def horizontal_minimum_width(self) -> int:
        return (
            PROPERTY_ROW_MIN_WIDTH
            + self.styles.gutter.width
        )

    def compose(self) -> ComposeResult:
        if self._node_id is None:
            if self._connection_id is not None:
                connection = next(wire for wire in self.document.connections if wire.id == self._connection_id)
                source = self.document.node(connection.source.node_id)
                target = self.document.node(connection.target.node_id)
                yield Label("Connection", classes="workflow-inspector-heading")
                yield Static(f"{source.title}.{connection.source.port}\n→ {target.title}.{connection.target.port}",
                             markup=False, classes="workflow-inspector-empty")
                siblings = self.document.incoming_connections()[target.id][connection.target.port]
                if len(siblings) > 1:
                    yield Label("Input order", classes="workflow-inspector-heading")
                    yield ConnectionOrderSelect(connection.id, siblings.index(connection), len(siblings))
                    if isinstance(target, ComposeCanvasNode):
                        entries = [f"{label} · {_position_text(target, key)}"
                                   for label, key in _canvas_layers(self.document, target.id)]
                    else:
                        entries = [f"{index + 1}. {self.document.node(wire.source.node_id).title}.{wire.source.port}"
                                   for index, wire in enumerate(siblings)]
                    yield Static("\n".join(entries), markup=False, classes="workflow-inspector-empty")
            else:
                yield Label("Workflow", classes="workflow-inspector-heading")
                yield PropertyRow(node_id=None, field_name="name", label="Name", value=self.document.name, annotation=str)
            return

        node = self.document.node(self._node_id)
        yield Label(node.title, id="workflow-node-title", classes="workflow-inspector-heading", markup=False)
        visible = _visible_config_fields(node)
        fields = _config_fields(node)
        primary = primary_fields(node, fields)
        rows = {
            name: PropertyRow(node_id=node.id, field_name=name, label=_field_label(name),
                              value=getattr(node.config, name), annotation=type(node.config).model_fields[name].annotation,
                              multiline=name in {"prompt", "negative_prompt", "offsets", "placements", "turns", "factors", "solid", "contour",
                                                 "names", "row_labels", "column_labels", "pins"}, visible=name in visible,
                              browse=name == "path", options=self._options(node, name),
                              placeholder=_field_placeholder(node, name))
            for name in fields if name != "positions"
        }
        for name in primary:
            if name != "positions":
                yield rows[name]
                continue
            yield Label("Layers · x y · back to front" if self._layers else "Connect layers to place them",
                        classes="workflow-inspector-heading")
            for label, key in self._layers:
                row = PropertyRow(node_id=node.id, field_name=f"positions.{key}", label=label,
                                  value=_position_text(node, key), annotation=str, placeholder="x y")
                row.tooltip = f"{label} · {key} · x y from top left"
                row.add_class("layer-position")
                yield row
        with Collapsible(title="Advanced", collapsed=True, id="workflow-advanced"):
            yield PropertyRow(node_id=node.id, field_name="title", label="Title", value=node.title, annotation=str)
            yield from (rows[name] for name in fields if name not in primary)
        text = node_description(node)
        with Collapsible(title="Node details", collapsed=not isinstance(node, ImageSelectionNode), id="workflow-node-help") as help_group:
            help_group.display = bool(text)
            yield Static(text, id="workflow-node-description", markup=False)

    def _options(self, node: WorkflowNode, name: str) -> tuple[tuple[str, object], ...] | None:
        if isinstance(node, ComposeCanvasNode) and name in ("check_left", "check_right"):
            choices = (("Off", ""), *self._layers)
            saved = getattr(node.config, name)
            if saved and all(key != saved for _, key in self._layers):
                return (*choices, (f"Disconnected · {saved}", saved))
            return choices
        return node_property_options(node, name)

    @on(Input.Changed)
    @on(TextArea.Changed)
    def property_changed(self, event: Input.Changed | TextArea.Changed) -> None:
        editor = event.control
        if isinstance(editor, (PropertyInput, PropertyTextArea)):
            editor.remove_class("-invalid")
            was_modified = bool(self._draft_editors)
            value = editor.text if isinstance(editor, PropertyTextArea) else editor.value
            if editor.is_mounted and value != editor.original_value:
                self._draft_editors.add(editor)
            else:
                self._draft_editors.discard(editor)
            if bool(self._draft_editors) != was_modified:
                self.post_message(self.DraftsChanged(bool(self._draft_editors)))

    def property_drafts(self) -> tuple[WorkflowPropertyEdit, ...]:
        drafts: list[WorkflowPropertyEdit] = []
        for row in self.query(PropertyRow):
            editor = row.editor
            if not row.display or not isinstance(editor, (PropertyInput, PropertyTextArea)):
                continue
            value = editor.text if isinstance(editor, PropertyTextArea) else editor.value
            if value != editor.original_value:
                drafts.append(WorkflowPropertyEdit(
                    node_id=row.node_id, field_name=row.field_name, raw_value=value,
                ))
        return tuple(drafts)

    def accept_properties(self) -> None:
        for row in self.query(PropertyRow):
            editor = row.editor
            if isinstance(editor, PropertyTextArea):
                editor.original_value = editor.text
                editor.history.checkpoint()
            elif isinstance(editor, PropertyInput):
                editor.original_value = editor.value
        if self._draft_editors:
            self._draft_editors.clear()
            self.post_message(self.DraftsChanged(False))

    def focus_invalid_draft(self, edit: WorkflowPropertyEdit) -> None:
        row = next(
            row for row in self.query(PropertyRow)
            if row.node_id == edit.node_id and row.field_name == edit.field_name
        )
        for ancestor in row.ancestors:
            if isinstance(ancestor, Collapsible):
                ancestor.collapsed = False
        row.editor.add_class("-invalid")
        self.call_after_refresh(row.editor.focus)

    async def show(
        self,
        document: WorkflowGraph,
        selected_node_id: str | None,
        selected_connection_id: str | None,
    ) -> None:
        previous_projection = (self.document.workflow_id, self._projection())
        previous_binding = self._binding()
        self.document = document
        self._node_id = selected_node_id
        self._connection_id = selected_connection_id
        self._layers = _canvas_layers(document, selected_node_id)
        if (document.workflow_id, self._projection()) == previous_projection:
            return
        if self._binding() != previous_binding or self._connection_id is not None:
            if self._draft_editors:
                self._draft_editors.clear()
                self.post_message(self.DraftsChanged(False))
            await self.recompose()
            return
        node = document.node(self._node_id) if self._node_id is not None else None
        visible_fields = _visible_config_fields(node) if node is not None else ()
        for row in self.query(PropertyRow):
            if row.node_id is None:
                row.show_value(document.name)
            elif row.field_name == "title":
                row.show_value(node.title)
            elif row.field_name.startswith("positions."):
                row.show_value(_position_text(node, row.field_name.removeprefix("positions.")))
            else:
                row.show_value(
                    getattr(node.config, row.field_name),
                    options=self._options(node, row.field_name),
                )
                row.display = row.field_name in visible_fields
                if isinstance(row.editor, PropertyInput):
                    row.editor.placeholder = _field_placeholder(node, row.field_name)
        if node is not None:
            self.query_one("#workflow-node-title", Label).update(node.title)
            description = self.query_one("#workflow-node-description", Static)
            text = node_description(node)
            description.update(text)
            self.query_one("#workflow-node-help").display = bool(text)

    def _binding(self) -> tuple[object, ...]:
        node = self.document.node(self._node_id) if self._node_id is not None else None
        return (
            self.document.workflow_id,
            self._node_id,
            self._connection_id,
            self._layers,
            (node.kind, type(node.config)) if node is not None else None,
        )

    def _projection(self) -> tuple[object, ...]:
        if self._node_id is not None:
            node = self.document.node(self._node_id)
            return (
                self._node_id,
                node.kind,
                node.title,
                node.config,
                self._layers,
            )
        if self._connection_id is not None:
            connection = next(
                connection
                for connection in self.document.connections
                if connection.id == self._connection_id
            )
            return (
                self._connection_id,
                connection.source,
                connection.target,
                connection.order,
                self.document.node(connection.source.node_id).title,
                self.document.node(connection.target.node_id).title,
                tuple((sibling.id, sibling.source, self.document.node(sibling.source.node_id).title)
                      for sibling in self.document.incoming_connections()[connection.target.node_id][connection.target.port]),
            )
        return (self.document.name, None)


def _field_label(field_name: str) -> str:
    return field_name.replace("_", " ").capitalize()


def _field_placeholder(node: WorkflowNode, field_name: str) -> str:
    if isinstance(node, OptimalSeamNode):
        if field_name in ("start", "end"):
            return "x y or free edge"
        if field_name == "window":
            return "left top right bottom or overlap"
    if isinstance(node, CutOutFramesNode) and field_name in ("solid", "shadow"):
        return "left top right bottom or nothing"
    if isinstance(node, ComposeCanvasNode) and field_name == "region":
        return "left top right bottom or full canvas"
    if isinstance(node, (ImageEditNode, CharacterEditNode)):
        if field_name in {"steps", "guidance", "strength"}:
            value = getattr(image_edit_backend_settings(node.config.backend), field_name)
            return f"Default: {value}" if value is not None else "Backend default"
        if field_name in {"width", "height", "aspect_ratio"}:
            return "Auto"
    if isinstance(node, CharacterRefineNode) and field_name == "max_side":
        return "Native source size"
    return ""


def node_property_options(
    node: WorkflowNode,
    field_name: str,
) -> tuple[tuple[str, object], ...] | None:
    values: tuple[str, ...] | None = None
    if isinstance(node, ImageSourceNode) and field_name == "mode":
        values = ("file", "directory")
    elif isinstance(node, ImageExportNode) and field_name == "format":
        values = ("original", "png", "webp", "jpeg")
    elif isinstance(node, (ImageEditNode, CharacterEditNode)):
        if isinstance(node, CharacterEditNode) and field_name == "pose_mode" and node.config.backend == "flux2-klein":
            values = ("native",)
        elif field_name == "backend":
            if isinstance(node, CharacterEditNode):
                from aigen.character_edit import CHARACTER_EDIT_BACKENDS
                values = CHARACTER_EDIT_BACKENDS
            else:
                values = IMAGE_EDIT_BACKENDS
        elif field_name in {"sampler", "scheduler"}:
            settings = image_edit_backend_settings(node.config.backend)
            values = getattr(settings, f"{field_name}s")
            default = getattr(settings, field_name)
            return ((f"Backend default ({default})", None),) + tuple(
                (value, value) for value in values
            )
    elif isinstance(node, (ImagePostprocessNode, FramePostprocessNode)):
        if field_name == "model":
            values = image_batch_postprocess_model_names()
        elif field_name == "outline":
            return tuple((f"{level} - {label}", level) for level, label in XPIXEL_OUTLINES.items())
    elif isinstance(node, AnimeGenI2VNode):
        if field_name == "sampling":
            values = ANIMEGEN_SAMPLINGS
        elif field_name == "precision":
            values = ANIMEGEN_PRECISIONS
    elif isinstance(node, Ltx23Node):
        if field_name == "model":
            values = tuple(LTX23_MODEL_TYPES)
        elif field_name == "solver":
            values = tuple(sorted(LTX23_SOLVERS))
        elif field_name == "phases":
            return tuple((str(value), value) for value in sorted(LTX23_PHASES))
    elif isinstance(node, HunyuanI2VNode) and field_name == "steps":
        return tuple((str(value), value) for value in sorted(HUNYUANVIDEO15_STEPS))
    if values is None:
        return None
    return tuple((value, value) for value in values)


def _config_fields(node: WorkflowNode) -> tuple[str, ...]:
    if isinstance(node, (ImageSelectionNode, BindMaskNode)):
        return ()
    return tuple(type(node.config).model_fields)


def _visible_config_fields(node: WorkflowNode) -> tuple[str, ...]:
    fields = _config_fields(node)
    hidden: set[str] = set()
    if isinstance(node, OptimalSeamNode) and not node.config.keep.endswith("-contour") and not node.config.contour:
        hidden.add("contour")
    if isinstance(node, ImageSourceNode) and node.config.mode == "file":
        hidden.add("filter")
    if isinstance(node, SplitSpriteSheetNode):
        if node.config.mode == "grid":
            hidden.update(("threshold", "min_area"))
        elif node.config.mode in ("auto", "areas"):
            hidden.update(("columns", "rows", "cell_width", "cell_height", "spacing"))
        if node.config.mode != "components":
            hidden.add("room")
        if node.config.mode == "areas":
            hidden.update(("count", "margin"))
        else:
            hidden.add("areas")
    if isinstance(node, FitFramesNode):
        if node.config.anchor == "canvas-bottom" or (node.config.anchor == "canvas" and node.config.floor == "none"):
            hidden.add("threshold")
        if node.config.anchor in ("bottom", "base", "canvas-bottom"):
            hidden.add("floor")
        if node.config.anchor not in ("base", "top"):
            hidden.add("base_rows")
    if isinstance(node, ScaleFramesNode):
        if not node.config.keep_pivot:
            hidden.add("pivot")
        if node.config.grid == "fixed":
            hidden.add("focus")
    if isinstance(node, RefineFramesNode):
        if not node.config.radius or node.config.mix == 1:
            hidden.add("sigma")
        if node.config.mix == 1:
            hidden.add("radius")
    if isinstance(node, SelectVariantsNode) and node.config.mode == "shared":
        hidden.add("switch_cost")
    if isinstance(node, CharacterEditNode) and node.config.backend == "flux2-klein":
        hidden.update(("structure_control", "max_sequence_length", "guidance_scale"))
    if (
        "seed_mode" in type(node.config).model_fields
        and getattr(node.config, "seed_mode") == "random"
    ):
        hidden.add("seed")
    if (
        isinstance(node, (ImagePostprocessNode, FramePostprocessNode))
        and isinstance(node.config, VosrPostprocessConfig)
    ):
        hidden.add(
            "scale"
            if node.config.sizing == "long-side"
            else "long_side"
        )
    return tuple(field for field in fields if field not in hidden)

def node_description(node: WorkflowNode) -> str:
    if isinstance(node, OptimalSeamNode):
        return ("Place B at offset x y in A. Window uses left top right bottom with right and bottom excluded. "
                "Keep A above or below a left-to-right seam, or left or right of a top-to-bottom seam. "
                "Blank start and end search the edges. Fixed points use x y in A. "
                "Contour takes x y pairs from the end back to the start. "
                "Join replaces the other side with B. Cutout keeps only the selected A pixels. "
                "The line belongs to A. Tolerance 0 keeps every step. Preview marks the seam in pink. "
                "Each input takes one picture or one selected frame.")
    if isinstance(node, ComposeCanvasNode):
        return ("Place each image or single frame at x y from the top left. Negative positions crop at the edges. "
                "Change a connection's input order to restack layers. Positions follow the sources. "
                "Use transparent or a color such as #102030. Choose both check layers to see overlap and "
                "the smallest horizontal gap in Results. Region uses left top right bottom, excluding right and bottom. "
                "In scripts, positions maps each source ID to [x, y]. Append .port for outputs other than image.")
    if isinstance(node.config, XPixelConfig):
        return ("XPixel draws a new pixel grid. Long side requests 12 to 96 pixels. "
                "The model rounds the grid and limits its area. See Results for actual sizes. "
                "Auto follows input transparency. Source keeps the input silhouette, rgba generates a mask "
                "and rgb gives an opaque image. One seed applies to all frames.")
    if isinstance(node, ImagesToFramesNode):
        return "Combine images in connection order at the selected FPS. Each directory contributes its files in filename order."
    if isinstance(node, InspectSpriteSheetNode):
        return "See the numbered alpha regions that Auto would cut. Raise minimum area to exclude specks. Red boxes touch the border. Coordinates and pixel counts are in Results → Details."
    if isinstance(node, SplitSpriteSheetNode):
        return "Read across, then down. Grid cuts exact cells. Components assigns alpha regions to cells, keeping overhangs. Auto centers one separate region per frame. Areas cuts what you list, one line per frame: left top right bottom, or the points x y x y x y of an outline. Count 0 takes all. A positive count checks Auto or limits grid cells. Margin, spacing and cell size are in pixels; cell size 0 divides the sheet. Room is a part of a cell that Components keeps free on every side, so that a longer reach in one frame leaves the others as they are."
    if isinstance(node, FitFramesNode):
        return "Use one scale. Canvas keeps motion. Canvas-bottom lines up bottom edges including transparent rows under airborne feet. Center and bottom use visible bounds. Centroid balances visible pixels. Base centers the lowest visible rows, and Top the highest, by all their pixels. Base rows is how many. Floor each also puts every frame on its own lowest visible pixel with canvas, center, centroid or top. Floor all puts them on the lowest pixel of all frames together, so that they go up and down as drawn. A zero axis is automatic. Set both to 0 for natural scale. Resample none keeps native pixels on a larger canvas and rejects a canvas that clips them. Hard alpha 0 preserves soft edges."
    if isinstance(node, PackSpriteSheetNode):
        return "Place equal-size frames in a transparent PNG. Margin surrounds the sheet and spacing separates cells. Use Fit frames first for mixed sizes."
    if isinstance(node, InspectFramesNode):
        return "Check visible bounds, disconnected areas, edges and alignment. Base rows measure the lowest visible band. Tile size only affects the report."
    if isinstance(node, ScaleFramesNode):
        return ("Use one factor. Factors has a line per frame that needs another one: number factor, such as 12 0.13 "
                "or 12-16 0.13, for a video in which the camera comes closer. Pixel aspect is the displayed W:H of a game pixel. Keep pivot locks the center "
                "or the middle of the bottom edge. Box averages whole samples, area includes fractional pixels. "
                "Gamma below 1 favors dark lines. Contrast restores local variation per channel (rgb) or together (joint). "
                "Edge ink darkens partially covered pixels before hard alpha. Grid searches one alignment (shared), "
                "a sequence or a closed loop for interior details. Focus optionally limits scoring to left top right bottom "
                "in output pixels. Connect a palette to judge and save indexed pixels.")
    if isinstance(node, CutOutFramesNode):
        return "Cut the figure out of every frame, whatever is behind it. A local model for drawn figures finds it. Use it for video frames and for drawings with a scene or a white figure on white paper. Grow makes the cut wider in pixels, or closer when it is negative, to lose a light edge. Minimum area drops loose things with fewer pixels, such as a shadow or something that a video model invented. Solid is a part of the frame, left top right bottom, in which nothing shows through the figure. An opening with its middle in there is filled, such as a white collar that was taken for the background. When it moves, use a line per frame: number left top right bottom. Shadow is a part of the frame, left top right bottom, in which the pale shadow and dust around the feet are taken off. A sheet of small sprites on one color needs Remove flat background instead."
    if isinstance(node, TurnFramesNode):
        return "Turn single frames around their middle. One line per frame: number angle, in degrees counterclockwise. All frames get one size that holds the figure at any angle. Turn at full size, before Scale frames. To turn one drawing in steps, repeat it first with Pick frames, such as 1 1 1 1."
    if isinstance(node, CheckFootingNode):
        return "Move the figure over a floor as the game does, Speed pixels per tick, and see whether the standing foot stays at its mark. Gold shows that foot. The report has how far it slides in each frame, and how many ticks each frame needs to let it stand still. Give the frames their ticks with Time frames, at the same FPS. Use it after scaling, with the feet at the bottom edge. Base rows are the rows of a foot that touch the floor. A negative speed goes to the left."
    if isinstance(node, ComparisonGridNode):
        return ("Connect one picture, directory or frame sequence per cell, left to right and then down. "
                "Enter one label per line on each axis. A blank axis is numbered automatically. "
                "Leave both blank for one row. Scale enlarges every pixel equally. "
                "Pivot lines up the bottoms or centers of all frames in a row.")
    if isinstance(node, SpriteLineupNode):
        return ("Place pictures and timed sequences on one floor in connection order. Width and height are game pixels. "
                "Display dimensions show that screen at another size or aspect. Zero keeps the native axis. "
                "Reference height sets the first standing canvas in game pixels. Zero uses its own height. "
                "Heights takes one relative length per sprite in the same units, separated by spaces. "
                "Leave it empty to scale every input by the same factor. Names takes one label per line. "
                "Set a unit to print the lengths under the sprites. "
                "Baseline from the top, side inset and bottom crop height use display pixels. Zero uses automatic layout. "
                "Use the standing canvas throughout a movement to keep jumps and crouches intact.")
    if isinstance(node, AnimationGridNode):
        return ("Connect pictures and timed sequences left to right, then down. Cells keep their pixel size. "
                "Shorter loops repeat until the longest ends. Use a color or transparent for empty space. "
                "Connect Export GIF for motion or Pack sprite sheet for a still.")
    if isinstance(node, CompareAnimationsNode):
        return "See all connected animations below each other, on one floor and around their pivot. The report compares their main colors with those of the first animation: around 2 is hard to see, 10 is a different shade. Names has a line per animation: its name, and the number of its first frame if that is not 1. Animations come in connection order."
    if isinstance(node, NudgeFramesNode):
        return "Move single frames. One line per frame: number x y, in pixels to the right and down. Frames count from 1. Unlisted frames stay. When a figure sticks out, all frames grow around the pivot. With the pivot at the bottom that edge is the floor and cuts off what comes below."
    if isinstance(node, MatchFrameColorsNode):
        return ("Match each channel to the reference. Choose a frame or a measured picture for one correction "
                "on all frames. Measure 0 measures every frame separately and accepts a matching reference sequence. "
                "Frames limits the change to a selection such as 30-32. Empty selects all.")
    if isinstance(node, RefineFramesNode):
        return ("Smooth colors up to Radius pixels away. Higher Sigma tolerates larger color differences. "
                "Guides mark the edges to preserve. Multiple guides use the median color at each pixel of the same pose. "
                "Mix adds guide color from 0 to 1, keeping the input alpha. Radius 0 skips smoothing. "
                "Ink darkens a one-pixel line inside the silhouette.")
    if isinstance(node, TransferDetailsNode):
        return ("Copy interior pixels from Details where they restore local color and contrast in the Reference. "
                "Use the same poses at the same size. A higher Threshold copies fewer accents. Min contrast 1 "
                "requires the donor to be at least as crisp as the base. Keep 0 to allow softer accents. "
                "Matching indexed inputs keep their palette.")
    if isinstance(node, SelectVariantsNode):
        return ("Compare matching poses to the reference. Give each variant a name on its own line. "
                "Choose one take (shared), a path through poses (sequence), or include the last to first transition "
                "(loop). Focus adds weight to left top right bottom in pixels. Ignore outline skips the outer "
                "row of visible pixels. Detail rewards fidelity to small features. Grain penalizes isolated colors. "
                "Stability penalizes extra motion. Switch cost discourages changing takes. Pin a choice with "
                "one line like 3-4 2 to use variant 2 on frames 3 and 4. Results includes the scores and picks.")
    if isinstance(node, MakePaletteNode):
        return "One palette for all connected images and frames. Bits per channel limits the colors to what a machine can show, such as 5 for 15-bit color. The result is a picture that can be exported and changed."
    if isinstance(node, ApplyPaletteNode):
        return ("Write indexed PNGs with the nearest colors in the palette (1–255 colors). Index 0 is transparent. "
                "Despeckle replaces a lone pixel if five neighbors agree and the RMS color difference is within "
                "the selected limit. Zero leaves all pixels as mapped.")
    if isinstance(node, OverlayPartNode):
        return "Put a transparent part on single frames. One line per frame: number x y [angle] [behind] [mirror] [at x y] [over x y radius]. The middle of the part comes x pixels right of the pivot and y above it, the middle of the bottom edge or of the frame. It turns counterclockwise at full size and is then scaled. At takes another point of the part instead of its middle, such as the grip of a sword: pixels from the top left of the part's own picture. Over keeps a circle of the figure in front, such as a fist, or with four numbers a box: left top right bottom. When a part sticks out, all frames grow around the pivot. With the pivot at the bottom that edge is the floor and cuts off what comes below."
    if isinstance(node, TrimFramesNode):
        return "Cut each frame close to its figure. The middle of the bottom edge, or of the frame, stays in the middle, so a game can draw every frame at the same place. Frames get different sizes, or one size with Together."
    if isinstance(node, PickFramesNode):
        return "Choose frames and their order, such as 1-4 8 1. A range may run back, such as 4-1. 1-48/4 takes every fourth frame. Frames keep the time that they stay. Audio is dropped."
    if isinstance(node, TimeFramesNode):
        return "Set how many ticks each frame stays, at FPS ticks a second: one number for all, or one for each. Repeat plays the sequence more often, to judge a loop. Audio is dropped."
    if isinstance(node, ExportGifNode):
        return ("Write a silent GIF. Connect animations in left-to-right order on a common floor. "
                "Shorter loops repeat until the longest ends. Scale enlarges whole pixels. "
                "Use transparent or a color such as #b3c3d6. Plays 0 repeats forever and 1 plays once.")
    if isinstance(node, ExportFramesNode):
        return "Write each frame to a file of its own. {number} counts from First, and may come more than once. Existing files are protected, unless Replace is on."
    if isinstance(node, CompareFramesNode):
        return "Compare neighbors, include the loop seam, or compare with the first frame. A reference image or matching sequence overrides pairing. Tolerance filters the change count and heatmap. Mean error uses all pixels."
    if isinstance(node, ImageExportNode):
        return "Output directory. Use {original_name} for the filename or {stem} for its base. Existing files are protected, unless Replace is on."
    if isinstance(node, ImageSourceNode) and node.config.mode == "directory":
        return "Process matching files directly in this folder. Filter with a glob such as *.png."
    if isinstance(node, ColorTransferNode):
        return "Source supplies colors. Target sets detail, dimensions and alpha. Sigma is in target pixels. Strength ranges from 0 to 1."
    if isinstance(node, ResizeNode):
        return "Fit keeps proportions within the bounds. Pad adds transparent margins. Crop fills the canvas and trims the edges. Stretch forces the exact size. Set one dimension to 0 for automatic sizing."
    if isinstance(node, AlphaThresholdNode):
        return "Alpha below the threshold (0–255) becomes transparent. At or above it, pixels become opaque. RGB stays unchanged."
    if isinstance(node, RemoveBackgroundNode):
        return "Make a background of one color transparent, such as that of an old sprite sheet. It is the color that the edge of the picture shows most. Tolerance is how far a color may differ per channel, for a photographed or compressed picture. The background goes where it reaches the edge, so that an outline or an eye in the same color stays. Enclosed also takes it from inside a figure, such as between an arm and the body."
    if isinstance(node, PaletteReductionNode):
        return "Limit visible RGB colors to 2–256 per image. Keep the original alpha channel."
    paragraphs: list[str] = []
    if isinstance(node, ImageSelectionNode):
        selected = node.config.selected
        paragraphs.append(
            f"Chosen image: {selected.artifact_identity[:16]}\nResults changes this choice; Continue uses this recorded image."
            if selected else "Run the connected collection, then choose an image in Results.",
        )
    if isinstance(node, LoraSourceNode):
        paragraphs.append("Import a trained LoRA for a matching image backend. Local training currently supports FLUX.1; Klein and Qwen LoRAs can be imported. Dataset preparation creates image/caption pairs.")
    if isinstance(node, Ltx23Node):
        paragraphs.append(f"Keyframes: positions 0–{node.config.frames - 1}. Canvas rounds up to multiples of 64px before fitting. No generated audio. Pad and transparent pixels become white.")
    elif isinstance(node, AnimeGenI2VNode):
        paragraphs.append("Start image and optional end image. Canvas follows the start image's aspect. No generated audio. Pad and transparent pixels become white.")
    elif isinstance(node, HunyuanI2VNode):
        paragraphs.append("One start image; native 480p aspect buckets; 24 FPS. Frames: 4n+1. No generated audio.")
    elif isinstance(node, PositionedKeyframeNode):
        paragraphs.append("Frame position starts at 0. Connect this keyframe to LTX.")
    elif isinstance(node, AudioSourceNode):
        paragraphs.append("Container stream index; leave blank for the first audio stream. Replacement audio starts at video time zero.")
    elif isinstance(node, AssembleVideoNode):
        paragraphs.append("Retain the recorded frame timeline. Preserve, remove, or replace audio; video determines the end time. Transparent frames use the chosen background.")
    if isinstance(node, CharacterEditNode):
        paragraphs.append("Raw candidates → visual audit → bounded retry → accepted image. VOSR runs after acceptance; leave upscale long side blank for raw output. Qwen supports depth/edge/keypoint controls. Image numbers follow references, native pose, then structural controls.")
    if isinstance(node, CharacterRefineNode):
        paragraphs.append("Qwen-2511 regional edit → raw audit → accepted image. Image 1 is the source; references follow in connection order. White mask pixels are editable; original pixels and alpha outside the mask are preserved. Strength selects round(steps × strength) denoising steps. Blank max side keeps native resolution.")
    if isinstance(node, SamSegmentNode):
        paragraphs.append("Select with SAM, then connect the mask and the same source to a regional edit. Coordinates refer to the displayed source. Positive/negative points use x,y;x,y. White is editable; grey mask edges retain feathering.")
    if isinstance(node, BindMaskNode):
        paragraphs.append("Bind a supplied mask image to its source. A selection imported from a region plan retains the original source and mask checksums.")
    if isinstance(node, (ImageEditNode, CharacterEditNode)):
        capabilities = image_edit_backend_settings(node.config.backend)
        count = f"1–{capabilities.max_references}" if capabilities.max_references is not None else "1+"
        description = f"References: {count}, in connection order. Canvas alignment: {capabilities.dimension_alignment}px."
        if capabilities.image_slot_labels:
            description += "\n" + " → ".join(capabilities.image_slot_labels)
        if capabilities.lora_architecture:
            description += f"\nLoRA: {capabilities.lora_architecture}"
        if capabilities.strength_description:
            description += "\n" + capabilities.strength_description
        paragraphs.append(description)
    return "\n\n".join(paragraphs)
