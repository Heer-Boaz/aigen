from __future__ import annotations

from dataclasses import dataclass

from PIL import Image
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal
from textual.message import Message
from textual.widgets import Label, Select
from textual_image.widget import HalfcellImage

from aigen.workflow_artifacts import ImageCandidate, ImageSequenceArtifact
from aigen.workflow_frame_player import FramePlayer, FrameTrack
from aigen.workflow_media_results import MediaCandidate


class ResultPreview(Container, can_focus=True):
    """A whole candidate tile is one mouse/keyboard target."""

    BINDINGS = [Binding('enter,space', 'inspect', show=False)]
    DEFAULT_CSS = '''
    ResultPreview { height: 7; border: solid #352944; padding: 0 1; }
    ResultPreview.-highlighted, ResultPreview:focus { border: solid #b791dd; }
    ResultPreview .result-preview-image { height: 3; width: 1fr; align: center middle; }
    ResultPreview HalfcellImage { width: auto; height: auto; }
    ResultPreview Label { height: 2; text-overflow: ellipsis; }
    '''

    class Highlighted(Message):
        def __init__(self, candidate: ImageCandidate | MediaCandidate, index: int, view_id: int) -> None:
            super().__init__()
            self.candidate, self.index, self.view_id = candidate, index, view_id

    def __init__(self, label: str, preview: Image.Image | None, index: int,
                 candidate: ImageCandidate | MediaCandidate, view_id: int) -> None:
        super().__init__(id=f'candidate-{index}')
        self.label, self.preview, self.index = label, preview, index
        self.candidate, self.view_id = candidate, view_id
        self.tooltip = label

    def compose(self) -> ComposeResult:
        with Container(classes='result-preview-image'):
            if self.preview is not None:
                yield HalfcellImage(self.preview)
        yield Label(self.label, markup=False)

    def on_click(self, event: events.Click) -> None:
        event.stop()
        self.action_inspect()

    def action_inspect(self) -> None:
        self.post_message(self.Highlighted(self.candidate, self.index, self.view_id))


@dataclass(frozen=True)
class ResultImage:
    label: str
    image: Image.Image | None
    sequence: ImageSequenceArtifact | None = None
    port: str = ""


class ResultComparison(Container):
    """Keep the chosen output identifiable when viewing or comparing its inputs."""

    DEFAULT_CSS = '''
    ResultComparison { height: 1fr; min-height: 5; }
    ResultComparison #result-view-controls { height: 1; }
    ResultComparison #result-view-mode { width: 18; }
    ResultComparison #result-input-choice { width: 1fr; }
    ResultComparison #result-comparison-panes { height: 1fr; }
    ResultComparison .result-image-pane { width: 1fr; height: 1fr; }
    ResultComparison .result-image-frame { width: 1fr; height: 1fr; align: center middle; }
    ResultComparison .result-image-title { height: 1; text-overflow: ellipsis; }
    ResultComparison HalfcellImage { width: auto; height: auto; }
    ResultComparison .result-image-empty { width: 1fr; height: 1fr; content-align: center middle; }
    '''

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._inputs: list[ResultImage] = []
        self._output = ResultImage('No output selected', None)
        self._pair: tuple[ResultImage, ResultImage] | None = None
        self._loop = False
        self.player = FramePlayer()
        self._mode = 'output'
        self._options: tuple[bool, bool] | None = None

    def compose(self) -> ComposeResult:
        with Horizontal(id='result-view-controls'):
            yield Select((('Output', 'output'), ('Input', 'input')), value='output', allow_blank=False,
                         compact=True, id='result-view-mode')
            yield Select([], prompt='Compare with input', compact=True, id='result-input-choice')
        with Horizontal(id='result-comparison-panes'):
            with Container(id='result-inputs', classes='result-image-pane'):
                yield Label('Input', id='result-input-title', classes='result-image-title', markup=False)
                with Container(classes='result-image-frame'):
                    yield HalfcellImage(id='result-input-image')
                    yield Label('No recorded input', id='result-input-empty', classes='result-image-empty', markup=False)
            with Container(id='result-output', classes='result-image-pane'):
                yield Label('Output', id='result-output-title', classes='result-image-title', markup=False)
                with Container(classes='result-image-frame'):
                    yield HalfcellImage(id='result-output-image')
                    yield Label('No output selected', id='result-output-empty', classes='result-image-empty', markup=False)
        yield self.player

    def on_mount(self) -> None:
        self.clear()

    def on_resize(self) -> None:
        self._layout()

    def _layout(self) -> None:
        wide = self.size.width >= 100
        selector = self.query_one('#result-view-mode', Select)
        options = wide, self._pair is not None
        if options != self._options:
            self._options = options
            choices = [('Output', 'output'), ('Input', 'input')]
            if wide:
                choices.insert(1, ('Compare', 'compare'))
                if self._pair:
                    choices.insert(1, ('Play A/B', 'pair'))
            with selector.prevent(Select.Changed):
                selector.set_options(choices)
                selector.value = self._mode if any(mode == self._mode for _, mode in choices) else 'output'
        mode = selector.value
        self.query_one('#result-inputs').display = mode != 'output'
        self.query_one('#result-output').display = mode != 'input'
        choice = self.query_one('#result-input-choice', Select)
        choice.display = mode in ('input', 'compare') and bool(self._inputs)

        if mode == 'pair':
            left, right = self._pair
            a, b = ('A · Previous', 'B · Current') if self._loop else ('A · Reference', 'B · Candidate')
        else:
            left = self._inputs[choice.value] if isinstance(choice.value, int) else ResultImage('No recorded input', None)
            right = self._output
            a, b = 'Input', 'Output'

        tracks = []
        if mode != 'input':
            self._pane('output', b, right, tracks)
        if mode != 'output':
            self._pane('input', a, left, tracks, previous=mode == 'pair' and self._loop)
        self.player.set_tracks(tuple(tracks))

    def _pane(self, role: str, title: str, preview: ResultImage, tracks: list[FrameTrack], *, previous: bool = False) -> None:
        target = self.query_one(f'#result-{role}-image', HalfcellImage)
        sequence = preview.sequence
        if sequence is not None and tracks and len(sequence.paths) != len(tracks[0].frames.paths):
            title += f' · frame 1 of {len(sequence.paths)} (different length)'
            sequence = None
        self.query_one(f'#result-{role}-title', Label).update(title)
        target.display = preview.image is not None
        if sequence is not None and len(sequence.paths) > 1:
            tracks.append(FrameTrack(target, sequence, preview.image, previous))
        elif target.image is not preview.image:
            target.image = preview.image
        empty = self.query_one(f'#result-{role}-empty', Label)
        empty.update(preview.label)
        empty.display = preview.image is None

    @on(Select.Changed, '#result-view-mode')
    def mode_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, str):
            self._mode = event.value
            self._layout()

    @on(Select.Changed, '#result-input-choice')
    def input_changed(self, event: Select.Changed) -> None:
        if isinstance(event.value, int) and event.value < len(self._inputs):
            self._layout()

    def set_inputs(self, inputs: list[ResultImage], *, pairing: str | None = None) -> None:
        self._inputs = inputs
        self._pair = None
        self._loop = pairing == 'loop'
        if pairing in ('reference', 'loop'):
            by_port = {item.port: item for item in inputs if item.image is not None}
            candidate = by_port.get('images')
            reference = candidate if self._loop else by_port.get('reference')
            if candidate is not None and candidate.sequence is not None and reference is not None:
                self._pair = reference, candidate
        selector = self.query_one('#result-input-choice', Select)
        previous = selector.value
        with selector.prevent(Select.Changed):
            selector.set_options((f'{index + 1}. {item.label}', index) for index, item in enumerate(inputs))
            selector.value = previous if isinstance(previous, int) and previous < len(inputs) else (0 if inputs else Select.NULL)
        self._layout()

    def set_output(self, preview: Image.Image | None, label: str, sequence: ImageSequenceArtifact | None = None) -> None:
        self._output = ResultImage(label, preview, sequence)
        self._layout()

    def clear(self) -> None:
        self._output = ResultImage('No output selected', None)
        self.set_inputs([])
