"""Timed preview and frame stepping for saved workflow results."""
from __future__ import annotations

import asyncio
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from time import monotonic

from PIL import Image
from rich.text import Text
from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.message import Message
from textual.widgets import Button, Label, Static
from textual_image.widget import HalfcellImage

from aigen.tui_action_button import ActionButton
from aigen.workflow_artifacts import ImageSequenceArtifact
from aigen.workflow_media_results import frame_thumbnail


@dataclass(frozen=True)
class FrameTrack:
    target: HalfcellImage
    frames: ImageSequenceArtifact
    poster: Image.Image
    previous: bool = False


class FrameScrubber(Static):
    """Equal slots let the user reach even very short frames."""

    class Seek(Message):
        def __init__(self, index: int):
            super().__init__()
            self.index = index

    def __init__(self):
        super().__init__(id="frame-track")
        self.index = 0
        self.count = 0
        self.dragging = False
        self.tooltip = "Click or drag to a frame. Left and right step one frame."

    def render(self) -> Text:
        width = self.content_size.width
        if not width or self.count < 2:
            return Text()
        pos = round((width - 1) * self.index / (self.count - 1))
        return Text.assemble(("━" * pos, "#b791dd"), ("●", "#f7eaff"), ("━" * (width - pos - 1), "#635976"))

    def _seek(self, event: events.MouseEvent) -> None:
        event.stop()
        end = max(1, self.content_size.width - 1)
        index = round(min(end, max(0, event.x)) * (self.count - 1) / end)
        self.post_message(self.Seek(index))

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if event.button == 1:
            self.capture_mouse()
            self.dragging = True
            self._seek(event)

    def on_mouse_move(self, event: events.MouseMove) -> None:
        if self.dragging:
            self._seek(event)

    def on_mouse_up(self, event: events.MouseUp) -> None:
        if self.dragging:
            self.dragging = False
            self.release_mouse()
            event.stop()


class FramePlayer(Horizontal):
    """One clock for the active sequence and its optional matching input."""

    BINDINGS = [Binding("space", "toggle_playback", priority=True, show=False)]
    DEFAULT_CSS = """
    FramePlayer { height: 1; display: none; }
    FramePlayer Button { width: auto; min-width: 3; padding: 0 1; margin-right: 1; }
    FramePlayer #frame-play, FramePlayer #frame-speed { width: 9; }
    FramePlayer #frame-track { width: 1fr; height: 1; }
    FramePlayer #frame-position { width: 21; text-align: right; color: #dec7f5; }
    """
    SPEEDS = (1.0, 0.5, 0.25, 2.0)

    def __init__(self):
        super().__init__()
        self.playing = False
        self.index = 0
        self._speed = 0
        self._tracks: tuple[FrameTrack, ...] = ()
        self._frames: OrderedDict[tuple[str, str], Image.Image] = OrderedDict()
        self._play = Button("Play", id="frame-play", compact=True, tooltip="Play or pause (Space)")
        self._bar = FrameScrubber()
        self._position = Label(id="frame-position")

    def compose(self) -> ComposeResult:
        yield Button("◀", id="frame-prev", compact=True, tooltip="Previous frame (Left)")
        yield self._play
        yield Button("▶", id="frame-next", compact=True, tooltip="Next frame (Right)")
        yield ActionButton("1×", id="frame-speed", compact=True, tooltip="Cycle speed through 1×, ½×, ¼× and 2×")
        yield self._bar
        yield self._position

    def set_tracks(self, tracks: tuple[FrameTrack, ...]) -> None:
        if tracks == self._tracks:
            return
        count = len(tracks[0].frames.paths) if tracks else 0
        retain = count == self._bar.count and self.display
        resume = retain and self.playing
        self.pause()
        if not retain:
            self._frames.clear()
        self._tracks = tracks
        self._bar.count = count
        self.display = count > 1
        if self.display:
            self._play.disabled = tracks[0].frames.timeline is None
            self.query_one("#frame-speed", Button).disabled = self._play.disabled
            if not retain:
                self.index = 0
            if resume and not self._play.disabled:
                self.action_toggle_playback()
            else:
                self._show(self.index)
            if not retain and not self._play.disabled:
                self._play.focus()

    def pause(self) -> None:
        self.workers.cancel_group(self, "playback")
        self.playing = False
        self._play.label = "Play"

    def action_toggle_playback(self) -> None:
        if self.playing:
            self.pause()
        elif self.display and not self._play.disabled:
            self.playing = True
            self._play.label = "Pause"
            self._show(self.index)

    def seek(self, index: int) -> None:
        self.pause()
        self.index = index % self._bar.count
        self._show(self.index)

    @on(FrameScrubber.Seek)
    def scrub(self, event: FrameScrubber.Seek) -> None:
        if self.display:
            self.seek(event.index)

    @on(Button.Pressed)
    def control(self, event: Button.Pressed) -> None:
        event.stop()
        match event.button.id:
            case "frame-prev":
                self.seek(self.index - 1)
            case "frame-next":
                self.seek(self.index + 1)
            case "frame-play":
                self.action_toggle_playback()
            case "frame-speed":
                self._speed = (self._speed + 1) % len(self.SPEEDS)
                event.button.label = f"{self.SPEEDS[self._speed]:g}×"
                if self.playing:
                    self._show(self.index)

    async def _thumbnail(self, track: FrameTrack, index: int) -> Image.Image:
        if track.previous:
            index = (index - 1) % len(track.frames.paths)
        if index == 0:
            return track.poster
        frames = track.frames
        assert frames.frame_sha256s is not None
        key = frames.paths[index], frames.frame_sha256s[index]
        if key in self._frames:
            self._frames.move_to_end(key)
            return self._frames[key]
        image = await asyncio.to_thread(frame_thumbnail, frames, index, (160, 128))
        self._frames[key] = image
        # Bound decoded memory even for long extracted videos.
        if len(self._frames) > 64:
            self._frames.popitem(last=False)
        return image

    @work(exclusive=True, group="playback")
    async def _show(self, index: int) -> None:
        tracks = self._tracks
        timeline = tracks[0].frames.timeline
        if timeline is not None:
            tick = float(timeline.time_base) / self.SPEEDS[self._speed]
            length = timeline.pts[-1] + timeline.durations[-1]
            origin = monotonic() - timeline.pts[index] * tick
            cycle = 0
        try:
            while True:
                # Do not publish half a pair when seeking during disk I/O.
                output = await self._thumbnail(tracks[0], index)
                if len(tracks) == 2:
                    tracks[1].target.image = await self._thumbnail(tracks[1], index)
                tracks[0].target.image = output
                self.index = self._bar.index = index
                self._bar.refresh()
                position = f"{index + 1}/{self._bar.count}"
                if timeline is not None:
                    ms = float(timeline.time_base * timeline.durations[index] * 1000)
                    position += f"  {ms:.1f} ms"
                self._position.update(position)
                if not self.playing or timeline is None:
                    return

                # Schedule from the original clock. Slow draws must not lengthen the loop.
                deadline = origin + (cycle * length + timeline.pts[index] + timeline.durations[index]) * tick
                await asyncio.sleep(max(0, deadline - monotonic()))
                cycle, elapsed = divmod((monotonic() - origin) / tick, length)
                index = bisect_right(timeline.pts, elapsed) - 1
        except (OSError, ValueError) as error:
            self.playing = False
            self._play.label = "Play"
            self.notify(str(error), title="Cannot preview frame", severity="error")
