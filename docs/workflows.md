# Image, animation, character and video workflows

The Workflows tab and `aigen workflow` commands use the same document,
compiler, executor, and cache. Klein and Qwen are separate, explicit backend
choices. A missing runtime or model is an error for the selected route.

For sprite sheets and timed image sequences, start with the
[animation workflows](animation.md). The bundled examples run on the CPU.

## Work on the canvas

Click a node to select it and drag its body to move it. Drag a port to a
compatible port to connect nodes. Select a connection before dragging its
endpoint to reconnect it. A completed drag is one undo step; Escape cancels
the preview. The background and middle mouse button pan the canvas. The wheel
scrolls vertically; Shift+wheel scrolls horizontally.

Right-click or Shift+F10 opens actions for the current node, connection, or
empty canvas. Node actions include **Run to here**, **Results** for viewable
outputs, and **Seed variants** for image edits. The inspector's **⋯** menu
exposes the same actions. **+ Node** or Insert opens a searchable node picker.
Adding from the canvas context menu places the new node near the clicked
location.

The single top bar keeps document commands in **Menu** (F10). Ctrl+S saves,
Ctrl+O opens a workflow, and Ctrl+Z/Ctrl+Y undo and redo graph edits. Text fields
retain their editing keys. Arrow keys select nodes; Shift+arrow moves them.
**Run** (F5) changes to **Stop** while executing. Shift+F5 reaches the running
process even when a menu or results dialog is open.

On a wide terminal the inspector sits beside the canvas. On a narrow terminal,
**Inspect** or Enter opens it as a side drawer; Escape or **×** closes it.
Resizing and closing the drawer preserve unfinished input. Before changing the
document or selection, the editor commits valid input or focuses the invalid
field. A property edit and the following node drag have separate undo steps.

Prompts and negative prompts use a multiline editor. Enter inserts a line;
Tab and Shift+Tab move between fields. Ctrl+Enter applies the current property
edits; Ctrl+S applies them and saves the workflow. Pasting retains all lines,
including blank lines. The active text editor keeps its selection and local
undo history across saves, backend changes, and drawer resizes. Ctrl+Z/Ctrl+Y
operate on that text while it has focus; focus the canvas to undo graph edits.
F7 selects all text. Backend details follow the editable properties.

For ports that accept multiple inputs, select a connection and choose its
**Input order** position in the inspector. The ordered source list shows the
result. Moving from position 1 to 3 inserts the connection after the other two
in one undo step. This orders connections: a reference-pack connection may
contain several images.

## Generate, compare, choose, continue

1. Choose **New image flow**, or **Open as workflow** on the Images form.
   Form import retains populated image/reference-pack order, LoRAs and weights,
   sampling settings, and seeds. The workflow owns its output locations; export
   an original result when a particular destination is needed.
2. Set the reference paths and the first edit's backend, prompt, and settings.
   Incoming reference connections have an explicit order. The inspector shows
   the backend's reference roles, canvas alignment, LoRA compatibility, and
   strength meaning.
3. Select the edit and choose **Seed variants** from its context menu or
   **⋯** menu in the inspector. Enter distinct integer seeds.
   This creates one edit per seed, a collection, and a selection node. Existing
   consumers of the edit are reconnected to the selection. This is one undo
   operation. Importing the Images form already creates this structure.
4. Save the workflow. Select the collection and choose **Run to here**. Only
   its prerequisites run; an unfinished later edit does not block this target.
5. Open **Results**. Inspect a candidate to see its original input previews,
   seed, effective settings, measured dimensions, model/runtime provenance, and
   record/log files. Thumbnails use the same display bounds and do not resize
   model references. The history selector opens earlier runs of this node.
6. Choose **Select image**. The editor saves the producer signature, output
   port, artifact identity, and result-manifest location in the selection node.
   Selection requires the original artifact to pass its integrity check.
   Opening Results on that selection starts at **Saved selection**, even when
   its collection has newer runs. Those runs remain available in the history.
7. Configure the following edit and use **Run**, or target a later node with
   **Run to here**. The saved choice is an input boundary: its generating nodes
   are not rerun. Changing an earlier seed or prompt does not change the choice.
   To choose again, run the collection and select a different saved result.

**Open original** launches the operating system's file viewer. **Export** copies
the original file bytes to a new path with the same extension; it does not
overwrite an existing destination. Export verifies the bytes during the same
read that copies them, including each frame and audio file in a frame archive.
It continues when you inspect another result or close Results, and reports
completion or failure with an application notification. Quitting waits for
active exports to finish. A later edit can also connect directly to an
image-producing node when no human selection is desired.

Running a continuation without a saved choice fails during compilation with a
concrete selection instruction. Merely highlighting a candidate does not save
it. A missing or modified historical input is displayed as unavailable, while
the already-generated output remains inspectable. Older records without input
file checksums cannot supply verified input previews.

New workflow runs capture source images, reference packs, LoRAs, video and audio
in `cache/sources`. Generators and result comparisons read these captured bytes,
so editing or removing an original file later does not change a saved result's
inputs. Capture preserves image resolution and reference order. The original
source location remains in the source node's effective settings. Unchanged
files reuse their stored copy; modified files receive a new content identity.
This storage consumes disk space alongside the generated-output cache.

**Stop** and quitting terminate the active command's process group without
blocking the interface. A process that has not stopped after five seconds is
killed, including descendants. Contact-sheet generation uses this same lifecycle.
Malformed progress events fail visibly and release the controls. Ctrl-C and
SIGTERM record an interrupted workflow and retain already completed outputs.
The TUI assigns the run ID before starting the command. After the process group
has exited, it finalizes that run's interrupted state if needed and restores
completed node statuses from the published results. This also preserves results
whose completion event was lost during a forced kill.

## Documents and results

Workflow JSON has no version field or migration step. Each document has a
persistent `workflow_id`. Rename, Save As, undo/redo, and editor restarts
retain it. A copy with the same ID shares the original result history.
Creating a new workflow generates a new ID.

By default, run records live under
`runs/workflows/runs/<workflow_id>/<attempt>/`. They contain the authored
workflow, resolved execution scope and settings, per-node result manifests,
and permanent backend record directories. Effective random seeds are recorded
before generation starts. Cached outputs live under `runs/workflows/cache`;
their records preserve the settings, inputs, measurements, and logs of the
original generation when reused in a later run.

Cache identity depends on effective configuration, ordered artifact inputs,
models, and implementation revisions. Titles and layout do not change it.
Changing one fixed seed regenerates that edit and its dependent outputs;
unchanged variants remain cached. Every fully saved Klein/Qwen batch output is
published separately. If the remainder fails or is stopped, a retry reuses
completed images. An unfinished denoise/decode is not an image result.

AnimeGen nodes with the same sampling, steps and precision share one loaded
model, whatever their images, prompts, lengths and seeds are. LTX nodes share it
when only their seeds differ. Video nodes wait until the other nodes that can
run are done, so that as many as possible go together. Each completed video is
measured and published before the next result arrives; stopping or failing later
retains the completed videos. Cached videos do not load the model.

Original backend outputs and cached files are hard-linked within the workflow
run root. Treat these as immutable artifacts and export before editing an
image in another application. Editing the original in place invalidates it.

## Video from images or an existing file

Choose **Open as workflow** on the Video form to retain the selected backend,
keyframes, fit policy, settings and seeds. Each seed becomes a video node.
Alternatively, add nodes to an existing image workflow and connect a saved
image selection to the desired video input.

| Route | Image inputs | Timing and canvas | Generated audio |
| --- | --- | --- | --- |
| AnimeGen | Start and optional end image | Configurable fps; at least 5 frames, `4n+1`; aspect-based native canvas | None |
| LTX-2.3 | Positioned keyframes: start, end and internal frames | Configurable fps; at least 17 frames, `8n+1`; requested dimensions round up to multiples of 64 | Removed by this adapter |
| HunyuanVideo-1.5 | Start image | Fixed 24 fps, `4n+1` frame count; native 480p canvas | None |

LTX frame numbers start at zero. Connect each image through a **Positioned
keyframe** node and enter its frame number. Duplicate positions and positions
outside the requested video fail during compilation. A single keyframe must
be at frame zero. Model availability is checked before execution; Hunyuan's
runtime/model is not installed in the tested local setup.

AnimeGen and LTX expose **crop**, **pad** (white background), and **stretch**.
The chosen policy is applied on the effective generation canvas and recorded
with the result. Source files remain the original references. Older AnimeGen
documents retain their existing stretch policy.

For an existing recording, use a **Video source** node and choose the file with
the inspector's **Browse** button. **Audio source** also supports browsing,
including video containers that hold the desired audio track. Connect a generated
or imported video to **Extract video frames**, optionally through frame
postprocessing, and then to **Assemble video**. The frame sequence carries
ordered file identities, rational timestamps and per-frame durations. Variable
frame timing survives extraction and assembly. The final decoded frame's
duration determines the presentation endpoint; a longer audio track cannot
extend the last frame. Files without a recoverable final-frame duration fail
with a timing error.

Assembly offers three audio policies:

- **Preserve** keeps the source's recorded first audio track and its timing
  relative to the video. Audio is encoded as AAC in the assembled MP4.
- **Remove** creates a silent video.
- **Replace** uses a connected **Audio source**. Its optional stream number
  is the absolute container stream index. The selected track starts at the
  video origin. Short audio does not shorten the video; excess audio is trimmed.

Pixel-only frame processing is cached independently of timing and audio.
Reusing processed pixels still carries the current sequence's timestamps and
audio location into assembly. Transparent frames use assembly's explicit
background color when encoded into H.264.

**Results** shows measured dimensions, frame count, timing and audio alongside
the original settings and logs. Video previews decode one poster frame;
**Open original** opens the complete video. Exporting a video copies its
original bytes. Use the [frame player](animation.md#play-and-export) to step
through sequences, compare input and output, or export a silent APNG loop.
The default ZIP export contains the original frames,
`frames.json` and its source audio container when present. After unpacking, the
relative manifest paths can be passed directly to `video-postprocess assemble`.

## Audited character editing

Choose **New character flow** and supply a reference pack and a direct edit
instruction. The **Character edit** node defaults to Klein and two raw
candidates. It compares the candidates visually against the complete reference
pack, selects a passing candidate, and runs VOSR to a 2048px long side. Leave
the upscale size blank to retain the accepted raw image.

An unsuccessful audit gets at most one additional generation round by default,
using new seeds on the chosen backend. The retry seeds belong to the individual
edit; other jobs and cache hits do not change them. The run fails with its saved
audit report when the configured rounds are exhausted or the audit response is
invalid. Raw candidates and individual audit requests/responses remain in
**Records / log**. The displayed result seed identifies the selected image;
the effective settings also retain the initial seed.

The audit checks completion of the requested edit as well as unintended visual
changes. Its verdict is a model judgment; inspect the image and saved report
when choosing a result. Acceptance testing has exposed an incomplete edit
that the model initially passed.

The explicit Qwen-2511 Lightning route supports a native pose source or a
DWPose keypoint control, together with optional scene depth/edges. Scene
framing determines the canvas unless an explicit canvas/aspect is supplied.
Scene controls keep their complete framing; pose keypoints use the existing
content-box fitting. Native reference resolution is retained.

For numbered prompts, image order is references, native pose image if used,
then scene control, then pose keypoints if used. The audit receives original
pose/scene sources in the corresponding order. It never rewrites the edit
instruction into a character description.

`characters qwen-edit-run` uses the same audit owner. It accepts the active
2511 Lightning profile and defaults to two candidates and VOSR after approval.
Use `--postprocess none` for raw output or `--max-iterations` to set the bound.
The ordinary **Image edit** node retains its unaudited contract.

## Regional edits with SAM or an existing mask

On **SAM Edit**, set the image and selection settings, then choose **Open as
workflow**. The **SAM segmentation** node exposes a repaint mask, cutout and
preview. Add **Qwen regional edit** and connect the same source image and the
mask. References and compatible Qwen LoRAs are optional extra inputs. Inspect
or export the mask in **Results** before continuing when needed.

A supplied mask goes through **Bind mask to source**: connect the source and
an Image node containing the mask. White means editable; black means preserve;
grey edges retain their feathering. The mask must have the source's displayed
dimensions. Its saved identity includes the original source content, so a mask
cannot silently be reused with a different source. An identical exported and
re-imported source remains compatible.

The SAM form's **Qwen edit** operation also opens as this workflow, including
selection from an existing region plan. Region-plan imports retain the source
and mask checksums saved by that plan. Creating a new text-region plan remains
available through the form's explicit **Text regions + SAM2 masks** operation.

The regional editor uses Qwen-2511 Lightning with native masking during each
denoising step. New edits default to strength 1.0 and use the complete
eight-step schedule. `strength` sets the starting noise level and selects
`round(steps × strength)` steps; 0.6 executes five steps. Existing saved
strength values are retained.
The source determines the canvas, padded to multiples of 16. Leave **max side**
blank for native resolution; an explicit value caps the generation canvas.

Final compositing uses the original source dimensions and mask. PNG output
preserves original RGB and alpha outside the mask. The raw composite passes
through the same bounded audit as whole-character edits; the decode before
compositing and the exact preservation report remain in the run records.
A full-image upscale is excluded from this route because it would change
protected pixels. Image 1 is the source, followed by references in connection
order. The prompt stays the direct user instruction.

`characters qwen-edit-refine` calls this same owner. Its explicit backend is
2511 Lightning; `--pack` is optional and `--max-iterations` controls the audit bound. Old Nunchaku
profile or crop-padding requests fail instead of switching model or strategy.

## LoRA capabilities

Dataset preparation produces image/caption pairs with train/validation splits,
TXT captions and JSONL metadata. The local trainer is the
[FLUX.1 DreamBooth-LoRA trainer](https://github.com/huggingface/diffusers/blob/v0.38.0/examples/dreambooth/train_dreambooth_lora_flux.py).
Training plans and preflight reports identify that architecture and reject a
different transformer class.

LoRA import is a separate capability: the image backend validates the adapter's
architecture before generation. Klein, FLUX.2 dev and Qwen adapters can be
imported for their matching backends. `aigen lora capabilities` lists dataset,
local training and image-edit import support separately. This capability list
does not claim that the corresponding model weights are installed.

## CLI

```bash
.venv/bin/aigen workflow new --output workflow.json
.venv/bin/aigen workflow validate --input workflow.json --target collection-id
.venv/bin/aigen workflow run --input workflow.json --target collection-id
.venv/bin/aigen workflow run --input workflow.json
.venv/bin/aigen workflow new --template video --output video-workflow.json
.venv/bin/aigen workflow new --template character --output character-workflow.json
.venv/bin/aigen lora capabilities
.venv/bin/aigen video-postprocess assemble --frames-manifest unpacked/frames.json --output assembled.mp4 --audio-policy preserve
```

`--target` can be repeated. Without a target the executor runs the authored
terminal nodes and the prerequisites they need, stopping at saved selections.
The TUI's default image template is intentionally unfilled; provide references
and an edit instruction before running it.

For **Image postprocess** and **Frame postprocess**, switching models loads
the new model's defaults. Selecting the same model keeps your settings.
In scripts and CLI overrides, the model can appear before or after its options.
For example, these two forms select Wu with a cell size of 4.

```python
flow.add("frame-postprocess", "reduce", images=frames, model="wu-pixelization", cell_size=4)
```

```bash
.venv/bin/aigen workflow run --input poses.json --set reduce.cell_size=4 --set reduce.model=wu-pixelization
```

For [XPixel](animation.md#pixel-art-with-xpixel) the same nodes accept
`long_side`, `outline`, `transparency`, `seed_mode` and `seed`.
Ready image and sequence nodes share a model load across different
settings. Each node retains its own cache entry and result. An image
directory uses a single session for all its uncached files.

```python
flow.add("frame-postprocess", "reduce", images=frames, model="xpixel-flux2",
         long_side=64, outline=3, transparency="source", seed=42)
```

Run `.venv/bin/aigen workflow nodes frame-postprocess` for the defaults
of each model. To process an ordered batch directly, choose a new directory.

```bash
.venv/bin/aigen image-postprocess-batch --input one.png --input two.png \
  --model xpixel-flux2 --long-side 64 --outline 3 --seed 42 \
  --transparency source --output-dir runs/pixel-frames
```

## Image transforms and folder processing

Use **+ Node** to insert any of these operations. Each produces an `image` output.

| Node | Inputs | Controls |
| --- | --- | --- |
| Resize (`resize`) | `image` | `width` and `height` in pixels. Set one to 0 to calculate it from the other. With two dimensions, `fit` (default) keeps the entire image within the bounds, `pad` centers it on a transparent canvas, `crop` fills the canvas and trims the edges, and `stretch` forces the requested dimensions. |
| Color Transfer (`color-transfer`) | `source` supplies colors, `target` supplies detail, dimensions and alpha | `sigma` is the Gaussian blur radius parameter in target pixels (default 5, positive). `strength` scales the correction from 0 to 1 (default 1). |
| [Optimal seam](#optimal-seam) (`optimal-seam`) | `a` supplies the canvas, `b` the other drawing | Choose the search window and which side of A to keep. The separate `preview` marks the path. |
| [Compose canvas](#compose-canvas) (`compose-canvas`) | `layers` in back-to-front order | Position each layer on a fixed screen. Optionally check the overlap and gap between two sources. |
| Alpha Threshold (`alpha-threshold`) | `image` | `threshold` is the minimum opaque alpha (0–255, default 128). Lower values become 0, all others become 255. RGB stays unchanged. |
| Remove flat background (`remove-background`) | `image` | Makes a background of one color transparent, such as that of a sprite sheet. The color is the one that the edge of the image shows most. `tolerance` is how far a color may differ per channel (0–255, default 0). The background goes where it reaches the edge, so an outline or an eye in the same color stays. `enclosed` also takes it from inside a figure. |
| Palette Reduction (`palette-reduction`) | `image` | `colors` limits visible RGB colors per image (2–256, default 32). Alpha stays independent. |

For a hard silhouette, place **Alpha Threshold** after Color Transfer and any
resizing. A threshold of 1 keeps every nonzero alpha opaque. At 255 only
fully opaque pixels remain visible. Images without alpha stay opaque.

Resize nodes saved without a mode now use `fit`. Select `stretch` for the previous behavior.

Color Transfer aligns Source to Target and blurs their signed RGB difference.
Larger sigma values transfer broader color shifts. Transparent areas contribute
no color. Use spatially corresponding images for this operation.

### Join drawings and place layers

[Optimal seam](../assets/workflows/optimal-seam.json) and
[Compose canvas](../assets/workflows/compose-canvas.json) run on the CPU.
Open either example and press **F5**. To use your own art, replace the Image
Source paths, then adjust the coordinates. Both nodes use whole pixels,
origin at the top left, x to the right and y down. Write rectangles as
`left top right bottom`, excluding the right and bottom edges.

Each input takes a still or one selected frame. For a timed sequence, use
**Pick frames** to choose a single frame. The output is a still with no
timeline. A directory maps both nodes over the files in order, as described
[below](#save-a-directory-workflow). The path is calculated independently per
file. Check the sequence for flicker before using it as animation.

#### Optimal seam

1. Connect the drawing to keep as **A** and the alternative as **B**.
   **Offset x** and **Offset y** place B's top left in A. With offsets
   `-4 3`, A's pixel `(6,5)` coincides with B's `(10,2)`. Nothing is scaled.
2. Set **Window** in A coordinates to a patch visible in both drawings,
   such as the band between a sleeve and a glove. Blank uses the entire
   overlap. Keep the patch small to restrict both the search and its cost.
3. **Keep** selects A's side. `top` and `bottom` search from left to right,
   `left` and `right` from top to bottom. Blank **Start** and **End** choose
   visible points on the two edges. Pin either with `x y` in A. For a side
   selection, interior endpoints extend straight to the corresponding edges.
4. Use **Results** to compare `preview` (the window with a pink line) and
   `image` (the clean result at A's original size). The hard boundary pixels
   belong to A. **Join** copies B's RGBA on the other side inside the window,
   preserving A everywhere else. **Cutout** keeps the selected part of A on
   transparent pixels, ready to position over another image.
5. For a custom silhouette, choose `horizontal-contour` or `vertical-contour`.
   In **Contour**, enter only the fixed return path, as `x y` pairs from the
   seam's end back toward its start. The node closes the polygon. Only the
   seam search is confined to the window. **Cutout** keeps A inside the whole
   polygon. **Join** takes B outside it wherever the drawings overlap. To
   place the cutout on B's canvas, negate both offsets.

The search uses eight neighbors and allows short backward steps. Its cost
combines **Step cost**, squared distance in premultiplied RGBA and
**Neighbor weight** times the largest squared distance in a 3 × 3 neighborhood.
Higher step cost favors short paths. Higher neighbor weight avoids nearby
contrasts. Pixels with zero alpha in either input cannot carry the seam or
contribute hidden RGB to the neighborhood. If no path exists, narrow or move
the window to a connected part of the drawing. Other copied pixels retain
their original alpha and RGB. **Tolerance** in pixels simplifies the line.
Use 0 for every step and reduce it if a shortcut crosses a transparent hole.
The image's JSON report contains the original and simplified points in A,
the offsets, window, endpoints and cost.

The base install includes [scikit-image](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/graph/mcp.py)
for its compiled geometric shortest-path search and polygon simplification.
This keeps the CPU workflow independent of image generation packages.

#### Compose canvas

Set the exact **Width**, **Height** and **Background** (`transparent`,
`#RRGGBB` or `#RRGGBBAA`). Connect **Layers** from back to front. The editor
creates an `x y` field per layer at `0 0`. It places the full source including
transparent margins, clips at all four edges and composites with source-over
alpha. Layers entirely outside the canvas draw nothing. Change a connection's
**Input order** to restack it. Its position and measurement role stay with it.

Choose **Check left** and **Check right** or leave both off. **Region**
defaults to the canvas. Overlap counts pixels whose alpha reaches **Alpha min**
in both placed sources after clipping, before any other layer covers them.
**Results** gives the overlap and minimum horizontal gap. The JSON report
also records the first row attaining that gap. On each row containing both
masks, the gap is the right layer's first x minus the left layer's last x
minus one. Zero means adjacent pixels. A negative gap can also occur across
a hole. Use the actual overlap count to detect contact. With no shared row,
`min_horizontal_gap_px` and `gap_y` are `null`.

#### Run and inspect

Run these commands from the repository root. Move the right coin seven pixels
left to measure the overlap behind the foreground coin.

```sh
.venv/bin/aigen workflow run --input assets/workflows/optimal-seam.json \
  --save seam.image=runs/joined.png --save seam.preview=runs/path.png \
  --save seam.image=runs/path.json --save grid=runs/comparison.png
.venv/bin/aigen workflow run --input assets/workflows/compose-canvas.json \
  --set 'screen.positions.right=18 0' \
  --save screen=runs/screen.png --save screen=runs/spacing.json
```

In a script, use the source node ID for `positions`, `check_left` and
`check_right`. Append the port for outputs other than `image`, for example
`part.images` for one cut frame. Order comes from the `layers` list.
The following example saves an editable workflow beside its relative inputs.

```python
from aigen.workflow_script import Flow

flow = Flow("Join and place")
a = flow.add("image-source", "a", path="animation-input/coin-01.png")
b = flow.add("image-source", "b", path="animation-input/coin-02.png")
seam = flow.add("optimal-seam", "rim", a=a, b=b, window="7 7 25 25",
                keep="bottom", end="24 19")
screen = flow.add("compose-canvas", "screen", width=64, height=32,
                  layers=[seam["image"], b], positions={"rim": (-2, 0), "b": (30, 0)},
                  check_left="rim", check_right="b")
flow.save("assets/workflows/join-and-place.json")
flow.run(save={screen: "runs/board.png", seam["preview"]: "runs/rim.png"})
```

#### Call a saved workflow from another program

Use the installed executable directly. No editor, model service or activated
shell is required. After saving the example above, a build job can run both
nodes together from any working directory.

```sh
"$AIGEN/.venv/bin/aigen" workflow run \
  --input "$AIGEN/assets/workflows/join-and-place.json" --runs-root "$PWD/cache" \
  --set "a.path=$PWD/input.png" --set 'screen.positions.b=24 1' \
  --save screen=out/screen.png --save screen=out/spacing.json \
  --save rim.image=out/seam.json --save rim.preview=out/preview.png
```

Set `AIGEN` to the absolute repository path. Relative source paths, even
those passed via `--set`, start at the workflow directory. Use absolute paths
for job inputs. Relative `--save` paths start at the caller's working
directory. A save request runs only the named nodes and their dependencies.
Keep the cache between calls and use a separate output directory per job.

A successful run returns exit code 0 and a JSON object on stdout. Read
`saved` for the requested files and `result` for the full run manifest.
Progress normally goes to the terminal or stderr. Optionally set the
environment variable `AIGEN_PROGRESS=0` to silence progress lines. This
lets the caller read a single JSON error with `error` and `message` on
stderr when a workflow fails with exit code 1. Check the exit code before
reading outputs.
For a folder, replace the source override with `--source a --input-dir "$PWD/inputs"`.
Use an extensionless `--save screen=out/screens` for separate images.
Each JSON report then maps input filenames to measurements.

### Save a directory workflow

1. Set **Image Source** to **directory**. Choose a folder and a case-sensitive
   filename filter such as `*.png` (default `*`). The engine reads supported
   images directly in the folder, in filename order. Numbers count: `walk_2` comes before `walk_10`.
2. Connect ordinary image operations. Branches from the same directory stay
   aligned. A single file on a second input acts as a fixed reference.
   Combining two independent directory sources in one operation is unsupported.
3. Connect **Image Export** and choose a destination. The default
   `{original_name}` keeps the input filename and format. Use `{stem}-small`
   for a suffix, and choose PNG, WebP or JPEG to change format. WebP conversion
   is lossless. JPEG conversion is lossy and rejects transparent pixels.
4. Save and press **F5**, or run `aigen workflow run --input flow.json`.
   All relative node paths start in the workflow file's folder. This includes
   images, video, audio, reference packs, LoRAs, directories and exports.
   Absolute paths stay fixed. The editor uses the project root for unsaved
   documents. After saving, the file picker records paths relative to the
   workflow so you can move a folder containing a workflow and its assets.
   When compiling a graph directly in Python, pass `base_dir=path.parent`
   for the document you loaded. A graph alone has no file location.

The run checks for duplicate and existing output paths before starting.
Use a fresh destination to repeat an export. Each file is published atomically.
A failed run can leave earlier exports in place. Results lists individual
images under their names. Unchanged images reuse cached steps, and compatible
model requests run together.

### Override directories for one run

```sh
aigen workflow run --input flow.json --input-dir originals --output-dir exports
```

CLI paths are relative to the working directory. Either override can be
used on its own. For a graph without Image Export, `--output-dir` adds an
export for this run. Use `--source NODE_ID` to choose which image source to
replace and `--target NODE_ID` to choose an endpoint. The saved document
stays unchanged. The equivalent `workflow batch` command requires both
directory arguments and uses the same executor.
