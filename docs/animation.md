# Animation workflows

Open **Workflows → New workflow → Sprite animation** and press **F5**.
The included coin has twelve frames with deliberate shifts. Open **Results**
on **Check cutting order** to see a numbered map of the poses. Open it on
**Split frames** to inspect the input motion, then on **Align and scale**
to see the corrected sequence. The last three nodes produce an annotated
overview, a clean transparent sheet and a comparison of every transition.
The basic cutting and comparison examples run locally without model downloads.

## Try it with your own images

| Start from | Open this workflow | Change |
| --- | --- | --- |
| A sheet | [Sprite animation](../assets/workflows/animation-sheet.json) | Set the sheet path, columns, rows, FPS and target size. |
| Timed sprites | [Export a GIF at two speeds](../assets/workflows/animation-gif.json) | Adjust the two timings and the output directory. The example replaces `runs/animation-gif/coin.gif` each time. |
| Two versions | [Compare two animations](../assets/workflows/animation-compare.json) | Point each image at a sheet. The sample aligns the second copy of the same sheet. For a direct A/B check connect Candidate frames straight to Compare frames. |
| Several sizes or filters | [Comparison grid](../assets/workflows/comparison-grid.json) | Choose a few poses in **Pick frames**. Compare the same poses at two sizes with nearest and Lanczos sampling. |
| Two drawings of one pose | [Optimal seam](../assets/workflows/optimal-seam.json) | [Join a local detail](workflows.md#optimal-seam) and inspect the path. Choose one frame per drawing. |
| A fixed game screen | [Compose canvas](../assets/workflows/compose-canvas.json) | [Place layers and check their spacing](workflows.md#compose-canvas) before a foreground image covers them. |
| Several downscales | [Select and combine sprite variants](../assets/workflows/sprite-variants.json) | Compare three filters on the CPU, choose twice with different priorities, and restore small details. |
| Multiple models and seeds | [Choose between Wu and XPixel seeds](../assets/workflows/sprite-seeds.json) | Try four poses with Wu, three XPixel seeds and their median. Requires both local models. |
| Characters on one screen | [Sprite lineup](../assets/workflows/sprite-lineup.json) | Set a standing height in game pixels and the relative lengths of the figures. |
| Several moving views | [Animation grid](../assets/workflows/animation-grid.json) | Compare two playback rates at two sizes. The example replaces `runs/animation-grid/comparison.gif`. |
| A drawing or frames to pixelize | [XPixel outlines and transparency](../assets/workflows/xpixel.json) | Requires the optional [XPixel installation](../README.md#optional-xpixel-sprite-conversion). Compare the input with two outlines and a preserved silhouette. |
| A folder | [Animation from individual frames](../assets/workflows/animation-directory.json) | Select your folder, file filter and column count. |

Use **Run to here** to inspect a stage in isolation. To see the animation,
open **Results** on **Align and scale**. Use **Output sprite sheet** for a
packed PNG and **Check loop seam** for the last-to-first comparison.

Run the same graphs from the project root. Choose a new output directory
for the last command to avoid replacing an existing file.

```bash
.venv/bin/aigen workflow new --template animation --output animation.json
.venv/bin/aigen workflow run --input animation.json
.venv/bin/aigen workflow run --input animation.json --save fit=loop.apng --save inspect=bounds.json
.venv/bin/aigen workflow run --input assets/workflows/animation-compare.json
.venv/bin/aigen workflow run --input assets/workflows/comparison-grid.json \
  --save grid=grid.png --save grid=grid.json
.venv/bin/aigen workflow run --input assets/workflows/animation-directory.json \
  --input-dir assets/workflows/animation-input --target pack --output-dir out
```

All relative paths in a saved workflow start in its folder. Move the JSON
and its inputs together to run the same workflow elsewhere. In Python,
`Flow.run()` uses the directory where you created the flow until you call
`Flow.save(path)`. Further runs use the saved file's directory. The CLI
overrides leave the graph intact.

## Pixel art with XPixel

Select `xpixel-flux2` under **Frame postprocess**. For a sprite sheet,
split it first. Align the frames with **Fit frames** to give the model the
same canvas and pivot throughout the sequence. A narrow canvas often works
well for a standing figure. Leave room for the widest pose.

| Setting | Effect |
| --- | --- |
| Long side | Request 12 to 96 pixels. Results shows the actual dimensions of the model grid. |
| Outline | 1 gives soft shading, 2 a thin edge and 3 a strong dark contour. |
| Seed | Use a fixed number to compare settings. Random draws one seed for the entire sequence and records it in Results. |
| Transparency | `auto` follows the input. `rgba` asks the model for a mask. `rgb` gives an opaque image. `source` uses the input alpha with the generated colors. |

If a generated mask loses parts of the figure, try `source` with an
already transparent input. The original alpha is area-averaged down to
the output grid and thresholded at 128. This preserves the silhouette.
It can reveal background colors where the model moved an edge. A drawing
with a solid background needs **Cut out frames** before this step.

Above 24 pixels XPixel rounds the dimensions to even values and limits
the grid to 6,144 pixels. A square request of 80 can give 78 × 78.
For a tall sprite, prepare a 608 × 640 canvas and request 80. The model
returns 76 × 80. A second **Fit frames** with `anchor=canvas`,
`resample=nearest` and size 80 × 80 centers it with two clear columns on
each side. Use **Make palette** and **Apply palette** afterwards if all
frames must share one set of indexed colors.

Inspect the motion before exporting. A shared seed keeps the noise
reproducible, but each frame is still drawn independently.

## Play and export

Open **Results** on a frame sequence. Use **Play** or Space in the player
to play and pause. The speed control cycles through 1×, ½×, ¼× and 2×.
Press Left or Right to step, or drag the marker to jump to a frame. The
counter shows the frame number and its original duration in milliseconds.
The terminal shows thumbnails and may skip frames to keep time. Step to
see every frame, including short ones.

At 100 columns of panel width, choose **Compare** to view input and output
side by side. Sequences of the same length step together by frame number
using output timing. For different lengths the input stays at frame 1.
Choose **Input** to play it on its own.

On a **Compare frames** report, select **Play A/B** to see a connected
reference on the left and the candidate on the right. With `loop` and no
reference, the left pane shows the previous frame. Step to frame 1 to
check the last-to-first transition. Switch back to **Output** to read the
report. Export on this node always saves the report.

**Export** accepts three extensions for a sequence. All work with `--save`.
Playback speed has no effect on the files.

* `.apng` writes a silent, repeating animated PNG at full resolution with
  transparency and individual frame durations. It needs two or more timed
  frames on one canvas. Use **Fit frames** to make their dimensions match.
* `.gif` saves a silent loop at the original size with binary transparency.
  Pixels with an alpha below 128 are transparent. Each frame has up to 255
  visible colors. Use `.apng` for smooth alpha or exact sub-20 ms timing.
* `.zip` saves numbered originals, `frames.json` and any source audio file.

### Share a loop or compare animations side by side

Connect one or more sequences to **Export GIF**. The first connection
appears on the left. Each sequence keeps its canvas and timing, with the
bottom edges aligned. A single pose stays still. Shorter sequences repeat
until the longest animation ends. For a seamless comparison of two cycles
lasting 48 and 30 ticks, set **Time frames** to repeat them 5 and 8 times
respectively. Both end after 240 ticks.

The node rounds transition times to hundredths of a second. Changes less
than 20 ms apart can share a frame so browsers play the loop at the intended
speed. The video output also connects to **Extract video frames**.

```sh
.venv/bin/aigen workflow run --input assets/workflows/animation-gif.json \
  --set gif.background='#b3c3d6' --set gif.scale=3 --set gif.plays=0
```

Use **Extract video frames** for a video source. **Assemble video** uses
the recorded timing and accepts equal, even dimensions. Choose a background
for transparent frames when encoding video.

### Compare sizes and timing on screen

**Sprite lineup** takes one picture or timed sequence per position, from
left to right. Use **Images to frames** for a directory. Keep the standing
canvas for each pose, including any air below the feet. The entire input
canvas determines the scale. A ducking figure stays shorter and a moving
foot keeps its distance from the floor.

* **Width** and **Height** are the game raster. **Display width** and
  **Display height** set the presentation size in square pixels. A zero
  keeps the native dimension. The preview uses nearest-neighbor sampling.
* **Reference height** is the first standing canvas in game pixels. Zero
  keeps its input height. Leave **Heights** empty to apply one scale to
  every input. For relative sizing enter one positive number per input in
  the same units. For example, `20 25 30` at 64 px gives 64, 80 and 96 px.
  **Unit** prints the supplied lengths. **Names** takes one label per line.
* **Caption** adds a header showing the first height and its fraction of
  the full screen. **Guides** marks that height and labels each canvas.
  **Baseline** sets the floor from the top in display pixels. Zero places
  it at 80% of the visible screen. In **Advanced**, **Inset** reserves space
  on both sides and **Crop height** shows the top part of the display.
  Both are in display pixels. Cropping leaves the scale unchanged.

**Animation grid** takes pictures or timed sequences in row order, including
the outputs of **Sprite lineup**. It preserves pixel sizes and aligns the
bottom edges in each row. Set **Background** to a color or `transparent`.
Both nodes output a silent sequence. A still stays in place. Shorter loops
repeat until the longest ends. Changes at the same instant share a frame,
even at different frame rates. Rounding to hundredths happens at GIF export.
For a still, use **Pack sprite sheet** with one column. The JSON reports
record placement boxes in display pixels, with right and bottom exclusive.

```bash
.venv/bin/aigen workflow run --input assets/workflows/sprite-lineup.json \
  --set lineup.reference_height=72 --save still=screen.png --save lineup=positions.json
.venv/bin/aigen workflow run --input assets/workflows/animation-grid.json \
  --set grid.columns=1 --save grid=views.apng
```

For square-pixel source art on a 640 × 512 raster displayed at 4:3, set
**Scale frames → Pixel aspect** to `16:15`. Each displayed pixel is wider
than it is high, so the node prefilters the width to 15/16 before averaging,
sharpening and applying the alpha threshold. Set **Sprite lineup** to
640 × 512 with display size 640 × 480. For art already prepared for that
raster, leave **Pixel aspect** at `1:1` to avoid correcting the width twice.

## Choose the right frame geometry

**Images to frames** turns ordered image connections and whole directories
into one timed sequence. Directory inputs use numeric order, so `frame2.png`
precedes `frame10.png`. Use **Input order** on incoming wires to change the
order of groups.

**Inspect sprite sheet** shows the regions that **Auto** would cut. It
numbers them in reading order. Red outlines mark contact with the sheet
edge or margin. Use the same `threshold`, `min_area` and `margin` on both
nodes. Try this before cutting a new sheet. For a directory each file gets
its own image and its own entry in the JSON report.

```bash
.venv/bin/aigen workflow run --input animation.json --set sheet.path=poses.png \
  --set regions.min_area=64 --save regions=order.png --save regions=order.json
.venv/bin/aigen workflow run --input animation.json --set sheet.path=poses.png \
  --set split.mode=auto --set split.min_area=64 --set split.count=12 \
  --set fit.anchor=centroid --save fit=poses.apng --save compare=changes.png
```

In this example each pose occupies at least 64 connected pixels and the
sheet has 12 poses. Adjust those values to your drawing.

**Split sprite sheet** reads across each row from the top left. Set `count`
to skip unused trailing cells or keep it at zero for the entire grid. Margin
surrounds the sheet and spacing is the gap between cells, both in pixels.

* **Grid** keeps the pixels inside each cell, including empty frames. If the
  dimensions do not divide evenly, smaller cells get transparent padding at
  the right and bottom. Use this for regular sheets and opaque backgrounds.
* **Components** groups eight-connected pixels whose alpha reaches the
  threshold. Each region goes to the cell containing the center of its
  bounding box. The canvas grows for all frames together to preserve
  overhangs. Raise `min_area` to remove isolated specks. This assumes one
  pose per occupied cell and a transparent gap between neighboring poses.
  Touching poses cannot be separated by connectivity alone.
  Set `room` for poses that you go on drawing. It keeps that part of a cell
  free on every side, such as `0.25`. A longer reach in one frame then leaves
  the pixels of all other frames as they are after scaling. The canvas still
  grows when a pose needs more.
* **Auto** cuts one region per frame on a common canvas centered on each
  region's bounds. It groups regions by vertical center, then sorts each
  row from left to right. Rows can have different lengths. Leave `count`
  at zero to accept every detected region, or enter the expected total to
  catch missing or extra frames. Use **Components** for poses made of
  detached parts and **Grid** when positions within cells carry motion.
* **Areas** cuts what you list in `areas`, one line per frame and each in its
  own size. Four numbers are a box, `left top right bottom`. Three or more
  points `x y` are an outline, for a part of a drawing such as a hat. Alpha
  below `threshold` and regions smaller than `min_area` drop out.

`cell_width` and `cell_height` give the grid cells a size in pixels. What is
left over stays at the right and the bottom. At 0 the cells divide the sheet.

**Fit frames** registers the sequence on a common canvas before resizing it
with one aspect-preserving scale. Shorter poses stay shorter. One zero axis
selects the size automatically. Set both to zero to align at natural scale.
Padding is measured in output pixels on all four sides.
Choose `resample=none` to pad a smaller animation to a larger canvas at
its current scale. A canvas that cannot hold the frames and padding fails.
For example, an 81 px run can share an 84 px standing canvas without growing.

| Anchor | Use it for |
| --- | --- |
| `canvas` | Preserve travel, jumps and intentionally empty space. |
| `canvas-bottom` | Align whole frames by their bottom center, including transparent rows. Use this for mixed-size frames already trimmed around a bottom pivot. |
| `center` | Center each frame's visible bounds. |
| `centroid` | Balance all visible pixels equally. An extended limb or a thin attachment has less influence on the center. Useful for airborne poses. |
| `bottom` | Align the bottom of the visible bounds and center their width. |
| `base` | Align the bottom and center the span of the lowest `base_rows` source rows. Useful when a long overhang shifts the center of the whole pose. |
| `top` | Align the top and center the pixels of the highest `base_rows` source rows, a head. Useful for a walk or a run whose poses were cut one by one: the head stays and the feet pass below it. |

`floor` decides how high the frames are and leaves the anchor the horizontal
position. `each` puts every frame on its own lowest visible pixel. Use it with
`canvas` for a jump that the game moves up itself, with `centroid` for a body
that falls or lies, and with `top` for a walk. `all` gives them one floor, the
lowest pixel of all frames, so that they go up and down as they were drawn. Use
it with `canvas` for a video of a figure that stays in its place.

For the five visible anchors and `floor`, `threshold` determines the bounds.
Empty frames keep their place. Use **nearest** for pixel art, **box** to average
areas when shrinking and **lanczos** for smooth resizing. A nonzero
`hard_alpha` makes the resized alpha binary at the specified value.
Zero preserves partial transparency.

**Pack sprite sheet** writes equal-size frames in row order. The sheet has
exactly the requested number of columns. Margins, spacing and unused cells
stay transparent. Use the same dimensions, margin and spacing to split it.

## Read the reports

**Inspect frames** marks the visible bounds in cyan, edge contacts in red
and the lowest occupied band in gold. `min_area` filters regions in the
measurements only. **EMPTY** indicates that no region meets the settings.
With an unpadded frame, contact with the bottom edge can be intentional.
The report includes the integer `centroid`, the offset of the base from
the first visible frame (`base_offset`) and the full horizontal and vertical
range of that base (`base_travel`). Empty frames are excluded from the range.
These measurements describe pixels, so a change in posture can move the base.

**Compare frames** shows A and B side by side, with an optional 50% overlay or
heatmap. Compare adjacent frames, include the last-to-first transition with
`loop`, or compare every subsequent frame with the first. Connecting a
reference overrides pairing. Use one image for a fixed reference or a
sequence for corresponding frames. Matching pairs need identical dimensions.

The change count measures pixels whose largest absolute channel difference
exceeds `tolerance` on a 0–255 scale. The heatmap uses the same threshold.
MAE is the mean absolute error across all four premultiplied RGBA channels
on the full canvas, independent of tolerance. Hidden RGB under zero alpha
does not affect it. The `peak_pair` entry identifies the transition with
the largest MAE. A large value can be intentional during a fast action.

**Compare animations** shows several sequences below each other, on one floor
and around their pivot. A head that is larger on one sheet, or a pose that
stands beside its place, then catches the eye. The two rows of color chips are
the main colors of the first animation and what they are here. `color` is how
far they are apart on average: around 2 is hard to see, 10 is a different
shade. `names` has a line per animation, with the number of its first frame
when that is not 1: `kick 3`.

**Comparison grid** puts one connection in each cell, from left to right
and then down. A connection can carry a single image, a directory or a
sequence. All frames from that connection stay together in display order.
Enter one name per line in `row_labels` and `column_labels`. Leave either
axis blank to number it automatically. Leaving both blank gives one row.
The inputs must fill the grid exactly.

Use `scale=1` for actual pixels or an integer up to 8 to magnify every cell
by the same factor with nearest-neighbor sampling. Each row aligns the
bottom edges of the frames by default. Choose `pivot=center` for objects
that rotate in place. The JSON report lists the original size of each
frame and its rectangle in the PNG. Changing playback timing alone reuses
the grid.

**Check footing** moves a figure over a floor, `speed` pixels per tick, the way
the game does. The marks on the floor are 10 pixels apart. Gold is under the
foot that carries the figure, and that foot should stay at its mark. `slides`
is how far it goes over the floor in that frame. `Holds that fit` are the ticks
per frame that keep it in place at this speed, ready for **Time frames**. A
walk that looks like skating has other holds. `Speed that fits` is the other way
around: how fast the game should move a figure that keeps these ticks. The foot is found again in the
next frame by its pixels, at most its own length away. When the figure has no
foot on the floor, or draws it quite differently, the frame says so and keeps
its ticks. Look at the picture before you take over the numbers.

Open **Results → Details** for the measurements. The node's `result.json`
contains them under `details.measured_outputs.image.report`. Frames are
numbered from 1. Coordinates start at 0 and the right and bottom bounds
are exclusive. Changing `tile_size` only changes the report layout.

## Choose between sprite variants

The two examples produce a GIF in `runs/sprite-variants/` or
`runs/sprite-seeds/`. The top row shows the reference and the clean choice.
The bottom row shows the detail choice and the combination. Run the CPU
example from the project root to export the chosen sheet and its decisions.

```bash
.venv/bin/aigen workflow run --input assets/workflows/sprite-variants.json \
  --save clean=runs/sprite-variants/clean.json \
  --save fine=runs/sprite-variants/fine.json \
  --save combined=runs/sprite-variants/combined.apng \
  --save sprites=runs/sprite-variants/sheet.png
```

### Prepare comparable versions

1. Pick one motion in playback order. Give every candidate and the reference
   the same number of frames, dimensions and pivot. The reference supplies
   playback timing. Keep separate loops for motions that never join.
2. Make a plain reference with **Scale frames**. In the model example a
   128 × 128 input gives 32 × 32 with Wu at cell size 4 or XPixel at long
   side 32. The three XPixel branches differ only in seed. Connect the
   models in parallel so AIGen can run ready XPixel nodes in one session.
   To try more seeds, duplicate a branch and append its name to both selectors.
3. Use **Refine frames** to combine guides at the same instant. Radius 0
   and mix 1 take the per-channel median, or the midpoint for two guides.
   Missing guide pixels contribute the original color. Radius 1 and a lower
   mix smooth the input along guide edges while preserving its alpha.
   For color drift, connect the original poses to **Match frame colors**
   with `measure=0`. Use a common palette before judging final pixel art.

### Choose the path

Connect the reference and each complete alternative to **Select variants**.
Names follow connection order, one per line. Put the reference among the
alternatives only if it can also win. The selector hands through the original
files and their palettes. It compares corresponding poses, so it cannot fix
a missing drawing, a misplaced pivot or a change in anatomy.

* **Shared** picks one take for the entire sequence. **Sequence** allows
  switches. **Loop** also prices the transition from last to first. The
  shortest path includes all those transitions, even across a pinned pose.
* Smaller scores win. The spatial score combines the RMS difference of
  locally smoothed Lab colors, the weighted RMS difference of fine details,
  isolated colors and the percentage of mismatched silhouette. **Grain**
  weights the distance to the closest of eight visible neighbors. **Detail**
  weights fidelity to fine structure. Both can reward the wrong feature,
  for example if a one-pixel highlight looks like a speckle.
* **Focus** adds half the spatial weight to a rectangle in output pixels,
  specified as `left top right bottom` with the last two bounds exclusive.
  The remaining half covers the whole visible subject. Silhouette mismatch
  always covers the frame. **Ignore outline** excludes a one-pixel rim
  before scoring. The output pixels stay intact.
* **Stability** penalizes changes in the smoothed color error relative to
  the moving reference. **Switch cost** adds a fixed cost per change of
  take. Use scores to compare alternatives under the same settings.
* The JSON report records component costs, the best individual choice
  (`local_best`), the chosen variant, transition cost and the best complete
  take without pins. To keep take 2 on poses 3 and 4, set **Pins** to
  `3-4 2` and run again. Both numbers start at 1. In shared mode a pin
  fixes the whole take.

### Combine the results

Connect the clean choice to **Transfer details**, the second choice to
**Details** and the original scaled poses to **Reference**. The node copies
an interior color when it improves agreement with the source in RGB and
local contrast taken together. Nearby pixels must support the change.
Threshold measures the required gain and local contrast in 8-bit RGB levels.
Raise it for fewer changes. A minimum contrast of 1 keeps the donor from
softening the base at that pixel. Matching indexed palettes stay indexed.
The report counts changed pixels per frame.

### Search the sampling grid

Use **Scale frames** with a palette to score and export the same colors.
Box averages whole samples, area integrates fractional boundaries. Nearest,
bilinear, Hamming, bicubic and Lanczos are also available. Gamma 1 samples
the original values. Smaller values favor dark lines. Local contrast can
be restored per channel (`rgb`) or with one gain (`joint`). The contrast
step adapts [Öztireli and Gross, equation 8](https://cgl.ethz.ch/Downloads/Publications/Papers/2015/Ozt15b/Ozt15b.pdf)
to alpha-weighted patches.

The default grid is fixed. Other modes try 25 offsets in fifths of an
output pixel. They measure reconstruction error against source pixels and
changes in that error across frames. Shared chooses one offset, sequence
chooses a path, and loop includes the seam. Here **Focus** limits the search
score to its rectangle. The chosen shift applies across the opaque interior.
The centered sample determines coverage and the silhouette throughout.
Save a JSON report to inspect the offsets and the cost of the fixed grid.

## Finish animation frames for a game

These nodes take a frame sequence, for instance from **Split sprite sheet** or
**Images to frames**, and keep its timing. In a table, `1-4` in front of a line
is for frames 1 to 4. `pivot` is the point that the game draws a frame by: the
middle of the `bottom` edge for what stands on a floor, the `center` for what
flies or glows. It stays in the middle while frames grow and shrink.

| Node | Controls |
| --- | --- |
| Cut out frames (`cut-out-frames`) | Cuts the figure from any background, in every frame, with a local model for drawn figures. For video frames, a drawing with a scene, or white clothes on white paper. `grow` makes the cut wider in pixels, or closer when it is negative. `min_area` drops loose things with fewer pixels, such as what a video model invents beside a figure. `solid` is a part of the frame, `left top right bottom`, in which nothing shows through the figure. An opening with its middle in there is filled, such as a white collar on white paper that the model takes for the background. Openings elsewhere stay, such as between an arm and the body. When the figure moves through the picture, give a line per frame: `number left top right bottom`, such as `48-50 720 500 860 620`. `shadow` is a part of the frame, `left top right bottom`, in which the pale shadow and dust on the floor around the feet are taken off, and the floor that shows through the figure where that is larger than `min_area`, such as inside the strap of a bag. It needs the GPU for a moment. Small sprites on a sheet of one color need **Remove flat background** ([Image transforms](workflows.md#image-transforms-and-folder-processing)) before the split. |
| Scale frames (`scale-frames`) | One `factor` for all frames. `factors`: a line `number factor` for a frame that needs another one, such as in a video in which the camera comes closer. Put the feet on the pivot with **Nudge frames** first and use `keep_pivot`: then they stay in their place while the rest changes size. `sharpen` is a percentage, 0 for none. `edge_ink` darkens partially covered pixels before the hard alpha threshold. `mirror` swaps left and right. `keep_pivot` is for aligned frames. See [search the sampling grid](#search-the-sampling-grid). |
| Turn frames (`turn-frames`) | `turns`: a line `number angle` per frame, in degrees counterclockwise around the middle of the frame. Repeat a drawing with **Pick frames**, such as `1 1 1 1`, to turn it in steps. Do it at full size, before **Scale frames**. |
| Nudge frames (`nudge-frames`) | `offsets`: a line `number x y` per frame, in pixels to the right and down. Frames grow as with **Overlay part**. |
| Match frame colors (`match-frame-colors`) | Match channels to one reference or, with `measure=0`, to the corresponding frame of a reference sequence. `strength` blends the correction. `frames` limits it to poses such as `30-32`. A fixed frame number or a `measured` picture gives one correction for the sequence. |
| Refine frames (`refine-frames`) | Smooth with a joint bilateral filter. Set `radius`, RGB tolerance `sigma`, guide `mix` and optional rim darkening `ink`. |
| Select variants (`select-variants`) | Pick a whole take or a path through poses. [Compare models, seeds and filters](#choose-between-sprite-variants). |
| Transfer details (`transfer-details`) | Restore selected interior pixels from a more detailed take using the original as evidence. |
| Overlay part (`overlay-part`) | Puts the image `part` on frames. `placements`: a line `number x y [angle] [behind] [mirror] [at x y] [over x y radius]` per frame. The middle of the part comes `x` right of the pivot and `y` above it. It turns counterclockwise at full size, then `factor` and `sharpen` apply. `at` takes another point of the part than its middle, such as the grip of a staff, in pixels from the top left of its own picture. The part turns around that point, which stays on the same place between the pixels at every angle. `over` keeps a circle of the figure in front of the part, such as a fist; four numbers are a box, `left top right bottom`. When a part sticks out, all frames grow equally around the pivot. With the pivot at the bottom that edge is the floor and cuts off what comes below. |
| Trim frames (`trim-frames`) | Cuts each frame close to its figure, with the `pivot` still in the middle. With `together` all frames get one size. Indexed frames stay indexed. |
| Make palette (`make-palette`) | One palette of at most `colors` for all connected frames and images. `bits` is what the machine has per channel. The output is a picture of the colors. |
| Apply palette (`apply-palette`) | Writes indexed PNG frames. Index 0 is transparent. `despeckle` allows a lone pixel to take the color of five or more neighbors within the specified RMS RGB difference. Set 0 to keep every pixel. |
| Pick frames (`pick-frames`) | `frames`: the chosen frames in their order, such as `1-4 8 1` or `4-1`. `1-48/4` takes every fourth, for a video. They keep the time that they stay. |
| Time frames (`time-frames`) | `holds`: the ticks that each frame stays at `fps`, one number or one per frame. `repeat` plays the sequence more often. |
| Export GIF (`export-gif`) | `path` is a directory relative to the workflow file. `filename` defaults to `animation.gif`. Set `replace` to overwrite a file. `scale` enlarges whole pixels. `background` accepts `transparent` or an opaque color. `plays` is the total play count, with 0 for an endless loop. |
| Export frames (`export-frames`) | Writes a file per frame. `{number}` counts from `first` and may come more than once in `filename`. The directory is relative to the workflow file. Existing files are protected, unless `replace` is on. `max_width` and `max_height` refuse frames that do not fit their place in video memory; 0 is no limit. |

`measured` and `part` take an image or a sequence of one frame, for
instance from **Pick frames**. Frame numbers count from 1. The heads on two sheets are seldom equally large:
give each sheet its own **Scale frames** factor, and compare a frame of both.
Align frames before scaling: with **Fit frames**, width and height 0 keep the size.
Then `keep_pivot` in **Scale frames** keeps the pivot exactly between two pixels, so that
planted feet get the same pixels in every frame and on every sheet. Aligned after scaling, they slide by a pixel.

`assets/workflows/` holds examples.

- `sprite-set.toml`: the coin as an animation and as a single picture that turns, see below. It needs nothing else.
- `drawing-to-loop.json`: a drawing that walks in a loop, for [an animation from one drawing](#from-one-drawing-to-an-animation). It needs the AnimeGen model.

These read art from a checkout of `gamecart-2023` beside this one.

- `sprite-sheets-to-game.json`: two sheets to trimmed, indexed frames with one palette.
- `sprite-animation-check.json`: the animation as an enlarged video, with an inspection and a comparison sheet.
- `sprite-loose-part.json`: a staff in the hand of a figure that is drawn without it.

## A figure with all its animations in one file

A game figure comes from many sheets. They have to agree on size, colors,
place and palette. Write what is true of the figure in a TOML file and run
that as a workflow. A new figure or another game takes a new file, no code.
Effects, objects and signs work the same way: anything with one palette.

```toml
output = "../res/img/hero"                  # directories count from this file
filename = "hero_{animation}_{number}"
bits = 5                                    # 15-bit colors

[parts.hat]                                 # drawn apart from the figure
image = "hat.png"
scale = 0.25

[animations.idle]
sheet = "hero_idle.png"
columns = 4
rows = 3
scale = 0.26
parts.hat = """
1 0.1 87.8
2 -0.6 88.6
"""

[animations.jump]
sheet = "hero_jump.png"
columns = 4
rows = 2
scale = 0.284
anchor = "cell"
offsets = """
3 2.5 -12
"""

[animations.walk]
sheet = "hero_walk.png"
columns = 4
rows = 2
scale = 0.27
speed = 2.5                                 # pixels per tick in the game
holds = "3 2 2 3 3 2 2 3"

[animations.axe]                            # no floor: one drawing in four steps
sheet = "things.png"
areas = "12 8 140 96"
frames = "1 1 1 1"
turns = """
2 -90
3 180
4 90
"""
scale = 0.2
anchor = "middle"

[variants.bareheaded_idle]
of = "idle"
without = ["hat"]
```

```bash
.venv/bin/aigen workflow run --input hero.toml                          # writes all pictures
.venv/bin/aigen workflow run --input hero.toml --save idle=/tmp/idle.png  # shows one animation
.venv/bin/aigen workflow run --input hero.toml --save walk-source=/tmp/all.png  # what `frames` chooses from
.venv/bin/aigen workflow run --input hero.toml --save walk=/tmp/walk.apng  # plays it as long as the game does
.venv/bin/aigen workflow run --input hero.toml --save walk=/tmp/walk.gif   # share the timed loop
.venv/bin/aigen workflow run --input hero.toml --save overview=/tmp/all.png --save overview=/tmp/all.json
.venv/bin/aigen workflow run --input hero.toml --save walk-footing=/tmp/floor.png
.venv/bin/aigen workflow new --from hero.toml --output hero.json        # a workflow for the editor
```

`walk-source` is all that the sheet or the video of `walk` has, with the numbers to
choose from in `frames`. `overview` is **Compare animations** for the whole file. What has no floor
comes in `overview-middle` when the file has both. An animation with a `speed`
gets **Check footing** under its name with `-footing`.

All places are in pixels of the figure: `scale` brings each sheet to those,
so that its head is as large as on the other sheets. `size` makes the whole
figure larger or smaller, and no table has to change for it. A table has a line for
each picture that needs one, with the number that is in its file name.

| For the figure | |
| --- | --- |
| `output`, `filename` | Where the pictures go. `{animation}`, `{number}` and `{pivot}` (`bottom` or `center`) may come more than once in the name. |
| `size` | Of the finished pictures, 1 for the pixels of the tables. |
| `max_width`, `max_height` | A larger picture stops the export. |
| `colors`, `bits`, `sharpen` | One palette for all pictures, as in **Make palette**, and the sharpening of **Scale frames**. |
| `foot_rows`, `head_rows` | How many rows of the drawing count as the feet, and as the head: 14 and 40 for a drawing of a few hundred pixels, a few for a small sprite. |
| `fps` | Ticks per second of the game, 60 by default. |
| `[reference]` | `image` and `area`: a picture in the right colors. Every sheet comes `strength` closer to it. |
| `[parts.NAME]` | `image`, `area` (a box or an outline), `threshold` and `min_area` cut it out. `scale` brings it to the pixels of the figure. `origin` is the point on its picture that `at` counts from. Parts come over each other in the order of the file. |

| For an animation | |
| --- | --- |
| `sheet`, `columns`, `rows`, `threshold`, `min_area` | How **Split sprite sheet** cuts the poses. `min_area` also counts for a video. |
| `auto` | Instead of columns and rows, for a sheet with loose poses in rows of any length: `true` takes everything that stands apart, and `frames` chooses from that. |
| `areas` | Instead of columns and rows, for drawings that are not in a grid: a line per picture, a box or an outline. |
| `video` | Instead of a sheet: a video of the figure, which is cut out of every frame. `frames` chooses from its frames. |
| `background` | `transparent`, or `flat` for a sheet on one color, with `tolerance` and `enclosed` as in **Remove flat background**. `scene` is for anything else and cuts out as **Cut out frames** does, with `grow`. Also for `[reference]` and `[parts.NAME]`. |
| `frames`, `first` | Which cells or video frames to use, such as `2-4` or `9-48/4` for every fourth, and the number of the first picture. |
| `turns` | Lines `number angle`: turns the drawing counterclockwise around the middle of its cell or area. |
| `holds`, `speed` | The ticks that each picture stays, one number or one per picture, to play it. `speed` is how many finished pixels the game moves it per tick, to the right. |
| `scale`, `mirror` | How large the figure is drawn here, and whether it looks the other way. |
| `anchor` | What stays in the middle: the `feet`, the `head` for a walk whose poses were cut one by one, in the air the middle of the `cell`, or for a fall the middle of the `body`. These put every picture on the floor. `place` keeps the figure where it is in its cell or video, up and down as well, with the lowest pixel of all pictures on the floor: for a video loop. `middle` is for what has no floor: the middle of its cell or area, in both directions. |
| `offsets` | Lines `number x y`, or `1-4 x y` for several pictures: moves the figure to the right and down, to keep a head on its way when a foot goes out. Leave feet that stand still at zero, or they slide. |
| `pivots` | Lines `number x y` in finished pixels: the pivot comes so far right of the feet. For a wide pose that would not fit; the game adds it back. |
| `like`, `measure` | For a sheet in quite different colors: picture `measure` should look like the first one of that animation. |
| `recolor` | Pictures that get the colors of the first one, such as `16` or `30-32`: a video model makes the last ones paler. |
| `parts.NAME` | Lines `number x y [angle] [behind] [mirror] [at x y] [over ...]` as in **Overlay part**, from the middle of the feet and the lowest pixel, or from the `middle`. `offsets` do not change them. |

`[variants.NAME]` takes the pictures of an animation again: `of`, `frames`, and `without` some parts.

### Old sprite sheets

A sheet from an old game mostly has one background color and loose poses in
rows of any length. Let `auto` cut it, look up the numbers, and choose.

```toml
output = "../res/img/hero"
sharpen = 0                                 # it is small already
foot_rows = 3
head_rows = 9

[animations.walk]
sheet = "hero_sheet.png"
background = "flat"
auto = true
min_area = 12                               # specks and letters are smaller
frames = "67-83"
scale = 1
anchor = "head"
speed = 0.4
```

### From one drawing to an animation

A video model moves a single drawing, in two steps that
`assets/workflows/drawing-to-loop.json` does. The first video goes from the
drawing to the movement. One pose from the middle of the movement then becomes
both the first and the last image of a second video, so that video is a loop and
the figure stays in its place.

Your drawing shows the whole figure from the side that the game needs, on a
plain background, with room around it: a figure that walks out of the picture
is lost.

```bash
flow=(--input assets/workflows/drawing-to-loop.json --set "drawing.path=$PWD/hero_side.png")
.venv/bin/aigen workflow run "${flow[@]}" --set "video.prompt=He walks to the left." --save frames=/tmp/frames.png
# choose the pose with the widest stride, here number 36
.venv/bin/aigen workflow run "${flow[@]}" --set "video.prompt=He walks to the left." --set pose.frames=36 \
  --set "loop-1.prompt=He keeps walking in place, facing left." \
  --save loop-1=hero_walk.mp4 --save loop-frames-1=/tmp/loop.png
```

The prompt is one short movement, as in [AI prompting guidelines](AI-PROMPTING-GUIDELINES.md).
Keep the 8 steps: with 4, quick arms and legs become transparent. Look at the
frames before you go on. A model can invent something that was never there, and
one seed can walk well where another shuffles. Clothes that hide the legs give
no walk. Let a figure that you see from behind walk away from the viewer in the
first video; asked to walk in place, it turned round. It gets smaller, and
`canvas` makes the chosen pose large again. For standing still, the drawing
itself is the first and the last image.

Then the video is a source like any sheet:

```toml
[animations.walk]
video = "hero_walk.mp4"
frames = "1-32/2"                           # 16 of the 33 frames; the last one is the first again
min_area = 5000                             # drops what lies beside the figure
grow = -1                                   # leaves no white edge
scale = 0.22
anchor = "place"                            # it goes up and down as in the video
recolor = "16"                              # the model makes its last four frames paler
holds = "4 3 4 3 4 3 4 3 4 3 4 3 4 3 4 3"
speed = -0.89
```

`walk-footing` says how fast the game should move the figure. A run needs 25
frames. A standing pose and one in full stride are not equally high, so compare
the heads in `overview` when you choose `scale`.

Loading the model takes minutes and some 64 GB of RAM, a video of 33 frames
little more than one minute with 16 GB of video memory. Videos with the same
sampling, steps and precision share one load, also with other drawings and
prompts. So make all movements of a figure in one run, with a
[script](#write-a-workflow-as-a-script).

## Quick work from the command line

```bash
.venv/bin/aigen workflow nodes                          # every kind with its inputs and outputs
.venv/bin/aigen workflow nodes overlay-part fit-frames  # what they do, and their settings
.venv/bin/aigen workflow run --input walk.json --save scale=/tmp/walk.png
.venv/bin/aigen workflow run --input walk.json --set scale.factor=0.3 --save scale=/tmp/smaller.png
.venv/bin/aigen workflow run --input walk.json --save inspect=/tmp/report.png --save inspect=/tmp/report.json
```

`--save NODE[.OUTPUT]=PATH` runs what that result needs and writes it under
that name, over an earlier file. Frames go to a directory as `1.png`,
`2.png` and so on. With an image file name they come together in one
overview: on a plain color, enlarged when they are small, with their numbers.
A `.json` path takes the measurements, such as the report of **Inspect
frames**. `--set NODE.FIELD=VALUE` changes a setting for this run only. Paths
of `--save` are relative to the working directory.

## Write a workflow as a script

For many sheets, or placements that you calculate, a script is shorter than
the canvas. It makes the same documents, laid out for the editor.

```python
from aigen.workflow_script import Flow

flow = Flow("Walk and jump")
moves = {}
for move, factor in {"walk": 0.32, "jump": 0.37}.items():
    sheet = flow.add("image-source", path=f"/art/{move}.png")
    cells = flow.add("split-sprite-sheet", image=sheet, columns=4, rows=4, mode="components")
    moves[move] = flow.add("scale-frames", move, images=cells, factor=factor)
palette = flow.add("make-palette", images=list(moves.values()), bits=5)
done = {move: flow.add("apply-palette", images=frames, palette=palette) for move, frames in moves.items()}

flow.run(save={done["walk"]: "/tmp/walk.png", done["jump"]: "/tmp/jump.png"})
flow.save("moves.json")
```

`add(kind, id, ...)` returns the step. Values named after an input connect
steps, and a list connects several. The other values are settings. A node
with more outputs gives them by name: `sam["cutout"]`. One step can feed
several others, for two versions beside each other. `run` takes steps as
targets, or runs what `save` needs, or everything. Steps that did not change
come from the cache, also in the next run of the script.
