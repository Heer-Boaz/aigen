# Animation workflows

Open **Workflows → New workflow → Sprite animation** and press **F5**.
The included coin has twelve frames with deliberate shifts. Open **Results**
on **Split frames** to inspect the input motion, then on **Align and scale**
to see the corrected sequence. The last three nodes produce an annotated
overview, a clean transparent sheet and a comparison of every transition.
The examples run locally without model downloads.

## Try it with your own images

| Start from | Open this workflow | Change |
| --- | --- | --- |
| A sheet | [Sprite animation](../assets/workflows/animation-sheet.json) | Set the sheet path, columns, rows, FPS and target size. |
| Two versions | [Compare two animations](../assets/workflows/animation-compare.json) | Point each image at a sheet. The sample aligns the second copy of the same sheet. For a direct A/B check connect Candidate frames straight to Compare frames. |
| A folder | [Animation from individual frames](../assets/workflows/animation-directory.json) | Select your folder, file filter and column count. |

Use **Run to here** to inspect a stage in isolation. **Results → Export**
saves a sequence as a ZIP with numbered frames and `frames.json`. Export a
packed sheet or report as PNG. You can connect **Extract video frames** to
the same processing nodes. **Assemble video** uses frame timing and accepts
equal, even dimensions. Choose a background for transparent frames.

Run the same graphs from the project root. Choose a new output directory
for the last command to avoid replacing an existing file.

```bash
.venv/bin/aigen workflow new --template animation --output animation.json
.venv/bin/aigen workflow run --input animation.json
.venv/bin/aigen workflow run --input assets/workflows/animation-compare.json
.venv/bin/aigen workflow run --input assets/workflows/animation-directory.json \
  --input-dir assets/workflows/animation-input --target pack --output-dir out
```

Individual image paths resolve from the project root. Directory paths in a
document resolve from its own folder. The CLI overrides leave the graph intact.

## Choose the right frame geometry

**Images to frames** turns ordered image connections and whole directories
into one timed sequence. Each directory contributes its files in filename
order. Use **Input order** on incoming wires to change the order of groups.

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

**Fit frames** registers the sequence on a common canvas before resizing it
with one aspect-preserving scale. Shorter poses stay shorter. One zero axis
selects the size automatically. Set both to zero to align at natural scale.
Padding is measured in output pixels on all four sides.

| Anchor | Use it for |
| --- | --- |
| `canvas` | Preserve travel, jumps and intentionally empty space. |
| `center` | Center each frame's visible bounds. |
| `bottom` | Align the bottom of the visible bounds and center their width. |
| `base` | Align the bottom and center the span of the lowest `base_rows` source rows. Useful when a long overhang shifts the center of the whole pose. |

For the three visible anchors, `threshold` determines the bounds. Empty
frames keep their place. Use **nearest** for pixel art, **box** to average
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

**Compare frames** shows A and B side by side, with an optional 50% overlay or
heatmap. Compare adjacent frames, include the last-to-first transition with
`loop`, or compare every subsequent frame with the first. Connecting a
reference overrides pairing. Use one image for a fixed reference or a
sequence for corresponding frames. Matching pairs need identical dimensions.

The change count measures pixels whose largest absolute channel difference
exceeds `tolerance` on a 0–255 scale. The heatmap uses the same threshold.
MAE is the mean absolute error across all four premultiplied RGBA channels
on the full canvas, independent of tolerance. Hidden RGB under zero alpha
does not affect it. A large value can be intentional during a fast action.

Open **Results → Details** for the measurements. The node's `result.json`
contains them under `details.measured_outputs.image.report`. Frames are
numbered from 1. Coordinates start at 0 and the right and bottom bounds
are exclusive. Changing `tile_size` only changes the report layout.
