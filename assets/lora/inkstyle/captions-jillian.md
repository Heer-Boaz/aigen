# Ink-style corpus — the Jillian portion

The 12 Jillian images for the ink-style LoRA, with their captions written out
per image. This is the part of `CORPUS_SPEC.md` step 3 that does not wait on
`incoming/`: the source drawings are already on disk in
`assets/lora/JSEED/dataset-v15/`.

Captions follow the spec's inversion — **the character and the clothing are
named, the style never is.** `dataset-v15` did the opposite, which is why its
trigger absorbed Jillian's identity.

This file is the source for the eventual `metadata.jsonl`. The trigger word
`INKSTYLE.` is a placeholder until the full corpus is assembled; changing it
means one substitution here.

## Selection

18 of the 22 watercolour masters are distinct drawings; four are background
recolours of poses already in the set and are excluded on sight. Of those 18,
these 12 are in, ranked. **Trimming below 12 means cutting from the bottom** —
the order drops portraits first, since a head-and-shoulders crop carries the
least proportion information and the most identity.

| # | file | view | expression |
| --- | --- | --- | --- |
| 1 | `front-full.png` | full-body front — the authority image | neutral |
| 2 | `side-full.png` | full-body left-facing side | neutral |
| 3 | `back-full.png` | full-body rear | — |
| 4 | `determined_nearly_fullbody.png` | full-body walking | determined |
| 5 | `upset_fullbody_wide.png` | seated on the ground, legs extended | tense, sweating |
| 6 | `three-quarter-upperbody.png` | left-facing three-quarter upper-body | neutral |
| 7 | `warm_smile_nearly_fullbody.png` | knee-up, hand on hip | warm smile |
| 8 | `determined_fullbody_wide.png` | full-body standing, small in a wide frame | determined |
| 9 | `front-upperbody.png` | front upper-body | neutral |
| 10 | `upset_waistup_wide.png` | waist-up, at the left of the frame | upset, tears |
| 11 | `portrait-lookleft.png` | portrait looking left | neutral |
| 12 | `warm_smile_portrait.png` | portrait | warm smile |

Nine distinct framings across the twelve; expressions run 6 neutral, 2
determined, 2 upset, 2 warm smile. `upset_fullbody_wide` is the only non-
standing pose in the whole master set, which is why it ranks high despite the
awkward crop.

### The six distinct drawings left out, and why

| file | why |
| --- | --- |
| `side-upperbody.png` | same angle as `side-full` at a closer crop; `three-quarter-upperbody` already covers the near-profile upper body |
| `determined_portrait.png` | third portrait; portraits are the least informative framing here |
| `determined_waistup_wide.png` | `upset_waistup_wide` already covers waist-up-at-the-left-of-frame |
| `upset_nearly_fullbody.png` | same framing as `determined_nearly_fullbody` |
| `upset_portrait.png` | fourth portrait |
| `warm_smile_waistup_wide.png` | near-duplicate of `warm_smile_nearly_fullbody` — same hand-on-hip pose, same smile, near-identical crop |

### The four excluded outright

`three-quarter-upperbody-blue`, `warm_smile_portrait-blue`,
`warm_smile_portrait-pink` and `warm_smile_nearly_fullbody-pink` are background
recolours of drawings already in the set. Count drawings, not files.

## The wardrobe clause

Every caption names what is **visible in that frame**, and nothing else. The
full clause, for a full-body view:

> A young woman with short brown hair and blue eyes, in a white collared shirt
> tucked in with a blue ribbon bow, an open brown leather jacket, brown leather
> gloves, a brown leather skirt, blue knee-high socks and brown knee-high
> boots.

**The wording is not invented here.** It is the working formula from the
checkpoint-3000 audit in `assets/lora/JSEED/TRAINING_HANDOFF.md`, recorded
there as the example that "doet alles tegelijk goed (outfit, stijl, scène)" on
this same base model:

> short brown hair, blue eyes, white collared shirt tucked in, blue ribbon bow,
> open brown leather jacket, brown leather skirt, brown leather gloves, blue
> thighhighs, kneehigh brown boots

Two other descriptions of the same outfit exist and agree with it —
`docs/pixai.md` ("blue thigh-high stockings, brown leather boots with buckle
straps") and the `--identity-prompt` example at `README.md:456`. Where a
synonym would have done, the already-tested term wins: there is no reason to
spend a training run finding out whether "bow tie" behaves like "ribbon bow".

**One term departs from all three sources.** They say *thighhighs*; this file
says **knee-high socks**, on Boaz's word that that is the design. Recorded so
nobody re-derives it: measured down one leg of `front-full.png`, the skirt hem
is at y=696, bare thigh runs to y=749, the blue runs from there to the boot top
at y=910, and the knee is at roughly y=865. The blue therefore covers the knee
and about 115 px of thigh above it, with only ~53 px of thigh bare. The boots
hide everything below the knee, so the drawing shows how high the legwear
reaches but not how long the garment is — that is a design fact, not a
measurable one. **If the design is thigh-highs after all, this is a one-word
change in twelve captions.**

Two further details were checked at zoom on `front-full.png` because they are
easy to get wrong from a contact sheet, and both match the audit formula: the
**gloves** are leather with a buckled cuff, not bare hands, and the **skirt**
is leather with front slits, matching the jacket — not a pleated fabric skirt.

Naming a garment that is outside the crop would teach the token against images
that do not show it, so the clause is trimmed per image. Two trims were checked
at zoom rather than guessed: `front-upperbody.png` is cropped just above the
hands, so it names no gloves — only the waistband of the skirt reaches the
frame; and `back-full.png` shows neither the shirt nor the bow, but does show
the gloves' buckled cuffs.

**The backgrounds were measured, not assumed.** The modal border colour of all
twelve is (252, 252, 252) with no hue — plain white is accurate everywhere, so
every caption ends the same way. A corner sample alone would have misread two
of them: `portrait-lookleft` has hair running off the frame edge, and
`determined_nearly_fullbody` has a soft neutral vignette in the corners. Both
are the figure or its shadow, not a tinted ground.

## The captions

### 1. `front-full.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow, an open brown leather jacket,
brown leather gloves, a brown leather skirt, blue knee-high socks and brown
knee-high boots. Full-body front view with a neutral expression. Plain white
background.
```

### 2. `side-full.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow, an open brown leather jacket,
brown leather gloves, a brown leather skirt, blue knee-high socks and brown
knee-high boots. Full-body left-facing side view with a neutral expression.
Plain white background.
```

### 3. `back-full.png`

```
INKSTYLE. A young woman with short brown hair, in a brown leather jacket,
brown leather gloves, a brown leather skirt, blue knee-high socks and brown
knee-high boots. Full-body rear view. Plain white background.
```

### 4. `determined_nearly_fullbody.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow, an open brown leather jacket,
brown leather gloves, a brown leather skirt, blue knee-high socks and brown
knee-high boots. Full-body walking view with a determined expression. Plain
white background.
```

### 5. `upset_fullbody_wide.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow, an open brown leather jacket,
brown leather gloves, a brown leather skirt, blue knee-high socks and brown
knee-high boots. Seated full-body view on the ground with her legs extended,
leaning back on one arm, tense and sweating. Plain white background.
```

### 6. `three-quarter-upperbody.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow, an open brown leather jacket,
brown leather gloves and a brown leather skirt. Left-facing three-quarter
upper-body view with a neutral expression. Plain white background.
```

### 7. `warm_smile_nearly_fullbody.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow, an open brown leather jacket,
brown leather gloves, a brown leather skirt and blue knee-high socks. Knee-up
view with one hand on her hip and a warm smile. Plain white background.
```

### 8. `determined_fullbody_wide.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow, an open brown leather jacket,
brown leather gloves, a brown leather skirt, blue knee-high socks and brown
knee-high boots. Full-body standing view with a determined expression, small
in a wide frame with empty space around her. Plain white background.
```

### 9. `front-upperbody.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow, an open brown leather jacket
and a brown leather skirt. Front upper-body view with a neutral expression.
Plain white background.
```

### 10. `upset_waistup_wide.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow, an open brown leather jacket
and a brown leather skirt. Waist-up view, visibly upset with tears, positioned
at the left of the frame with empty space to the right. Plain white
background.
```

### 11. `portrait-lookleft.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow and an open brown leather
jacket. Tightly cropped upper-body portrait looking to the left with a neutral
expression. Plain white background.
```

### 12. `warm_smile_portrait.png`

```
INKSTYLE. A young woman with short brown hair and blue eyes, in a white
collared shirt tucked in with a blue ribbon bow and an open brown leather
jacket. Portrait with a warm smile. Plain white background.
```

## What this does not settle

- **Twelve is the spec's ceiling, not a measurement.** At 12 of a 60–70 image
  corpus Jillian is ~20% of it, and she is also the largest leak risk. The
  ranking above exists so that dropping to 8 or 10 is a decision, not a
  rewrite.
- **Her head count is the one measured number (6.2).** The other characters
  still need measuring once they are on disk — see the proportions section of
  `CORPUS_SPEC.md`, and record chin depth as a fraction of figure height rather
  than as a head count.
- **The source files are the `dataset-v15` copies**, which are already at
  training resolution (832×1248, 880×1184, 1248×832). Whether the final corpus
  trains at those sizes or re-derives from `masters/` is open.
- **Pose is nearly constant across half of these twelve.** Six are neutral, and
  five of those six differ only by camera angle — standing straight, arms down.
  The masters contain no further Jillian poses, so this cannot be fixed by
  reshuffling the selection. It is instead a constraint on the batch still to
  be generated: **the PixAI characters have to carry the pose variation**, or
  "standing straight, arms down" gets absorbed by the trigger the same way an
  outfit would.
- **One question for Boaz, not answered here.** The reject rule in
  `CORPUS_SPEC.md` is "brown leather jacket + blue bow + brown skirt + blue
  socks". The gloves are not in it, so as written the rule would pass an
  impostor wearing Jillian's distinctive buckled leather gloves. Whether to add
  them to the acceptance criterion is his call — this file does not change it.
