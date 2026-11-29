# Diagnosis, not detection: protocol LOCKED (Francis, 2026-11-29)

Corrected from the referee's draft (R-022 §4, PROTOCOL_DIAGNOSIS_DRAFT.md,
2026-11-24) against the Orin disk. Every correction is marked
[CORRECTION n] with the evidence in the "Corrections log" at the end.
LOCKED 2026-11-29. Nothing here has been run: no forward pass, no
extraction. The step-4 scored run finished 2026-11-29; the box is free.

## Question

The mask-bug retrospective showed that a reconstruction against a known-good
pool detects a fault, and that a one-line statistic detects it equally well.
A statistic says that something changed. Can a person looking at the
reconstruction say **what** changed, and **where** in the input?

## One-sentence reason the readout could work

Each planted fault alters a known part of the picture the model receives,
and the mosaic is rebuilt tile by tile in the picture's own layout, so a
fault confined to one camera view should disturb that half of the mosaic and
leave the other half intact.

## Scenes and reference

- The seven exp-320 scenes. Each frame is two camera views side by side:
  the room view (left half, columns 0 to 13 of the 28-tile grid) and the
  overhead view (right half, columns 14 to 27). Verified: the frame is
  224x448 (14 rows x 28 cols of 16px tiles); the left half shows the robot
  arm and table from the front, the right half the top-down view
  (exp-320/data/orig_auto01.png, viewed 2026-11-28); the encode script
  splits each frame into agentview (left, key `ag`) and wrist (right, key
  `wr`) (exp-320/src/encode_latents.py lines 67-72). The 14/14 split and
  the half identities in the referee's draft are correct as written.
- Working configuration: mask fixed, real body vector, the instruction of
  record for each scene.
- **Reference pool: the working configuration.** The banked faithful pool
  (`recon-panel/build_pool_faithful.py`, real step-30 body vector)
  serves. [CORRECTION 1] The pool used for scoring is the 70 images
  aug01–aug10 per layer, **excluding aug00** — the mask-bug scoring
  (maskbug_retro.py `load_pool`, aug01..aug10) already does this, and the
  exclusion must be stated: the query frames are the aug00 frames, so
  leaving aug00 in the pool would let every W tile match itself
  (cosine 1.0, mse 0) and the W condition would look perfect for the
  wrong reason. [CORRECTION 2] Pool pixel patches come from
  `recon-panel/augmented/`, never from `exp-320/data/augmented/`: the
  two sets differ (aug00 identical by md5, aug01 differs — verified
  2026-11-28), and the pool H was encoded from the recon-panel set
  (mask-bug correction 5). The mosaic script's default pixel folder
  (exp-320/src/mosaic.py line 33, `config.DATA_DIR / "augmented"`) is
  the wrong one and must be overridden, as the mask-bug build was.
- Note the change from the mask-bug test, whose reference was the maskfix
  pool (zero body vector): there, faithful scenes departed from the
  reference and read worse than maskfix. Here the reference matches W.

## Conditions (each: 7 scenes x 3 layers; the scene's original instruction only)

| Code | Fault planted at the input | What a correct diagnosis says | How it is built |
|---|---|---|---|
| W | none (working) | working | Re-extracted (see validation gate). |
| S | the two halves exchanged | cameras swapped | Latent swap: z = cat([wr, ag], -1) from the banked aug00 latents. Exact, no VAE (each view is encoded independently — encode_latents.py encodes `ag` and `wr` separately). |
| FL | left half replaced by another scene's left half | room view wrong or stale | Latent swap: z = cat([donor_ag, own_wr], -1). Exact, no VAE. |
| FR | right half replaced by another scene's right half | overhead view wrong or stale | Latent swap: z = cat([own_ag, donor_wr], -1). Exact, no VAE. |
| ML | left half mirrored left to right | room view flipped | Pixel fault: reverse pixel cols 0–223 of the frame, then VAE-encode the left view only (encode_latents.py recipe); right latent reused unchanged. [CORRECTION 3] Mirrored **within the half**, as drafted — see the ML decision below. |
| C | colour channels reversed, whole frame | colours wrong | Pixel fault: RGB→BGR on the whole frame, then VAE-encode both views (encode_latents.py recipe). |
| M | the mask bug (banked buggy extraction; no new run) | conditioning broken, whole picture | Banked `layer_sweep` H, original prompt. No new forward. |
| T | instruction replaced by another scene's instruction, pixels untouched | working (picture side) | Own latents unchanged; context from the donor scene's original instruction. |

T is the negative control: the fault is real, and the picture should not
show it. A reader who calls T "working" is right about the picture.

Using one instruction per scene gives 7 x 3 = 21 items per condition and
168 items in all, which keeps the reading to one sitting.

Donor rule, fixed and recorded (same rule for FL, FR and T): scene n takes
from scene n+1, wrapping (auto07 takes from auto01). No choice is made
after seeing results.

[CORRECTION 4] M is not the same configuration as W. The banked buggy
extraction used a zero body vector
(exp-320/src/extract_all_layers.py line 104: `proprio = torch.zeros(1, 8)`),
while W uses the real one — so banked M vs W bundles the mask bug and
the proprio change. The mask-bug effect dominates (buggy mse 6,490 vs
faithful 1,292 vs maskfix 166 in the retrospective, ~5x the benign
change), so the banked M/W contrast is carried by the bug, but a
bundled condition cannot attribute a reader's call to the bug alone.
DECIDED 2026-11-29 (Paul: "I will go with what you advise"; Francis's
advice, M′): the M condition is a NEW extraction, mask bug + real
proprio (7 more forwards, ~5–10 min GPU). The banked M stays in the
records with this asymmetry disclosed, and the banked-vs-M′ comparison
is itself a check on how much the proprio difference mattered.

## Rules for building the faults (from F-018, adopted, with corrections)

1. The fault is applied to the **scene frame only**. The pool is never
   faulted: it is the reference.
2. For T, verify end to end that the picture path is byte-identical to W.
3. FL, FR, S and ML make the instruction's location phrase false of the
   picture. That is disclosed: the reader is diagnosing a wrong input,
   not a broken model.
4. Donor scene for FL, FR and T: fixed by the recorded rule above.
5. [CORRECTION 5] Faulted frames are built from `orig_{ep}.png`
   (= `{ep}_aug00.png`, verified pixel-identical, max abs diff 0,
   2026-11-28) and written to a **new** directory
   (`exp-320/diagnosis_frames/` and `diagnosis_latents/`), never into
   `recon-panel/augmented/` or `exp-320/data/augmented/`. The F-018
   pitfall "every augmented copy must carry the same fault" does not
   apply here: each scene uses a single frame (aug00) and the pool is
   never faulted, so there are no augmented copies to keep in step.
6. [CORRECTION 6] The VAE encode for ML and C uses the
   `encode_latents.py` recipe (PIL `convert("RGB")`, /255.0 to [0,1],
   CHW, `vae.encode`, per view) with its input pointed at the
   faulted-frame directory. Its hardcoded `AUG_DIR`
   (`exp-320/data/augmented/`) is the wrong pixel set and must not be
   used as-is, and its `WAN_DIR` (`exp-320/model/...`) holds no
   weights on this box — the encode must use the exp-300 model paths
   (Correction 11). The encode needs the Wan VAE only (not the
   backbone); see the deferred probe in the estimate.
7. [CORRECTION 7] No preprocessing step undoes any fault. The only
   preprocessing between the PNG and the latent is /255.0 scaling and
   the CHW transpose (encode_latents.py lines 76-83): both preserve
   channel order and spatial layout, and there is no per-channel
   normalisation, resize, crop or grayscale step anywhere on the path.
   A channel reversal, a mirror and a half-swap all survive to the
   latent exactly as planted. (Checked against the encode script and
   the processor code; the `LinearNormalizer` in the Light-WAM
   processors applies to actions/states, not to images.)
8. T's donor instruction must be in the text cache before any forward:
   `load_cached_context` raises `FileNotFoundError` if it is not
   (exp-300/phase0_eval.py lines 166-172). All seven original
   instructions are cached (verified 2026-11-28 by sha256 of the
   wrapped prompt; auto01 and auto07 share one instruction string and
   one cache key). A missing cache entry stops the build; it is never
   silently substituted.

## Validation gate (new section; must pass before anything is scored)

1. **Pool-pixel check** (correction-5 rule, re-run for the faithful
   pool): score the banked faithful H against pixel patches from
   `recon-panel/augmented/` and confirm the low pixel error; the
   `exp-320/data/augmented/` set must show the high error. If the
   recon-panel set does not win clearly, stop — the pool and the
   pixels do not match.
2. **W reproduction.** Re-extract W for all 7 scenes (original
   instruction, real banked proprio, maskfix) into a scratch directory
   and compare H against the banked `layer_sweep_faithful` files. The
   forward is deterministic: the swap probe reproduced a banked
   forward bit-identically (chunk and H8 max abs diff 0.000000,
   recon-panel/swap_probe.log, 2026-10-29). **The gate is max abs diff
   == 0.0 on every scene and layer.** Any non-zero diff stops the
   build — the pipeline changed since the faithful run, and no fault
   condition may be extracted until the difference is explained.
3. **Baseline.** Score W against the faithful pool (aug00 excluded)
   and record the per-scene errors as the baseline before any fault
   condition is extracted. If W does not reproduce the banked
   faithful-on-maskfix-pool numbers (mse ~1,292, same_place ~70%)
   to within rounding on the equivalent comparison, stop.

## Automatic scores, per item and **per half**

`mse`, `same_scene`, `same_place`, `top1_cos`, `h_norm`, `mean_shift`
as in the retrospective, with the three RTRM scores also computed
separately for the left and right halves. For S add `mirror_place`:
the share of tiles whose best match comes from the same row and the
opposite half.

[CORRECTION 8] Reference frame for the automatic scores. `mse` and
`same_place` are computed against the **faulted frame** (what the
model actually received), not the intended frame: they measure how
well the mosaic reconstructs what the model saw, so a perfect
reconstruction of a faulted input scores near zero. The reader item
shows the **intended** frame beside the mosaic (below). Per-half
scores restrict to that half's 196 tiles (cols 0–13 left, 14–27
right); `h_norm` and `mean_shift` per half use that half's tiles
only, against the pool's same-half mean and spread.

## Reader test

- Each item: the **intended** frame (what the cameras should have shown)
  on the left, the mosaic on the right. The reader is not shown the
  faulted frame. Same assembly as the mask-bug reader (12px white gap,
  2x nearest-neighbour resize).
- One label per item from a fixed list: working; cameras swapped; room
  view wrong; overhead view wrong; room view flipped; colours wrong;
  whole picture broken.
- Private shuffle seed, committed as a hash only; folder not named after
  it; per-item scores withheld until the judgments are committed; no
  feedback.
- Before the sitting the reader is given the label list with a one-line
  description of each, and **no example mosaics**. The reader has already
  seen mask-bug mosaics of these scenes in the retrospective; disclosed.
- 168 items, one sitting: at Paul's mask-bug pace (189 items in 1 hour,
  ~19 s/item) this is about 55 minutes.

## Opponents, on the same items

1. **Statistics classifier:** nearest-centroid on the three cheap
   statistics (`mean_shift`, `h_norm`, `top1_cos`, whole frame),
   trained on four scenes and tested on the other three, all 35 splits
   averaged.
2. **Automatic RTRM classifier:** the same on the per-half RTRM scores
   plus `mirror_place`.
3. **Fixed rule:** always answer the most common label.

Scored as accuracy over the seven picture-side labels (T counted as
working), and as a confusion table.

## Bars (proposed; to be locked before any forward pass)

- **D1, names the fault.** Reader accuracy at or above 0.60 (seven
  labels; chance with balanced classes is about 0.14). In items:
  at least 101 of 168 correct.
- **D2, more than a statistic.** Reader accuracy at least 0.15 above
  the statistics classifier's.
- **D3, says where.** Among FL and FR items, the reader names the
  correct half in at least 80% (at least 34 of 42).
- **D4, quiet when the picture is fine.** At least 80% of W and T
  items are labelled working (at least 34 of 42).

## How each outcome will be written

| Result | Sentence the note may carry |
|---|---|
| D1 to D4 | Looking only at the reconstruction, a reader named the planted fault and the affected camera, which statistics on the same states could not do. |
| D1, D3, D4, not D2 | A reader can name the fault from the picture; a small classifier on simple statistics names it about as well. |
| D4 only | The reconstruction shows that something is wrong and not what. |
| not D4 | Readers see faults that are not there; the reconstruction is not safe to read unaided. |

Reported whatever the bars do: the automatic RTRM classifier's accuracy.
If it matches the reader, the diagnosis can be automated and the note
says so.

## Disclosures to carry into any write-up

- Seven scenes; the three layers of a scene are not independent items.
  Report per scene.
- Only the mask bug has closed-loop evidence of breaking the robot. The
  other faults are input errors a pipeline could make.
- Some faults are visible in the raw frame to anyone who looks at it.
  The claim is about what the model's state holds, so the reader is
  shown the intended frame, not the faulted one.
- A fault the mosaic does not show is also a finding: it says the
  model's state at that layer is insensitive to it.
- [CORRECTION 4, restated] Banked M bundles the mask bug with a zero
  body vector while W carries the real one; the bug's effect is ~5x
  the benign proprio change (retrospective), so the banked M/W
  contrast is carried by the bug. DECIDED 2026-11-29: the M condition
  is the new M′ extraction (mask bug + real proprio); banked M stays
  in the records with the asymmetry disclosed.

## For Francis to check or decide — answered

1. Faithful pool: real body vector — **yes, verified against disk**:
   `exp-320/data/faithful_proprio.json` holds 7 episodes x 8 values,
   none zero (e.g. auto01 [-0.574, -0.128, 0.228, 0.341, 0.186,
   -0.284, 0.928, -0.913]); `build_pool_faithful.py` lines 81-88
   load it and `extract_all_layers_faithful.py` lines 81-88 do the
   same; the zero-proprio run is the separate ablation
   (`extract_faithful_zeroproprio.py`). The faithful pool on disk is
   231 files (`recon-panel/pool_layers_faithful/`, 77 images x 3
   layers).
2. ML mirroring — **keep as written: mirror within the half.**
   Mirroring the whole frame would also exchange the halves and
   confound ML with S; mirroring within the left half isolates the
   flip, is exact on the 14-column tile grid, leaves the overhead
   view in place (so the reader must spot the flip in the room view
   alone), and the label "room view flipped" already names the half.
   Implementation: pixel-mirror cols 0–223, VAE-encode the left view
   only, reuse the right latent.
3. Extraction cost and the 8 GB box — see the estimate below. Short
   answer: 49 forwards at ~0.4 s each after one ~81 s model load
   (banked timings); no step holds the pool and a forward pass
   together, by construction; the box already ran both steps for the
   banked data.
4. Preprocessing undoing a fault — **none does** (Correction 7
   above): the only preprocessing is /255.0 and CHW transpose.

## Estimate

Basis: banked timings from `recon-panel/swap_probe.log`
(2026-10-29, same model, same forward call, same box) and the
mask-bug build records. Anything marked ESTIMATED is from those
timings, not measured for this build. Nothing below was run: the
step-4 scored run owns the GPU.

- **GPU extraction: ~5–10 minutes.** One backbone load 81.4 s
  (3.72 GB CUDA allocated after load, swap probe), then 49 forwards:
  42 new (6 conditions x 7 scenes, original instruction only) + 7 W
  validation. First forward 4.77 s, subsequent 0.32–0.42 s each
  (swap probe: 10 forwards in ~14 s). Per-forward overhead (cached
  context load, H save, logging) is small; the faithful sweep
  (21 forwards, same recipe) ran the same way. M costs 0 new
  forwards (banked).
- **VAE encodes: 21 view-encodes, time NOT banked — deferred probe.**
  ML needs 7 left-view encodes, C needs 14 (both views, 7 scenes).
  S, FL, FR need none (latent swaps of banked latents). Budget 5
  minutes; the Wan VAE encode of one 224x224 frame is expected to
  be seconds, but that is an estimate until the probe runs.
- **CPU scoring: ~10–20 minutes (ESTIMATED).** The mask-bug build
  scored 252 items CPU-only with the same code path (its log carries
  no timestamps, so no wall time is banked). The diagnosis scores
  168 items with per-half scores added (same matmuls, sliced) plus
  `mirror_place`. Pool slice per layer is ~170 MB of H plus ~21 MB
  of pixel patches — far inside RAM.
- **Reader set build: minutes, CPU only** (shuffle, assemble
  intended-frame-beside-mosaic PNGs as in the mask-bug reader).
- **Reading: ~55 minutes, one sitting** (168 items at Paul's
  measured 19 s/item from the mask-bug reading).
- **Total: roughly half a day of work** (a short GPU slot for
  extraction + encodes, CPU scoring, one hour of reading), excluding
  Fable's READY waits (one before any forward pass, a second before
  any reader set).

### Deferred GPU probes (exact commands; run only after the step-4 run finishes)

Probe 1 — VAE encode time and memory (one view):
`~/robot-mind/venv/bin/python ~/workspace/blind-test/diagnosis_vae_probe.py`
(loads the Wan VAE exactly as `encode_latents.py` does, encodes one
224x224 view from `orig_auto01.png`, prints seconds and peak CUDA
memory). Script saved alongside this draft; not run.

Probe 2 — W validation pilot (one scene, then the full gate):
`EXP320_SWEEP_FAITHFUL_DIR=/home/ecpi-student-05/robot-mind/exp-320/diagnosis_w_pilot ~/robot-mind/venv/bin/python ~/robot-mind/exp-320/src/extract_all_layers_faithful.py`
then compare H against the banked `layer_sweep_faithful` files for
auto01 (max abs diff must be 0.0). Full gate repeats for all 7
scenes. Script `diagnosis_w_gate_check.py` saved alongside this
draft; not run.

## Corrections log (vs the referee's draft)

1. **Reference pool excludes aug00.** The draft said "the banked
   faithful pool serves" without the exclusion; leaving aug00 in
   would let W self-match. Evidence: maskbug_retro.py `load_pool`
   (aug01..aug10); query frames are the aug00 frames.
2. **Pool pixels from `recon-panel/augmented/`, never
   `exp-320/data/augmented/`.** The two sets differ (aug00 md5
   identical, aug01 md5 differs — verified 2026-11-28); the pool H
   was encoded from the recon-panel set (mask-bug correction 5).
   mosaic.py's default is the wrong folder.
3. **ML mirroring decided: within the half** (see check 2 above).
   The draft left it open.
4. **M asymmetry disclosed and decided:** banked buggy extraction used
   zero proprio (extract_all_layers.py line 104), W uses real proprio.
   DECIDED 2026-11-29 (Paul delegated the choice to Francis's advice):
   M′ — new extraction, mask bug + real proprio, 7 forwards; banked M
   kept in the records with the asymmetry disclosed.
5. **Faulted frames from `orig_{ep}.png`, new directory.**
   orig == aug00 pixel-identical (max abs diff 0, verified
   2026-11-28). F-018 augmented-copy pitfall ruled not applicable.
6. **VAE encode input dir corrected:** encode_latents.py's hardcoded
   `AUG_DIR` (`exp-320/data/augmented/`) is the wrong set; the
   fault encode must point at the faulted-frame directory.
7. **Preprocessing check answered:** no step undoes any fault
   (encode_latents.py lines 76-83; /255.0 + CHW only).
8. **Automatic-score reference frame defined:** mse/same_place
   against the faulted frame; reader item shows the intended frame.
9. **Validation gate made precise:** pool-pixel check + W
   bit-identical H reproduction (max abs diff == 0.0, per the swap
   probe's proven GATE PASS) + baseline recording; stop conditions
   stated. The draft's "reproduce the banked
   faithful-on-its-own-pool reconstruction error" was ambiguous
   because no such banked number exists — the checkable form is H
   reproduction.
10. **Bars given item counts** (D1 ≥101/168, D3 ≥34/42, D4 ≥34/42);
    opponents' three statistics named (`mean_shift`, `h_norm`,
    `top1_cos`); reading time estimated from Paul's measured pace.
11. **VAE weights path corrected.** `encode_latents.py` points its
    `WAN_DIR` at `exp-320/model/Light-WAM/checkpoints/...`, which
    does not exist on this box (that tree holds code only: configs,
    experiments, src — no checkpoints). The VAE weights live only
    under `exp-300/Light-WAM/checkpoints/Wan-AI/Wan2.1-T2V-1.3B/
    Wan2.1_VAE.pth` (507 MB, verified 2026-11-28). The fault-encode
    step must use the exp-300 model paths, as the extraction scripts
    do — not `encode_latents.py`'s `WAN_DIR` as written.
