# Model assets and model swaps

What the two pinned ONNX files are, where they come from, and what a swap can silently change.

Deep dive split out of [README.md](../README.md), which keeps the short version.
Related: [configuration.md](configuration.md) (`detector.input_w/h`, `paths.*`), [limitations.md](limitations.md) (the pinned export's defect)

---

## Assets you must supply (not in this repository)

`build/models/` and `build/data/` are **gitignored** — a fresh clone compiles but has
nothing to load, so `main` prints `Loaded 0 person(s)`. Place the assets yourself:

```
build/
├── models/
│   ├── yunet_120x160.onnx            # detector
│   └── edgeface_xs_gamma_06.onnx     # embedder (default)
└── data/
    ├── <person_name>/*.jpg       # one folder per person, their photos
    └── ...
```

Both of those files are fetched automatically, pinned and checksum-verified:

```sh
./scripts/get_models.sh                    # → the detector AND the default embedder
./scripts/get_models.sh --check            # verify the digests on disk; no network, exit 1 on trouble
./scripts/get_models.sh --with-yunet-320   # + the 320x320 per-level export (see "Swapping models")
```

MobileFaceNet (`mobilefacenet.onnx`) is **not** fetched: its redistribution terms were never
established. It is still the fixed reference model of the augmentation harness
(`--reference=`), so drop it in by hand when you want the ratio column.

A model path that points at nothing, at an empty file (what a failed `curl -o` leaves behind),
or at a Git LFS pointer is reported by the knob that names it — `Invalid config:
paths.detector_model: model file … is a Git LFS pointer (131 bytes), not weights` — instead of
surfacing as an ONNX importer stack.

**Detector** — YuNet, 160×120 input. Upstream restructured `ShiqiYu/libfacedetection.train`
and deleted the old `tasks/task1/onnx/` path, so a branch-name URL 404s; the file is pinned
to the commit that shipped it:

```
https://raw.githubusercontent.com/ShiqiYu/libfacedetection.train/1688402dbd9b9fc4a3a6793810f558b7407ff384/tasks/task1/onnx/yunet_120x160.onnx
sha256 50ef07f702a31741ca46a4c0d947773b64143b9362780237bf0d427d6c79bab7   345478 bytes
```

**Embedder (default)** — EdgeFace-XS at γ = 0.6: 112×112 input, **512-d** output, the ArcFace
contract (mean 127.5 / std 127.5, i.e. the built-in `arcface()` preset — no knob changes needed).
Pinned to the public release asset:

```
https://github.com/yakhyo/edgeface-onnx/releases/download/weights/edgeface_xs_gamma_06.onnx
sha256 9206e2eb13a2761d7b5b76e13016d4b9acd3fa3535a9a09939f3adacd139a5ff   7277264 bytes
```

License, stated plainly rather than assumed: the repository that **hosts this file**
(`yakhyo/edgeface-onnx`) carries an MIT license (`LICENSE`, 1080 B, verified). The repository that
holds the **training code** (`yakhyo/edgeface`) has no license file, and the EdgeFace paper's model
card attaches CC BY-NC-SA 4.0 to the weights, which the release page for this file does not repeat.
Those three have not been reconciled for this specific export by anyone; if you ship commercially,
resolve it with the author first. What is also not documented anywhere for this file: the training
set, so "unseen subject" stays the paper's claim (its headline number is LFW-AC 99.39%, a
*verification* benchmark). What this repository does measure, on LFW, through its own production
path, so the comparison is not folklore:

| LFW run | EdgeFace-XS (default) | MobileFaceNet (the pre-v1.6 default) |
|---|---|---|
| official pair protocol, 6000 pairs / 10 folds - EER (1:1) | **2.63%** @ t 0.209 | 2.53% @ t 0.156 |
| same run - AUC / best fold-mean accuracy | 0.9877 / **98.37%** @ t 0.30 | 0.9886 / 98.33% @ t 0.25 |
| held-out 1:N, gallery of 600 people, at `recognize.thresh: 0.45` | **0.92%** false accepts, 3.3% false rejects | 1.83% / 3.2% |

Same identities, same held-out probes, OpenCV 5.1.0; the commands are in
[evaluation.md](evaluation.md). Two cautions when reading this table: the pair protocol answers
*verification* (1:1) and is the row comparable with published accuracies, while the row that
describes what this project ships is the 1:N one; and neither row says anything about the other
dataset family - LFW is near-frontal webcam-quality portraiture, and a corpus of harder public-domain
portraits ranks these two models differently in the mean.

opencv_zoo's exports (`2023mar`, and `2026may` — the same weights re-exported with dynamic
input dims, for OpenCV 5's ONNX Runtime engine) work as alternate detectors but are **not drop-in
defaults** — they are 320×320 with a per-level head, so they need the config keys listed under
"Swapping models"; `--with-yunet-320` fetches the first one, pinned and checksummed. A
community re-export of the 120×160 shape is a different matter: at least one fails to parse in
OpenCV 4.13's ONNX importer, so do not swap it in for the default.

Its contract, as consumed by `PriorBox::decode`:

| tensor | shape | notes |
|---|---|---|
| `input` | 1×120×160×3 | BGR, no mean subtraction, scale 1.0 |
| `loc`   | 1076×14 | 4 box deltas + **10 landmark values**, order `[right_eye, left_eye, nose, mouth_left, mouth_right]` |
| `conf`  | 1076×2  | background / face |
| `iou`   | 1076×1  | objectness |

Final score is `sqrt(conf_score · iou)`. Landmarks are **person-side** named
(`right_eye` is the person's right eye, i.e. on the left of the image).

**Embedder** — MobileFaceNet, 112×112 input, **512-d** output:
`input` 1×3×112×112, RGB order, normalized as `(x/255 − 0.5) / 0.5`, output `1×512`.
This repository does not redistribute the weights; supply any MobileFaceNet ONNX
matching that contract. It must be a model trained with **ArcFace-style 5-point
alignment** — the aligner here targets the standard ArcFace 112×112 reference template,
so a differently-aligned model will silently degrade.

---

### Swapping models

Configuration covers the **shape** axis completely; it cannot cover the **graph contract**
axis. Measured behaviour:

Works by editing the yml only:

- **any input size** for a YuNet-160×120-style graph — verified at 320×320, 224×224 and
  128×96. The graph is shape-dynamic, and the prior grid (strides 8/16/32/64 over
  floor-halved feature maps) equals the graph's own anchor count at every size. Set
  `detector.input_w/h`, and `display.rfactor` so the canvas stays a sane size.
- **the tensor names** of a fused head — `detector.out_loc` / `out_conf` / `out_iou`.
- **the other YuNet head layout** — `face_detection_yunet_2023mar.onnx` (320×320, outputs split
  per level as `cls_8 … kps_32`) is decoded too: the head type is inferred from the model's own
  layer names, so the only keys to change are `paths.detector_model`, `detector.input_w/h` (a
  multiple of the largest stride, 32) and `display.rfactor` (3 gives a 960×960 canvas). No key
  says which head it is — an unrecognized head is an error listing the names the model exposes.
  Fetch it with `./scripts/get_models.sh --with-yunet-320`. Because the strides come from the
  model rather than a hardcoded grid, other per-level exports run unchanged: zoo's newer
  `face_detection_yunet_2026may.onnx` was tried with no code or config change beyond the model
  path, and detects and self-matches (1.000) at both 320×320 and 160×160 — it is not fetched by
  the script and has not been put through the numbers below. OpenCV 4's DNN is shape-agnostic,
  so either of those runs at **any** input size divisible by 32 (`detector.input_w/h`); the model
  was trained at 320×320, so quality away from that size is unmeasured, not guaranteed.
- **any ArcFace-convention embedder, at its native shape** — `paths.embedder_model` plus
  `embedder.input_w/h`. The aligned crop is warped to exactly that size, so the model must
  have been trained on that crop. Feature length is irrelevant (fusion and cosine are
  dimension-agnostic): verified by dropping in opencv_zoo SFace, whose output is 128-d
  instead of 512-d — self-match still 2/2.

Two head layouts are understood: **fused** (one `loc` of 14 floats per anchor — 4 box + 5 × 2
landmarks — plus `conf` (2 per anchor) and `iou` (1 per anchor), 4 levels at strides
8/16/32/64) and **per-level** (`cls_{s}/obj_{s}/bbox_{s}/kps_{s}`, one anchor per cell, strides
taken from the names). Anything else is an error at startup.

Don't expect a free accuracy win from the bigger export — measured on the same scene, with the
face placed at equal size **in detector space** (not equal size in the scene):

| face size in detector pixels | pinned YuNet 120×160 (fused) | zoo 2023mar 320×320 (per-level) |
|---|---|---|
| ~76 px | — | detected, score 0.84 |
| ~38 px | detected, score 0.51 | not detected |
| ~19 px | score 0.20 | not detected |

The per-level export's advantage is that a 320×320 input gives a 4:3 scene ~2.7× more detector
pixels per face, so on the *same* scene it detects faces the small export misses; at equal
detector pixels this export is the weaker one below ~50 px. On the augmentation harness (26
samples, seed `12345`) the two are a wash: within 0.902 / between −0.039 / margin 0.941 for
fused@160×120 vs 0.901 / −0.034 / 0.935 for per-level@320×320, zero detection misses either way.

What stays fixed regardless of head:

- **the detector's normalization is fixed**: scale 1.0, no mean, BGR — every YuNet export in
  this family takes raw pixels. The embedder's is **configurable**, because that is exactly the
  knob a swap needs; see [Swapping the embedder](#swapping-the-embedder) below.
- **alignment is the ArcFace 5-point template** with a square ROI of 3.2 × eye distance. An
  embedder trained on a different crop (MTCNN/RetinaFace) runs without any error and scores
  badly — the one failure mode that stays silent, so check your scores after a swap.
- **a face at the frame edge keeps its geometry.** The similarity transform comes from the
  landmarks, so clipping the ROI never changes the warp — the only question is what to put
  where the window sticks out of the frame. `align.border` chooses that fill; measured over
  312 edge-clipped cases (mean cosine to the unclipped reference embedding):
  `constant` 0.507, `reflect` 0.509, `replicate` 0.489 — copying the edge pixels inward is
  measurably *worse* than black, so the default stayed black. The other idea worth closing:
  a second embedding from a horizontally mirrored crop ("TTA") scored +0.006 mean cosine and
  rescued 1 case in 312 — implemented, measured, removed. Mirroring moves the hole instead of
  filling it; the model+aligner are already mirror-invariant at 0.97/0.98 cosine.

Both decoders check their layout contract instead of trusting it: when the tensors do not match
the grid implied by `detector.input_w/h` they stop and name the sizes, which turns a wrong
model/shape pair into a message rather than an out-of-bounds read.

### Swapping the embedder

Four knobs describe the crop the model wants, and all of them are model contract rather than taste:
`embedder.input_w`/`input_h` (the aligned crop is warped to exactly this size) and
`embedder.mean_r/g/b` + `embedder.std_r/g/b` + `embedder.swap_rb` — the per-channel affine
`y[c] = (p[c] − mean_c) / std_c` over 0–255 aligned-face pixels. Feature dimension needs no knob
— it is read from the output tensor.

| export | input | `embedder.mean_*` (r,g,b) | `embedder.std_*` (r,g,b) |
|---|---|---|---|
| MobileFaceNet and EdgeFace-XS (the default since v1.6.0), ArcFace/InsightFace family | 112×112 RGB | `127.5` ×3 | `127.5` ×3 |
| `opencv_zoo` SFace `face_recognition_sface_2021dec.onnx` (128-d) | 112×112 RGB | `0` ×3 | `1` ×3 |
| (p−127.5)/128-style exports | 112×112 RGB | `127.5` ×3 | `128` ×3 |
| ImageNet-normalised exports — torchvision `Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])` | as the export states | `123.675, 116.28, 103.53` | `58.395, 57.12, 57.375` |

The default row is corroborated by an implementation written independently of this one: the Python
`uniface` toolkit (4.4.0) loads **the same** `edgeface_xs_gamma_06.onnx` with
`PreprocessConfig(input_mean=127.5, input_std=127.5, input_size=(112, 112))` and `swap_rb=True`
(`uniface/recognition/edgeface.py`, `uniface/recognition/base.py`). Its scalar branch is
`cv2.dnn.blobFromImage(scalefactor=1.0/127.5, mean=127.5, swapRB=True)`, i.e. `(p−127.5)/127.5` on RGB
as well — over all 256 u8 values that agrees with `y = (p − mean)·(1/std)` to **1 ulp** (max abs
5.96e-8) — and its `reference_alignment` is the same ArcFace 5-point template (its mouth corner is
`70.7299, 92.2041` where this repo has `92.5066`: the two circulating variants of `arcface_src`, 0.3 px
apart in one of five points, well below the 3–5 px fit residual). A score difference between the two
runtimes is therefore the inference engine, not the input contract.

**How to read any model card into these numbers.** They *are* the card's numbers — mean and std,
per channel — so `transforms.Normalize(mean, std)` transcribes with no arithmetic. Two rules close
the gaps:

- **Units are 0–255**, because this pipeline always feeds `u8` pixels. A card writing
  `[0.485, 0.456, 0.406]` is writing 0–1 units and means `×255`. Copying it un-multiplied is the
  single most likely mistake in this knob family (it squashes every pixel onto one number), so
  `validate_config` refuses it: `mean_*` all inside 0..1 with `std_*` below 8 is a hard stop naming
  the rule. `NetPreprocess::imagenet()` is the multiplied-out triple, as a code constant tests
  assert against, so no table value has to be retyped.
- **Channel order is the model's view.** With the default `swap_rb=1` the blob handed to the network
  is RGB, so `_r/_g/_b` line up with the card's first/second/third number. Set `swap_rb=0` and
  reverse the triples; `tests/preprocess.cpp` asserts both directions and that `swap_rb` really
  moves pixels instead of just relabelling them.

Per-channel mean/std is expressible now. It used to be the honest limit of the
`embedder.range_min`/`range_max` pair, which pinned `p=0 → lo` and `p=255 → hi` and could therefore
carry only one affine for all three channels. The two coordinate systems cover the same family —
`mean = −255·lo/(hi−lo)`, `std = 255/(hi−lo)` — and the rewrite is measured, not asserted: the same
affine expressed both ways on one export gives augmentation margin **+0.612218** either way.
Interval shorthand (`[0,1]`, `[-1,1]`, …) keeps its meaning below: pixel 0 → lo, pixel 255 → hi.

the SFace row is **measured, not quoted from its model card**, and it is the reason this is a
knob at all. The file is `face_recognition_sface_2021dec.onnx` from `opencv_zoo`, 38,696,353 B,
sha256
`0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` — fetched from the zoo's
`github.com/<repo>/raw/<commit>/…` path (`raw.githubusercontent.com` serves the 131-byte
Git-LFS pointer instead). Not shipped by this repository. Same three enrollment photos,
same aligned crops, only the preprocessing contract changed — cross-person cosine
(alice↔bob / alice↔BruceLi / bob↔BruceLi). These five rows were measured through the old
`range_min`/`range_max` pair; the coordinates below are the same affine maps rewritten, which is
what the equivalence test pins:

| contract (mean / std) | cross-person cosine | self-match | verdict |
|---|---|---|---|
| `[0,1]` → `mean 0, std 255` | +0.909 / +0.759 / +0.876 | 1.000000 | every stranger is above `recognize.thresh: 0.45` |
| `[-1,1]` → `mean 127.5, std 127.5` (the old hard-coded value) | +0.903 / +0.867 / +0.933 | 1.000000 | same |
| `[0,2]` → `mean 0, std 127.5` | +0.804 / +0.725 / +0.763 | 1.000000 | same |
| `[-127.5,127.5]` → `mean 127.5, std 1` | +0.783 / +0.693 / +0.611 | 1.000000 | same |
| `[0,255]` → `mean 0, std 1` | +0.010 / +0.048 / +0.051 | 1.000000 | a working embedder (the default MobileFaceNet scores −0.029 / −0.026 / −0.040 on the same three pairs) |

Two things to take from that table. First, **self-match is `1.000000` in every row** — there is
no self-test that catches a wrong convention, which is why the value lives in the config and in
`tests/preprocess.cpp` instead of in someone's memory. Second, the published SFace usage
(`blobFromImage(face, 1/255, …)`) is *not* what this export wants: its graph begins with
`_minusscalar0` / `scalar_op*` nodes, so it normalises internally and wants raw 0–255 pixels.

How far the wrong conventions distort the space, measured directly (cosine between one aligned
face and a **flat grey 112×112 patch** — a pair that should be about as far apart as two images
can be): `[0,1]` **+0.613**, `[-1,1]` **+0.705**, `[0,255]` **+0.310**. Under the two wrong ones
the embedding of a face is closer to the embedding of nothing than a working embedder allows.

The second line of defence, added with this change: the preprocessing knobs (mean/std/swap_rb,
plus `align.border`, the detector input size and `display.rfactor`) are part of the enrollment-index
digest, so changing one rebuilds the index. Without that, an index built under one convention
would be queried under another — the same silent-corruption failure, one layer down.

**What per-channel normalisation bought, measured** (the augmentation generator the README numbers
come from: fused YuNet 160×120, three identities, 12 warps + original each, seed 12345, OpenCV
5.1.0). A `mobilenetv2.onnx` export that was trained with ImageNet normalisation, three ways:

| contract | within | between | margin |
|---|---|---|---|
| the default ArcFace contract | +0.6311 | +0.0616 | **+0.5695** |
| a single scalar fitted to that triple's mean/std | +0.6361 | +0.0239 | **+0.6122** |
| the true per-channel ImageNet triple | +0.6346 | +0.0240 | **+0.6106** |

Feeding the real contract is worth **+0.041** over feeding the wrong one, and it is what the model
was trained with — but on this export it is *not* worth more than a well-fit scalar. MobileFaceNet
on the same generator and same generator settings scores **+0.7715** (3-identity corpus; the default
EdgeFace-XS scores **+0.7136** = 0.925× of it): the remaining gap is the embedder, not the
preprocessing. Do not expect per-channel mean/std to rescue
a weak model. Absolute margins do not travel between corpora — on a harder Commons-portrait corpus
(23 identities / 66 photos) the same MobileFaceNet scores **+0.3363** and EdgeFace-XS **+0.2835**
(0.843×) — so the harness prints a
reference margin measured in the same run on the same identities and the same warp draw
(`--reference=`, default MobileFaceNet); read the ratio, not the absolute. Those ratios do travel:
`edgeface_xs` 0.86× → 0.84× and a non-FR backbone 0.76× → 0.75× across the two corpora, while the
absolutes moved by 2.5×.

That harness answers "is this embedder's feature space separable at all" — a 1:1 statement. It
cannot rank embedders for `identify`, which is 1:N, and it is not where the model ordering
belongs: at a fixed 0.45 the default MobileFaceNet looks best on our corpus, while at a matched
false-accept budget two other exports beat it — because the threshold that zeroes the impostor
tail sits at 0.15 for one export and 0.40 for another. Model ranking is therefore `evaluate`'s
job: read its **AUC** and **matched-FAR** rows, and treat any embedder swap as incomplete until
`recognize.thresh` has been re-derived from the new export's impostor tail. Method, the measured
table and what is signal at that sample size:
[evaluation.md → Comparing embedders](evaluation.md#comparing-embedders-matched-far-not-a-fixed-threshold).

---

### Which OpenCV version

Built and run against **OpenCV 4.13.0 and 5.1.0** on one machine: same source, both pass
`make && ctest` (7 targets), both recognize both detector heads, both self-match `1.0000` on the
docs' photos, `--dump-config` byte-identical on either. There is no version knob and no
`CV_VERSION_MAJOR` branch — the places that differ are handled once, where they touch:

- **How the detector head is recognized.** The head is picked by matching the model's *tensor* names
  (`loc`/`conf`/`iou`, or `cls_8 … kps_32`). Which list holds those tensor names is engine-specific:
  under 4.13 they appear in `Net::getLayerNames()` *and* in `getUnconnectedOutLayersNames()`; under 5.1
  the built-in engine rewrites the graph, `getLayerNames()` returns internal node names
  (`Conv_0`, `Concat_74`), and only the latter list still carries the tensor names. The matcher is fed
  the union — that is what is verified on both; either list alone is verified on only one. An
  unrecognized head is still a hard error that names what the model exposes.
- **The aligner's 2×3 similarity matrix.** 5.x removed the `cv::Mat_<T>(rows,cols) << v, v, …` comma
  initializer; a `cv::Matx23d` is built instead. Measured identical — the two forms are byte-equal and
  `warpAffine` on both returns `max|Δ| = 0`.
- **The enrollment index notices the version.** `CV_VERSION` is part of the `gallery.idx` digest, so
  switching OpenCV rebuilds the index instead of answering 5.x-built queries with 4.x-built features.
  With the version left out that was completely silent: `alice` self-matched **0.9999** instead of
  **1.0000**; adding it moved the digest `70134585…` → `96d48e02…` and the stale index was rejected.
  One shared `gallery.idx` therefore rebuilds once per version switch — that is the fix working.

What moves numerically (same source, same photos, `-O3`, CPU):

| | OpenCV 4.13.0 | OpenCV 5.1.0 |
|---|---|---|
| `compare` alice↔bob — MobileFaceNet (the pre-v1.6 default) | **-0.028715** | **-0.027679** |
| `compare` alice↔bob — EdgeFace-XS (the default now) | not re-measured here | **-0.189673** |
| `identify` alice self-match (either embedder) | 1.0000 | 1.0000 (after the index rebuilds) |
| embedder output for one identical blob | — | max abs diff **3.7e-6** against 4.13 |

So every published number here is an OpenCV-4.13 number, and it drifts at the 1e-3 level on 5.x —
re-run `./facer evaluate` and the augmentation harness before quoting 5.x numbers. The 1e-6 network
difference cannot explain a 1e-3 end-to-end shift; the plausible remainder is the image **decoders**
(5.1's `imgcodecs` links `libjpeg.so.62` *and* `libjpeg.so.8`; the 4.13 build linked only the latter),
which is **not nailed down** — the experiment that would nail it is a pixel diff of `imread` output
across the two versions. What is nailed down: changing only the decode path *inside one build* (the
same JPEG re-encoded losslessly by ffmpeg, MobileFaceNet) moves self-match 1.0000 → 0.9988 and cross-person to
−0.0219, so 1e-3 is decoder-sensitive territory rather than a geometry or model problem.

One correction that came out of the 5.1 run: the fused export's unreliable last level
([Limitations](limitations.md)) is a property of **OpenCV 4.13's classic engine**, not of the graph.
Against an onnxruntime reference for one frame, 4.13 deviates **8.2e-2** on those 6 stride-64 anchors
while staying ≤ 4.8e-7 on the other 1070; 5.1 agrees with the reference within **2e-8** there. The
two `PriorBox::decode` gates stay load-bearing on either version — they filter garbage scores, and a
garbage score can still forge a 0.99 while garbage `loc` yields a degenerate box. That probe is one
image against one reference (the reference dumps are not kept in the repo), so it is a measured claim
with a recipe, not a ctest target.

CI builds against a distro OpenCV **4.x** (`libopencv-dev` on ubuntu-24.04). A 5.x job would mean
compiling OpenCV itself in every run, so the 5.x path stays hand-verified — which is also why the
version sits in the index digest rather than in someone's memory of which build produced which
features.

---
