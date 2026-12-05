# Spoofing (liveness), opt-in

A face that matches the gallery is not a face that is *present*. Recognition answers "who";
liveness answers "is this a live face in front of the camera, or a photo / screen / reprint of
one". Facer.cpp carries that as a **third network per face**, off by default:

```sh
./facer demo 0 --set spoof.enabled=1
./facer identify --image photo.jpg --set spoof.enabled=1   # faces[].liveness in the JSON
```

Deep dive: what the model is, what the score means, what it costs (measured), and what the
calibration status actually is — including the part that is not yet done.

## The model

`models/MiniFASNetV2.onnx` — MiniFASNet V2 from
[yakhyo/face-anti-spoofing](https://github.com/yakhyo/face-anti-spoofing), pinned release asset
(`weights` tag, sha256 `b32929ad…c907`, 1,743,581 B; `scripts/get_models.sh` fetches it and
`--check` verifies the digest offline). Three facts about the export were verified against the
upstream training code before any of this was wired in, because all three change the contract:

- **Input: 80×80 BGR, raw pixels 0–255, no normalisation.** The repo's inference path feeds
  `face.astype(np.float32)` straight in. The graph is *not* dynamic: an 81×81 input is rejected by
  its `Gemm` layer, and OpenCV's `Net` has no public "query the input shape" API — so the input size
  is a model contract hardcoded as the 80×80 member default, not a knob (one less place to
  misconfigure).
- **Output: 3 logits, not 2.** Softmax over them puts **class 1 = Real**; classes 0 and 2 are the
  two attack families (printed photo, screen replay). Verified in the training repo's class
  definition and in the release's inference script.
- **Crop: bbox centre, ×2.7, clamped to the frame — no padding.** Identical to the upstream
  `_crop_face`, so the numbers below are the upstream contract's numbers, not a re-derivation.

## The score

`score = p_real − max(p_fake)`, the p's being the softmax over the three logits — the
real-vs-best-attack probability margin, in `[-1, 1]`, with `+1` = unanimous Real. It is not a pure
function of `p_real` (the split between the two attack classes moves it), but `score >= 0` is
exactly `p_real >= max(p_fake)` — upstream's argmax==Real decision, ties included. So the default
`spoof.thresh = 0.0` makes enabling the feature change *visibility*, not behaviour, until a
calibrated threshold exists (see Calibration below).

The crop window is `spoof_crop_window()` (`src/core/spoof.cpp`): pure, tested without weights,
including the degenerate cases (zero-width box, NaN box, `scale <= 0` → empty `cv::Rect`, and
`classify` then reports `ran=false` instead of guessing).

## What it costs (measured)

Isolated `SpoofDetector::classify`, one face, median of 60 (OpenCV 5.1.0, this machine):
**0.793 ms** (p90 0.812). For scale against the numbers the README already carries: detection
0.93 ms, embedding **5.94 ms** per face. So a recognized face goes 6.87 → 7.66 ms of inference,
**+11.5%** — the liveness net is a fifth of an embed, not a doubling.

The demo's on-screen `Inference time` on the still-image source reads **13.79 ms → 16.06 ms** for
the same first frame with the feature off / on: the +2.3 ms there is the *cold* first forward
(one-time net init), not the steady-state cost. Both numbers are from one Xvfb run each, same
source, same window.

Per-face cost is paid **only on measured frames** — the verdict is cached per track id exactly
like the identity label (`LivenessCache` in `src/core/spoof.hpp`): a measured frame's verdict
overwrites the cache *including* "fake" (an old name or an old "live" must not linger), and
extrapolated (carried) frames reuse the last measured verdict without running the net. The cache
expires entries older than `tracking.max_lost`, so a track that never gets measured again never
keeps a stale verdict.

## Wire format

`identify` / `serve` / `mcp` all serialise faces through one function, so the field is defined in
one place: when a liveness verdict exists, every face object carries

```json
"liveness":{"score":0.9851,"live":true}
```

and when the feature is off (or the face's crop was degenerate) the key is **absent** — never a
fabricated `0`. The demo's face overlay uses the same verdict: a face judged fake is drawn with a
**red box and `spoof <score>`** instead of the identity label, and the legend line explains the
rule; live faces keep the normal box and label. Verified on real screenshots, both branches.

## Calibration status — honest

The threshold is **0.0 = upstream behaviour**, and the physical-replay half of the calibration is
**not done yet**: it needs a camera pointed at a phone screen / a printed photo, which is a
hand-run session, not a ctest. What *is* measured, on the shipped 23-person corpus (66 photos,
all faces detected, all 66 classified):

| live-side score on `data/` | value |
|---|---|
| photos scored | 66 / 66 |
| score >= 0 (judged live) | 18 |
| score < 0 (judged fake) | **48** |
| min / median / max | −0.9991 / −0.7314 / +0.9935 |

The split is not random: the modern portraits (`alice`, `bob`, several Commons photos) score
+0.81…+0.99, while the century-old black-and-white portraits score −0.5…−1.0, photo by photo,
*within the same identity* (one `bean` photo at −0.90, four at +0.81…+0.99). MiniFASNet was
trained on modern photography; an old printed reproduction has print-like grain and moiré by
construction, so the model flags it — arguably doing exactly its job on out-of-domain input, but
that means **on this corpus, `spoof.enabled=1` at the default threshold rejects most enrolled
historical photos**. That is a domain caveat to know before enabling the feature against this
`data/`, not a bug to fix in the crop.

Re-running the calibration once replay media exists:

```sh
./facer identify --image <photo-of-a-phone-screen> --set spoof.enabled=1   # read faces[0].liveness.score
```

Record the attack-side distribution next to the live-side one above, pick the threshold, and move
`spoof.thresh`'s default off 0.0 in the same commit that records the numbers.

## Knobs

| key | default | what it does |
|---|---|---|
| `spoof.enabled` | `0` | run the liveness net at all (demo overlay + `liveness` on the wire) |
| `spoof.model` | `./models/MiniFASNetV2.onnx` | the export; swapping it re-stamps nothing (it is not in `Gallery::source_stamp` — the gallery is identity features, not liveness) |
| `spoof.scale` | `2.7` | bbox expansion factor, upstream's V2 value; `validate_config` pairs it with the model filename (V1SE wants 4.0), so a wrong pair is a hard stop, not a silent bad crop |
| `spoof.thresh` | `0.0` | live iff `score >=` this; 0.0 = upstream argmax==Real |

All four are `PipelineConfig` fields + `knobs()` entries, so `--set`, `--config` and
`--dump-config` handle them with no bespoke code; `config.example.yml` carries them.

## Tests

`tests/spoofing.cpp` (ctest target `spoofing`, no weights) pins the four things that can be
pinned without a model: the crop geometry (centre / scale / clamp / degenerate boxes), the
threshold semantics including the `0.0` boundary, the verdict cache's overwrite-on-fake and
expiry, and the wire contract (`liveness` present iff a verdict exists). The model-dependent half
— "a real face scores high" — is the hand-run calibration above, not a ctest, for the same reason
the embedder's self-match is not one: CI fetches no weights.