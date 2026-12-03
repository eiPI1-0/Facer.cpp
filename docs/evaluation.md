# Measuring accuracy, and choosing a threshold

Why a per-pair false-accept rate and a gallery false-accept rate differ by two orders of magnitude, and how both are measured through the production path.

Deep dive split out of [README.md](../README.md), which keeps the short version.
Related: [configuration.md](configuration.md) (`recognize.thresh`), [limitations.md](limitations.md)

---

### Choosing the recognition threshold (measured, not chosen)

`identify` answers "who is this?" by scoring the query against **every** enrolled person
and keeping the maximum. So the false-accept rate is a property of the gallery size, not
just of the threshold: a per-pair false-accept rate of 1% means ~99.7% against a 610-person
gallery (1 − 0.99^609). That is arithmetic, not a prediction.

Measured on LFW through the **production** path — YuNet detection, landmark alignment, the
configured embedder, the same letterbox canvas, the same enrollment fusion — with photos held
out of enrollment (`./facer evaluate <dataset>`). Both embedders, same identities, same held-out
probes: 600 of the 610 LFW identities that have >= 4 photos (sampled with `--seed 12345`), 2
enrolled + 2 held out per person, so the 1:N gallery is N=600 and the 1:1 tail rests on
1,437,600 impostor pairs. OpenCV 5.1.0, `lfw/` (the original 5749-identity packaging, not a
funneled variant):

| embedder | thresh | 1:1 FAR | 1:1 FRR | 1:N FAR (N=600) | 1:N FRR |
|---|---|---|---|---|---|
| **EdgeFace-XS (default)** | 0.20 (the old default) | 2.8e-2 | 0.026 | **1.000** | 0.018 |
| | 0.30 | 1.9e-3 | 0.030 | 0.684 | 0.018 |
| | 0.40 | 6.0e-5 | 0.043 | 0.052 | 0.023 |
| | **0.45 (default)** | **1.0e-5** | 0.062 | **0.0092** | 0.033 |
| | 0.55 | 3e-6 | 0.145 | 0.0017 | 0.077 |
| MobileFaceNet (pre-v1.6 default) | 0.20 | 1.26e-2 | 0.027 | 0.995 | 0.018 |
| | **0.45** | 1.8e-5 | 0.060 | **0.0183** | 0.032 |

The 0.45 row is the shipped operating point: **at 600 people, about 1 in 100 strangers is matched
somebody** with the current default, and the old 0.20 default matches essentially all of them.
That is the number `recognize.thresh` exists to control - and it is a *measured* number, not the
independence model (the model's own estimate for the same run: 4.5e-1 at a 1e-3 1:1 target).

Both EERs sit near 2.6% (default: 0.0258 at t=0.2031; MobileFaceNet: 0.0258 at t=0.1658), and
the two embedders are within ~1 pt of each other at every 1:1 threshold above 0.20 - the same
"no measurement on this machine separates them at 0.45" result the 24-identity matched-FAR
comparison gave, now on LFW. An earlier run on a *disjoint* set (1680 identities, 1 enrolled
photo, the deepfunneled packaging) put the 1:1 FAR at 1.9e-5 for MobileFaceNet at 0.45 versus
1.8e-5 here: same model, different sample, ~5% apart. The *shape* belongs to the model; the
decimals belong to the sample.

`0.45` is where the trade steepens: 0.20 → 0.45 cuts the 610-person false-accept rate 76×
for +0.9 pt of rejections, while 0.45 → 0.55 cuts it another 16× and *doubles* the
rejections. It is a defensible starting point for a small gallery, not a certified operating
point. Pushing to FAR=1e-3 at N=610 wants threshold ≈ 0.71 — that number comes from the
independence model, because this run cannot *measure* a 1:N FAR below 8.2e-4 (one probe in 1220;
the table prints `unreachable` below it), and at 0.70 the measured false-reject rate is already
29%. So a large unconstrained gallery is limited by the embedder, not by the threshold: no
threshold choice buys you past the model.

Two columns and one word are there deliberately:

- **1:1 and 1:N are separate columns.** `/v1/compare` and `compare_faces` are 1:1;
  `/v1/identify`, `/v1/verify` and `./facer verify` are 1:N. A threshold tuned on one is
  wrong for the other by orders of magnitude.
- **`unreachable` and measurement resolution.** N people give N(N−1) impostor pairs, so a
  FAR below 1/(pairs) cannot be certified — only extrapolated. The report says `unreachable`
  and prints the certifiable floor instead of inventing a confident number.

### Comparing embedders (matched FAR, not a fixed threshold)

The same report is the tool for choosing *which* embedder — but the columns that compare
models are not the threshold table. Every model puts its impostor tail somewhere else: on our
corpus, across five exports, the first threshold (on the report's 0.05 grid) at which the 1:1
false-accept rate reaches zero moves between **0.15** and **0.40**. Scoring two embedders at a
fixed threshold therefore compares "did you re-threshold after the swap" as much as it
compares the models. Two printed numbers do the comparison honestly:

- **AUC** — P(a genuine pair outscores an impostor pair), ties half credit. Scale-free, and
  computed straight from the two histograms (bin 0.0005), so it differs from a raw-pair
  computation by ≤ 1e-4 (measured: 0.9785 vs 0.9784).
- **matched-FAR operating points** — for each target FAR, the threshold is set by the impostor
  tail (the *most permissive* threshold meeting that FAR, which is the one with the highest
  pass rate), then both pass rates are read at that same threshold. Same false-accept budget
  on both sides, so the pass rate is the thing being compared.

Measured on the local corpus (23 identities, 11 with held-out photos; 1 enrolled + 2 held out
per identity → 22 probes, 220 impostor pairs; detector 160×120, `display.rfactor 6`,
OpenCV 5.1.0; MobileNetV2's row uses its own ImageNet `mean/std`, which is what that export wants):

| embedder | AUC | t at FAR1:1 = 1e-2 | pass 1:1 | pass 1:N | pass at t=0.45 | first t with FAR1:1 = 0 |
|---|---|---|---|---|---|
| MobileFaceNet (default) | 0.9791 | 0.3205 | 0.864 | 0.864 | 0.773 | 0.40 |
| EdgeFace-XS (γ0.6) | **0.9921** | 0.2460 | **0.955** | 0.955 | 0.727 | 0.30 |
| EdgeFace-XXS | 0.9784 | 0.2955 | 0.818 | 0.818 | 0.591 | 0.35 |
| LVFace-T (Glint360K) | 0.9776 | 0.1320 | **0.955** | 0.955 | 0.591 | 0.15 |
| MobileNetV2 (non-FR backbone) | 0.9851 | 0.2480 | 0.818 | 0.818 | 0.636 | 0.40 |

Read the ranking off the matched-FAR columns, not the `0.45` column: at 0.45 the default looks
best, and at a matched 1% false-accept budget two other exports beat it by ~9 points — while
needing a threshold 0.1–0.2 lower. That is the whole point of the last column: **after any
embedder swap, re-derive `recognize.thresh` from that export's impostor tail** (the matched-FAR
row, or `thresh_for_far`) — carrying the old one over is a measurement error, not a detail.

How much of this table is signal, by the report's own arithmetic: 22 probes put the pass-rate
resolution at 1/22 ≈ 0.045, and 220 pairs mean only FAR ≥ 4.5e-3 is certifiable (the report
prints `unreachable` for the 1e-3/1e-4/1e-5 rows here). A 0.955-vs-0.864 gap is **two probes**:
enough to say "re-threshold, then re-measure, before assuming the default is best", not enough
to pick a model. Pick on LFW-scale data; use a corpus this size to catch a swap that broke
something.

**The same comparison on a corpus built for the question.** Because the shipped 23-person gallery
cannot certify a tail, a second corpus was built for this one comparison, and both embedders are run
on the *same* split of it. Source: the public-domain Commons pool the shipped `data/` came from (48
identities, 870 candidate photos), filtered **symmetrically with respect to the two models being
compared** — a photo enters only if both embedders find a face in it (258 of 870 qualify), and a photo
stays only if it agrees with its identity's consensus, where that agreement score is the *average of
both models'* cosine to the fused record (threshold 0.35). 24 identities survived with 3 photos each
(72 photos; 155 photos and 21 identities dropped). A cross-identity duplicate scan — fused records of
two different names scoring ≥ 0.45, the "same face, two labels" trap that would fake an impostor pair —
found **0 pairs**. Split: 1 enrolled + 2 held out per identity → 24 gallery persons, 48 probes, **1104
impostor pairs** (5× the shipped corpus), so 1:1 FAR resolves to 9.06e-4; the smallest certifiable 1:N
FAR at n=24 is still only 2.15e-2.

| measure (same split, geometry 160×120 / rf 6, OpenCV 5.1.0) | EdgeFace-XS (the default) | MobileFaceNet |
|---|---|---|
| genuine 1:1 mean | 0.6757 | **0.6872** |
| impostor 1:1 mean | **0.0058** | 0.0192 |
| max-other 1:N mean | 0.2408 | **0.2297** |
| AUC (1:1) | 0.9985 | **0.9991** |
| EER (1:1) | 0.0557 at t = 0.2486 | **0.0222 at t = 0.3008** |
| measured FAR1:1 / FAR1:N at 0.45 | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| FRR1:N at 0.45 | 0.1875 | 0.1875 |
| FRR1:N at 0.40, and the FAR1:N there | **0.1250**, FAR1:N 0.0000 | 0.1042, FAR1:N 0.0625 |
| t at FAR1:1 = 1e-2 → pass 1:N | 0.3065 (measured 0.00996) → 0.9375 | 0.3085 (0.00996) → **0.9583** |
| t at FAR1:1 = 5e-3 → pass 1:N | 0.3530 (0.00272) → 0.9375 | 0.3495 (0.00453) → 0.9375 |

What that says, plainly: **the 23-id table above does not survive a bigger impostor tail.** On the
shipped gallery EdgeFace-XS leads (AUC 0.9921 vs 0.9791, impostor mean 0.0000 vs 0.0148); on a tail
5× longer the two are within noise of each other — identical measured FAR and FRR at 0.45, one probe
apart at a matched 1% FAR, AUC 0.0006 apart — and MobileFaceNet's EER is better. The honest reading of
both runs together: **at production semantics these two exports are a wash on local data.** The case
for making EdgeFace-XS the default is not "it measures better"; it is that its impostor tail is
*lower in the mean* (0.0058 vs 0.0192, and 0 false accepts at 0.40 where MobileFaceNet takes 3 of 48),
that a public release asset with a stated license is fetchable by `scripts/get_models.sh`, and that
MobileFaceNet's redistribution terms were never established. The cost moves the other way and it is
real: **5.94 ms vs 3.10 ms per face** (isolated `FeatureExtractor::extract`, median of 40).

Two limits on the table, stated rather than hidden. First, filtering on *feature consensus* uses the
two models being compared, so the corpus is biased toward photos both models handle; it is symmetric
between them (no favoritism) but it is not an independent identity audit, and the labels are still
Commons titles. Second, this is century-old portrait photography — a harder domain than LFW — so its
**absolute** numbers are not comparable to the LFW table above and are not a quality claim; only the
within-row comparison travels. The corpus builder is not in the repo (it is a `/tmp` harness like the
others AGENTS lists), so treat these rows as the rationale for the default, reproducible in kind but
not by a single command.

`recognize.thresh` stays **0.45** under the new default, and that is a measurement, not inertia: on
this corpus 0.45 sits well inside the 1% budget for *both* exports (their own 1% points are 0.3065 and
0.3085), and at 0.45 the measured FAR is 0 for both at gallery 24 — so no threshold change is
supported by any measurement here. On the 23-person gallery a threshold change would be **unmeasurable
anyway**: 220 pairs certify nothing below 4.5e-3, and 0 gallery pairs sit above 0.45 for either model.
One visible consequence of the swap *is* measurable there: at 0.45 the photo `curie/04` now matches a
**different** person (`fleming`, 0.5097) while its own identity's fused feature scores 0.4945 — a false
accept at the default threshold with 23 people in the gallery, worth knowing before someone reads a `?`
as "no match".

Every shell that holds a gallery estimates this at startup **from the gallery itself** — no
dataset needed, because every cross-person pair inside it *is* an impostor pair:

```
recognize.thresh=0.20 against a 200-person gallery admits strangers: an unenrolled face is
matched to somebody with probability 95.3% (per-pair rate 1.518e-02 over 39800 gallery
cross-matches; a gallery-side estimate is good to the order of magnitude, not the third digit -
on LFW it ran 11 points high vs held-out probes). Raise recognize.thresh, or calibrate on your
own population with './facer evaluate <dataset>'.
```

And the opposite failure — a threshold that looks safe but only because the gallery is too small
to see the tail:

```
recognize.thresh=0.45 against a 200-person gallery: no cross-person pair among 39800 exceeded
it, so the expected false-accept rate is below 5.0e-03 (this gallery's one-pair resolution).
Enroll more people, or run './facer evaluate <dataset>' for a tighter number.
```

`serve` logs it as a `threshold_check` event (WARN once the estimate reaches
`recognize.self_far_warn`, default 0.01), prints it in its banner, and answers it at
`/readyz` (`recognize.thresh`, `gallery_persons`, `far_1n_estimate`, `far_1n_resolution`,
`far_1n_above`, `far_1n_pairs`, `far_1n_certifiable`, `gallery_fingerprint`).
When no cross-person pair in the gallery crossed the threshold, **`far_1n_estimate` is `null`,
not `0.0`** — "not observed among N pairs" is not "does not happen", and a bare zero gets read
as *proven safe*, which is the mirror image of the mistake that made `0.2` the default.
`far_1n_resolution` is that gallery's certifiable floor, and `far_1n_above` / `far_1n_pairs` let
a consumer bound the tail itself. `serve`'s and `mcp`'s `startup` audit lines carry the same
fields, encoded by one function (`recognize_audit_fields` in `src/app/api.cpp`) so the endpoint
and the log cannot drift apart; `tests/evaluation.cpp` pins both shapes. `mcp` logs the same event and prints the same sentence to **stderr** in
both transports (stdout is the protocol channel). `identify` deliberately stays silent: it is one
shot per process, so it would pay the estimate's matmul on every call and bury a caller's JSON in
prose — read `/readyz` or a server banner instead.

The estimate is good to the **order of magnitude, not the third digit**: on 200 LFW identities it said 95% where held-out probes measured 84% (gallery-side
pairs are not probe-side pairs, so the sign of that bias is empirical, not derivable), and
applying the same conversion to the measured 1:1 tail gives 1.14% at N=610 against 1.31%
measured directly. That is enough for what the check is for — telling 0.2 (99.7%) from 0.45
(1.3%) — and it recomputes itself whenever the gallery changes. The mechanism exists because a
false accept emits no error, no 503 and no latency spike: it looks exactly like success.

To get a number that applies to *your* population, measure on your own photos:

```sh
./facer evaluate /path/to/dataset --gallery-photos 2 --probe-photos 2 --workers 8 --csv t.csv
# same layout as data/: one directory per person, >=4 photos each. The first 2 photos are
# the enrollment side; the next 2 are held out and never enrolled. --limit/--seed sample
# identities deterministically.
```

Provenance of the table above, so it is checkable rather than folklore. The corpus is a local
copy of LFW in its original packaging (`lfw/<Identity>/<Identity>_NNNN.jpg`, 5749 identities,
with `pairs.txt` and `lfw_test_pair.txt` beside it); the machine that refreshed these numbers
cannot reach `vis-www.cs.umass.edu`, so the copy was supplied by hand and every number below was
produced by these two commands (no weights in CI - these stay hand-run):

```sh
# 1:N held-out: 600 sampled identities, 2 enrolled + 2 held out, both embedders
./facer evaluate <path>/lfw --gallery-photos 2 --probe-photos 2 --limit 600 \
    --matched-far 0.01,0.001 --workers 10
./facer evaluate <path>/lfw --gallery-photos 2 --probe-photos 2 --limit 600 \
    --set paths.embedder_model=models/mobilefacenet.onnx --workers 10

# 1:1 pair protocol (the protocol published LFW accuracies use) - see the section below
./facer evaluate <path>/lfw --pairs <path>/pairs.txt --workers 10
```

### The pair protocol: `--pairs` (the 1:1 number the literature reports)

`./facer evaluate <dataset> --pairs=<pairs.txt>` scores the 6000 official pairs instead of
building a gallery: 3000 same-identity, 3000 different-identity, ten folds, nothing enrolled.
It is the only number in this repository comparable with published LFW accuracies, and the
report says so next to the numbers rather than in a footnote - pair rates are **1:1** statements
and bound nothing about `recognize.thresh`'s 1:N behaviour.

Measured here, same production path, 4720 unique images, none skipped:

| embedder | EER (1:1) | at threshold | AUC | best fold-mean accuracy | accuracy at 0.45 |
|---|---|---|---|---|---|
| **EdgeFace-XS (default)** | **0.02633** | 0.2088 | 0.9877 | 0.9837 +/- 0.0055 (t=0.30) | 0.9682 |
| MobileFaceNet | 0.02533 | 0.1555 | 0.9886 | 0.9833 +/- 0.0049 (t=0.25) | 0.9705 |

Two properties of this harness are worth knowing before quoting it. First, the same pair set in a
*different packaging* (`lfw_test_pair.txt`, which has no header and puts the label at the end of
the line) reproduces AUC 0.9877 and EER 0.02633 @ 0.2088 exactly - that cross-check is what makes
the parser's three accepted line shapes trustworthy, because a mis-parsed 4-field line silently
drops exactly half the impostor pairs and then reports accuracy 1.0 with an empty 1:1 tail.
Second, fold means come with the sample std: the spread across folds is +-0.01 on FAR at a fixed
threshold, so a single fold is not a measurement.

LFW is not your population: it is webcam-quality, near-frontal, one identity per person with a
 handful of photos each, and 610 of its 5749 identities are usable for a held-out run at all.
Treat the *shape* (how steeply FAR falls with the threshold, how far 1:1 and 1:N separate) as
transferable and the absolute numbers as a ceiling to re-measure on your own photos.

`detect_every` is the main performance/accuracy dial. Measured here (CPU, 960×720,
one face):

| `detect_every` | max box-centre error |
|---|---|
| 1 (default) | ~6 px |
| 3 | ~9 px |
| 5 | ~18 px |

Detection is cheap relative to embedding, so raising it buys almost nothing:

```
YuNet detect            0.93 ms/frame
EdgeFace-XS embed       5.94 ms/face   ← this dominates (3.10 ms with MobileFaceNet,
                                         4.47 ms for MobileFaceNet on the OpenCV 4.13 build)
```

The embed cost is part of a model swap's price and it is not small: the current default is ~1.9× the
previous one per face, which shows up in `timing_ms.embed` and therefore in every serving figure
([serving.md](serving.md)). Measure it in isolation before quoting it — through the HTTP shells the
SHA-256 result cache replays the first request's timings, so a repeated identical image reports the
**cache**, not the model.

Frames carried by prediction are **not** embedded: `FaceTracker` reports each track as
`measured` or not, the app recognizes only measured ones, and the label persists on the
track's id. Predicted landmarks are last-known values offset by velocity — fine for drawing,
garbage for embedding, and the resulting embedding looks perfectly normal, which is how a
phantom box ends up wearing somebody's name. At `detect_every: 3` this cuts embeddings from
1.06 to 0.39 per frame at the same box accuracy.

Measured before/after the tracker rewrite (both trackers compiled against one synthetic
harness; one face unless stated):

| sequence | old (single IoU gate, `max_lost` 15, `min_hits` 1) | new |
|---|---|---|
| face at frame edge, box geometry alternating, 40 frames | 1.98 boxes/frame, doubled in 39/40 frames | 1.00 boxes/frame, 0 doubled |
| two faces 1.5 face-widths apart | 2.63 boxes/frame, peak 3 | 2.00, peak 2 |
| target vanishes (26 frames) | ghost box drawn 14 frames, embedded 14 times | carried 5 frames, embedded 0 |
| false positive present for one frame | drawn 11 more frames | never drawn |
| motion + 3-frame detection miss | 5 boxes far from the truth (the clamp pinned them at the frame edge) | 0 |
| box-centre error, 7 px/frame motion | 1.70 px mean / 2.92 peak | 1.70 / 2.92 (unchanged) |

---
