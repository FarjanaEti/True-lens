# TrueLens Phase 3B — Forensic Reliability and Coverage Audit

Date: 2026-11-29 (Asia/Dhaka)

Scope: read-only audit of the current Phase 3 implementation. No product code,
threshold, scoring rule, dependency, proxy setting, or agent architecture was
changed. This report is a new diagnostic artifact.

## Executive findings

1. **Confirmed bug — the lighting heuristic is misnamed and materially
   overclaimed.** It measures the circular concentration of strong whole-image
   Sobel gradient orientations, not illumination direction. Natural texture,
   subject boundaries, background edges, hair, clothing, foliage, architecture,
   shadows, and perspective all enter the statistic. A value near 1 means the
   selected edge directions cancel, not that lighting is synthetic. There is no
   cited calibration or scientific validation for thresholds 0.85/0.93, the
   `critical` label, the -20 deduction, confidence 90, or the words
   "high-reliability indicator."
2. **Confirmed bug — incomplete eye coverage does not gate facial asymmetry.**
   Facial asymmetry is calculated as soon as one face box exists. The two-eye
   test gates only eye color/catchlight checks. A one-eye face makes the separate
   face-artifact module partial, but its asymmetry flag remains in the whole-image
   AI-heuristic module and is scored.
3. **Confirmed reliability defect — forensic confidence is hand-authored, not
   empirically calibrated.** Overall confidence is a rule table based on counts
   and module status. Per-flag confidence is fixed at 90/70/50 by severity.
4. **Confirmed correlation error — face geometry and lighting are treated as
   independent score dimensions inside the Forensics Agent even though pose and
   illumination directly drive the raw half-face pixel difference and the
   so-called lighting statistic is itself an edge-orientation statistic.
5. **Confirmed coverage restriction — an ordinary authentic image without fully
   trusted C2PA cannot receive `Likely Authentic`.** Clean forensics, an
   `AUTHENTIC` forensic verdict, hash continuity, metadata, a near-duplicate, and
   source/claim corroboration add zero authentic support under Phase 3.
6. **Confirmed reachability problem — current still-image heuristics do not
   realistically reach the high-confidence whole-image manipulation gate.** The
   final engine requires a `MANIPULATED`-class verdict at confidence >=85. The
   Forensics Agent requires score <40 and at least two critical dimensions for
   an image. Of the implemented still-image pixel checks, severe lighting is the
   only normally emitted critical signal; the other face, ELA, frequency,
   texture, and hand checks are moderate/minor. One critical dimension is
   forcibly `UNCERTAIN`, regardless of how low the score becomes.
7. **Confirmed semantic conflation — completed invalid C2PA verification selects
   `Likely Manipulated`.** It establishes a credential/asset-binding integrity
   failure, not proven pixel manipulation, yet the combined category and media
   assessment use manipulation language.
8. **Confirmed high abstention by policy.** All states other than trusted C2PA,
   qualifying contextual contradiction, strong whole-media forensic verdict, or
   invalid C2PA end in `Needs Review`. Region-only evidence is explicitly
   non-decisive.
9. **Evaluation is insufficient.** The repository has zero independently labeled
   A–D examples. The one verified fixture is a C2PA parser/provenance control,
   not a content-authenticity label. No accuracy, coverage-by-class, false-positive,
   or false-negative estimate is supportable.

## 1. Lighting algorithm audit

### Exact computation

For a grayscale image `I`, OpenCV computes 5x5 Sobel derivatives:

```text
Gx = Sobel(I, dx=1, dy=0, ksize=5)
Gy = Sobel(I, dx=0, dy=1, ksize=5)
M  = sqrt(Gx^2 + Gy^2)
S  = pixels where M > percentile(M, 90)
theta_i = atan2(Gy_i, Gx_i), for i in S
C = mean(cos(theta_i))
S = mean(sin(theta_i))
R = sqrt(C^2 + S^2)
circular_variance = 1 - R
```

The check runs only if the maximum magnitude is positive and more than 100
pixels exceed the 90th-percentile cutoff. Exact implementation:
`agent/forensic.py:949-964`.

### Pixels and regions

- Standalone photo: every pixel in the full grayscale image is eligible; the
  strongest 10% of gradient magnitudes are retained. There is no face mask,
  foreground segmentation, shadow mask, material mask, or background removal
  (`agent/forensic.py:807-812,949-954`).
- Document/layout: the global check is skipped
  (`agent/forensic.py:942-947`).
- Extracted photographic region: the same whole-crop method is rerun on each PNG
  crop (`agent/forensic.py:2267-2280`). It still uses all strong edges inside the
  crop, not identified illumination gradients.

### Thresholds and score effect

| Circular variance | Flag | Internal severity/effect |
| --- | --- | --- |
| `<= 0.85` | none | 0 |
| `(0.85, 0.93)` | `LIGHTING_DIRECTION_INCONSISTENT` | moderate, normally -10 |
| `>= 0.93` | `LIGHTING_DIRECTION_SEVERE` | critical, -20; displayed confidence 90 |

Thresholds are at `agent/forensic.py:687-689`; flag text at
`agent/forensic.py:692-715`; critical mapping and deduction at
`agent/forensic.py:1591-1594,1637-1642,1749-1754`; fixed confidence 90 at
`agent/forensic.py:1978-1986`.

### What it measures

This is **general image-gradient orientation dispersion**, not actual lighting
direction. Sobel responds to reflectance boundaries and geometry: object
silhouettes, facial features, hair, fabric, text, branches, horizon lines,
architecture, compression edges, and shadows. It does not estimate surface
normals, separate albedo from shading, identify light sources, account for the
180-degree axial nature of unoriented edges, or compare illumination estimates
across matched surfaces.

Ordinary natural photographs can readily approach 1. A diverse or approximately
balanced set of edge directions makes `mean(cos theta)` and `mean(sin theta)`
approach zero, hence variance approaches one. Multiple real light sources,
diffuse skylight, cast shadows, textured scenes, curved surfaces, pose,
perspective, and busy backgrounds all increase dispersion. Conversely, a
synthetic image with dominant aligned edges can score low. The reported values
0.955, 0.984, 0.97 (`chek.jpeg` crop), and 0.959
(`carson-screenshot8_0.png` crop) are therefore unsurprising edge-field results,
not evidence of synthetic illumination.

No special handling exists for shadows, textures, multiple lights, pose, or
background edges. The only applicability control is the coarse document/layout
gate. The comments asserting “single-light-source shading” and “near-random
gradient field” (`agent/forensic.py:688,694-696`) are assumptions, not properties
established by this computation.

### Scientific justification

No paper, validation dataset, calibration experiment, ROC analysis, uncertainty
estimate, or source citation exists in the repository. The thresholds and
confidence are manually encoded. The description “well beyond normal
single-light-source photography” and “strong indicator of synthetic/composited
lighting” (`agent/forensic.py:706-708`) is unsupported. Assigning confidence 90
and calling it high reliability is scientifically unjustified.

**Reliability assessment:** unsuitable as manipulation evidence in its current
form; at most an unvalidated scene-complexity/orientation-dispersion screening
feature. High circular variance must not be interpreted as synthetic lighting.

## 2. Remaining forensic heuristics

### Facial asymmetry

The first detected face is split vertically, the right half is mirrored, and
mean absolute grayscale pixel difference is computed. `<4` flags
over-symmetry; `>35` flags asymmetry (`agent/forensic.py:814-838`). There is no
landmark alignment, pose normalization, occlusion handling, expression model,
or illumination normalization. Off-axis pose shifts facial features and exposes
different visible areas; side lighting directly changes corresponding pixels.
Only the first face is analyzed by this module.

**Incomplete-eye bug:** computation occurs at lines 819-838, before eye
detection at 840-887, and has no eye-count condition. The face module separately
marks `<2` eyes as partial (`agent/forensic.py:646-665`), but the asymmetry flag
lives in `ai_heuristics`, whose module remains `ok`, so whole-image scoring
includes it. The Phase 3 region policy does reject face-family region evidence
when coverage is partial (`decision_engine.py:118-125,137-140`), but that does
not undo the Forensics Agent's whole-image score/confidence.

### Eye color mismatch

The two leftmost Haar eye detections are used, and the mean BGR value of each
entire detected rectangle is compared by Euclidean distance; `>40` flags a
mismatch (`agent/forensic.py:840-887`). This is not iris segmentation. Eyelid,
skin, sclera, eyebrows, crop size, shadow, makeup, glasses, red-eye, specular
highlights, and the possibility of two detections from one eye all affect it.
Natural heterochromia is acknowledged but not modeled. It is strongly correlated
with pose/lighting and catchlight findings.

### Catchlight mismatch

The single brightest grayscale pixel in each Haar eye rectangle is treated as a
catchlight if intensity exceeds 200. Presence mismatch or normalized brightest-
pixel distance `>0.35` flags (`agent/forensic.py:851-878`). It does not segment
the pupil/cornea, distinguish reflections from sclera/glasses/hot pixels, model
eye geometry, or allow multiple real light sources. Exposure clipping,
occlusion, head pose, glasses, and different visible corneal areas create false
positives. Correlated with eye color and lighting.

### Ear and cheek texture

Fixed strips immediately outside the detector face box are assumed to be ears;
a fixed left-side inner crop is assumed to be cheek. The sum of grayscale
standard deviations in ear strips divided by twice the cheek standard deviation
is flagged below 0.5 (`agent/forensic.py:889-907`). There is no ear/cheek
landmarking. Hair, background, crop alignment, earrings, depth of field, pose,
occlusion, noise, and directional lighting dominate the statistic.

### Hand/finger counting

HSV skin-color threshold `[0,30,60]..[25,180,255]`, morphology, contour area
0.5%–35% of image, aspect 0.6–2.2, and at most two contours define “hands”
(`agent/forensic.py:1042-1064`). Convexity defects deeper than 12 pixels are
counted plus one; counts `<3` or `>6` flag only when count is positive
(`agent/forensic.py:994-1028,1077-1099`). This is not hand detection or finger
recognition. Skin tone, color balance, sleeves, faces, body regions, scale,
closed hands, foreshortening, occlusion, jewelry, and background objects cause
misses/miscounts. Phase 3 correctly keeps it screening-only for regions
(`decision_engine.py:135-136`).

### Noise and frequency

Noise is `gray - GaussianBlur(gray,5x5)` with global standard-deviation thresholds
`<1.5` and `>30`. FFT uses mean log magnitude in a central 40x40 square divided
by the top/bottom 10 rows; `>100` flags (`agent/forensic.py:455-500`). These
features are highly dependent on resolution, JPEG quality, denoising,
sharpening, resizing, flat content, depth of field, sensor ISO, and crop size.
They are neither camera-noise residual analysis nor GAN fingerprint detection.
The clean text “No GAN fingerprints” overstates what was tested
(`agent/forensic.py:513-514,1582`). Frequency/noise and texture/ELA are
correlated through compression and resampling.

### ELA

The image is re-saved as JPEG quality 90, absolute RGB difference is multiplied
by 10, mean `>15` and fraction of channel samples `>50` exceeding 20% are flagged
(`agent/forensic.py:345-380`). It is correctly disabled for native non-JPEG
formats (`agent/forensic.py:412-447`). For JPEGs, unknown original quality,
multiple saves, local texture, chroma subsampling, camera processing, social
recompression, and uniform global edits confound it. A clean ELA result cannot
prove authenticity; the code partly acknowledges this at lines 394-398.

### Face artifact detection

Face localization uses YuNet then Haar then a skin/contour fallback. For each
face, it compares inner-face Laplacian variance to only top/bottom border strips,
flags ratio `>15`, flags global grayscale standard deviation `<8` as smooth
skin, and uses Haar eye count 0 or >3 (`agent/forensic.py:529-644`). Depth of
field, crop boundary, motion blur, beauty filters, low resolution, complexion,
lighting, expression, glasses, occlusion, and detector errors create false
positives or noncoverage. “No face-swap or deepfake artifacts” at confidence 70
when these checks are clean (`agent/forensic.py:666-668`) is broader than the
implemented tests support.

### Correlation/applicability summary

- Face asymmetry, eye color, catchlight, ear texture, smooth skin, and the
  lighting statistic share face localization, pixel intensities, pose, and
  illumination; they are not independent observations.
- Noise, texture CV, edge-density variation, FFT, and ELA share compression,
  resolution, sharpening, and resampling causes.
- Global methods are applied across heterogeneous backgrounds/materials.
- A document gate exists, but standalone-photo applicability is treated as
  sufficient even when face/eye/pose coverage is incomplete.

## 3. Forensics Agent scoring audit

### `forensics_score`

The score starts at 85 (`agent/forensic.py:1735-1739`). For every non-noise flag:

- critical: -20 each, uncapped;
- moderate: -10 each, total moderate cap -30;
- minor: -5 each, total minor cap -15;
- two populated evidence dimensions: additional -5;
- three or more dimensions: additional -15;
- errored module: -10 each, cap -25;
- if no critical flag exists, final score cannot fall below 45;
- clamp to 0–100.

Exact logic: `agent/forensic.py:1713-1803`.

The “corroboration bonus” is a further deduction, not a positive bonus. Dimension
mapping is at `agent/forensic.py:1660-1687`; bonus constants and application at
`agent/forensic.py:1689-1690,1764-1777`.

Important defects:

- `LIGHTING_DIRECTION_SEVERE` is critical solely by keyword.
- Asymmetry/eyes/ears are grouped as `facial_symmetry`, while lighting/texture/
  edges are `structural_texture`; correlated measurements can therefore earn a
  cross-dimension bonus.
- Unknown flags become an `other` dimension and can increase corroboration.
- Module failures reduce an authenticity-oriented score even though absence of
  coverage is not evidence of manipulation.

### `media_authenticity`

At `agent/forensic.py:1806-1832`:

- score `<40`: image is `MANIPULATED` only with at least two critical
  dimensions; otherwise `UNCERTAIN`;
- score `>=70`: `AUTHENTIC` unless there is >=1 critical dimension, >=2 moderate
  dimensions, >=3 dimensions of any severity, or one moderate plus two minor;
- otherwise `UNCERTAIN`.

For images, even an `AUTHENTIC` result is downgraded to `UNCERTAIN` unless C2PA
is valid or the hash lookup says `VERIFIED_AUTHENTIC`
(`agent/forensic.py:2570-2580`).

### `confidence`

`compute_confidence` counts findings dictionaries as modules, treats `ok` and
`skipped` as resolved, counts flag severities, selects a manual base (55–95),
then multiplies it by `0.5 + 0.5*coverage_ratio`
(`agent/forensic.py:1835-1870`). It is not a probability and has no empirical
calibration. Notably, a skipped module increases coverage. A single critical
flag starts at 76; critical+moderate starts at >=82; this makes >=85 possible by
counting manually classified flags, not measured predictive performance.

Per-finding explainability confidence is independently hardcoded as critical
90, moderate 70, minor 50 (`agent/forensic.py:1978-1986`). Thus the severe
lighting display confidence 90 is assigned by taxonomy, not data.

### `evidence_strength`

At `agent/forensic.py:1873-1884`:

- none: no populated dimensions;
- strong: >=2 critical dimensions, or critical+moderate;
- moderate: >=1 critical, >=2 moderate, or >=2 dimensions;
- weak: everything else.

This inherits the unvalidated severities and independence/correlation errors.

### Whole-image versus region duplication

- The Forensics Agent's `forensics_score` uses only `all_flags` from whole-image
  modules; region findings are deliberately not appended and therefore are not
  double-counted in that score (`agent/forensic.py:2247-2299,2562-2568`).
- The Decision Engine rejects a region family already present in whole-image
  `all_flags` (`decision_engine.py:101,145-146`). This blocks direct same-family
  whole/region duplication.
- Remaining issue: the engine sums accepted support per region up to 30 without
  de-duplicating the same evidence family across overlapping/different regions
  (`decision_engine.py:158-168,189-190`). Region detection suppresses overlap but
  does not establish statistical independence. This can inflate diagnostic
  support, though region-only support still cannot change the final category.

## 4. Phase 3 Decision Engine coverage

### Reachability table

| Final category | Exact source condition | Threshold / precedence | Practical result |
| --- | --- | --- | --- |
| `Needs Review` | ingestor unavailable/failed, custody mismatch; context conflict; official-source corroboration without media proof; or no stronger branch | first branch for custody; otherwise default (`decision_engine.py:360-362,373-388`) | Dominant outcome for ordinary uncredentialed photos and region-only findings |
| `Likely Manipulated` | strong forensic verdict **or** completed invalid C2PA | forensic class in `{MANIPULATED, LIKELY_MANIPULATED, DEEPFAKE, AI_GENERATED}` and confidence >=85; or C2PA present + verification `INVALID` + execution completed (`decision_engine.py:232-245,363-368`) | Invalid credentials are sufficient; current still-image pixel path is not realistically reachable |
| `Misleading Context` | at least one claim group has trusted-domain contradiction, no support, verdict only debunked/contradicted, confidence >=65 | branch after manipulation; high confidence only with >=2 contradicting domains, confidence >=75, trusted provenance, and no context conflict (`decision_engine.py:257-274,369-372`) | Reachable if live/connected evidence succeeds |
| `Likely Authentic` | fully trusted C2PA provenance | signature+binding valid, applicable verification, trusted credential, matching integrity, `C2PA_VERIFIED/VALID`, no declared generative AI; reached only after no manipulation/contradiction/conflict (`decision_engine.py:218-230,376-379`) | Not reachable for ordinary authentic photos without C2PA |

### Specific questions

- **Authentic without C2PA:** no. Clean checks add zero support and even the
  Forensics Agent's `AUTHENTIC` class does not select the category
  (`decision_engine.py:174-199,376-388`; regression at
  `tests/test_phase3_evidence_policy.py:58-66`).
- **Manipulated without metadata/external references:** only if the Forensics
  Agent itself emits a qualifying class at >=85. With current still-image
  critical signals, this is practically blocked as described above. Tests make
  it reachable by injecting `MANIPULATED, confidence=90`, not by demonstrating
  a real labeled image (`tests/test_phase3_evidence_policy.py:141-148`).
- **Region-only restriction:** region evidence can add 5 per applicable family,
  cap 20 per region/30 total, but the verdict selection never consumes
  `region_points`; therefore it always remains `Needs Review` absent another
  decisive channel (`decision_engine.py:158-168,189-190,357-388`). This prevents
  both false escalation and any valid region-localized detection. Whether the
  missed detections are accurate is unvalidated because there is no labeled
  region dataset.
- **Invalid credentials versus pixel manipulation:** conflated in the selected
  category and `media_authenticity_assessment` (`decision_engine.py:363-366,
  405-414`), despite policy documentation acknowledging that no pixel technique
  was detected (`docs/phase3-evidence-policy.md:25-29`).
- **Excessive abstention:** confirmed as a policy/coverage consequence. It is not
  yet quantifiable as an error rate, but the reachable-state analysis proves
  that all uncredentialed authentic photos and all nonqualifying/region-only
  manipulation evidence abstain.

## 5. Preliminary evaluation

### Available labels

`tests/image_evaluation_manifest.json:14-25` identifies
`adobe-20220124-C.jpg` as a `verified_control_only` official C2PA public-test
asset with an expected SHA-256. It explicitly does not label depicted pixels as
authentic, AI-generated, or manipulated. All seven other manifest entries are
`unverified` (`tests/image_evaluation_manifest.json:32-82`). The evaluator
correctly records zero labeled A–D examples and no accuracy
(`tests/run_image_evaluation.py:320-343`). Canonical images are derived pipeline
artifacts, not independent examples (`tests/run_image_evaluation.py:326`).

### Unchanged Phase 3 execution evidence

The current test suite was run unchanged:

```text
Ran 109 tests in 8.518s
OK (skipped=1)
```

The Adobe control exercised the current ingestion/provenance/decision path:

- ground truth/source: official C2PA test asset and hash from the manifest;
- C2PA: signature and asset binding valid, credential untrusted
  (`C2PA_VALID_UNTRUSTED` / `VALID_UNTRUSTED`);
- accepted authenticity support: 0, because signer trust is not established;
- final verdict in the current integration path: `Needs Review`, support
  `{authentic:0, manipulated:0, misleading_context:0}`;
- this is the correct Phase 3 trust-semantics behavior for the available control,
  but it is not a content-classification true positive or true negative.

The preserved Phase 3 diagnostic run for `chek.jpeg` and
`carson-screenshot8_0.png` (`result/phase3-validation.json`) reports both as
`Needs Review`, with zero accepted support. Severe lighting and other crop
signals were retained as non-decisive screening signals. Both images are
unlabeled, so those outcomes cannot be counted as correct, false positive, or
false negative.

### Metrics that can and cannot be reported

| Measure | Result |
| --- | --- |
| Independently labeled A–D images | 0 |
| Content-class coverage | Not measurable |
| Abstention on labeled A–D images | Not measurable |
| Accuracy / precision / recall | Not measurable |
| False positives / false negatives | Not measurable |
| Provenance-control behavior | 1 control exercised; valid-but-untrusted correctly abstains |
| Software regression status | 109 passed, 1 skipped |

Running all unlabeled fixtures again would create fresh predictions but no valid
evaluation information, so prior evaluation files were preserved and filenames,
logos, test names, and heuristic outputs were not promoted to ground truth.

## 6. Operational blockers

### Restricted proxy / DuckDuckGo

Proxy environment variables (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, plus Git
variants) are set; the values were inspected only as configured/redacted. WinHTTP
reports direct access, but Python Requests honors the environment proxy. An
unchanged live `_run_ddg_search` call returned `SEARCH_FAILED` because the proxy
endpoint `127.0.0.1:9` timed out. No bypass or setting change was attempted.

The implementation uses a two-failure circuit breaker and a 300-second cooldown
(`agent/crossReff.py:422-466`), so repeated routed queries may produce no HTTP
request after the breaker opens. Current blocker: live DuckDuckGo retrieval is
unavailable under the restricted proxy.

### Local reference store

`data/reference_images.json:1-4` contains `"references": []`. The code therefore
returns `NO_REFERENCE_DATABASE` (`agent/reference_images.py:61-76,169-174`).
Whole-image and region perceptual matching have no operational coverage.

### Frontend

The existing `frontend/.next` build artifact is present (last modified
2026-11-29 16:29 local). A non-emitting current TypeScript check completed with
exit code 0 (`tsc --noEmit --incremental false`). A fresh `next build` was not
run because this phase requested read-only inspection and it would rewrite build
artifacts. Therefore source type-check status is confirmed; fresh production
bundle status is not independently revalidated in this audit.

## 7. Prioritized minimal fixes (recommendations only)

No fix is implemented here.

1. **P0 — remove decisive semantics from the lighting statistic.** Stop calling
   it illumination direction, severe, synthetic/composited, critical, confidence
   90, or high reliability until it is replaced or validated on independently
   labeled natural/manipulated data. This removes the largest demonstrated false-
   positive driver.
2. **P0 — gate face-derived checks by reliable landmarks/coverage.** Do not score
   facial asymmetry without reliable bilateral eye/landmark coverage; add pose,
   size, occlusion, and single-subject applicability gates. Propagate partial
   coverage from face localization into the AI-heuristic module.
3. **P0 — separate credential integrity from pixel manipulation in the verdict.**
   A completed invalid C2PA should report provenance/credential failure, not by
   itself claim likely pixel manipulation.
4. **P1 — stop presenting manual rule scores as confidence.** Rename them to
   rule strength/coverage, or calibrate against held-out labeled data. Remove
   hardcoded 90/70/50 evidentiary confidence until calibrated.
5. **P1 — revise independence groups.** Treat face symmetry, eye color,
   catchlight, ear/cheek texture, and lighting as correlated when driven by the
   same face/pose/illumination; likewise group compression/resampling-dependent
   ELA/noise/FFT/texture/edge signals. Do not let unknown flags create an
   independent `other` bonus.
6. **P1 — decide a validated path for uncredentialed media.** The present policy
   guarantees abstention for ordinary authentic photos and nearly all localized
   manipulations. Any relaxation should follow, not precede, a labeled benchmark
   with explicit coverage and false-positive targets.
7. **P1 — build a small licensed benchmark first.** Include camera-original
   photos across pose/light/texture; documented generator outputs; original/edit
   pairs with masks; and genuine-image/false-caption pairs with authoritative
   sources. Preserve hashes, licenses, and label provenance.
8. **P2 — prevent cross-region duplication.** Deduplicate evidence families and
   source pixels across regions, not only against whole-image families.
9. **P2 — correct evidence wording.** Replace “GAN fingerprints,” “deepfake
   artifacts,” and similar broad clean claims with the exact simple statistic
   that ran and its known applicability limits.

## 8. Remaining blockers and unvalidated assumptions

### Confirmed bugs/limitations

- lighting statistic/description/reliability mismatch;
- asymmetry scored despite incomplete eye coverage;
- manually assigned, uncalibrated confidence;
- correlated face/lighting and compression families treated as independent;
- invalid C2PA mapped to a manipulation category;
- no authentic verdict path without trusted C2PA;
- region evidence cannot select a manipulation verdict;
- still-image high-confidence manipulation path is not realistically produced by
  current emitted critical dimensions;
- empty reference store;
- DuckDuckGo blocked by restricted proxy.

### Unvalidated assumptions (not claimed as bugs)

- Whether a revised region-only path would improve accuracy: no labeled region
  data exists.
- Whether any numeric replacement thresholds are appropriate: no calibration
  dataset exists.
- Whether the two user-supplied standalone photographs are authentic or
  manipulated: no independent labels/source records were supplied.
- Actual false-positive and false-negative rates of every heuristic and final
  verdict: unmeasurable with current fixtures.
- Fresh Next.js production bundling: not rerun in this read-only phase.

Audit stops here pending approval. Phase 4 was not started and no pretrained
image-manipulation classifier was introduced.
