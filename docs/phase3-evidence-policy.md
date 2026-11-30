# Phase 3 evidence policy

The Decision Engine reports three independent policy support scores from 0 to
100. They are not probabilities, do not describe percentages of image content,
and are not normalized to sum to 100. Zero means that no qualifying evidence
was established for that category.

## Evidence channels

Cryptographic provenance, pixel forensics, visual reference linkage, textual
claim verification, and contextual contradiction remain separate. Evidence in
one channel cannot silently authenticate another channel. In particular, a
reference-image match establishes linkage only, while claim corroboration says
nothing about the uploaded pixels.

## Provenance rules

- Valid signature + valid asset binding + trusted signer + matching input hash
  + no generative-media declaration: 80 authentic-support points.
- A valid but untrusted credential: zero authentic-support points. Its
  cryptographic validity is retained diagnostically.
- Hash continuity, EXIF/camera metadata, missing metadata, and a clean hash
  lookup add zero authenticity support.
- A completed invalid signature or asset-binding verification: 70 manipulated-
  support points in the provenance-integrity channel. This does not claim that
  a particular pixel-editing technique was detected.

The authentic-support rule is capped at 80 because even trusted, asset-bound
provenance does not establish the truth of a depicted event or caption.

## Forensic rules

- A whole-media `MANIPULATED`, `LIKELY_MANIPULATED`, `DEEPFAKE`, or
  `AI_GENERATED` verdict with confidence at least 85: 80 manipulated-support
  points.
- Clean checks, missing anomalies, and unavailable/skipped modules: zero.
- Region detection confidence is routing confidence only and never contributes
  manipulation support.

Region findings must come from a completed region classified as photographic.
Flags are grouped into face geometry, lighting, texture/blending,
noise/frequency, hand geometry, and other. Repeated flags from one family count
once. Face-family evidence requires complete face coverage, at least one face
at least 48 pixels in both dimensions, at least two detected eyes, and exactly
one analyzed subject so that cross-subject geometry is not conflated. Face
geometry from composite/screenshot layouts remains screening-only because crop,
resizing, and recompression can dominate these measurements. Hand
heuristics remain screening-only. Lighting is not independent by itself. A
region needs at least two applicable families before it contributes five points
per family, capped at 20 per region and 30 across all regions. A family already
used at whole-image level is rejected at region level. Region support alone is
non-decisive and cannot produce `Likely Manipulated`.

## Context rules

- A qualifying trusted-source claim contradiction: 80 misleading-context
  support points.
- Conflicting contextual evidence: 35 misleading-context points and abstention.
- Corroborated claims, missing search results, provider failure, and no claims:
  zero misleading-context support.

## Verdict policy

- Strong whole-media forensic evidence or completed invalid/tampered C2PA:
  `Likely Manipulated`.
- Qualifying trusted-source contradiction: `Misleading Context`.
- Fully trusted, valid, asset-bound provenance with matching integrity and no
  stronger conflict: `Likely Authentic`.
- All other states, including region-only support: `Needs Review`.

Contradictory strong channels are retained independently. The selected category
follows the precedence above and policy confidence is reduced when appropriate.
