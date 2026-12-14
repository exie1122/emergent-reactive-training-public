# Falling snow, step 2: flight evaluation, result 2026-11-25

The protocol was fixed before any scored flight. This was evaluation only: nothing was trained, and I flew existing
models on sighted dev cases. Both arms used exact simulator velocity (a declared assumption). The run had 15,360
flights and finished cleanly.

Snow is simulated as falling flakes in the rendered images, which then pass through the same stereo depth and pooled
depth observation as clear flights.

Vocabulary (as in the protocol):
- R: the recurrent GRU policy.
- M: its matched memoryless control.
- K: kept fraction, the snow successes divided by the clear sighted successes for the same model.
- D: K(R) − K(M) for a seed pair.
- C0: clear flights with the simulated sensor noise reseeded. This shows how much K moves from noise alone.
- S1: 1,000 flakes/m³, bright flakes, daylight (the primary condition).
- S2: 300/m³. S3: 3,000/m³. S4: dim flakes. S5: dusk light. S2-S5 are flown at 600k only.

## Verdicts (fixed in the protocol)

- Primary: "no difference shown." D was positive in 4 of the 8 informative pairs and negative in 4. Median
  D = −0.06. Exact one-sided Wilcoxon for R > M: p = 0.73; for M > R: p = 0.32. Sign test 4-4.
- Snow cost check: median K over the 16 models is 0.66, below 0.95. So "moderate snow barely affects these
  policies" is not stated. Moderate snow costs the median model about a third of its successes.
- Settling: the median change between S1 snapshots is 4 of 96, under the limit of 9, so the comparison is
  settled.
- C0 (no verdict): median K₀ = 0.99, median D₀ = +0.04 (Wilcoxon p = 0.23). A fresh noise draw alone costs
  nothing, so the S1 losses come from the snow, not from the reshuffled noise.
- Integrity: the source code was unchanged from start to end of the run. All five pre-run checks passed (G1:
  288/288 clear flights identical to the archive).

As the protocol says, a null result here says little about memory. Under the protocol's consequence rule, snow stays
an evaluation stress test, and its cost is a robustness result for the system.

## Per pair (S1, mean of 590k/595k/600k)

| pair | R clear → snow | K(R) | M clear → snow | K(M) | D | D₀ (C0) |
|---|---|---|---|---|---|---|
| s1 | 57.3 → 74.7 | 1.30 | 49.3 → 59.7 | 1.21 | +0.09 | −0.07 |
| s2 | 42.7 → 30.0 | 0.70 | 47.7 → 25.7 | 0.54 | +0.16 | +0.08 |
| s3 | 55.0 → 66.0 | 1.20 | 52.3 → 6.0 | 0.11 | +1.09 | +0.07 |
| s6 | 68.7 → 42.7 | 0.62 | 27.3 → 23.0 | 0.84 | −0.22 | +0.01 |
| s7 | 58.3 → 36.3 | 0.62 | 48.0 → 23.7 | 0.49 | +0.13 | −0.09 |
| s9 | 46.3 → 30.7 | 0.66 | 64.7 → 75.0 | 1.16 | −0.50 | −0.01 |
| s11 | 26.7 → 3.3 | 0.13 | 57.7 → 59.7 | 1.03 | −0.91 | +0.07 |
| s12 | 35.0 → 9.0 | 0.26 | 41.0 → 27.3 | 0.67 | −0.41 | +0.18 |

Clear and snow figures are successes out of 96. The spread is the seed-to-seed spread seen in every campaign. The
models range from losing almost everything (M s3 to 6, R s11 to 3) to gaining (R s1 +17, M s9 +10). Which arm
does better depends on the seed, not on the arm.

## Reported with the primary (no verdicts)

Lost and gained flights (same case and snapshot, clear → S1):
- R lost 544 and gained 252; M lost 532 and gained 268. Both are strongly net losses (sign p < 1e-20).
- Clear → C0 is balanced: R 311/326, M 221/203.

Failure types, S1 against clear (16 models, 3-snapshot means summed):
- R: collisions 377 → 468, time-outs 1 → 7.
- M: collisions 315 → 363, time-outs 65 → 105.
- Most of the loss is extra collisions, which points to flakes being mistaken for gaps or trunks being masked, not
  to braking.
- The exception is M s3, whose time-outs rose from 7 to 66 of 96. It stops and hovers in snow, which looks like
  phantom braking.

By texture (S1, summed over models in each arm):

| texture | R clear → snow | M clear → snow |
|---|---|---|
| rich | 172.7 → 125.7 | 196.7 → 141.3 |
| repeated | 167.0 → 128.7 | 185.3 → 111.0 |
| low contrast | 50.3 → 38.3 | 6.0 → 47.7 |

The median K is 0.73 on rich, 0.73 on repeated and 1.0 on low contrast. Rich and repeated trunks lose about a
quarter to a third of their successes. On low contrast the models that score at all tend to gain: R s1 goes from
6 to 18 at 600k, and from 6 to 27 at 3,000/m³. I have not tested why.

## Descriptive: dose and light (600k, no verdicts)

| condition | median K (16 models) | median K(R) | median K(M) | successes R / M (clear 388 / 378) |
|---|---|---|---|---|
| S2, 300/m³ | 0.98 | 0.98 | 0.98 | 382 / 377 |
| S1, 1,000/m³ | 0.65 | 0.61 | 0.84 | 285 / 312 |
| S3, 3,000/m³ | 0.13 | 0.10 | 0.21 | 179 / 182 |
| S4, dim flakes | 0.84 | 0.84 | 0.87 | 329 / 332 |
| S5, dusk | 0.31 | 0.39 | 0.18 | 231 / 160 |
| C0, re-noised clear | 0.99 | 0.98 | 1.01 | 389 / 381 |

- Density: light snow (300/m³) is harmless. Moderate snow costs about a third. Heavy snow (3,000/m³) breaks most
  models, though R s1, R s3 and M s9 still keep 57-85 of 96.
- Contrast: dim flakes cost much less than bright ones.
- Light: dusk costs much more than daylight.
- Arms: R and M move together at every density. S5 is the only condition where the arm totals separate (231
  against 160). It is one snapshot and descriptive only.
- The models that hold up in heavy snow (R s1, R s3, M s9, and M s11 partly) are mostly the same ones that gain on
  low contrast at S1.

## What this means

- Memory: there is no sign that existing recurrent policies discount short-lived phantoms better than memoryless
  ones. The test could only detect a large and consistent difference. Snow-trained models were not tested.
- System: moderate bright snow in daylight costs the current policies about a third of their successes, and
  heavy snow or dusk light breaks most of them. Light snow and dim flakes are tolerated. This rests on the
  simulated snow, whose flake brightness against the simulated forest is the largest unknown.
- Next: test the real stereo camera in falling snow before claiming the simulation is what snow looks like.
  Snow in training was conditional on a positive primary, so it is not a consequence of this result.
- Simulation only.
