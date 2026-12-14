# Corrected 1.0 m/s DiffPhys transfer collection, 2026-09-23

I collected these flights on 2026-09-23 (UTC) under a test plan declared before the run. This was evaluation only, with no training and no holdout use. All 72 flights completed in 215.99 s.

The old secondary collection passed 0.5 m/s to the external policy despite its 1.0 m/s label. It remains archived and excluded from speed-sensitivity claims. This fresh collection derives the network and decoder target from case guidance, and verifies that the saved world target has magnitude 1.0 m/s.

## Results

| Requested speed | Ours | External stereo | External ideal depth |
|---|---:|---:|---:|
| Valid archived primary, 0.5 m/s | 24/24 | 15/24 | 24/24 |
| Corrected secondary, 1.0 m/s | 24/24 | 17/24 | 21/24 |

All failures in the corrected collection are collisions; there are no timeouts. The stereo arm gains two successes and loses none relative to the primary cases. The ideal-depth arm loses three successes: geometry seed 3700003, blocked side +1 / open side −1, across all three textures. These are texture replicas of one geometric case, not three independent geometric failures. The failed ideal-depth flights end at sensing step 157 before crossing the doorway. No rotor saturation is recorded in those three flights.

By texture, external stereo scores rich 8/8, low-contrast 5/8, repeated 4/8. Ideal depth scores 7/8 in each. Ours scores 8/8 in each.

## Interpretation

Speed changes outcomes in this transfer setup. Ideal depth improves the aggregate secondary result but does not rescue every case. Measured stereo errors alone cannot explain all failures at 1.0 m/s. These flights do not identify whether the remaining failures come from policy or task distribution shift, sensing and timing adaptation, or surrogate dynamics and control. The ideal-depth rescue in the valid primary remains a result at 0.5 m/s, not a universal claim.

## Verification

- All 72/72 flights were independently re-scored from physics histories, including body clearance, collision, terminal crossing, success and timeout.
- 6,394 actions were replayed byte-exactly. Saved external targets agree with case guidance and job speed. Preprocessing, network state, observation timing, held commands and command delay all pass.
- Deliberate corruptions of success, observation timing, actor state and command delay are rejected. Checkpoint hashes pass.
- The dynamics profile is `nominal` for ours and `diffphys_roma3` with attitude gain 13 for the external policy.
- The external response residual is 0.1822464264, under the declared 0.20 gate. The surrogate dynamics have known limits. This is not a reproduction of the external authors' flight stack, and not an airframe-only causal comparison.
- Own-trajectory identity at 0.5 m/s was established earlier. This 1.0 m/s-only run correctly reports that it does not reproduce the old primary trajectory, since a different requested speed should not.

After collection I found that the test plan's wording overstated how the arms were paired on sensing delay. The arms share the same delay rule and repeat probability, not an identical realized sequence. Verification checks each flight against its own saved timing. The collector's wording is corrected; the saved collection is unchanged.

The collector is `tools/visfly_stereo/rt/diffphys_benchmark.py` and the verifier is `tools/visfly_stereo/rt/diffphys_benchmark_verify.py`. The original mislabelled collection and the earlier same-airframe September 20 benchmark remain unchanged.

## Limits

Simulation only. One doorway task family. The external policy is flown through a surrogate dynamics model, not its authors' own stack.
