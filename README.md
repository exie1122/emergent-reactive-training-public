<h1 align="center">Emergent Reactive Training</h1>

Can a drone remember an obstacle after it disappears from stereo depth? I train a recurrent controller
with reinforcement learning and compare it with a matched controller whose memory resets at every step.

<p align="center">
  <img src="docs/figures/best_model_weave.gif" width="720" alt="A simulated drone weaves between tree trunks, with a depth visualization in the lower left.">
</p>

This repository contains the policy networks, PPO learner, procedural environments, and selected experiment records.
The examples below run on a CPU with synthetic inputs. All reported flight results are from simulation.

## Hardware showcase

<p align="center">
  <a href="https://ethanxyz.com/#teardown">
    <img src="https://ethanxyz.com/media/depth-camera/teardown-poster.webp" width="720" alt="Open the interactive 3D teardown of the quadcopter and its front-mounted stereo camera">
  </a>
  <br>
  <a href="https://ethanxyz.com/#teardown"><strong>Explore the drone in 3D →</strong></a>
</p>

## Results (October 15, 2026)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/lowcontrast_benchmark_dark.svg">
  <img src="docs/figures/lowcontrast_benchmark_light.svg" width="720" alt="Successful flights out of 96 held-out forest layouts. Low contrast: learned 41.3, best classical 12. Repeated pattern: learned 72.3, best classical 63. Rich texture: learned 73.3, best classical 87.">
</picture>
</p>

The October benchmark used 96 held-out forest layouts. The policy used a velocity estimator trained with
true velocity as its only supervised target. The classical controllers received exact position and velocity.
On low-contrast bark, stereo depth often failed.

- The learned policy averaged 41.3 finishes out of 96 across three checkpoints.
- The classical planner chosen before the test (VFH+ with a remembered map, given exact position and velocity)
  succeeded on 4. The difference is significant at p < 0.00001.
- The best classical result was 12, from a stronger stereo front end I built for this test.
- With a perfect map, 88 of the 96 layouts are flyable.

The best classical planner won on rich textures (87 against 73.3). The learned policy led on repeated patterns
(72.3 against 63). The [benchmark report](docs/audits/LOWCONTRAST_BENCHMARK_RESULT_20261015.md)
describes the comparisons and their limits.

These results apply to the historical forest layouts. A later check found straight paths through some forest
generators that a controller could follow without camera input. A finish count alone cannot establish use of vision
or memory.

## Newest model (December 15, 2026)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/december_model_dark.svg">
  <img src="docs/figures/december_model_light.svg" width="720" alt="Successful flights out of 32 unseen forest layouts. Rich texture: newest 27, previous best 28. Repeated pattern: newest 20, previous best 19. Milder low contrast: newest 25, previous best 19. Severe low contrast: newest 5, previous best 3. A straight line flown without the camera finishes 4 of 32 practice layouts.">
</picture>
</p>

Both models trained and flew in rebuilt forest layouts that remove most of the straight paths mentioned above. The
newest model was trained on all four bark textures; the previous best never trained on the milder low-contrast bark.
I chose the newest model with a rule fixed before testing (the best checkpoint on practice layouts), then compared
it with the previous best on 32 new layouts that neither model had flown.

- On rich, repeated and milder low-contrast bark it finished 72 of 96 flights. The previous best finished 66.
- Matched layout by layout, that overall difference could be chance (p = 0.44, a check added after the test).
- Its clearest gain is on milder low contrast: 25 against 19 of 32 (p = 0.18, not significant). There it crashed
  about once every 84 m, against 41 m for the previous best, and it flew more slowly (0.86 against 0.96 m/s).
- Severe low contrast is still unsolved (5 and 3 of 32). A straight line flown without the camera finishes about
  4 of 32 practice layouts per texture.

Both models received exact simulated velocity, while the October policy used a velocity estimator. These numbers are
therefore not comparable with the October benchmark. This model has not been compared with the classical controllers
or flown with the estimator yet.

## Memory tests

- The tests with hidden trunks, branched forests and falling snow found no clear benefit from memory
  ([snow test](docs/audits/RT_SNOW_FLIGHT_RESULT_20261125.md), November 25).
- The controller has not flown on the real aircraft yet ([defect 40](docs/defects/DEFECT_040.md)).

## Observed behaviour

These observations alone do not establish that the policy uses memory.

- It brakes near obstacles ([behaviour tests](docs/RT_BEHAVIOR_FULL_RESULTS_20260909.md)).
- It weaves between trunks.
- It hovers or stops short when the reward makes that a better bet than risking a crash
  ([analysis](docs/audits/RT_HOVER_ANALYSIS_20261123.md)).
- Given two doors, it always takes the same one and only succeeds when the other is blocked
  ([result](docs/audits/RT_GENERALIST_RESULT_20261021.md)).
- A probe could decode a hidden trunk’s location from some recurrent models ([decode](docs/audits/RT_HIDE_MEMORY_DECODE_RESULT_20261022.md)),
  but none has been shown to use that to fly better.

## Comparison with DiffPhysDrone (September 2026)

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/sjtu_benchmark_dark.svg">
  <img src="docs/figures/sjtu_benchmark_light.svg" width="720" alt="Doorway successes out of 24, both on our stereo depth. At a 0.5 m/s request: ours 24, SJTU / DiffPhysDrone 15. At 1.0 m/s: ours 24, SJTU / DiffPhysDrone 17.">
</picture>
</p>

I flew SJTU's released DiffPhysDrone checkpoint zero-shot in my simulator through an adapter, so this measures how
well it transfers to my setup rather than how good it is in its own
([details](docs/audits/RT_DIFFPHYS_SPEED_CORRECTION_RESULT_20260923.md)).

## Try it locally

Use Python 3.10 or later in a virtual environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python tools/visfly_stereo/rt/check_snapshot.py
python tools/visfly_stereo/rt/test_low_contrast_mild.py
```

The first check compares the recurrent policy and its memoryless control on synthetic input and generates a forest layout.
The second checks texture generation and the evaluation suite. Neither command trains a model.

## Scope of this snapshot

- [Policy networks](tools/visfly_stereo/rt/models.py) and [PPO](tools/visfly_stereo/rt/ppo.py) operate on prepared tensors.
- [Forest tasks](tools/visfly_stereo/rt/forest_task.py) and [scene geometry](tools/visfly_stereo/rt/scenes.py) generate simulated layouts. The general scene generator uses an illustrative stripe spacing.
- [Experiment configurations](configs/) are historical references with backend selection removed.
- [Research hypothesis](docs/HYPOTHESIS.md) describes the memory comparison and the separate velocity estimation work.

Camera processing, the integrated flight simulator, aircraft software, weights and raw flight records are outside
this release. The reported benchmarks cannot be reproduced end to end from this snapshot.
