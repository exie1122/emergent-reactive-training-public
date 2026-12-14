# Generalist vs doghair specialist, result, 2026-10-21

I compared one policy trained on three tasks (the generalist) with a policy trained only on forest (the doghair specialist), three seeds each.

Q1, forest: mixing costs forest skill. A Wilcoxon signed-rank test over the 96 doghair cases gives p = 1.6e-12. The specialist is ahead on 74 cases, the generalist on 7, and 15 are tied. Arm totals: generalist 72.3, specialist 120.3 of 288 (three models × 96, three-snapshot means). Both arms settled (median snapshot change 3.5 and 8; the bar is 9).

Q2, office and two-door: not learned on either. Office: generalist 5.8 / 32 against the specialist's zero-shot 3.1 (1.9×, below the 25% bar). Two-door: generalist 9.7 / 24 against the specialist's zero-shot 10.6 and the reference's 24. Every one of the six models takes the same doorway every time and succeeds only when the other one is blocked, so two-door scores are side bias, not choice.

The test and its bars were declared on 2026-10-21 at 18:36 PDT, before training started. The evaluation driver, `tools/visfly_stereo/rt/generalist_eval.py`, was written after training launched and before any scored flight. The run was 2,736 flights on CPU, 22:27-23:25 PDT. Dev cases only. The holdout was untouched.

## Integrity

- The reference reproduced. The 24/24 two-door policy flew 24/24 in the driver's two-door environment, on CPU, with the archived outcome and step count on every case (the archive was flown on CUDA).
- Training checks passed for all six runs. Each reached its total step count, every update's learning rate equals the schedule (constant 3e-4, then linear to 0 over the final 20%), and every scored checkpoint is finite, with optimizer rates matching the schedule and configs matching the declaration.
- Configs differ between arms only in the declared task-mix and budget keys, plus the checkpoint interval, a budget key the declaration's list omitted.
- Every flight's saved CPU actions replay byte for byte. Checkpoints, suites and sources were unchanged during the run.
- One environment per suite, shared by every model: doghair in the specialist's env, office in the generalist's training env, two-door in the reference audit's env (terminal plane on, 500 steps).

## Forest (doghair 96, three-snapshot means)

| Seed | Generalist (590k / 595k / 600k) | Specialist (190k / 195k / 200k) |
|---|---|---|
| s1 | 62.3 (63 / 60 / 64) | 9.7 (7 / 8 / 14) |
| s2 | 10.0 (15 / 6 / 9) | 66.3 (89 / 25 / 85) |
| s3 | 0.0 (0 / 0 / 0) | 44.3 (49 / 39 / 45) |
| Arm total | 72.3 | 120.3 |

Per-seed pairs 1–2: the seed does not carry over between arms (generalist s1 is the strongest generalist, specialist s1 the weakest specialist). Seed spread within an arm (0–62, 10–66) is as large as the arm difference, as the 0–80/96 per-model spread measured before predicted. The per-case test still finds the difference because it holds across most cases.

By scene texture (arm mean per model, of 32 each):

| | rich | low contrast | repeated |
|---|---:|---:|---:|
| generalist | 12.4 | 0.8 | 10.9 |
| specialist | 16.0 | 7.7 | 16.4 |

The gap is largest on low contrast, where the learned policy's advantage over the classical method lives (see the [2026-10-15 low-contrast benchmark](LOWCONTRAST_BENCHMARK_RESULT_20261015.md)).

Settling: generalist median change 3.5 (two scoring models), specialist 8.0. Specialist s2 swung 89 → 25 → 85. The arm stays under the 9 mark, but only just.

For scale (same 96 cases, three-snapshot means): the best previous model, a recurrent s2 from 2026-10-04, scored 89.0; the deployed lineage s6 63.7; tuned VFH+ 48. Generalist s1 (62.3) is at the s6 level.

## Office (32 cases) and two-door (24 cases)

| | Office (3 models) | Two-door (3 models) |
|---|---|---|
| generalist | 7.7 / 5.7 / 4.0, mean 5.8 | 9.3 / 12.0 / 7.7, mean 9.7 |
| specialist (zero-shot) | 2.0 / 3.7 / 3.7, mean 3.1 | 9.3 / 12.0 / 10.3, mean 10.6 |
| bar for "learned" | ≥ 2× specialist and ≥ 8 | ≥ 2× specialist and ≥ 6 |
| reference | n/a | 24 |

Two-door is side bias. Successes by blocked side, summed over three snapshots:

| model | left blocked (−1) | right blocked (+1) |
|---|---:|---:|
| generalist s1 / s2 / s3 | 28 / 0 / 23 | 0 / 36 / 0 |
| specialist s1 / s2 / s3 | 0 / 36 / 0 | 28 / 0 / 31 |

Each model always flies one side. None reads which door is blocked. The generalist trained on two-door for about a third of 600k steps and did no better than models that never saw it.

Office is guidance-mode dependent. Generalist flights (3 models × 3 snapshots): constant-direction 41 successes of 126, waypoint 11 of 162 (87 timeouts, 64 collisions). The suite is 18 waypoint and 14 constant-direction cases.

### Post hoc check of the office gap

This check was not part of the declared test. In training, generalist s2's last fifth succeeded on 45 % of office episodes, against 5.7 / 32 here. Re-flying s2 at 600k deterministically on 16 freshly sampled office episodes gave 6/16 (train layouts) and 7/16 (dev layouts), again succeeding mostly on constant-direction guidance and timing out on waypoints. So the gap comes from deterministic versus stochastic actions plus the suite's waypoint share, not an evaluation fault. The exploration noise in training appears to unstick the policy at waypoints.

## Training (descriptive)

Step shares: generalists forest 0.33–0.35, office 0.33–0.39, two-door 0.26–0.34 (so the "less forest practice" caveat does not apply). Training success, last fifth of episodes:

| model | forest | office | two-door |
|---|---|---|---|
| generalist s1 | 32 / 89 | 19 / 96 | 6 / 98 |
| generalist s2 | 7 / 119 | 45 / 100 | 6 / 102 |
| generalist s3 | 0 / 105 | 11 / 110 | 2 / 93 |
| specialist s1 / s2 / s3 | 6 / 87, 23 / 85, 44 / 104 | | |

Generalist two-door training success uses the historical success rule (the generalist env has no terminal plane). Scoring used the terminal plane, as declared.

## What this does and does not show

- At this budget (600k total, about 200k per task), one policy for three tasks lost forest skill against a forest-only policy given the same forest steps, mostly on low contrast, and learned neither office nor two-door to the declared bar.
- Two-door did not transfer from the 24/24 recipe. The declared differences (644-step episodes, collision 100, the 80×40 observation and multiscale encoder) and the mixing are confounded. This run cannot say which matters.
- Seeds specialised only in training success. In this evaluation s1 is best on both forest (62.3) and office (7.7 vs 5.7 for s2), so the evaluation does not show seeds specialising.
- Q1's per-case test conditions on these six models. The arm gap comes mostly from generalist s3 (0 on all forest cases) and specialist s2, which supplies 63 of the specialist arm's 69 low-contrast successes over three snapshots (the other five models: 13). With three seeds per arm, interference cannot be told apart from the seed lottery. The verdict is unchanged.
- Simulation only, exact simulator velocity, dev cases. The office family is new and unvalidated against real offices.

A demonstration video was made with `tools/visfly_stereo/rt/office_video.py`. Its flight was selected by rule, and it is not a benchmark.
