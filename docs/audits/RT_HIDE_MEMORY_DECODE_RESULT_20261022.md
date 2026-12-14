# Does the recurrent state carry hidden trunks? Linear decoding probe, result 2026-10-22

The verdict, by the rule fixed in advance, is "memory carries the hidden side" (one-sided Wilcoxon over the nine recurrent models,
p = 0.006; probe validity 0.78 against the bar of 0.75). Three models carry it individually by the declared rule
(s1, s3, s5). Five have a gap whose 95 % interval is above zero (s1, s3, s4, s5, s8). The effect is modest: the
carried state reads the hidden trunk's side at a mean AUC of 0.72 against 0.68 from the same network on the current
observation alone.

It is not tied to flying well. The two best hidden-trunk flyers (s6, 49.7/96; s2, 22.0) show no gap, and s3
(0/96) shows one of the largest. The state holds information about hidden trunks in most models. That does not
translate into success, consistent with the null arm comparison (6-3, p = 0.51).

The protocol was fixed before any probe flight. The driver is `tools/visfly_stereo/rt/hide_memory_decode.py`.
This was evaluation only, on dev cases, with the holdout untouched and exact simulator velocity.

## Integrity

- 2,592 flights (nine models × 290k/295k/300k × 96 cases, trunks hidden, original noise). Every flight's success,
  collision, timeout, steps and progress equal the training evaluation's hidden flight. The recorder only reads.
- The first launch failed with a full disk and was re-run from scratch. Its partial output was deleted.
- I made one fix after the flights, before any outcome was read: `eligible()` returned a numpy bool that JSON could
  not write, so the first analysis crashed at the write. It now returns `bool(...)`. No computation changed.
- 288,033 hidden-side and 224,494 visible-side labelled steps.

## Results (three-snapshot means)

AUC measures how well a linear readout separates "hidden trunk on the left" from "on the right" (0.5 chance, 1
perfect). It is cross-validated with no case in both training and test. "Carried" is the state the actor reads.
"Current-only" is the same network on the same observation from a zero state. It sees velocity, attitude and the
previous action, so any side channel through those is in this control.

| model | hidden success /96 | carried | current-only | gap | 95 % interval | carries (rule) | visible, current-only |
|---|---:|---:|---:|---:|---|---|---:|
| s1 | 3.0 | 0.739 | 0.657 | +0.081 | +0.054, +0.107 | yes | 0.78 |
| s2 | 22.0 | 0.698 | 0.705 | −0.008 | −0.029, +0.015 | no | 0.77 |
| s3 | 0.0 | 0.747 | 0.672 | +0.075 | +0.042, +0.110 | yes | 0.81 |
| s4 | 39.3 | 0.750 | 0.701 | +0.049 | +0.036, +0.062 | no (gap < 0.05) | 0.85 |
| s5 | 22.7 | 0.760 | 0.672 | +0.088 | +0.065, +0.112 | yes | 0.78 |
| s6 | 49.7 | 0.679 | 0.675 | +0.004 | −0.020, +0.028 | no | 0.77 |
| s7 | 4.7 | 0.737 | 0.714 | +0.023 | −0.011, +0.061 | no | 0.74 |
| s8 | 8.3 | 0.703 | 0.661 | +0.042 | +0.018, +0.065 | no | 0.79 |
| s9 | 1.0 | 0.652 | 0.641 | +0.011 | −0.024, +0.045 | no | 0.73 |

Hidden success reproduces the training result exactly.

Gap by time since hiding (mean over models with samples): it tends to grow with time. For example, s5 is +0.009 at
5-9 steps, +0.057 at 10-19 and +0.120 at 20-39; s1 is +0.039, +0.077, +0.092; s4 is +0.014, +0.047, +0.061. That
is the pattern expected if the current observation's cues fade while the state keeps the information.

## What this does and does not show

- It shows that in most hide-trained recurrent models, the GRU state holds which side a hidden trunk is on, beyond
  what the network computes from the current observation, and that the excess grows after the trunk disappears.
- It does not show the state is about the trunk itself. The policy usually starts reacting while the trunk is
  still visible, so a memory of its own recent motion (its earlier swerve) also predicts the side. The current-only
  control includes the present velocity and previous action, but not the history before them. A control with the
  last several steps' proprioception as features would separate "remembers the trunk" from "remembers its own
  motion". I did not run it.
- It does not show use or benefit. Holding the information is unrelated to success here (s6 and s2 fly best
  with no gap). With s4, the swap result already showed the state steers behaviour on holdout. This probe is
  consistent with that and extends "holds" to most models, not "helps".
- The probe is weak even on visible trunks (0.78), so a linear readout misses much of what the network
  represents. A null in a single model does not mean it holds nothing.
- Simulation only, exact simulator velocity, dev cases.
