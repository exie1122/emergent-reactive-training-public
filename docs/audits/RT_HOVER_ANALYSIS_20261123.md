# Why some hide-long runs learn to hover (2026-11-23)

## Question

In the hide-long campaign, some memoryless runs stopped flying and hovered until the deadline. Why does hovering pay, when did the runs diverge, and which changes deserve a test? This is a post hoc analysis of archived simulation training records.

## Setup

The recurrent arm (R) is a GRU policy that carries state between frames. The memoryless arm (M) is the same network with its state zeroed each frame. On hidden flights, selected nearby trunks disappear from the stereo depth view but remain solid. A sighted flight is the same case with hiding off. Both arms trained hidden, with exact simulator velocity supplied and true clearance available only to the critic. Within a seed pair, only the recurrent keep-gate bias differs at initialization.

## Results

### A. What a novice is paid

At rest, the per-step reward is −0.01 for time and −0.03 for tracking the unmet 1 m/s command. A collision costs 100 and ends the flight. Finishing earns 36 plus 0.05 per unused step, on top of accumulated progress. Over 644 steps a stationary hover sums to −25.76, or −19.00 discounted at γ = 0.999. PPO bootstraps a time-out from the critic's value of the final observation, while a crash or success has zero continuation. For a stationary policy costing c per step, H = −c + γH gives H = −c/(1−γ) = −40.00. The often-quoted −11.7 → −34.0 is the blind-side case (c = 0.034 over 420 steps). A related long-hover blind-side pilot gave a mean critic prediction of −37.2. A time-out while still moving has an unknown continuation.

On 32 rich-texture doghair layouts, a scripted 1 m/s geometry-aware dodge always finished and straight cruise always crashed. An attempt that succeeds with probability p and otherwise crashes beats hovering above p* = (H−C)/(S−C). These are prices for fixed paths, not information given to a policy.

| Return convention | Successful dodge S | Straight crash C | Hover H | Success at tie | Crash at tie |
|---|---:|---:|---:|---:|---:|
| Episode sum | +87.42 | −90.52 | −25.76 | 36.4% | 63.6% |
| Discounted to episode end | +61.13 | −79.82 | −19.00 | 43.1% | 56.9% |
| Discounted with learner continuation | +61.13 | −79.82 | −40.00 | 28.3% | 71.7% |

So a novice earns more by hovering until its success rate exceeds 28.3% on these paths.

In the four failed controls' first 200k steps, 4 flights finished, 890 crashed and 691 timed out. All four finishes were s8's. Among flights ending in success or collision, success was 4/894 = 0.45%. Repricing those flights from episode summaries gives approximate discounted S = +52.1 and C = −66.9, and an illustrative threshold of 22.6% success / 77.4% crash against a settled hover at −40. This rests on only four successful paths and an approximate step reward of 2.5d/T − 0.03|1−23d/T| − 0.01 (progress d spread evenly over length T, effort and smoothness omitted).

There is no single crash-rate cutoff for all training flights. Moving time-outs add a term qU whose value U episode summaries do not identify. An earlier estimate of 18% used an undiscounted late crash at about −52 and success at +90. In an older hidden confirmation, novices making under 0.1 m/s averaged −23.5, while the 0.1–0.7 m/s bins averaged −74.2 to −80.3 (reconstructed episode sums). The paying dodge is also hard to sample: one second of white exploration noise moved the aircraft sideways by 0.032 m standard deviation, against 0.198 m from a held command and about 0.13 m needed to clear a head-on stem.

### B. When the runs diverged

Each cell gives forward/lateral log_std · entropy · critic value · time-out%/crash%. Log widths are natural logs of the pre-tanh Gaussian standard deviations. Entropy is differential entropy in nats before squashing, so it can be negative. Critic values are approximate raw reward units averaged over visited states, so no critic-accuracy claim follows. For the resumed R s5 and s8 runs, I joined parent and resume logs at 75,776 steps (and 175,776 for the second s5 resume). Rates are weighted by episodes per batch.

| Original seed and arm | 0–50k | 150–200k | 550–600k |
|---|---|---|---|
| s4 M | −.72/−.71 · 1.41 · −9 · 44/56 | −.84/−.78 · 1.22 · −43 · 90/10 | −1.30/−1.21 · .33 · −40 · 100/0 |
| s4 R | −.71/−.70 · 1.43 · −20 · 25/75 | −.69/−.67 · 1.48 · −65 · 33/67 | −.77/−.69 · 1.38 · −21 · 0/53 |
| s5 M | −.71/−.71 · 1.42 · −22 · 26/74 | −.72/−.72 · 1.40 · −48 · 55/45 | −1.11/−1.10 · .63 · −43 · 100/0 |
| s5 R | −.72/−.71 · 1.40 · −26 · 18/82 | −.72/−.70 · 1.42 · −83 · 15/85 | −.69/−.68 · 1.47 · −15 · 0/67 |
| s8 M | −.71/−.71 · 1.42 · −15 · 29/71 | −.74/−.72 · 1.39 · −64 · 45/55 | −1.01/−.92 · .90 · −45 · 63/37 |
| s8 R | −.71/−.70 · 1.43 · −13 · 43/57 | −.68/−.64 · 1.51 · −69 · 20/80 | −.90/−.79 · 1.15 · −69 · 5/86 |
| s10 M | −.73/−.71 · 1.40 · −20 · 19/81 | −.79/−.71 · 1.34 · −66 · 69/31 | −1.15/−.99 · .70 · −54 · 63/37 |
| s10 R | −.71/−.70 · 1.42 · −8 · 41/59 | −.71/−.64 · 1.49 · −63 · 26/61 | −.91/−.83 · 1.10 · −4 · 0/67 |

On the final three checkpoints, hidden/sighted mean completions per 96 were s4 R 44.0/63.3, s5 R 51.0/69.7, s8 R 13.3/21.7 and s10 R 36.7/57.3. All four M twins scored zero in both conditions. R s8 flew and sometimes finished but missed the sighted competence threshold of 24. The campaign's primary comparison showed no difference (8 informative pairs, one-sided p = 0.15625). Selecting failed twins here diagnoses a failure mode. It cannot establish a memory advantage.

The budget branches below continue M from 480k, before the parent's learning-rate decay.

| Budget branch, M only | 480–530k | 630–680k | 830–880k |
|---|---|---|---|
| s4 | −1.23/−1.13 · .49 · −39 · 100/0 | −1.41/−1.29 · .14 · −41 · 100/0 | −1.61/−1.46 · −.23 · −40 · 100/0 |
| s5 | −1.07/−1.06 · .71 · −44 · 100/0 | −1.27/−1.23 · .34 · −42 · 100/0 | −1.47/−1.40 · −.02 · −40 · 100/0 |
| s8 | −.96/−.88 · 1.00 · −50 · 56/44 | −1.05/−.97 · .82 · −48 · 45/55 | −1.14/−1.04 · .67 · −50 · 61/39 |
| s10 | −1.09/−.94 · .81 · −52 · 78/22 | −1.12/−.97 · .75 · −48 · 96/4 | −1.12/−.98 · .74 · −48 · 95/5 |

Hovering started early for s4 and intermittently for s5 and s10. I define hover as ≥80% time-outs and <4 m mean progress in a window. In 100–150k, s4 reached 92% and 0.48 m with entropy still 1.32, and hovered in every later 50k window. S5 briefly reached 85% and 2.82 m in that window at entropy 1.42, fell back to 55% time-outs, then hovered persistently from 350–400k. S10 first crossed the thresholds in 200–250k. A counterexample is M s7: 73% time-outs and entropy 1.30 at 150–200k, yet its rolling 100 episodes reached 10 successes at step 508,672 and its hidden mean was 43.7/96. An early low-entropy or high-time-out stopping rule would discard learnable runs.

Narrowing can sustain a hover. Throughout the extension, s4 and s5 had no crash or success. Their forward σ fell from .302 to .199 and from .356 to .230, while both critics approached −40. This fits a policy repeating a tolerable outcome, but does not establish causation. S10 drifted toward hovering with little further entropy change. S8 kept making roughly 5–9 m and hitting trunks or timing out while keeping wider exploration. None reached the lower σ clamp of exp(−3). Across the four branches there were zero successes in 2,627 episodes, despite returning to the full learning rate through 760k. A common noise collapse before 200k is unsupported.

### C. Which changes deserve a test

These are proposals and have not been run. Ordinary flight outcomes may shape behaviour, but a reward or label for moving, dodging, slowing or using memory would invalidate an emergence claim (see [the hypothesis](../HYPOTHESIS.md)). Each option changes one factor in both arms.

For each option I propose fresh R/M pairs for s4, s5 and s8, compared against the archived hard-only models. This selection is post hoc and favours gains in M, so a pass justifies only a fresh-seed replication. Train 600k steps with decay from 480k, and score the mean of 590k/595k/600k on the 96 hard cases, hidden and sighted, flagging ≥9/96 snapshot spread as unsettled. A variant passes if at least two of the three M seeds take off (≥10 successes in the last 100 hard episodes) and finish ≥24/96 both hidden and sighted, with hidden successes gained exceeding added hidden crashes, and the R arm's mean hidden score and crash count each worsening by no more than 5/96. A 200k failure would be a poor gate given the late recoveries in §B. Six runs at an estimated 20–23 steps/s need 7¼–8⅓ hours of training plus about 1½ hours of evaluation per variant (the four-run budget branch's 38 steps/s would be optimistic for six).

First choice: easier geometry, then the hard forest. Thin the training trunks for the first 120k steps, then use the original doghair generator for 480k, with reward fixed. With the §A prices, raising success from an illustrative 15% to 35% moves the advantage over hover from −18.7 to +9.5. Earlier evidence is weak: in a cue-delay task, two skilled sighted recurrent parents kept 48/48 door pairs over 150k more steps under abrupt or gradual hiding (no M arm), and in an older forest continuation 5/18 sighted parents stayed competent after hidden training. If this passes, a follow-up would spread the same 120k easy steps in four 30k blocks within the first 480k, and keep early ordering only if it adds ≥5 hidden completions/96 in at least two M seeds without more crashes. The [generalist experiment](RT_GENERALIST_RESULT_20261021.md) mixed tasks and does not test this.

Second choice: charge a missed deadline. A fixed charge P on every time-out is an ordinary failure outcome. With the critic fixed, at P = 20 H moves from −40 to −50.5 and break-even falls to 20.8%. Above P ≈ 75.8 even the straight crash beats hover. Making the deadline terminal instead would price hover at only −29.5 at P = 20. A toy adaptive critic (one shared hover value, λ = 0.95) reproduces −40 at P = 0, gives −67.3 at P = 20 (8.9% success to beat hover) and −81.0 at P = 30, below the straight crash. The gap between the two estimates argues for a CPU price check of a modest charge first. In an earlier plugged-door task, lowering collision from 100 to 30 removed stalling, yet two seeds simply chose a fixed door.

Third choice: protect exploration width. A pre-tanh σ floor of 0.40 on both axes would bind in the late hoverers and leave the roughly 0.50 initial widths alone. The alternative is entropy coefficient 0.008 against the current 0.004. Neither changes the 28.3% threshold. Excess noise caused passivity in a raised-limits forest, where matching noise in m/s rescued 6/6 models against 1/6, and s8 failed with broad noise.

Lowest priority: cheaper crashes or higher time cost. I repriced the stored forest paths: a crash at step T gains (100 − new collision cost) × γ^(T−1), a finite path loses the extra step cost times (1−γ^T)/(1−γ), and a hover loses it divided by (1−γ).

| Collision / time per step | Dodge | Straight crash | Settled hover | Success needed to beat hover |
|---|---:|---:|---:|---|
| 100 / .01, current | +61.1 | −79.8 | −40.0 | >28.3% |
| 80 / .01 | +61.1 | −62.1 | −40.0 | >17.9% |
| 30 / .01 | +61.1 | −17.8 | −40.0 | Even 0% pays |
| 100 / .02 | +57.3 | −81.0 | −50.0 | >22.4% |
| 100 / .06 | +41.9 | −85.6 | −90.0 | Even 0% pays |
| 40 / .06 | +41.9 | −32.4 | −90.0 | Even 0% pays |

Several settings make a certain crash profitable. An earlier one-seed cheap-crash probe reduced sideways command (0.034 vs 0.12) but did not by itself show more crashes. A 2 m/s experiment that changed two weights together had 0/48 successes and M crashed every flight. The last table row replays the 1 m/s paths and is not that experiment. On an older fork, raising collision alone from 36 to 80 changed 17/24 with seven crashes to 24/24 with none. The acceptable break-even band is unresolved. Longer training alone already failed the budget test.

## Conclusion

Hovering is a rational response to the reward for a novice: with learner continuation, a hover is worth −40.00 and beats attempting the dense forest until success exceeds 28.3%. Novices actually succeeded on 0.45% of decisive flights. Two M runs then narrowed their exploration while hovering, and extra training produced zero successes in 2,627 episodes. The first change worth testing is an easier-layout curriculum with fixed reward, then a priced missed deadline, then an exploration floor. Cheaper crashes or higher step costs should be left out.

## Limits

This is simulation only and post hoc, on failure-selected seeds, so it cannot establish a memory advantage. Thresholds come from scripted paths on 32 layouts and from approximate reconstructions with only four successful novice paths. Critic values are averages over visited states. The deadline-charge numbers come from a fixed critic and a stationary toy critic, and real training can differ. None of the proposed tests have been run.
