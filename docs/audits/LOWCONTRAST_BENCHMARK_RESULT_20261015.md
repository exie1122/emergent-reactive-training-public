# Low-contrast benchmark: deployed policy against tuned classical on a fresh holdout, 2026-10-15

The verdict, under a decision rule I declared before the run started, is "learned better". On 96 held-out low-contrast layouts, C3 + E3 as configured for the aircraft succeeded on 41.3 (mean of three snapshots: 44 / 40 / 40) against 4 for the primary classical controller (`vfh_grid`). The mean paired difference is +0.39 per layout (bootstrap 95% CI +0.31 to +0.47), p < 0.00001 (sign-flip permutation; the 200,000-draw floor). C3 was ahead on 62 layouts, the classical controller on 4.

The run used 1,728 classical, 864 C3 and 5,184 model flights and took 2.3 h. The test layouts had never been flown before. This was evaluation only; nothing was trained.

## Low contrast (of 96 layouts)

| system | successes | note |
|---|---:|---|
| C3 + E3 as configured for the aircraft | 41.3 (44 / 40 / 40) | E3 velocity estimate, with the aircraft's command latency and input holds |
| vfh_grid (primary classical) | 4 | remembered map, exact pose and velocity |
| vfh_robust (best classical here, chosen after the fact) | 12 | C3 still ahead: 58 vs 10 layouts, p < 0.00001 |
| vfh_plus, apf, straight | 0 | |
| oracle (true map; ceiling) | 88 | nearly every layout is flyable |

Each snapshot alone against the primary: 42/2, 38/2, 38/2 discordant layouts (McNemar p ≤ 1.5e-9).

## Other textures (descriptive)

| texture | C3 + E3 | vfh_plus | vfh_robust | vfh_grid | apf | oracle |
|---|---:|---:|---:|---:|---:|---:|
| rich | 73.3 | 87 | 85 | 74 | 39 | 88 |
| repeated | 72.3 | 63 | 47 | 23 | 0 | 88 |

Classical is better on rich texture. C3 leads on repeated texture and low contrast.

## Secondary 1: how reliably does training produce such a model?

I compared the 18 decayed exact-velocity models (same exact velocity as the classical side) against `vfh_grid` on low contrast. 9 of 18 were "learned better" (recurrent s1, s2, s4, s6, s7, s8; memoryless s3, s4, s6) and none were "classical better". The median was 6.2 of 96. The best were memoryless s3 at 74.7 and recurrent s2 at 71.7. Six models score 0 on all three snapshots. So about half of training runs produce a model that clearly beats classical on low contrast. The deployed model is one of them.

## Secondary 2: memory on low contrast (holdout)

Recurrent won 5 seed pairs, memoryless 2, with 2 ties (both 0). Sign test p = 0.45, so "no detectable difference". The development pattern (recurrent median 10.3 vs 0.3 of 32) does not establish a memory effect on unseen layouts. The arm difference is again dominated by seeds where one arm never learned the task.

## Process notes

- Before the tuning grid was declared, a smoke run and a debug run on separate training layouts found two bugs in the new classical front end. Both were fixed.
- The first tuning launch was killed after 60 min by a stall watchdog, and its flights were lost. The driver now saves each job as it finishes, and the tuning was rerun in full. The holdout run was not under the watchdog.
- No test case was flown before launch.

## Caveats

Simulation only; one forest family; classical methods tuned over a declared grid on 48 training layouts; classical given exact position and velocity, our policy an estimated velocity. This is not "learning beats classical" in general: on rich texture classical VFH+ (87) beats our policy (73). About half of training runs produce a model this good on low contrast. Memory is not shown to be the reason.

## Limits

Simulation only. Doghair stand only. C3 + E3 was flown in simulation with the aircraft's command latency and input holds, not on the real aircraft. A different hand-engineered system could do better than the classical controllers tested.
