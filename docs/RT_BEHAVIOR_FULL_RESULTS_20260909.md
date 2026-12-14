# Full development behavior tests, September 9, 2026

I tested the latest 1M GRU and feedforward checkpoints on every frozen development episode. The GRU has learned active braking, and its recurrent state influences progress, speed and waypoint transitions. These tests do not establish emergent uncertainty awareness. No actor training, reward changes or final-holdout use occurred.

All episode indices are retained, including failures.

## Design and validation

There were 480 rollouts over the same 40 episode specifications. These are not 480 independent scenes.

- GRU 1M: intact, sham, one reset at frame 46, resets every 23 frames from frame 46.
- Feedforward 1M: the same four arms as a negative control.
- GRU 1M sensitivity check: intact, sham, one reset at frame 1, resets at every subsequent decision. The initial decision already starts from zero memory.

The first two sets were declared before they ran. The continuous-reset condition was declared separately, also before it ran, because occasional resets permit rapid state recovery and do not test sustained absence of carried GRU state. Every condition used all 40 episodes. None was selected for favorable effects. No source, config or checkpoint changes occurred.

All three sets completed and passed their verification gates. Original outcomes and lengths reproduced with zero progress difference, and sham trajectories were bit-exact. Feedforward observations, actions, rewards and positions also stayed bit-exact under actual resets. Source and input hashes were verified. Additional fixed-input memory analyses at 100k and 300k passed action and hidden-state replay checks.

## Complete outcome comparison

| Policy / memory condition | Success | Collision | Timeout | Mean speed | Mean progress |
|---|---:|---:|---:|---:|---:|
| GRU intact | 27/40 | 12/40 | 1/40 | 0.694 m/s | 5.222 m |
| GRU one reset at frame 46 | 26/40 | 12/40 | 2/40 | 0.665 m/s | 5.172 m |
| GRU reset once per second from frame 46 | 26/40 | 12/40 | 2/40 | 0.652 m/s | 5.242 m |
| GRU one reset at frame 1 | 26/40 | 12/40 | 2/40 | 0.690 m/s | 5.171 m |
| GRU reset before every decision after frame 0 | 24/40 | 9/40 | 7/40 | 0.552 m/s | 4.973 m |
| Feedforward intact and all tested reset arms | 20/40 | 20/40 | 0/40 | 1.075 m/s | 4.934 m |

Sham matches intact in every set. Continuous removal reduces mean speed by about 20%, loses three successes and reduces progress. Five original collisions become timeouts. Two original successes become collisions, and another success becomes a timeout. Counting fewer collisions alone would misrepresent this tradeoff.

I ran a paired geometry-cluster bootstrap (37 clusters, 2,000 resamples) for continuous removal minus intact:

- success: -7.5 percentage points, interval [-17.1, 0]
- collisions: -7.5 points, interval [-20.5, +5]
- timeouts: +15 points, interval [+5, +27.5]
- mean progress: -0.250 m, interval [-0.529, -0.032]

These describe one development suite and one training seed, not across-seed confirmation. The multiple descriptive analyses were exploratory. They are not corrected confirmatory hypothesis tests.

The previous-action input and the depth observation still carry some history even under continuous GRU resets. Feedforward is a control with no explicit recurrent hidden state, but its observation is not devoid of historical information.

## Behavior changes and counterexamples

### Active braking developed with training

I define a braking candidate as requested horizontal velocity opposing actual velocity (dot product < -0.02 m²/s²), at actual speed >0.25 m/s. During zero-command frames, GRU 100k has zero such frames out of 410. GRU 1M has 226 out of 351 (~64%). This is observable learned control, consistent with ordinary flight and command-tracking rewards. It is not an uncertainty label or proof of awareness. Checkpoint trajectories and how often each meets these events differ, so these fractions are descriptive.

### Carried state helps some waypoint transitions

Episode 9 times out in both the intact and continuous-reset conditions, but the behavior differs. Intact passes the first waypoint and ends 0.412 m from the final goal. Continuous reset stays on the first target and ends 2.272 m from the final goal. Progress drops from 6.423 to 4.664 m. Success and timeout labels alone would miss this difference.

In episode 24, occasional resets cause a near-threshold miss (0.361 m versus the intact 0.349 m arrival, tolerance 0.35 m). Continuous reset instead stalls before the first waypoint, 3.430 m from the final goal.

These are examples from the complete set, not separate independent confirmations of a memory mechanism.

### Removing state can also prevent a collision

In episode 6, the continuous-reset trajectory moves around the immediate obstruction and times out, while intact collides. Across the full suite, five collision-to-timeout changes occur. Only two success-to-collision changes and one success-to-timeout explain the loss of three successes. This rules out a simple "all memory effects are beneficial" story. A speed- and progress-matched control is needed before attributing a collision benefit to perceptual reasoning.

### Feedforward retreat increased, with mixed outcomes

Sustained backward body-frame motion (>0.1 m/s for at least 12 frames) appears in 5 episodes at 300k and 11 at 1M, while success drops from 30/40 to 20/40. The 11 final-model retreat episodes include six successes and five collisions. Five episodes contain retreat events opposing the desired direction for over 80% of event frames. This is a candidate for braking, oscillation or poor recovery. It is not proof that retreat caused the deterioration, or that the drone intentionally gathers information.

### Lateral movements remain ambiguous

Sustained velocity perpendicular to the requested direction appears in 15 final-GRU episodes (nine succeed). Such motion can be avoidance, turning inertia or tracking error. I recorded every detected event without assigning intent. Yaw comes from guidance, so none of these plots establishes actor-selected visual peeking.

## Memory-action sensitivity is not awareness

On each checkpoint's own recorded current inputs, the mean one-step requested-velocity change from zeroing incoming GRU memory is 0.182 m/s at 100k, 0.171 at 300k and 0.377 at 1M. Replacing it with memory from one second earlier gives 0.026, 0.127 and 0.123 m/s. These are action-dependence measurements on different visitation distributions, not a controlled estimate of improved useful memory. Sham and feedforward effects are zero.

The defensible result is learned braking plus sensitivity of motion and progress to recurrent state. I have not isolated remembered perceptual reliability from ordinary controller dynamics or command history. Current-render truth labels are saved separately and are not assumed to be aligned with the actor's depth observation. No label-based uncertainty probes or targeted memory-content interventions were run.

## Next test

Construct physically plausible matched occlusion and history situations with the same current visual evidence and command, but different earlier obstacle evidence. Compare intact GRU, controlled memory swaps and speed- and progress-matched controls. Freeze the conditions before measuring them. Only then can I test whether the recurrent state encodes useful hidden hazards or depth reliability, rather than mostly supporting ordinary motion control. Any such discovery stays exploratory until it is replicated across training seeds and prospectively chosen unseen scenes.

## Limits

Simulation only. One development suite, one training seed. Training checkpoints are untouched.
