# Research hypothesis

This is what I am investigating, not what has been shown. Results are in the dated result documents.

## Main hypothesis

With long reinforcement learning training and access to memory, a quadcopter controller may develop useful,
unprogrammed behaviour under degraded sensing. It should come from ordinary flight rewards, not from supervision or
rewards for the target behaviour.

The central behaviour is perceptual persistence: continuing to act on an obstacle that current stereo depth no
longer shows reliably. Slowing, retreating, changing approach and revisiting useful viewpoints are other candidate
behaviours, not prescribed policies.

The question is whether these behaviours emerge, improve outcomes and depend on remembered information. I compare
memory architectures and training lengths against matched reactive controls, and use interventions to test whether
the memory is actually used. Long training is an experimental variable, not a guarantee of emergence.

The aim includes real quadcopters in real environments, including BC forests. Doorway simulations are one
diagnostic stage, not the target environment.

## Memory and its control

The recurrent policy is a GRU. Its control, `gru_memoryless: true`, zeroes the incoming hidden state at every step,
so the cell computes `h_t = GRUCell(x_t, 0)`: the same parameters and gates, but no information carried between
steps and no gradient through time.

- The main line of experiments runs with recurrence on. A memoryless arm is a control.
- A control never becomes the parent of a recurrent arm. Resuming a recurrent arm from a memoryless checkpoint makes
  the comparison unfair in both directions.
- Every recurrence experiment carries its matched memoryless arm. Without it, a recurrent result can't be attributed
  to memory.
- If memory does not pay, the reactive policy is still a working result: a controller that flies on degraded stereo
  depth. That is a negative result for the memory hypothesis, not evidence for it.

## Velocity is an assumption, not sensed

The hypothesis is tested in simulation with velocity supplied: exact simulator velocity, or exact plus a small slow
error (about 0.025 to 0.05 m/s), identical for the memory and no-memory arms and stated in each result.

The real aircraft has no velocity sensor (Betaflight supplies attitude, gyro, accelerometer and barometer). Learning
to estimate velocity is a separate track. There, velocity is the only quantity the controller may learn by
supervised loss, either from an extra output head or a separate estimator network, compared with true velocity in
training only. True velocity never enters an input. Everything else (avoiding obstacles, choosing speed and route,
using memory) is learned from flight rewards alone, and no uncertainty or stereo-failure labels are used. Results
that use an estimate say so and are never pooled with exact-velocity results.

## Scoring

From October 2026, training ends with the learning rate decaying linearly to 0 (by default over the final 20% of
training). A model's score is the mean of its scores at its final three checkpoints, all inside the decay. Each
result also reports the median change between those snapshots, and if it is 9 or more of 96 the comparison is
reported as unsettled. Results under this rule are not pooled with earlier constant-rate results.

The reason: at a constant learning rate, a model's score changed by a median of 12 to 16 of 96 between checkpoints
25k steps apart, so a single checkpoint could not rank two arms. Decay alone was not enough either, because arm
totals still moved by up to 61 between the final snapshots.

## Windowed attention instead of recurrent state

An idea to test later. Replace the GRU's single 128-d state with attention over a rolling buffer of recent
observation embeddings, so the controller re-reads its recent past instead of compressing it. Frames are very
redundant at 23 Hz, so subsample: 15 tokens at a 4-step stride covers 2.6 s.

It could help in two ways. Credit assignment: a gradient that now has to cross a 36-step (1.57 s) blind gap through
36 state updates would take one hop. Causal testing: single frames can be removed from the window and the cost
measured directly, where a GRU only allows whole-state resets.

The cheapest first test is frame stacking (feed a strided set of past observations as input). Only if that fails is
attention worth building. It would be killed by frame stacking solving the task alone, or by ablations showing the
policy ignores the informative frames. It also weakens the "emergent" framing: given a window, retention is built in,
and only the choice of which past frame matters is learned. It would run as a separate, declared experiment.
