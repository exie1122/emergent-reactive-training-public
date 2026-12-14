# 40. Physical-flight observation and control transfer is unvalidated (open)

Physical quadcopter flight in BC forests is part of the research direction. Success in the simulated doorway task does not validate the assembled airframe, branch detection or outdoor control. The stereo camera on the flight mount, its effective range, thin-obstacle visibility in the pooled depth observation, real end-to-end timing, feedback precision and state-estimator errors all remain unmeasured.

The current actor controls horizontal velocities, with altitude and yaw handled externally. General 3-D forest navigation is not implemented by that interface.

No hardware was queried or modified in the doorway audit. There is no automated guard for physical transfer.

The policy has not been flown in closed loop on the aircraft. Live depth compatibility, end-to-end timing and physical control remain untested.
