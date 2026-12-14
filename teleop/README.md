# Teleoperation Stack (`teleop/`)

Lightweight smartphone + webcam teleoperation pipeline for the teleop lab in `papers/18_umi/lab/` and the capstone in `capstone/`.

- `phone_server.py`: Serves a mobile touch-joystick + DeviceOrientation (IMU) web page over local Wi-Fi and logs `(vx, vy, vz, gripper)` commands.
- `webcam_recorder.py`: Captures synchronized webcam frames (`cv2`) and latest teleop state into episode folders (`episodes/ep_NNNN/`).
- `replay.py`: Inspects recorded episodes and prints frame/action statistics.
