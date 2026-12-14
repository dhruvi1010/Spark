"""Record synchronized webcam frames + phone teleop actions into episodes/."""
import argparse
import json
import time
import urllib.request
from pathlib import Path


def poll_cmd(url: str) -> dict:
    try:
        with urllib.request.urlopen(url, timeout=0.1) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return {"vx": 0.0, "vy": 0.0, "yaw": 0.0, "gripper": 0.0}


def main():
    import cv2

    p = argparse.ArgumentParser()
    p.add_argument("--out", default="episodes/ep_0001")
    p.add_argument("--cmd-url", default="http://127.0.0.1:8780/cmd")
    p.add_argument("--fps", type=float, default=15.0)
    p.add_argument("--steps", type=int, default=150)
    args = p.parse_args()

    out_dir = Path(args.out)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam 0")

    dt = 1.0 / args.fps
    records = []
    for step in range(args.steps):
        t0 = time.time()
        ok, frame = cap.read()
        if not ok:
            break
        cmd = poll_cmd(args.cmd_url)
        img_path = out_dir / "frames" / f"{step:05d}.jpg"
        cv2.imwrite(str(img_path), frame)
        records.append({"step": step, "t": t0, "image": str(img_path.name), "action": cmd})
        time.sleep(max(0.0, dt - (time.time() - t0)))

    cap.release()
    (out_dir / "episode.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(f"Saved {len(records)} frames to {out_dir}")


if __name__ == "__main__":
    main()
