"""Inspect recorded teleop episodes."""
import argparse
import json
from pathlib import Path


def summarize(ep_dir: Path):
    lines = (ep_dir / "episode.jsonl").read_text().strip().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    print(f"{ep_dir.name}: {len(rows)} steps")
    if rows:
        print("  first action:", rows[0]["action"])
        print("  last action :", rows[-1]["action"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episode_dir", type=Path)
    args = p.parse_args()
    summarize(args.episode_dir)
