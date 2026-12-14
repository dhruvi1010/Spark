"""Run pytest / sanity checks across curriculum items and write tracker/status.json."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.validate_curriculum import load  # noqa: E402


def run_item_check(item: dict, impl: str = "model") -> dict:
    folder = item.get("folder")
    if not folder:
        return {"status": "skip", "impl": impl, "detail": "No folder"}
    fpath = ROOT / folder
    tests_file = fpath / "tests.py"
    if not tests_file.exists():
        return {"status": "skip", "impl": impl, "detail": "No tests.py"}

    env = os.environ.copy()
    env["MODEL_IMPL"] = impl
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(tests_file), "-q"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    ok = proc.returncode == 0
    return {
        "status": "pass" if ok else "fail",
        "impl": impl,
        "detail": (proc.stdout + proc.stderr).strip()[-1000:],
    }


def main():
    parser = argparse.ArgumentParser(description="Check paper/lab tests and update tracker/status.json")
    parser.add_argument("--impl", choices=["model", "solution"], default="model")
    parser.add_argument("--stage", type=int, default=None)
    args = parser.parse_args()

    c = load()
    results = {}
    for it in c["items"]:
        if args.stage is not None and it["stage"] != args.stage:
            continue
        results[it["id"]] = run_item_check(it, impl=args.impl)

    out_path = ROOT / "tracker" / "status.json"
    existing = json.loads(out_path.read_text()) if out_path.exists() else {}
    existing.update(results)
    out_path.write_text(json.dumps(existing, indent=2))
    passed = sum(1 for v in results.values() if v["status"] == "pass")
    failed = sum(1 for v in results.values() if v["status"] == "fail")
    print(f"Checked {len(results)} items (impl={args.impl}): {passed} pass, {failed} fail")


if __name__ == "__main__":
    main()
