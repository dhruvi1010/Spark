"""Validate tracker/curriculum.js: unique ids, prereqs exist and come earlier (no forward refs), stages 1-N, known tracks, folders exist."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VALID_TYPES = {"paper", "lab", "revise", "reading", "award"}
VALID_MACHINES = {"mac", "gpu", "both", "phone+webcam"}


def load():
    txt = (ROOT / "tracker" / "curriculum.js").read_text(encoding="utf-8")
    start, end = txt.index("{"), txt.rindex("}")
    return json.loads(txt[start : end + 1])


def validate(c):
    errs = []
    tracks = {t["id"] for t in c["tracks"]}
    days = {d["stage"] for d in c["stages"]}
    if days != set(range(1, c["meta"]["stages"] + 1)):
        errs.append("stages must be 1..N with no gaps")
    seen = {}
    for idx, it in enumerate(c["items"]):
        i = it.get("id")
        if not i:
            errs.append(f"item at index {idx} missing id")
            continue
        if i in seen:
            errs.append(f"duplicate id {i}")
        if it.get("stage") not in days:
            errs.append(f"{i}: bad stage {it.get('stage')}")
        if it.get("track") not in tracks:
            errs.append(f"{i}: unknown track {it.get('track')}")
        if it.get("type") not in VALID_TYPES:
            errs.append(f"{i}: unknown type {it.get('type')}")
        if it.get("machine") and it.get("machine") not in VALID_MACHINES:
            errs.append(f"{i}: unknown machine {it.get('machine')}")
        for p in it.get("prereqs", []):
            if p not in seen:
                errs.append(f"{i}: prereq {p} missing or listed later (forward reference)")
        f = it.get("folder")
        if f and not (ROOT / f).exists():
            errs.append(f"{i}: folder {f} does not exist")
        seen[i] = idx
    return errs


if __name__ == "__main__":
    e = validate(load())
    print("\n".join(e) if e else "curriculum OK")
    sys.exit(1 if e else 0)
