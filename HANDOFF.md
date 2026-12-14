> **Current layout (supersedes any `days/`, `papers/`, `labs/` paths below):** one folder per paper in `papers/NN_name/`, grouped into 9 stages in the tracker (`stages` in `tracker/curriculum.js`, no per-day schedule). Labs and sim tests sit inside the paper they exercise: `papers/NN_name/sim/` or `papers/NN_name/lab/`. Extras are reading only in `extras/`. The capstone is `capstone/`. Shared scenes and robots are in `assets/`, shared outputs go to the git-ignored `outputs/`. Paper READMEs are complete; `model.py`, `solution.py` and tests for papers 08 to 26 are still placeholders to fill, following the style of papers 01 to 07.

# HANDOFF: Universal_learning (14-Day Robot Learning Crash Course App)

This document is the complete specification and build brief for the next model. Read this entire file before creating or editing any files.

> **Target directory:** `/Users/dhruvikoshiya/Desktop/claude/DK_high/IP/Universal_learning`
> **Source scaffolds to merge (keep intact as backup, do not delete):**
> - `/Users/dhruvikoshiya/Desktop/claude/DK_high/IP/temp/Spark` (tracker UI, `curriculum.js` schema + DAG validator, `papers/` + `labs/` layout, `sanity/checks.py` stubs, `envs/`, `teleop/`)
> - `/Users/dhruvikoshiya/Desktop/claude/DK_high/IP/temp/robot-foundations-crash-course` (`CURRICULUM.md`, `docs/references.md`, `envs/cloud-gpu.md`, `envs/macbook-m4.md`, 6-step DL-33 rigor)
> **Reference style:** `https://github.com/vatsalv101/DL-33` (strict topological order, zero magic, 6-step paper-to-PyTorch pipeline, shared `core/` and `sanity/`).

---

## 1. Learner Profile & Locked Decisions (Do Not Re-Ask)

All major architectural choices are already decided by DK:

1. **Code delivery mode:** Pure `# TODO` stubs in `model.py` and `train_sanity.py` **plus** a separate `solution.py` reference implementation in each paper/lab folder so DK can check when stuck.
2. **Locomotion platform:** Both **quadruped** (Unitree Go2 / ANYmal) and **humanoid** (Unitree G1 / H1), starting with quadruped first and progressing to humanoid.
3. **Pace & topic balance:** **8-10 focused hours/day** across 14 days, **balanced ~7:7 split** between locomotion and manipulation/VLA.
4. **App architecture:** **Static offline tracker (`tracker/index.html`) + optional local Python server (`scripts/serve.py`)**.
   - Opening `tracker/index.html` directly via `file://` must work with zero server (`localStorage` progress + JSON export/import).
   - Running `python scripts/serve.py` unlocks live features: real `pytest` / `train_sanity.py` pass-fail badges per paper, inline `README.md` and `solution.py` viewer, interactive 5-question self-check quiz drawer, prerequisite DAG view, and a local Wi-Fi Phone Teleop WebSocket endpoint.
5. **Hardware & workflow:**
   - **Cloud GPU:** Ubuntu 24.04, RTX 4090, accessed from VS Code via Remote-SSH; long runs under `tmux` / `screen`.
   - **Local machine:** MacBook M4 Air (MPS, reading, lightweight notebooks, MuJoCo viewer, webcam + phone teleop capture).
   - **Peripherals:** Webcam and smartphone for teleoperation and Real2Sim scene capture.
   - **Real robot hardware:** Not assumed; simulation labs target MuJoCo / MJX / Isaac Lab, while real-world loops target webcam + phone teleop and Real2Sim capture.
6. **Existing background (do not over-teach):**
   - Already strong in: Isaac Sim, MuJoCo, robotic arms, mobile robots, ROS control, classical planning, SLAM, control basics. Keep these as light `revise` cards only (e.g. PythonRobotics, HF Deep RL Course).
   - Needs structured build-up: **flow matching and diffusion**, approached **via transformers** (build transformers first, then bridge to diffusion, flow matching, and VLAs like pi0 / pi0.5).
7. **Prose & citation rules:**
   - Avoid em dashes in prose.
   - Never invent citations. Verify every paper title, author, year, and arXiv/conference URL.

---

## 2. Target Repository Layout

```text
Universal_learning/
├── HANDOFF.md
├── README.md                      # Quick start (uv, pytest, tracker, serve.py, remote-SSH)
├── CURRICULUM.md                  # Narrative Day 1 -> Day 14 roadmap + locomotion/manip split
├── pyproject.toml                 # uv-managed base deps + optional [sim], [hf], [teleop], [server]
├── conftest.py
├── .python-version
├── .gitignore
├── tracker/
│   ├── index.html                 # Upgraded offline-first learning cockpit
│   ├── curriculum.js              # Master data file (window.CURRICULUM)
│   └── app.js                     # UI logic: filters, DAG view, quiz drawer, live status, backup
├── scripts/
│   ├── serve.py                   # Optional local server (live pytest status, README/solution API, phone teleop WS)
│   ├── validate_curriculum.py     # DAG & schema validator (no forward refs, folders exist, valid tracks)
│   ├── status.py                  # CLI: run pytest + train_sanity.py per day/item, output tracker/status.json
│   ├── setup_gpu.sh               # Ubuntu 24.04 + RTX 4090 setup (uv, CUDA torch, mujoco, isaac-lab notes)
│   └── setup_mac.sh               # MacBook M4 Air setup (uv, MPS torch, mujoco viewer, teleop deps)
├── sanity/
│   ├── __init__.py
│   └── checks.py                  # assert_shape_contract, audit_gradients, overfit_single_batch
├── core/
│   ├── __init__.py                # Reusable verified blocks promoted from papers (Attention, RoPE, LoRA, FlowHead, etc.)
│   └── ...
├── papers/
│   ├── _template/                 # README.md, model.py, solution.py, tests.py, train_sanity.py, notebook.ipynb
│   ├── 01_attention_rope/
│   └── ... (01 through 26)
├── labs/
│   ├── _template/                 # README.md, run.py, solution.py, tests.py
│   ├── L01_toy_diffusion_pusht/
│   └── ... (L01 through L13)
├── extras/
│   ├── _template/                 # README.md (award summary, key idea, why it won, robot connection)
│   ├── E01_open_x_embodiment/
│   └── ... (E01 through E09: ICRA, CoRL, RSS Best Paper Awards)
├── envs/
│   ├── README.md
│   ├── cloud-gpu.md               # RTX 4090 + Remote-SSH + tmux + checkpoint sync guide
│   ├── macbook-m4.md              # M4 Air local workflow + MPS + MuJoCo viewer
│   └── ...                        # Shared MuJoCo / MJX / Gymnasium wrappers
├── teleop/
│   ├── README.md
│   ├── phone_server.py            # WebSocket receiver for phone IMU / touch joystick
│   ├── webcam_recorder.py         # OpenCV webcam + state capture -> LeRobot-style episode format
│   └── replay.py                  # Inspect & visualize recorded episodes
├── docs/
│   └── references.md              # Full verified bibliography + reading-alongside links
└── tests/
    ├── test_curriculum.py         # Runs validate_curriculum.py under pytest
    └── test_sanity_checks.py      # Unit tests for sanity/checks.py itself
```

---

## 3. Per-Paper Pipeline & Coding Standard (6 Steps)

Every `papers/NN_<slug>/` folder follows the DL-33 + Spark pipeline:
1. **`README.md`** (8 sections):
   - Historical breaking point (what failed before this paper)
   - "If I were inventing it" thought experiment
   - Step-by-step math
   - Explicit tensor shape contract `(B, T, D) -> ...`
   - What to implement here vs. what to skip
   - How it connects to robots (locomotion / manipulation / teleop)
   - Downstream unlocks in this course
   - 5 self-check questions (also mirrored in `curriculum.js` for the interactive quiz)
2. **`model.py`**: Shape contract docstring at top; clean `# TODO` stubs for DK to implement bottom-up.
3. **`solution.py`**: Complete, clean, verified reference implementation matching `model.py`'s exact class/function signatures and shape contracts.
4. **`tests.py`**: `pytest`-compatible tests that print `[PASS]`/`[FAIL]` for notebook use and assert for `pytest`. Must pass when tested against `solution.py` (support `MODEL_IMPL=solution` env var or import fallback so CI/status checks can verify `solution.py` while keeping `model.py` as `# TODO` for DK).
5. **`train_sanity.py`**: Calls `sanity.checks` (`assert_shape_contract`, `audit_gradients`, `overfit_single_batch`) on a toy batch.
6. **`notebook.ipynb`**: Optional exploration and visualization only (plots, rollouts, attention maps).

Large foundation models (OpenVLA, pi0, pi0.5, GR00T N1) are **not** trained from scratch: implement the key mechanism at small scale in `papers/NN_*` (e.g., flow-matching action expert, FAST DCT action tokenizer, VLM projector), and run LoRA fine-tuning or inference probes on the 4090 in `labs/LNN_*`.

---

## 4. Upgraded Tracker Schema (`tracker/curriculum.js`)

```js
window.CURRICULUM = {
  meta: {
    title: "Universal Learning: 14-Day Robot Learning Crash Course",
    subtitle: "Transformers -> Diffusion/Flow -> Locomotion Sim2Real -> Teleop -> Real2Sim2Real -> VLMs & VLAs",
    days: 14
  },
  tracks: [
    { id: "found",  name: "Foundations (Transformers, Diffusion, Flow)" },
    { id: "rl",     name: "RL and Locomotion" },
    { id: "sim",    name: "Simulation" },
    { id: "s2r",    name: "Sim2Real / Real2Sim2Real" },
    { id: "teleop", name: "Teleop and Imitation" },
    { id: "vlm",    name: "VLM" },
    { id: "vla",    name: "VLA and Robot Foundation Models" },
    { id: "awards", name: "Extras: ICRA / CoRL / RSS Best Papers" }
  ],
  days: [
    // { day: 1..14, title, focus, hours_budget }
    // Note: use day: 0 (or day: 1..14 mapped by topic) for Extras, OR allow day: "extra" in validator if desired.
    // Recommended: map each Extra item to the most relevant Day (e.g. Day 5, 7, 9, 12, 13) with type: "award", track: "awards", hours: 0 (optional bonus) so days stay strictly 1..14!
  ],
  items: [
    {
      id: "01",                      // "NN" papers, "LNN" labs, "RNN" revise, "E01".."E09" awards
      title: "Full Paper Title",
      short: "Card Title",
      authors: "Surname et al.",
      year: 2017,
      url: "https://arxiv.org/abs/...",
      day: 1,
      track: "found",
      type: "paper",                 // "paper" | "lab" | "revise" | "award"
      machine: "mac",                // "mac" | "gpu" | "both" | "phone+webcam"
      hours: 3,
      prereqs: [],                   // strictly earlier items in items[] (no forward refs)
      folder: "papers/01_attention_rope",
      award: "",                     // e.g. "ICRA 2024 Best Conference Paper"
      keywords: ["transformer", "rope"],
      quiz: [                        // 5 self-check Q&A pairs for the interactive quiz drawer
        { q: "...", a: "..." }
      ]
    }
  ]
};
```

### Complementing App Features to Build in `tracker/` + `scripts/serve.py`
1. **Live Test/Sanity Status (`scripts/status.py` + `serve.py`)**: Run `pytest` on `solution.py` or DK's `model.py` and display green/amber/red status pills on each card.
2. **DAG Dependency Visualizer**: Toggle between Stage view and Prerequisite Graph view (SVG/Canvas) showing how Day 1-3 foundations unlock Locomotion and VLA tracks.
3. **Interactive Self-Check Quiz Drawer**: Click "Quiz (5)" on any card to test understanding before marking it done.
4. **Hardware & Track Filters**: Filter by `All / Mac M4 / 4090 GPU / Phone+Webcam`, by track (including `Extras: Best Papers`), and search by keyword/author/year.
5. **Inline Markdown & Code/Solution Viewer** (when `serve.py` is running): Read `README.md` or peek at `solution.py` without leaving the cockpit.
6. **JSON Backup Export/Import**: Download/restore `localStorage` progress + personal notes.

---

## 5. Curriculum

The ordered list of papers, labs and extras with stages and prerequisites is `CURRICULUM.md` and `tracker/curriculum.js`. There is no per-day schedule. Do not add one.

---

## 6. Extras Track: Top-Tier Robotics Conference Best Paper Awards (`track: "awards"`, `type: "award"`)

Create `extras/E01_*` through `extras/E09_*` with `README.md` breakdowns (why it won, core technical insight, connection to the 14-day core) and `hours: 0` (bonus/optional so they do not inflate the 8-10h/day core budget; filterable via the `Extras: ICRA / CoRL / RSS Best Papers` track chip):

| ID | Paper & Award | Venue | arXiv / Link | Linked Stage |
|---|---|---|---|---|
| `E01` | **Open X-Embodiment: Robotic Learning Datasets and RT-X Models** (ICRA 2024 Best Conference Paper Award) | ICRA 2024 | `https://arxiv.org/abs/2310.08864` | Day 12 |
| `E02` | **NoMaD: Goal Masked Diffusion Policies for Navigation and Exploration** (ICRA 2024 Best Conference Paper Award) | ICRA 2024 | `https://arxiv.org/abs/2310.07896` | Day 3 |
| `E03` | **PoliFormer: Scaling On-Policy RL with Transformers Results in Masterful Navigators** (CoRL 2024 Outstanding Paper Award) | CoRL 2024 | `https://arxiv.org/abs/2406.20083` | Day 5 |
| `E04` | **Distilled Feature Fields Enable Few-Shot Language-Guided Manipulation (F3RM)** (CoRL 2023 Best Paper Award) | CoRL 2023 | `https://arxiv.org/abs/2308.07931` | Day 11 |
| `E05` | **Robot Parkour Learning** (CoRL 2023 Oral / Best Paper Finalist) | CoRL 2023 | `https://arxiv.org/abs/2309.05665` | Day 7 |
| `E06` | **Robo-DM: Data Management for Large Robot Datasets** (ICRA 2025 Best Paper Award on Robot Learning) | ICRA 2025 | Search/verify exact arXiv before linking | Day 9 |
| `E07` | **D(R, O) Grasp: Cross-Embodiment Dexterous Grasping** (ICRA 2025 Best Paper Award on Robot Manipulation & Locomotion) | ICRA 2025 | Search/verify exact arXiv before linking | Day 9 |
| `E08` | **Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning** (RSS 2025 Outstanding Student Paper Award / Finalist) | RSS 2025 | `https://arxiv.org/abs/2503.02881` | Day 13 |
| `E09` | **Fabrica: Dual-Arm Assembly via Integrated Planning and Learning** (CoRL 2025 Best Paper Award) | CoRL 2025 | Search/verify exact arXiv before linking | Day 14 |

*(Note: For E06, E07, E09, verify the exact arXiv URLs before writing `curriculum.js`.)*

---

## 7. Build Order for the Next Model

Execute in this exact order:
1. **Scaffold root & environment**: `pyproject.toml`, `conftest.py`, `.python-version`, `.gitignore`, `README.md`, `CURRICULUM.md`, `docs/references.md`, `envs/cloud-gpu.md`, `envs/macbook-m4.md`, `scripts/setup_gpu.sh`, `scripts/setup_mac.sh`.
2. **Implement `sanity/checks.py` & `tests/test_sanity_checks.py`**: Working `assert_shape_contract`, `audit_gradients`, `overfit_single_batch`, and verify with `pytest`.
3. **Create templates**: `papers/_template/` (including `solution.py`), `labs/_template/`, `extras/_template/`.
4. **Build `tracker/` & `scripts/`**:
   - `scripts/validate_curriculum.py` + `tests/test_curriculum.py`
   - `scripts/status.py`
   - `scripts/serve.py` (stdlib `http.server` + optional WebSocket/SSE or lightweight `fastapi`/`websockets` under `[server]` extra)
   - `tracker/curriculum.js` (all 14 days, 26 papers, 13 labs, 2 revisions, 9 award extras)
   - `tracker/index.html` + `tracker/app.js` (offline-first + live server enhancements, DAG view, 5Q quiz drawer, hardware filter, JSON backup)
5. **Create all `papers/NN_*`, `labs/LNN_*`, `extras/E01..E09` folders** and run `python scripts/validate_curriculum.py` + `pytest` to confirm zero schema/DAG errors.
6. **Populate content day by day (Day 1 -> Day 14)**:
   - For each paper: complete `README.md`, `model.py` (`# TODO` stubs), `solution.py` (passing reference), `tests.py`, `train_sanity.py`, `notebook.ipynb`.
   - Verify every `solution.py` passes `tests.py` and `train_sanity.py`.
7. **Implement `teleop/` & `envs/`**: Phone WebSocket teleop + webcam recorder + replay + MuJoCo/Isaac Lab wrappers.
8. **Final verification**: Run `pytest` across `tests/`, `papers/`, and `labs/` (against `solution.py`) and verify `tracker/index.html` loads cleanly both directly and via `python scripts/serve.py`.
