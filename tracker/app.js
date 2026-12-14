(function () {
  const C = window.CURRICULUM;
  const KEY = "spark_done_v1";
  const done = new Set(JSON.parse(localStorage.getItem(KEY) || "[]"));
  const state = { q: "", stage: "all", track: "all", machine: "all", view: "stages" };
  let liveServer = false;
  let statusMap = {};

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  $("title").textContent = C.meta.title;
  $("subtitle").textContent = C.meta.subtitle;

  async function probeServer() {
    if (location.protocol === "file:") return;
    try {
      const r = await fetch("/api/ping");
      if (r.ok) {
        liveServer = true;
        $("serverPill").textContent = "Live Server Connected";
        $("serverPill").classList.add("live");
        const sr = await fetch("/api/status");
        if (sr.ok) statusMap = await sr.json();
        render();
      }
    } catch (_) {}
  }

  function chips(el, items, key) {
    el.innerHTML = items
      .map(([v, label]) => `<button class="chip${state[key] === v ? " on" : ""}" data-v="${esc(v)}">${esc(label)}</button>`)
      .join("");
    el.onclick = (e) => {
      const b = e.target.closest(".chip");
      if (!b) return;
      state[key] = b.dataset.v;
      render();
    };
  }

  function match(it) {
    if (state.stage !== "all" && String(it.stage) !== state.stage) return false;
    if (state.track !== "all" && it.track !== state.track) return false;
    if (state.machine !== "all" && (it.machine || "both") !== state.machine) return false;
    if (!state.q) return true;
    const hay = [it.id, it.title, it.short, it.year, it.authors, it.award || "", (it.keywords || []).join(" ")]
      .join(" ")
      .toLowerCase();
    return hay.includes(state.q.toLowerCase());
  }

  function card(it) {
    const isDone = done.has(it.id);
    const isAward = it.type === "award" || it.track === "awards";
    const pre = (it.prereqs || []).length
      ? `<span class="tag">Prereqs: ${it.prereqs.map(esc).join(", ")}</span>`
      : `<span class="tag">Root</span>`;
    const link = it.url ? ` <a href="${esc(it.url)}" target="_blank" rel="noopener">paper</a>` : "";
    const st = statusMap[it.id];
    const stTag = st
      ? `<span class="tag ${st.status === "pass" ? "pass" : st.status === "fail" ? "fail" : ""}">${esc(st.status)} (${esc(st.impl)})</span>`
      : "";
    const awardTag = it.award ? `<span class="tag award">${esc(it.award)}</span>` : "";
    const quizBtn = (it.quiz || []).length ? `<button class="mini" data-quiz="${esc(it.id)}">Quiz (${it.quiz.length})</button>` : "";
    const readmeBtn = liveServer && it.folder ? `<button class="mini" data-file="${esc(it.folder)}/README.md">README</button>` : "";
    const solBtn =
      liveServer && it.folder && it.type === "paper"
        ? `<button class="mini" data-file="${esc(it.folder)}/solution.py">Solution</button>`
        : "";
    const testBtn =
      liveServer && it.folder && (it.type === "paper" || it.type === "lab")
        ? `<button class="mini" data-test="${esc(it.id)}">Run Check</button>`
        : "";

    return `<div class="item${isDone ? " done" : ""}${isAward ? " award" : ""}">
      <input type="checkbox" data-id="${esc(it.id)}"${isDone ? " checked" : ""}>
      <div class="item-body">
        <div class="tag">#${esc(it.id)} ${esc(it.year || "")} ${it.machine ? "· " + esc(it.machine) : ""}</div>
        <div class="t">${esc(it.short || it.title)}${link}</div>
        <div class="meta">
          <span class="tag type">${esc(it.type || "paper")}</span>
          <span class="tag">${esc(it.hours ?? 0)}h</span>
          ${awardTag}
          ${stTag}
          ${pre}
          ${it.folder ? `<span class="tag">${esc(it.folder)}</span>` : ""}
        </div>
        <div class="actions">${quizBtn}${readmeBtn}${solBtn}${testBtn}</div>
      </div>
    </div>`;
  }

  function renderDag() {
    const items = C.items.filter(match);
    const byDay = {};
    for (const it of items) {
      (byDay[it.stage] = byDay[it.stage] || []).push(it);
    }
    const cols = Object.keys(byDay).sort((a, b) => +a - +b);
    const colW = 190, rowH = 58, pad = 20;
    const maxRows = Math.max(1, ...cols.map((d) => byDay[d].length));
    const width = Math.max(700, cols.length * colW + pad * 2);
    const height = maxRows * rowH + 60;
    const pos = {};
    cols.forEach((d, ci) => {
      byDay[d].forEach((it, ri) => {
        pos[it.id] = { x: pad + ci * colW + 80, y: 40 + ri * rowH };
      });
    });

    let edges = "";
    items.forEach((it) => {
      (it.prereqs || []).forEach((p) => {
        if (pos[p] && pos[it.id]) {
          edges += `<line x1="${pos[p].x}" y1="${pos[p].y}" x2="${pos[it.id].x}" y2="${pos[it.id].y}" stroke="#394968" stroke-width="1.5" />`;
        }
      });
    });

    let nodes = "";
    items.forEach((it) => {
      const p = pos[it.id];
      const fill = done.has(it.id) ? "#214f3b" : it.type === "award" ? "#3b3018" : "#1d273b";
      nodes += `<g>
        <rect x="${p.x - 74}" y="${p.y - 16}" width="148" height="32" rx="7" fill="${fill}" stroke="#4b5e82"/>
        <text x="${p.x}" y="${p.y + 4}" text-anchor="middle" fill="#e8ecf4" font-size="11" font-family="ui-monospace, monospace">${esc(it.id)}: ${esc((it.short || it.title).slice(0, 16))}</text>
      </g>`;
    });

    $("list").innerHTML = `<div class="dag-wrap"><svg width="${width}" height="${height}">${edges}${nodes}</svg></div>`;
  }

  function render() {
    chips($("dayChips"), [["all", "All stages"], ...C.stages.map((d) => [String(d.stage), `S${d.stage}: ${d.title}`])], "stage");
    chips($("trackChips"), [["all", "All tracks"], ...C.tracks.map((t) => [t.id, t.name])], "track");
    chips(
      $("machineChips"),
      [["all", "All hardware"], ["mac", "Mac M4"], ["gpu", "4090 GPU"], ["both", "Mac + 4090"], ["phone+webcam", "Phone + Webcam"]],
      "machine"
    );

    const core = C.items.filter((i) => i.type !== "award");
    const awards = C.items.filter((i) => i.type === "award");
    const coreDone = core.filter((i) => done.has(i.id)).length;
    const hTot = core.reduce((s, i) => s + (+i.hours || 0), 0);
    const hDone = core.filter((i) => done.has(i.id)).reduce((s, i) => s + (+i.hours || 0), 0);
    $("fill").style.width = core.length ? (100 * coreDone) / core.length + "%" : "0";
    $("count").textContent = `${coreDone} / ${core.length} core done`;
    $("hours").textContent = `${hDone} / ${hTot} hrs`;
    $("awardsStat").textContent = `${awards.filter((i) => done.has(i.id)).length} / ${awards.length} awards read`;

    if (state.view === "dag") {
      renderDag();
      return;
    }

    $("list").innerHTML = C.stages
      .filter((d) => state.stage === "all" || String(d.stage) === state.stage)
      .map((d) => {
        const items = C.items.filter((i) => i.stage === d.stage && match(i));
        return `<section class="day">
          <div class="dayhead"><h2>Stage ${d.stage}: ${esc(d.title)}</h2><span class="sub">${esc(d.focus)} · ${items.length} items</span></div>
          ${items.length ? `<div class="grid">${items.map(card).join("")}</div>` : `<div class="empty">No matching items for this filter.</div>`}
        </section>`;
      })
      .join("");
  }

  $("q").oninput = (e) => {
    state.q = e.target.value.trim();
    render();
  };

  $("list").onchange = (e) => {
    const id = e.target.dataset.id;
    if (!id) return;
    e.target.checked ? done.add(id) : done.delete(id);
    localStorage.setItem(KEY, JSON.stringify([...done]));
    render();
  };

  $("list").onclick = async (e) => {
    const qid = e.target.dataset.quiz;
    if (qid) {
      const it = C.items.find((x) => x.id === qid);
      $("modalTitle").textContent = `Self-Check Quiz: #${it.id} ${it.short || it.title}`;
      $("modalBody").innerHTML = (it.quiz || [])
        .map(
          (qa, idx) => `<div class="qbox">
            <div><strong>Q${idx + 1}:</strong> ${esc(qa.q)}</div>
            <button class="mini" style="margin-top:6px;" onclick="this.nextElementSibling.classList.toggle('show')">Reveal Answer</button>
            <div class="ans">${esc(qa.a)}</div>
          </div>`
        )
        .join("");
      $("modal").showModal();
      return;
    }
    const fpath = e.target.dataset.file;
    if (fpath && liveServer) {
      const r = await fetch(`/api/file?path=${encodeURIComponent(fpath)}`);
      const d = await r.json();
      $("modalTitle").textContent = fpath;
      $("modalBody").innerHTML = `<pre>${esc(d.content || d.error || "Unable to load")}</pre>`;
      $("modal").showModal();
      return;
    }
    const tid = e.target.dataset.test;
    if (tid && liveServer) {
      e.target.textContent = "Running...";
      const r = await fetch(`/api/run_check?id=${encodeURIComponent(tid)}&impl=solution`, { method: "POST" });
      const res = await r.json();
      statusMap[tid] = res;
      render();
    }
  };

  $("closeModal").onclick = () => $("modal").close();
  $("viewDays").onclick = () => {
    state.view = "stages";
    $("viewDays").classList.add("active");
    $("viewDag").classList.remove("active");
    render();
  };
  $("viewDag").onclick = () => {
    state.view = "dag";
    $("viewDag").classList.add("active");
    $("viewDays").classList.remove("active");
    render();
  };

  $("exportBtn").onclick = () => {
    const blob = new Blob([JSON.stringify({ done: [...done] }, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "universal_learning_progress.json";
    a.click();
  };
  $("importBtn").onclick = () => $("importFile").click();
  $("importFile").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const data = JSON.parse(await file.text());
    done.clear();
    (data.done || []).forEach((id) => done.add(id));
    localStorage.setItem(KEY, JSON.stringify([...done]));
    render();
  };

  render();
  probeServer();
})();
