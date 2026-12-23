const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c != null));
  return node;
};
const video = $("video");
const canvas = $("overlay");
const calm = matchMedia("(prefers-reduced-motion: reduce)");

const MARK = 14; // pixels, width of a mark on the timeline and the gap that keeps two apart
const ROW = 24;
const BEFORE = 1.2; // seconds played before and after an event
const AFTER = 0.9;

let data, run, selected, stopAt;

const word = (label) => (label === "two-wheeler" ? "motorbike" : label);
const seconds = (t) => `${t.toFixed(1)} s`;

/** Where a tracked vehicle is at time t, between the two nearest detections. */
function boxAt(track, t) {
  const trail = run.trails[track];
  if (!trail || t < trail[0][0] - 0.05 || t > trail.at(-1)[0] + 0.05) return null;
  const i = trail.findIndex((p) => p[0] >= t);
  if (i <= 0) return trail.at(i < 0 ? -1 : 0).slice(1);
  const [a, b] = [trail[i - 1], trail[i]];
  const share = (t - a[0]) / (b[0] - a[0]);
  return a.slice(1).map((v, k) => v + (b[k + 1] - v) * share);
}

function draw() {
  const [width, height] = run.size;
  const scale = canvas.clientWidth / width;
  const ratio = devicePixelRatio;
  const w = Math.round(canvas.clientWidth * ratio);
  const h = Math.round(canvas.clientHeight * ratio);
  if (canvas.width !== w || canvas.height !== h) Object.assign(canvas, { width: w, height: h });
  const c = canvas.getContext("2d");
  c.setTransform(scale * ratio, 0, 0, scale * ratio, 0, 0);
  c.clearRect(0, 0, width, height);
  const stroke = (color, size, path) => {
    for (const [s, extra] of [
      ["rgb(0 0 0 / .55)", 2.5],
      [color, 0],
    ]) {
      c.strokeStyle = s;
      c.lineWidth = (size + extra) / scale;
      c.beginPath();
      path();
      c.stroke();
    }
  };
  c.lineJoin = c.lineCap = "round";
  for (const { a, b } of Object.values(run.lines)) {
    stroke("#ffd43b", 2.5, () => (c.moveTo(...a), c.lineTo(...b)));
  }
  if (!selected) return;
  const trail = run.trails[selected.track].filter((p) => Math.abs(p[0] - selected.t) <= 1.5);
  // Vehicles are counted where their wheels are, so the path runs along the bottom of the boxes.
  stroke("#7cc4ff", 2, () => trail.forEach(([, x, y, , bh]) => c.lineTo(x, y + bh / 2)));
  const box = boxAt(selected.track, video.currentTime);
  if (box) stroke("#ffffff", 2.5, () => c.rect(box[0] - box[2] / 2, box[1] - box[3] / 2, box[2], box[3]));
}

function tick() {
  if (stopAt != null && video.currentTime >= stopAt) {
    stopAt = null;
    video.pause();
  }
  $("clock").value = seconds(video.currentTime);
  $("lanes").style.setProperty("--at", video.currentTime / run.seconds);
  draw();
  if (!video.paused) requestAnimationFrame(tick);
}

function select(event, { play = true, focus = false } = {}) {
  selected = event;
  for (const b of $("lanes").querySelectorAll("button")) {
    const mine = b.dataset.id === event.id;
    b.setAttribute("aria-pressed", mine);
    b.tabIndex = mine ? 0 : -1;
    if (mine && focus) b.focus();
  }
  showEvent();
  if (play && !calm.matches) return playMoment();
  stopAt = null;
  video.pause();
  video.currentTime = event.t;
}

function playMoment() {
  video.currentTime = Math.max(selected.t - BEFORE, 0);
  stopAt = Math.min(selected.t + AFTER, run.seconds - 0.05);
  video.play().catch(() => {});
}

function step(by) {
  const i = run.events.indexOf(selected) + by;
  if (run.events[i]) select(run.events[i], { focus: $("lanes").contains(document.activeElement) });
}

function showEvent() {
  const e = selected;
  const i = run.events.indexOf(e);
  const icon = (id) => {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("aria-hidden", "true");
    svg.innerHTML = `<use href="#${id}" />`;
    return svg;
  };
  const move = (by, id, name) =>
    el("button", { type: "button", ariaLabel: name, disabled: !run.events[i + by], onclick: () => step(by) }, icon(id));
  const hand =
    e.real == null
      ? "Outside the part counted by hand"
      : e.real
        ? "The hand count has this vehicle"
        : "The hand count has no such vehicle";
  const facts = el(
    "dl",
    { className: "facts" },
    el("dt", {}, "Line"),
    el("dd", {}, `${e.line}, ${e.direction}`),
    el("dt", {}, "Doubts"),
    el("dd", {}, e.doubts.length ? e.doubts.join("; ") : "none, so the model is not asked"),
    el("dt", {}, "By hand"),
    el("dd", {}, hand),
  );
  const parts = [
    el(
      "div",
      { className: "title" },
      el("h2", {}, `${e.id}: ${word(e.label)} at ${seconds(e.t)}`),
      el("div", { className: "steps" }, move(-1, "previous", "Previous event"), move(1, "next", "Next event")),
    ),
    facts,
    el("button", { type: "button", className: "moment", onclick: playMoment }, icon("play"), "Play this moment"),
  ];
  if (e.outcome) {
    const said = { confirmed: "the same vehicle", rejected: "two different vehicles", unsure: "it cannot tell" };
    const [first, second] = e.reason.replace(/^before: /, "").split("; after: ");
    const photo = (side, words) =>
      el(
        "figure",
        {},
        el("img", {
          src: `photos/${run.clip}/${e.id}-${side}.jpg`,
          alt: `The vehicle ${side} the line`,
          loading: "lazy",
        }),
        el("figcaption", {}, el("b", {}, side === "before" ? "Before the line " : "After the line "), words ?? ""),
      );
    const agrees = e.real == null || e.outcome === "unsure" ? null : (e.outcome === "confirmed") === e.real;
    parts.push(
      el("div", { className: "photos" }, photo("before", first), photo("after", second)),
      el(
        "p",
        { className: `verdict ${e.outcome}` },
        el("strong", {}, `The model says: ${said[e.outcome]}.`),
        agrees == null ? null : agrees ? " The hand count agrees." : " The hand count disagrees.",
      ),
    );
  }
  $("event").replaceChildren(...parts);
}

/** Puts marks that would touch into rows below each other. */
function layLanes() {
  const width = $("lanes").clientWidth;
  for (const lane of $("lanes").querySelectorAll(".lane")) {
    const ends = [];
    for (const mark of lane.querySelectorAll("[data-t]")) {
      const x = (mark.dataset.t / run.seconds) * width;
      let row = ends.findIndex((end) => x - end >= MARK + 2);
      if (row < 0) row = ends.length;
      ends[row] = x;
      mark.style.left = `${Math.min(x, width - MARK / 2)}px`;
      mark.style.top = `${row * ROW}px`;
    }
    lane.style.height = `${ends.length * ROW}px`;
  }
}

function showLanes() {
  const lanes = Object.keys(run.lines).map((line) => {
    const marks = [
      ...run.events.filter((e) => e.line === line).map((e) => ({ t: e.t, event: e })),
      ...run.missed.filter((m) => m.line === line),
    ].sort((a, b) => a.t - b.t);
    const lane = el("div", { className: "lane" });
    for (const { t, event, label } of marks) {
      const mark = event
        ? el("button", {
            type: "button",
            className: `mark ${event.outcome === "rejected" ? "rejected" : event.doubts.length ? "doubtful" : ""}`,
            ariaLabel: `${word(event.label)} at ${seconds(t)}${event.outcome === "rejected" ? ", rejected" : event.doubts.length ? ", doubtful" : ""}`,
            onclick: () => select(event),
          })
        : el("span", { className: "gap", title: `Missed: ${word(label)} at ${seconds(t)}` });
      mark.dataset.t = t;
      if (event) mark.dataset.id = event.id;
      lane.append(mark);
    }
    return [el("h3", {}, line), lane];
  });
  $("lanes").replaceChildren(...lanes.flat());
  layLanes();
}

function score(runs, remove) {
  const n = { right: 0, extra: 0, missed: 0 };
  for (const r of runs) {
    n.missed += r.missed.length;
    for (const e of r.events) {
      if (e.real == null) continue;
      if (remove && e.outcome === "rejected") n.missed += e.real ? 1 : 0;
      else n[e.real ? "right" : "extra"] += 1;
    }
  }
  return { ...n, f1: (2 * n.right) / (2 * n.right + n.extra + n.missed) };
}

function showScores() {
  const remove = $("remove").checked;
  document.body.classList.toggle("removing", remove);
  const final = data.runs.filter((r) => r.part === "final");
  const rows = [
    ["This clip", [run]],
    [`${final.length} test clips`, final],
  ];
  const cell = (now, was, digits = 0) =>
    el("td", {}, now.toFixed(digits), now === was ? null : el("small", {}, ` was ${was.toFixed(digits)}`));
  $("scores").replaceChildren(
    el("thead", {}, el("tr", {}, ...["", "Right", "Extra", "Missed", "F1"].map((h) => el("th", { scope: "col" }, h)))),
    el(
      "tbody",
      {},
      ...rows.map(([name, runs]) => {
        const [now, was] = [score(runs, remove), score(runs, false)];
        return el(
          "tr",
          {},
          el("th", { scope: "row" }, name),
          cell(now.right, was.right),
          cell(now.extra, was.extra),
          cell(now.missed, was.missed),
          cell(now.f1, was.f1, 3),
        );
      }),
    ),
  );
  const [before, after] = [score(final, false), score(final, true)];
  $("finding").textContent = remove
    ? `On the test clips the model removes ${before.extra - after.extra} of ${before.extra} extra events, and ${before.right - after.right} real vehicles with them. That is why eventproof marks a rejected event for review and keeps it in the count.`
    : "The test clips were not used to adjust anything. F1 falls with every extra and every missed vehicle.";
}

function open(next) {
  run = next;
  stopAt = null;
  for (const b of $("clips").children) b.setAttribute("aria-pressed", b.dataset.clip === run.clip);
  $("notice").hidden = true;
  video.poster = `clips/${run.clip}.jpg`;
  video.src = `clips/${run.clip}.mp4`;
  video.parentElement.style.aspectRatio = run.size.join(" / ");
  showLanes();
  select(run.events.find((e) => e.outcome === "rejected") ?? run.events[0], { play: false });
  showScores();
  tick();
}

video.addEventListener("play", () => {
  $("toggle").querySelector("use").setAttribute("href", "#pause");
  $("toggle").querySelector("span").textContent = "Pause";
  requestAnimationFrame(tick);
});
video.addEventListener("pause", () => {
  $("toggle").querySelector("use").setAttribute("href", "#play");
  $("toggle").querySelector("span").textContent = "Play clip";
});
video.addEventListener("seeked", () => tick());
video.addEventListener("loadedmetadata", () => (video.currentTime = selected.t));
video.addEventListener("error", () => {
  $("notice").hidden = false;
  $("notice").textContent = "This browser could not load the clip. The events and photos still work.";
});
$("toggle").onclick = () => {
  stopAt = null;
  if (!video.paused) return video.pause();
  if (video.ended) video.currentTime = 0;
  video.play().catch(() => {});
};
$("lanes").addEventListener("keydown", (e) => {
  const by = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (by) e.preventDefault(), step(by);
});
$("remove").onchange = showScores;
new ResizeObserver(() => run && (layLanes(), draw())).observe($("lanes"));

try {
  const reply = await fetch("data.json");
  if (!reply.ok) throw new Error(reply.statusText);
  data = await reply.json();
  $("clips").append(
    ...data.runs.map((r) => {
      const b = el(
        "button",
        { type: "button", onclick: () => open(r) },
        el("img", { src: `clips/${r.clip}.jpg`, alt: "" }),
        el("span", {}, r.name),
        el("small", {}, `${r.events.length} events`),
      );
      b.dataset.clip = r.clip;
      return b;
    }),
  );
  $("tools").append(...data.tools.flatMap((t) => [el("dt", {}, t.name), el("dd", {}, t.does)]));
  $("recorded").textContent =
    `The answers were recorded: ${data.model.model.split("/")[1]} in vLLM ${data.model.vllm} on an ${data.model.gpu}. No model runs in this page. The photos are the ones it was shown then; eventproof has since changed to photos that show the whole vehicle.`;
  open(data.runs[0]);
} catch (error) {
  $("notice").textContent = `The count could not be loaded (${error.message}). Reload the page to try again.`;
}
