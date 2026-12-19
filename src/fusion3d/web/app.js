const $ = (s) => document.querySelector(s);
let specification,
  result,
  tab = "input",
  cloud = null,
  angle = 0.25,
  pitch = 0.3,
  auto = true,
  zoom = 1;
const file = (p) => "/files/" + p;
const frame = () => specification.frames[$("#frame").selectedIndex];
const number = () => frame().split("_").at(-1);
const current = () => result?.frames.find((f) => f.id === frame());
async function initialize() {
  specification = await (await fetch("/api/input")).json();
  specification.frames.forEach((id) => {
    let o = document.createElement("option");
    o.textContent = "Кадр " + id.split("_").at(-1);
    $("#frame").append(o);
  });
  $("#frame").onchange = refresh;
  $("#variant").onchange = refresh;
  $("#support").onchange = loadCloud;
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) => (b.onclick = () => switchTab(b.dataset.tab)));
  $("#rotate").onclick = () => {
    auto = !auto;
    $("#rotate").textContent =
      "Обертання: " + (auto ? "увімкнено" : "вимкнено");
  };
  $("#start").onclick = async () => {
    await fetch("/api/run", { method: "POST" });
  };
  const metrics = await (await fetch("/api/metrics")).json();
  const labels = {
    B1: "Найближчий сусід",
    B2: "Лінійна інтерполяція",
    M1: "M1 · LiDAR",
    M0: "M0 · RGB + LiDAR",
  };
  ["B1", "B2", "M1", "M0"].forEach((name) => {
    let m = metrics.metrics[name].held;
    let row = document.createElement("tr");
    if (name === "M0") row.className = "best";
    [labels[name], m.mae_m.toFixed(6), m.rmse_m.toFixed(6)].forEach((v) => {
      let cell = document.createElement("td");
      cell.textContent = v;
      row.append(cell);
    });
    $("#metric-rows").append(row);
  });
  $("#mae").textContent = metrics.metrics.M0.held.mae_m.toFixed(6);
  $("#gain").textContent = metrics.rgb_mae_advantage_percent.toFixed(3) + "%";
  refresh();
  poll();
}
async function poll() {
  const state = await (await fetch("/api/state")).json();
  $("#status").textContent = state.label;
  $("#start").disabled = state.status === "running";
  $("#progress").classList.toggle(
    "hidden",
    state.status === "idle" || state.status === "ready",
  );
  $("#stage").textContent = state.label;
  $("#progress progress").value = state.completed;
  $("#log").textContent = state.events.slice(-3).join("\n");
  if (state.status === "ready" && !result) {
    result = state.summary;
    document
      .querySelectorAll("[data-tab]")
      .forEach((b) => (b.disabled = false));
    $("#start").textContent = "Повторити обробку";
    refresh();
  }
  if (state.status === "running") result = null;
  setTimeout(poll, 800);
}
function switchTab(name) {
  tab = name;
  ["input", "depth", "cloud", "metrics"].forEach((n) =>
    $("#" + n).classList.toggle("hidden", name !== n),
  );
  document
    .querySelectorAll("[data-tab]")
    .forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $("#heading").textContent = {
    input: "RGB та справжній LiDAR",
    depth: "Доповнена карта глибини",
    cloud: "Кольорова хмара точок",
    metrics: "Фінальне оцінювання на test",
  }[name];
  $("#variant").classList.toggle("hidden", !["depth", "cloud"].includes(name));
  $("#support").classList.toggle("hidden", name !== "cloud");
  $("#rotate").classList.toggle("hidden", name !== "cloud");
  refresh();
}
function refresh() {
  $("#rgb").src = file("data/input/" + number() + "-rgb.png");
  $("#lidar").src = file("data/input/" + number() + "-lidar.png");
  $("#depth-rgb").src = $("#rgb").src;
  if (current()) {
    const base = current().variants[$("#variant").value].directory;
    $("#prediction").src = file(base + "/depth_pred.png");
    $("#error").src = file(base + "/error.png");
    if (tab === "cloud") loadCloud();
  }
}
let cloudRequest = 0;
async function loadCloud() {
  if (!current()) return;
  const request = ++cloudRequest;
  const entry = current().variants[$("#variant").value];
  const response = await fetch(
    file(entry.directory + "/points-" + $("#support").value + ".json"),
  );
  const data = await response.json();
  if (request !== cloudRequest) return;
  cloud = data;
  angle = 0.25;
  pitch = 0.3;
  zoom = 1;
  const axes = [0, 1, 2].map((i) =>
    data.points.map((p) => (i === 1 ? -p[i] : p[i])).sort((a, b) => a - b),
  );
  cloud.center = axes.map((v) => v[Math.floor(v.length / 2)]);
  $("#cloudnote").textContent =
    data.displayed_points.toLocaleString("uk-UA") +
    " точок у перегляді / " +
    data.total_points.toLocaleString("uk-UA") +
    " у вибраній області · X праворуч, Y вниз, Z уперед";
}
const canvas = $("#canvas"),
  ctx = canvas.getContext("2d");
let last = 0,
  drag = null;
canvas.onpointerdown = (e) => {
  drag = [e.clientX, e.clientY];
  canvas.setPointerCapture(e.pointerId);
  auto = false;
  $("#rotate").textContent = "Обертання: вимкнено";
};
canvas.onpointerup = () => (drag = null);
canvas.onpointermove = (e) => {
  if (drag) {
    angle += (e.clientX - drag[0]) * 0.007;
    pitch += (e.clientY - drag[1]) * 0.007;
    drag = [e.clientX, e.clientY];
  }
};
canvas.onwheel = (e) => {
  e.preventDefault();
  zoom = Math.max(0.3, Math.min(3, zoom * Math.exp(-e.deltaY * 0.001)));
};
function draw(now) {
  requestAnimationFrame(draw);
  if (tab !== "cloud" || !cloud || now - last < 45) return;
  const dt = (now - last) / 1000;
  last = now;
  if (auto) angle += Math.min(dt, 0.1) * 0.25;
  const box = canvas.getBoundingClientRect();
  canvas.width = box.width;
  canvas.height = box.height;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const ca = Math.cos(angle),
    sa = Math.sin(angle),
    cp = Math.cos(pitch),
    sp = Math.sin(pitch),
    center = cloud.center;
  const projected = cloud.points
    .map((p, i) => {
      const x = p[0] - center[0],
        y = -p[1] - center[1],
        z = p[2] - center[2];
      const xx = ca * x + sa * z,
        zz = -sa * x + ca * z,
        yy = cp * y - sp * zz,
        depth = sp * y + cp * zz;
      const scale = (620 * zoom) / (90 + depth);
      return [
        canvas.width / 2 + xx * scale,
        canvas.height / 2 - yy * scale,
        depth,
        i,
      ];
    })
    .sort((a, b) => b[2] - a[2]);
  for (const [x, y, z, i] of projected) {
    if (z < -85) continue;
    const c = cloud.colors[i];
    ctx.fillStyle = `rgb(${c[0]},${c[1]},${c[2]})`;
    ctx.fillRect(x, y, 1.9, 1.9);
  }
  ctx.fillStyle = "#60748a";
  ctx.font = "12px system-ui";
  ctx.fillText("Координати камери · метри", 15, 23);
}
requestAnimationFrame(draw);
initialize();
