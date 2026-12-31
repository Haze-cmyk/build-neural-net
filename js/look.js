/* What the page can show besides text: the drawing pad, pictures, small games as movies, and files to download. */
const Look = (() => {
  const make = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };
  const button = (text, onclick, cls = "") => make("button", { type: "button", textContent: text, onclick, className: cls });
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  /* The same steps as to_image() in Python, so a drawing looks to the net like the letters it learned from. */
  function toImage(strokes, pen = 1.2) {
    const all = strokes.flat(), at = (f, i) => Math[f](...all.map((p) => p[i]));
    const lo = [at("min", 0), at("min", 1)], hi = [at("max", 0), at("max", 1)], scale = 11 / Math.max(hi[0] - lo[0], hi[1] - lo[1], 1e-6);
    const put = (p) => [0, 1].map((i) => (p[i] - (lo[i] + hi[i]) / 2) * scale + 8);
    const lines = strokes.flatMap((s) => (s.length > 1 ? s.slice(1).map((p, i) => [put(s[i]), put(p)]) : [[put(s[0]), put(s[0])]]));
    return Array.from({ length: 256 }, (_, k) => {
      const x = (k % 16) + 0.5, y = Math.floor(k / 16) + 0.5; let far = 99;
      for (const [a, b] of lines) { const dx = b[0] - a[0], dy = b[1] - a[1], t = Math.max(0, Math.min(1, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy + 1e-9))); far = Math.min(far, Math.hypot(x - a[0] - t * dx, y - a[1] - t * dy)); }
      return Math.max(0, Math.min(1, pen - far));
    });
  }

  function forward(net, x) {
    net.W.forEach((W, i) => { const out = net.b[i].slice(); x.forEach((v, r) => { if (v) W[r].forEach((w, c) => { out[c] += v * w; }); }); x = i < net.W.length - 1 ? out.map((v) => Math.max(0, v)) : out; });
    return x;
  }
  const softmax = (s) => { const m = Math.max(...s), e = s.map((v) => Math.exp(v - m)), t = e.reduce((a, b) => a + b, 0); return e.map((v) => v / t); };

  /* Paint a grid of numbers. Negative numbers get a second colour. */
  function paint(canvas, grid) {
    const h = grid.length, w = grid[0].length, c = canvas.getContext("2d"), flat = grid.flat(), lo = Math.min(...flat), top = lo < 0 ? Math.max(...flat.map(Math.abs)) : 1;
    canvas.width = w; canvas.height = h; const im = c.createImageData(w, h);
    flat.forEach((v, i) => { const a = Math.min(1, Math.abs(v) / (top || 1)), to = lo < 0 ? (v < 0 ? [235, 120, 90] : [110, 175, 245]) : [255, 255, 255]; for (let k = 0; k < 3; k++) im.data[4 * i + k] = 22 + (to[k] - 22) * a; im.data[4 * i + 3] = 255; });
    c.putImageData(im, 0, 0);
  }
  const rows = (x) => Array.from({ length: 16 }, (_, i) => x.slice(16 * i, 16 * i + 16));

  /* A square to draw on. change(strokes) is called while you draw. */
  function pad(change) {
    const cv = make("canvas", { width: 520, height: 520, className: "pad" }), c = cv.getContext("2d"); let S = [], on = false;
    cv.setAttribute("role", "img"); cv.setAttribute("aria-label", "Drawing pad. Draw a letter with your mouse or finger.");
    const draw = () => { c.clearRect(0, 0, 520, 520); c.lineWidth = 26; c.lineCap = c.lineJoin = "round"; c.strokeStyle = css("--ink");
      if (!S.length) { c.fillStyle = css("--soft"); c.font = "28px sans-serif"; c.textAlign = "center"; c.fillText("Draw a letter here", 260, 268); }
      S.forEach((s) => { c.beginPath(); c.moveTo(...s[0]); s.forEach((p) => c.lineTo(...p)); if (s.length === 1) c.lineTo(s[0][0] + 0.1, s[0][1]); c.stroke(); }); };
    const at = (e) => { const r = cv.getBoundingClientRect(); return [520 * (e.clientX - r.left) / r.width, 520 * (e.clientY - r.top) / r.height].map((v) => Math.round(Math.max(0, Math.min(520, v)))); };
    cv.onpointerdown = (e) => { e.preventDefault(); try { cv.setPointerCapture(e.pointerId); } catch {} on = true; S.push([at(e)]); draw(); change(S); };
    cv.onpointermove = (e) => { if (!on) return; const p = at(e), s = S[S.length - 1], q = s[s.length - 1]; if (Math.hypot(p[0] - q[0], p[1] - q[1]) < 6) return; s.push(p); draw(); change(S); };
    cv.onpointerup = cv.onpointercancel = () => { on = false; };
    requestAnimationFrame(draw);
    return { el: cv, clear() { S = []; draw(); change(S); }, get strokes() { return S; } };
  }

  /* The pad with the net's best three guesses next to it */
  function letters(net, names) {
    const sees = make("canvas", { className: "sees" }), list = make("ol", { className: "guess" }); list.setAttribute("aria-live", "polite");
    const p = pad((S) => {
      const x = S.length ? toImage(S) : Array(256).fill(0); paint(sees, rows(x));
      const best = S.length ? softmax(forward(net, x)).map((v, i) => [v, names[i]]).sort((a, b) => b[0] - a[0]).slice(0, 3) : [];
      list.replaceChildren(...best.map(([v, n]) => { const bar = make("i"); bar.style.width = `${100 * v}%`; return make("li", {}, make("b", { textContent: n }), make("span", {}, bar), make("em", { textContent: `${Math.round(100 * v)}%` })); }));
      if (!best.length) list.append(make("li", { className: "none", textContent: "No drawing yet" }));
    });
    paint(sees, rows(Array(256).fill(0))); list.append(make("li", { className: "none", textContent: "No drawing yet" }));
    return make("div", { className: "drawing" }, make("div", {}, p.el, button("Clear", () => p.clear())), make("div", {}, make("p", { textContent: "The net's guess" }), list, make("p", { textContent: "What the net sees" }), sees));
  }

  function pictures(p) {
    return make("div", { className: "pics" + (p.images.length < 4 ? " big" : "") }, ...p.images.map((g, i) => { const cv = make("canvas"); paint(cv, g); return make("figure", {}, cv, ...(p.labels[i] ? [make("figcaption", { textContent: p.labels[i] })] : [])); }));
  }

  const COLOURS = { blue: "#6eaff5", yellow: "#f0c94a", red: "#eb785a", green: "#6cc070", grey: "#8b919c", white: "#ffffff" };
  function scene(c, shapes) {
    const k = c.canvas.width / 20, col = (n) => COLOURS[n] || n; c.fillStyle = "#16181c"; c.fillRect(0, 0, c.canvas.width, c.canvas.height); c.lineWidth = 0.18 * k; c.lineCap = "round";
    for (const [kind, x, y, a, b, d] of shapes) {
      if (kind === "circle") { c.fillStyle = col(b); c.beginPath(); c.arc(x * k, y * k, a * k, 0, 7); c.fill(); }
      if (kind === "box") { c.fillStyle = col(d); c.fillRect(x * k, y * k, a * k, b * k); }
      if (kind === "line") { c.strokeStyle = col(d); c.beginPath(); c.moveTo(x * k, y * k); c.lineTo(a * k, b * k); c.stroke(); }
      if (kind === "text") { c.fillStyle = "#e6e8eb"; c.font = `${0.8 * k}px sans-serif`; c.fillText(a, x * k, y * k); }
    }
  }
  const screen = (label) => { const cv = make("canvas", { width: 800, height: 400, className: "screen" }); cv.setAttribute("role", "img"); cv.setAttribute("aria-label", label); return cv; };

  function movie(m) {
    const cv = screen("The game as a short film"), c = cv.getContext("2d"), n = m.frames.length, bar = make("input", { type: "range", min: 0, max: Math.max(0, n - 1), value: 0 }); let i = 0, last = 0, going = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    bar.setAttribute("aria-label", "Frame"); const show = () => { if (n) scene(c, m.frames[i]); bar.value = i; };
    const play = button(going ? "Pause" : "Play", () => { going = !going; if (going && i >= n - 1) i = 0; play.textContent = going ? "Pause" : "Play"; });
    bar.oninput = () => { i = +bar.value; going = false; play.textContent = "Play"; show(); };
    const tick = (t) => { if (!cv.isConnected && last) return; if (going && t - last >= 1000 / m.fps - 4) { last = t; show(); if (i < n - 1) i++; else { going = false; play.textContent = "Play again"; } } else if (!last) last = t; requestAnimationFrame(tick); };
    show(); requestAnimationFrame(tick);
    return make("div", { className: "movie" }, cv, make("div", { className: "bar" }, play, bar));
  }

  function file(f) {
    const a = make("a", { className: "btn", download: f.name, textContent: `Download ${f.name}`, href: URL.createObjectURL(new Blob([f.text], { type: "application/json" })) });
    return make("p", {}, a, make("span", { className: "size", textContent: ` ${Math.max(1, Math.round(f.text.length / 1024))} KB` }));
  }

  /* ---------- things above the editor that give Python something of yours ---------- */
  const store = (k, v) => { try { if (v === undefined) return JSON.parse(localStorage.getItem(k)); localStorage.setItem(k, JSON.stringify(v)); } catch { return null; } };
  const py = (x) => "[" + x.map((v) => +v.toFixed(3)).join(",") + "]";
  const WIDGETS = {
    guess: () => ({ el: letters(BRAIN, [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"]), setup: () => "" }),
    draw() { let S = []; const p = pad((s) => { S = s; }); return { el: make("div", { className: "drawing" }, make("div", {}, p.el, button("Clear", () => p.clear()))), setup: () => (S.length ? `\ndrawing = np.array(${py(toImage(S))}).reshape(16, 16)\n` : "") }; },
    collect() {
      const KEY = "first-stop-nets-letters"; let mine = store(KEY) || [];
      const pick = make("select", {}, ...[..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"].map((l) => make("option", { textContent: l }))), note = make("p", { className: "tip" }), p = pad(() => {}); note.setAttribute("role", "status");
      const say = () => { const n = {}; mine.forEach((m) => { n[m[0]] = (n[m[0]] || 0) + 1; }); note.textContent = mine.length ? `Saved: ${Object.entries(n).sort().map(([l, k]) => `${l} × ${k}`).join(", ")}` : "Nothing saved yet."; }; say();
      const add = button("Save this drawing", () => { if (!p.strokes.length) { note.textContent = "Draw the letter first."; return; } mine.push([pick.value, toImage(p.strokes).map((v) => +v.toFixed(3))]); mine = mine.slice(-300); store(KEY, mine); p.clear(); say(); }, "main");
      return { el: make("div", { className: "drawing" }, make("div", {}, p.el), make("div", {}, make("label", {}, "This is the letter ", pick), make("div", { className: "bar" }, add, button("Clear", () => p.clear()), button("Delete all saved", () => { mine = []; store(KEY, mine); say(); })), note)), setup: () => (mine.length ? `\nmy_letters = [${mine.map(([l, x]) => `("${l}", ${py(x)})`).join(",")}]\n` : "") };
    },
    walk() {
      const cv = screen("A small game. Walk to the yellow flag and stand still on it."), c = cv.getContext("2d"), note = make("p", { className: "tip", textContent: "Use the arrow keys, or hold the buttons. Walk to the yellow circle, and let go to stand still on it." }), M = [[0, 0], [-0.25, 0], [0.25, 0], [0, -0.25], [0, 0.25]], KEYS = { ArrowLeft: 1, ArrowRight: 2, ArrowUp: 3, ArrowDown: 4 };
      let me = [10, 5], flag = [16, 3], wait = 0, score = 0, held = [], log = [], timer = 0; note.setAttribute("role", "status");
      const show = () => scene(c, [["circle", ...flag, 0.7, "yellow"], ["box", me[0] - 0.4, me[1] - 0.4, 0.8, 0.8, "blue"], ["text", 0.4, 0.9, `flags: ${score}`]]);
      const stop = () => { clearInterval(timer); timer = 0; held = []; go.textContent = "Play"; if (log.length) note.textContent = `Recorded ${log.length} moments of you playing. They're in my_moves now, so press Run.`; };
      const tick = () => { if (!cv.isConnected) { clearInterval(timer); return; } const a = held[held.length - 1] || 0; log.push([(flag[0] - me[0]) / 10, (flag[1] - me[1]) / 10, a]); me = [Math.min(19.5, Math.max(0.5, me[0] + M[a][0])), Math.min(9.5, Math.max(0.5, me[1] + M[a][1]))];
        wait = !a && Math.abs(flag[0] - me[0]) < 0.5 && Math.abs(flag[1] - me[1]) < 0.5 ? wait + 1 : 0; if (wait === 15) { score++; wait = 0; flag = [1 + 18 * Math.random(), 1 + 8 * Math.random()]; } note.textContent = `Recording: ${log.length} moments, ${score} flags. Get about 10 flags.`; show(); if (log.length >= 4000) stop(); };
      const go = button("Play", () => { if (timer) return stop(); log = []; score = 0; go.textContent = "Stop"; timer = setInterval(tick, 33); go.focus(); }, "main");
      const press = (a) => { if (!held.includes(a)) held.push(a); }, lift = (a) => { held = held.filter((x) => x !== a); };
      const arrows = ["←", "→", "↑", "↓"].map((t, i) => { const b = button(t, null); b.setAttribute("aria-label", ["Left", "Right", "Up", "Down"][i]); b.onpointerdown = (e) => { e.preventDefault(); press(i + 1); }; b.onpointerup = b.onpointerleave = b.onpointercancel = () => lift(i + 1); return b; });
      const el = make("div", { className: "movie" }, cv, make("div", { className: "bar arrows" }, go, ...arrows), note);
      el.addEventListener("keydown", (e) => { if (timer && KEYS[e.key]) { e.preventDefault(); press(KEYS[e.key]); } }); el.addEventListener("keyup", (e) => { if (KEYS[e.key]) lift(KEYS[e.key]); }); el.addEventListener("focusout", () => { held = []; }); show();
      return { el, setup: () => (log.length && !timer ? `\nmy_moves = [${log.map(([x, y, a]) => `(${x.toFixed(3)},${y.toFixed(3)},${a})`).join(",")}]\n` : "") };
    },
  };
  const SHOW = { pictures, movie, file, letters: (p) => letters(p, p.letters) };
  return { show: (p) => SHOW[p.kind](p), widget: (name) => WIDGETS[name](), toImage, forward };
})();
