"""Train the net for letters and digits for the drawing pad on the start page and write it to js/brain.js. Same code as lesson 13, with more letters."""
import base64, json, subprocess
from pathlib import Path

HERE = Path(__file__).parent
ns = {}
exec(json.loads(subprocess.check_output(["node", str(HERE / "dump.js")]))["SETUP"]["net loss adam letters"], ns)
np, Net, Adam = ns["np"], ns["Net"], ns["Adam"]
rng = np.random.default_rng(0)
X, y = ns["make_letters"](55000, rng, ns["SIGNS"])
X_val, y_val = ns["make_letters"](6000, rng, ns["SIGNS"])
net = Net([256, 128, 36])
opt = Adam(net.params(), lr=0.003)
steps = 15000
for step in range(steps):
    pick = rng.integers(0, len(X), 128)
    loss, grad = ns["softmax_loss"](net.forward(X[pick] + rng.normal(0, 0.05, (128, 256))), y[pick])
    opt.lr = 0.003 * (1 - step / steps)
    opt.step(net.backward(grad))
right = lambda: (net.forward(X_val).argmax(1) == y_val).mean()
print("right:", right())
parts = []
for i, w in enumerate(net.W):
    scale = abs(w).max() / 127
    small = np.round(w / scale).astype(np.int8)
    net.W[i] = small * scale
    parts.append([*w.shape, float(f"{scale:.6g}"), base64.b64encode(small.tobytes()).decode()])
print("right with small weights:", right())
(HERE.parent / "js" / "brain.js").write_text(
    "/* The trained letter net for the drawing pad, made by tools/train_brain.py. Each weight is one byte. */\n"
    "const BRAIN = { W: " + json.dumps(parts) + ".map(([rows, cols, scale, text]) => { const b = Int8Array.from(atob(text), (c) => c.charCodeAt(0)); return Array.from({ length: rows }, (_, r) => Array.from(b.subarray(r * cols, (r + 1) * cols), (v) => v * scale)); }),\n"
    "  b: " + json.dumps([v.round(4).tolist() for v in net.b]) + " };\n")
