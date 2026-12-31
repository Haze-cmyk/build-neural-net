lesson({ id: "save-load", stage: 3, title: "Save your net",
  about: "Put a trained net into a file, so you never have to train it again.", mins: 15,
  body: `After training, everything the net knows is in its weights and biases. If you save those numbers, you can load them somewhere else and get exactly the same answers. The training examples and the optimizer aren't needed any more.

A good format is *JSON*. It's plain text, and every language can read it. The file only has to contain the tables ~W~ and the lists ~b~, since the sizes of the layers can be seen from them.

Python prints about 17 digits for each number, and nobody needs that many. With 4 digits after the point the file gets much smaller, and the answers hardly change. The letter net has almost 19,000 numbers, so it fits into a file of roughly 150 KB.

When you load a net, check that it gives the same answers as before. The example does this with the validation examples. If the results differ, something got lost on the way, for instance the order of rows and columns.

The code ends with two files you can download. ~letters.json~ is for Python and game engines. ~letters.js~ has the same content with ~const NET =~ in front, so a web page can load it like any other script. You'll need it in the next lesson.`,
  code: [{ t: "Train, save, load and compare", pre: "net loss adam letters", slow: 1, limit: 90, c: String.raw`import json

rng = np.random.default_rng(0)
X, y = make_letters(4000, rng, SIGNS)                # letters and digits
X_val, y_val = make_letters(300, rng, SIGNS)
net = Net([256, 64, len(SIGNS)])
opt = Adam(net.params(), lr=0.003)
for _ in range(800):
    pick = rng.integers(0, len(X), 64)
    loss, grad = softmax_loss(net.forward(X[pick]), y[pick])
    opt.step(net.backward(grad))

def to_json(net):
    return json.dumps({"W": [w.round(4).tolist() for w in net.W],
                       "b": [b.round(4).tolist() for b in net.b]})

def from_json(text):
    data = json.loads(text)
    W = [np.array(w) for w in data["W"]]
    net = Net([W[0].shape[0]] + [w.shape[1] for w in W])
    net.W, net.b = W, [np.array(b) for b in data["b"]]
    return net

text = to_json(net)
copy = from_json(text)
a, b = net.forward(X_val), copy.forward(X_val)
print("numbers:", sum(p.size for p in net.params()), "  file:", len(text) // 1024, "KB")
print("biggest difference in a score:", round(abs(a - b).max(), 4))
print("same guess for", (a.argmax(1) == b.argmax(1)).sum(), "of", len(a), "drawings")

save_file("letters.json", text)
save_file("letters.js", "const NET = " + text + ";")` }],
  traps: ["Save what belongs to the net as well: the order of the inputs, how you scaled them, and what each output means. A file full of weights is useless if you don't know that input 3 was the speed divided by 10.", "Only load nets with formats like JSON when they come from other people. Python's pickle files can run any code when you open them."],
  quiz: [
    { q: "What do you need to use a finished net?", o: ["The weights and biases", "The weights and all training examples", "The optimizer"], a: 0, w: "The examples have done their job. What was learned from them is in the weights." }],
  ex: { pre: "net", p: "Write ~sizes_of(data)~. ~data~ is what you get from ~json.loads~, a dictionary with ~'W'~ and ~'b'~. ~W~ holds one table per layer, as lists of rows. Return the list you'd pass to ~Net~, such as ~[256, 64, 26]~.",
    starter: String.raw`def sizes_of(data):
    return []`,
    hint: "The number of inputs is the number of rows in the first table. After that, each list of biases has as many numbers as its layer has neurons.",
    tests: [["sizes_of({'W': [[[1, 2, 3], [4, 5, 6]]], 'b': [[0, 0, 0]]})", "[2, 3]"], ["sizes_of({'W': [[[1, 2]], [[1], [2]]], 'b': [[0, 0], [0]]})", "[1, 2, 1]"]],
    sol: String.raw`def sizes_of(data):
    return [len(data["W"][0])] + [len(b) for b in data["b"]]` },
  do: [
    { id: "small-weights", t: "Weights as whole numbers", d: "Medium", p: "To make a file really small, you can store each weight as a whole number from -127 to 127. Write ~pack(ws)~ for a list of weights that aren't all 0. The scale is the largest absolute weight divided by 127. Return the list of rounded ~w / scale~ and the scale.",
      starter: "def pack(ws):\n    return ws, 1.0", hint: "~max(abs(w) for w in ws)~ is the largest absolute weight.",
      tests: [["pack([1.27, -0.5, 0.0])", "([127, -50, 0], 0.01)"], ["pack([-2.54, 1.0])", "([-127, 50], 0.02)"]],
      sol: "def pack(ws):\n    scale = max(abs(w) for w in ws) / 127\n    return [round(w / scale) for w in ws], scale" },
    { id: "same-net", t: "Are these two nets the same?", d: "Easy", p: "Write ~same_net(a, b, room)~. ~a~ and ~b~ are lists of NumPy arrays. Return ~True~ if they have the same number of arrays, the same shapes, and no two values differ by more than ~room~.",
      starter: "import numpy as np\n\ndef same_net(a, b, room):\n    return True", hint: "Compare the shapes before you subtract, because arrays with different shapes can't always be subtracted. Return a plain ~True~ or ~False~ with ~bool()~.",
      tests: [["same_net([np.ones(2)], [np.ones(2) + 0.001], 0.01)", "True"], ["same_net([np.ones(2)], [np.ones(3)], 0.01)", "False"], ["same_net([np.ones(2)], [np.zeros(2)], 0.5)", "False"], ["same_net([np.ones(2)], [], 1)", "False"]],
      sol: "import numpy as np\n\ndef same_net(a, b, room):\n    if len(a) != len(b):\n        return False\n    return all(p.shape == q.shape and bool((abs(p - q) <= room).all()) for p, q in zip(a, b))" },
  ] });

lesson({ id: "any-language", stage: 3, title: "Run it in any language",
  about: "The way forwards is about ten lines, in a web page, Roblox, Unity or Godot.", mins: 30,
  body: `Training is easiest in Python, but the place where you want to use the net is often a website or a game. You don't need Python there, and you don't need a library either. Using a net only takes the way forwards, which is a few loops with multiplying and adding.

The first example shows those loops in Python without NumPy. If you can read this function, you can write it in any language. For each layer you start with the biases, add each input times its row of weights, and cut off negative numbers on every layer except the last. The result is the same as with NumPy.

After that comes a complete web page. Save it as ~index.html~, put the ~letters.js~ you downloaded in the last lesson next to it, and open it with a double click. You can draw a letter or a digit, and your net reads it, without a server or an internet connection. The function ~toImage~ centres and scales the drawing exactly as in the training, and that part is just as important as the net.

The last three are for game engines. In Roblox, Unity and Godot you load the JSON text once when the game starts and then call the function whenever a character has to decide something. A net with 10 inputs and 32 hidden neurons needs only a few hundred multiplications, so dozens of characters can think many times per second.`,
  code: [
    { t: "The loops behind @", pre: "net", slow: 1, c: String.raw`import json

net = Net([3, 8, 2], seed=4)                         # any net will do for this
text = json.dumps({"W": [w.tolist() for w in net.W], "b": [b.tolist() for b in net.b]})

def run(net, x):                                     # no NumPy in here
    for i in range(len(net["W"])):
        out = list(net["b"][i])                      # start with the biases
        for row, value in zip(net["W"][i], x):       # one row for each input
            for n, weight in enumerate(row):
                out[n] += value * weight
        if i < len(net["W"]) - 1:
            out = [max(0, v) for v in out]
        x = out
    return x

inputs = [0.5, -1.0, 2.0]
print("loops:", [round(v, 6) for v in run(json.loads(text), inputs)])
print("NumPy:", net.forward(np.array(inputs)).round(6).tolist())` },
    { t: "A web page that reads your letters and digits", where: "your browser, saved as index.html next to letters.js", python: false, c: String.raw`<!DOCTYPE html>
<meta charset="utf-8">
<title>Letter reader</title>
<canvas id="pad" width="300" height="300" style="border:1px solid; touch-action:none"></canvas>
<p><button id="clear">Clear</button> <b id="guess" style="font-size:40px"></b></p>
<script src="letters.js"></script>
<script>
const SIGNS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
const pad = document.getElementById("pad"), pen = pad.getContext("2d");
let strokes = [], drawing = false;

function run(net, x) {
  for (let i = 0; i < net.W.length; i++) {
    let out = [...net.b[i]];
    x.forEach((value, r) => net.W[i][r].forEach((weight, n) => { out[n] += value * weight; }));
    if (i < net.W.length - 1) out = out.map((v) => Math.max(0, v));
    x = out;
  }
  return x;
}

// centre the drawing, scale it and turn it into 16 x 16 pixels, as in the training
function toImage(strokes) {
  const all = strokes.flat(), xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const midX = (Math.min(...xs) + Math.max(...xs)) / 2, midY = (Math.min(...ys) + Math.max(...ys)) / 2;
  const size = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1);
  const put = (p) => [(p[0] - midX) * 11 / size + 8, (p[1] - midY) * 11 / size + 8];
  const image = [];
  for (let row = 0; row < 16; row++) for (let col = 0; col < 16; col++) {
    let far = 99;
    for (const s of strokes) for (let i = 0; i < s.length; i++) {
      const a = put(s[Math.max(0, i - 1)]), b = put(s[i]);
      const dx = b[0] - a[0], dy = b[1] - a[1], x = col + 0.5 - a[0], y = row + 0.5 - a[1];
      const t = Math.max(0, Math.min(1, (x * dx + y * dy) / (dx * dx + dy * dy + 1e-9)));
      far = Math.min(far, Math.hypot(x - t * dx, y - t * dy));
    }
    image.push(Math.max(0, Math.min(1, 1.2 - far)));
  }
  return image;
}

pad.onpointerdown = (e) => { drawing = true; strokes.push([[e.offsetX, e.offsetY]]); };
pad.onpointermove = (e) => {
  if (!drawing) return;
  const s = strokes[strokes.length - 1], from = s[s.length - 1];
  s.push([e.offsetX, e.offsetY]);
  pen.lineWidth = 14; pen.lineCap = "round";
  pen.beginPath(); pen.moveTo(...from); pen.lineTo(e.offsetX, e.offsetY); pen.stroke();
};
window.onpointerup = () => {
  if (!drawing) return;
  drawing = false;
  const scores = run(NET, toImage(strokes));
  document.getElementById("guess").textContent = SIGNS[scores.indexOf(Math.max(...scores))];
};
document.getElementById("clear").onclick = () => {
  strokes = []; pen.clearRect(0, 0, 300, 300); document.getElementById("guess").textContent = "";
};
</script>` },
    { t: "Roblox, in a ModuleScript named Net", where: "Roblox Studio", python: false, c: String.raw`local HttpService = game:GetService("HttpService")
local Net = {}

-- text is the content of your JSON file, for example from another ModuleScript
function Net.load(text)
	return HttpService:JSONDecode(text)
end

function Net.run(net, x)
	for i, W in ipairs(net.W) do
		local out = table.clone(net.b[i])
		for r, value in ipairs(x) do
			for n, weight in ipairs(W[r]) do
				out[n] += value * weight
			end
		end
		if i < #net.W then
			for n, v in ipairs(out) do
				out[n] = math.max(0, v)
			end
		end
		x = out
	end
	return x
end

-- the position of the highest score, starting at 1
function Net.best(scores)
	return table.find(scores, math.max(table.unpack(scores)))
end

return Net` },
    { t: "Unity, with the Newtonsoft Json package", where: "a Unity project", python: false, c: String.raw`using System;
using Newtonsoft.Json;

public class Net
{
    public float[][][] W;
    public float[][] b;

    public static Net Load(string json) => JsonConvert.DeserializeObject<Net>(json);

    public float[] Run(float[] x)
    {
        for (int i = 0; i < W.Length; i++)
        {
            var output = (float[])b[i].Clone();
            for (int r = 0; r < x.Length; r++)
                for (int n = 0; n < output.Length; n++)
                    output[n] += x[r] * W[i][r][n];
            if (i < W.Length - 1)
                for (int n = 0; n < output.Length; n++)
                    output[n] = Math.Max(0f, output[n]);
            x = output;
        }
        return x;
    }

    public static int Best(float[] scores)
    {
        int best = 0;
        for (int i = 1; i < scores.Length; i++)
            if (scores[i] > scores[best]) best = i;
        return best;
    }
}

// TextAsset file;  var net = Net.Load(file.text);  int action = Net.Best(net.Run(inputs));` },
    { t: "Godot 4", where: "a Godot project", python: false, c: String.raw`class_name Net

var W: Array
var b: Array

func _init(path: String) -> void:
	var data = JSON.parse_string(FileAccess.get_file_as_string(path))
	W = data["W"]
	b = data["b"]

func run(x: Array) -> Array:
	for i in W.size():
		var out: Array = b[i].duplicate()
		for r in x.size():
			for n in out.size():
				out[n] += x[r] * W[i][r][n]
		if i < W.size() - 1:
			for n in out.size():
				out[n] = max(0.0, out[n])
		x = out
	return x

func best(scores: Array) -> int:
	return scores.find(scores.max())

# var net = Net.new("res://brain.json")
# var action = net.best(net.run([0.5, -1.0]))` },
  ],
  traps: ["Lua starts counting at 1. Output 1 in Roblox is output 0 in Python, so write your list of actions with that in mind.", "Prepare the inputs in the game exactly as in the training, with the same order and the same scaling. When a net works in Python and acts silly in the game, this is nearly always the reason.", "Load the file once at the start. Reading it again for every decision is what makes a game stutter."],
  quiz: [
    { q: "What do you have to write in the other language?", o: ["The way forwards", "The way forwards and backwards", "The whole training"], a: 0, w: "Training is finished. The game only asks for answers." }],
  ex: { p: "Write ~run(W, b, x)~ without NumPy for one layer. ~W~ is a list of rows, one per input. ~b~ has one bias per neuron. Return the list of outputs, with ReLU.",
    starter: String.raw`def run(W, b, x):
    return b`,
    hint: "Copy the biases with ~list(b)~. Then loop over ~zip(W, x)~, and inside over the weights of the row.",
    tests: [["run([[1, 2], [3, 4]], [0, 1], [1, 1])", "[4, 7]"], ["run([[1, -2]], [0, 0], [3])", "[3, 0]"], ["run([[1.0], [1.0], [1.0]], [-1.0], [0.5, 0.25, 1.0])", "[0.75]"]],
    sol: String.raw`def run(W, b, x):
    out = list(b)
    for row, value in zip(W, x):
        for n, weight in enumerate(row):
            out[n] += value * weight
    return [max(0, v) for v in out]` },
  do: [
    { id: "flat-weights", t: "Weights in one long list", d: "Easy", p: "Some engines only like flat lists, so all the rows of W are put one after another. Write ~weight(flat, neurons, i, n)~. It returns the weight from input ~i~ to neuron ~n~, both counted from 0, where ~neurons~ is the number of neurons in the layer.",
      starter: "def weight(flat, neurons, i, n):\n    return flat[0]", hint: "Each row has ~neurons~ numbers, and you have to skip ~i~ rows.",
      tests: [["weight([1, 2, 3, 4, 5, 6], 3, 1, 0)", "4"], ["weight([1, 2, 3, 4, 5, 6], 2, 2, 1)", "6"], ["weight([1, 2, 3, 4, 5, 6], 3, 0, 2)", "3"]],
      sol: "def weight(flat, neurons, i, n):\n    return flat[i * neurons + n]" },
    { id: "work-per-decision", t: "What does a decision cost?", d: "Easy", p: "Write ~work(sizes, characters, per_second)~. It returns how many multiplications per second a game needs if each of the characters runs a net with these sizes that many times per second. Count one multiplication for each weight, and ignore the biases.",
      starter: "def work(sizes, characters, per_second):\n    return 0", hint: "A layer from a to b neurons has ~a * b~ weights.",
      tests: [["work([10, 32, 4], 1, 1)", "448"], ["work([10, 32, 4], 50, 10)", "224000"], ["work([256, 64, 26], 1, 60)", "1082880"]],
      sol: "def work(sizes, characters, per_second):\n    return sum(a * b for a, b in zip(sizes, sizes[1:])) * characters * per_second" },
  ] });

lesson({ id: "own-problem", stage: 3, title: "A net for your own problem",
  about: "How to choose inputs, outputs and examples, with an archer who learns to aim.", mins: 30,
  body: `When you want to use a net for something new, you have to answer three questions, and none of them is about code.

What goes in? Give the net what a person would need to decide, and nothing else. Use distances and directions as seen from the character instead of positions on the map, because "the enemy is 3 steps to my left" means the same everywhere. Then scale everything to roughly -1 to 1.

What comes out? If the net should pick one of several things, use one output for each with softmax. If it should give an amount, such as an angle or a speed, use one output without an activation and the squared difference as the loss.

Where do the examples come from? You can collect them from players, make them with a program, or let the net try things out, which is the topic of the next stage.

The example is an archer who has to hit a target in the wind. Working out the right angle with a formula is hard, but trying it out is easy. So the program shoots 3,000 arrows at random angles and writes down where they land. Then it turns the question around. If an arrow with this wind and this angle landed at 23 metres, then this is the right angle for a target at 23 metres. Every shot is an example, and none of them missed.

For the size of the net, start with one or two hidden layers of 32. Make sure it can learn 20 examples perfectly before you give it all of them. If it can't do that, there's a mistake in the code.`,
  code: [{ t: "An archer who allows for the wind", pre: "net adam", slow: 1, limit: 60, c: String.raw`rng = np.random.default_rng(0)

def shoot(angle, wind):                              # angle in degrees; returns the arrow's path
    a = np.radians(angle)
    vx, vy = 20 * np.cos(a), 20 * np.sin(a)
    t = np.linspace(0, 2 * vy / 9.8, 40)             # until it's back on the ground
    return vx * t + 0.5 * wind * t ** 2, vy * t - 4.9 * t ** 2

# random shots, turned into examples
angles, winds = rng.uniform(5, 40, 3000), rng.uniform(-3, 3, 3000)
landed = np.array([shoot(a, w)[0][-1] for a, w in zip(angles, winds)])
X = np.stack([landed / 20 - 1, winds / 3], axis=1)   # scaled to about -1 to 1
Y = angles[:, None] / 40

net = Net([2, 32, 1])
opt = Adam(net.params(), lr=0.01)
for step in range(1, 4001):
    pick = rng.integers(0, 3000, 64)
    wrong_by = net.forward(X[pick]) - Y[pick]
    opt.step(net.backward(2 * wrong_by / 64))
    if step == 2500:
        opt.lr = 0.001                               # smaller steps at the end
    if step in (1, 100, 4000):
        print(f"step {step:4}   loss {(wrong_by ** 2).mean():.5f}")

frames = []
for target, wind in [(12, 2.0), (30, -2.5), (22, 0.0), (33, 1.0)]:
    angle = float(net.forward(np.array([target / 20 - 1, wind / 3]))[0]) * 40
    path_x, path_y = shoot(angle, wind)
    print(f"target at {target} m, wind {wind:4}: angle {angle:.1f}, lands at {path_x[-1]:.1f} m")
    for i in list(range(40)) + [39] * 20:
        k = 0.5                                      # metres to the size of the field
        frames.append([("line", 0, 9, 20, 9, "grey"), ("box", 1 + target * k - 0.4, 8.6, 0.8, 0.4, "red"),
                       ("text", 0.4, 0.9, f"wind {wind}"), ("circle", 1 + path_x[i] * k, 9 - path_y[i] * k, 0.2, "yellow")])
movie(frames)` }],
  traps: ["A net guesses badly outside the range it was trained on. This archer has never seen a wind of 10, so don't expect a sensible angle for it.", "Angles have a jump between 359 and 0 degrees, although the two are neighbours. Give the net the sine and the cosine of the angle instead.", "If a short formula or an ~if~ solves the problem, use that. It's faster and never surprises you."],
  quiz: [
    { q: "Which input is best for a character that should follow the player?", o: ["The player's position on the map", "The position of the player as seen from the character", "The name of the level"], a: 1, w: "The answer depends on the direction from the character to the player, so give it exactly that." },
    { q: "The net should choose between attack, block and wait. How many outputs do you use?", o: ["1", "3", "9"], a: 1, w: "One score for each choice, and softmax for the training." }],
  ex: { p: "Write ~sees(me, enemy, view)~. ~me~ and ~enemy~ are (x, y) positions. Return a list of three numbers: the horizontal and the vertical distance from me to the enemy, both divided by ~view~ and limited to -1 to 1, and then 1.0 if the enemy is within ~view~ steps in both directions, otherwise 0.0.",
    starter: String.raw`def sees(me, enemy, view):
    return [0.0, 0.0, 0.0]`,
    hint: "~max(-1.0, min(1.0, value))~ limits a number.",
    tests: [["sees((5, 5), (8, 3), 10)", "[0.3, -0.2, 1.0]"], ["sees((0, 0), (30, 5), 10)", "[1.0, 0.5, 0.0]"], ["sees((0, 0), (-10, 0), 10)", "[-1.0, 0.0, 1.0]"]],
    sol: String.raw`def sees(me, enemy, view):
    dx, dy = (enemy[0] - me[0]) / view, (enemy[1] - me[1]) / view
    limit = lambda v: max(-1.0, min(1.0, v))
    return [limit(dx), limit(dy), 1.0 if abs(dx) <= 1 and abs(dy) <= 1 else 0.0]` },
  do: [
    { id: "one-hot", t: "Words as inputs", d: "Easy", p: "A net can't read the word 'sword'. For things without an order you use one input per possibility, with 1 for the right one and 0 for the others. This is called *one-hot*. Write ~one_hot(item, items)~, which returns that list.",
      starter: "def one_hot(item, items):\n    return []", hint: "One number for each entry in ~items~, and it's 1 if the entry is ~item~.",
      tests: [["one_hot('bow', ['sword', 'bow', 'none'])", "[0, 1, 0]"], ["one_hot('sword', ['sword', 'bow'])", "[1, 0]"], ["one_hot('axe', ['sword', 'bow'])", "[0, 0]"]],
      sol: "def one_hot(item, items):\n    return [int(i == item) for i in items]" },
    { id: "angle-input", t: "An angle without the jump", d: "Medium", p: "Write ~turn_needed(facing, target)~ for two angles in degrees. Return how far to turn to get from ~facing~ to ~target~ on the shorter way, as a number above -180 and up to 180. Positive means the angle has to grow.",
      starter: "def turn_needed(facing, target):\n    return target - facing", hint: "Take the difference ~% 360~ first. If it's above 180, going the other way is shorter, so subtract 360.",
      tests: [["turn_needed(350, 10)", "20"], ["turn_needed(10, 350)", "-20"], ["turn_needed(0, 180)", "180"], ["turn_needed(90, 45)", "-45"]],
      sol: "def turn_needed(facing, target):\n    d = (target - facing) % 360\n    return d - 360 if d > 180 else d" },
  ] });
