/* Course data starts here. Each stage file calls lesson({...}) once per lesson.
   Prose uses a tiny markup: ~code~, *italic*, "- " for list items, blank line for a new paragraph.
   do: is the list of practice tasks. Code with where: "..." can't run on the page and only gets a Copy button.
   widget: puts something above the editor that gives the code a drawing or a recording, see look.js. */
const STAGES = [
  { name: "One neuron" },
  { name: "A whole network" },
  { name: "Read handwriting" },
  { name: "Use it in your own project" },
  { name: "Teach it to play" },
  { name: "Where to go next" },
];
const LESSONS = [];
const lesson = (o) => LESSONS.push(o);

/* Helper code loaded before an example or exercise, for instance pre: "net loss adam". Order matters.
   what is shown to the learner; show replaces code that is too long to read. */
const HELPERS = {
  net: { what: 'The Net class', code: String.raw`import numpy as np

class Net:
    """Net([2, 16, 3]) has 2 inputs, 16 hidden neurons and 3 outputs."""
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, x):
        self.seen = [x]                              # what goes into each layer
        for i in range(len(self.W)):
            x = x @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                x = np.maximum(0, x)                 # ReLU, but not on the last layer
            self.seen.append(x)
        return x

    def backward(self, grad):
        """grad is the slope of the loss for each output. Returns the slopes for W and b."""
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, self.seen[i].T @ grad)
            gb.insert(0, grad.sum(axis=0))
            grad = grad @ self.W[i].T
            if i > 0:
                grad = grad * (self.seen[i] > 0)     # back through the ReLU
        return gW + gb

    def params(self):
        return self.W + self.b
` },
  loss: { what: 'softmax() and softmax_loss()', code: String.raw`def softmax(scores):
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def softmax_loss(scores, targets):
    """The loss, and its slope for every score."""
    p, rows = softmax(scores), np.arange(len(targets))
    loss = -np.log(p[rows, targets] + 1e-12).mean()
    p[rows, targets] -= 1
    return loss, p / len(targets)
` },
  adam: { what: 'The Adam class', code: String.raw`class Adam:
    def __init__(self, params, lr=0.01):
        self.params, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m += 0.1 * (g - m)                       # average slope
            v += 0.01 * (g * g - v)                  # average squared slope
            p -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.99 ** self.t)) + 1e-8)
` },
  letters: { what: 'make_letters(), to_image() and scribble(), which write training letters', show: String.raw`LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SIGNS = LETTERS + "0123456789"
SHAPES = {"A": ..., "B": ...}    # every letter and digit as pen strokes, for example
# A is a line 0,10 to 5,0 to 10,10, and a second one from 2,6.5 to 8,6.5

GRID = np.stack(np.meshgrid(np.arange(16) + 0.5, np.arange(16) + 0.5), axis=-1).reshape(256, 1, 2)

def to_image(strokes, pen=1.2):
    """Turn pen strokes into 16 x 16 pixels. The drawing is centred and made the same size first."""
    pts = np.concatenate(strokes)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale = 11 / max((hi - lo).max(), 1e-6)
    a = np.concatenate([s[:-1] for s in strokes])
    b = np.concatenate([s[1:] for s in strokes])
    a, b = [(p - (lo + hi) / 2) * scale + 8 for p in (a, b)]
    d = b - a
    t = np.clip(((GRID - a) * d).sum(-1) / ((d * d).sum(-1) + 1e-9), 0, 1)
    far = np.sqrt(((GRID - a - t[..., None] * d) ** 2).sum(-1)).min(axis=1)
    return np.clip(pen - far, 0, 1)                  # distance to the nearest line, as brightness

def scribble(letter, rng):
    """One letter written a little differently every time."""
    ways = SHAPES[letter]
    turn, lean = rng.normal(0, 0.1), rng.normal(0, 0.15)
    wide = np.exp(rng.normal(0, 0.18))
    M = np.array([[wide * np.cos(turn), np.sin(turn)], [lean - np.sin(turn), np.cos(turn)]])
    wave, start = rng.normal(0, 0.35, 2), rng.uniform(0, 6, 2)
    soft, out = rng.integers(0, 4), []
    for s in ways[rng.integers(len(ways))]:
        s = np.array(s) + rng.normal(0, 0.4, (len(s), 2))
        k = np.linspace(0, len(s) - 1, 4 * (len(s) - 1) + 1)
        s = np.stack([np.interp(k, np.arange(len(s)), s[:, i]) for i in (0, 1)], axis=1)
        for _ in range(soft):                        # round the corners
            s[1:-1] = (s[:-2] + 2 * s[1:-1] + s[2:]) / 4
        s = s + wave * np.sin(s[:, ::-1] * 0.5 + start)
        out.append(s @ M)
    return out

def make_letters(n, rng, signs=LETTERS):
    """n pictures of random signs, and the position of each one in signs, so 0 is A."""
    y = rng.integers(0, len(signs), n).astype(int)
    X = np.stack([to_image(scribble(signs[i], rng), rng.uniform(0.9, 1.6)) for i in y])
    return X, y
`, code: String.raw`LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SIGNS = LETTERS + "0123456789"
SHAPES = {}                                          # sign: ways to write it, each a list of pen strokes
for line in """
A 0,10 5,0 10,10 / 2,6.5 8,6.5
A 0,10 0,4 2,1 5,0 8,1 10,4 10,10 / 0,6 10,6
B 0,0 0,10 / 0,0 6,0 8,1 8,4 6,5 0,5 / 0,5 7,5 9,6 9,9 7,10 0,10
B 0,10 0,0 7,1 8,3 2,5 9,7 8,9 0,10
C 10,2 8,0 5,0 2,1 0,4 0,6 2,9 5,10 8,10 10,8
D 0,0 0,10 / 0,0 5,0 8,2 9,5 8,8 5,10 0,10
E 9,0 0,0 0,10 9,10 / 0,5 7,5
E 9,1 5,0 1,1 1,4 5,5 1,6 0,9 5,10 9,9
F 0,10 0,0 9,0 / 0,5 7,5
G 9,2 7,0 4,0 1,2 0,5 1,8 4,10 8,9 9,6 5,6
G 9,2 7,0 4,0 1,2 0,5 1,8 4,10 7,9 9,6 / 5,6 10,6 / 9,6 9,10
H 0,0 0,10 / 10,0 10,10 / 0,5 10,5
I 5,0 5,10
I 1,0 9,0 / 5,0 5,10 / 1,10 9,10
J 8,0 8,7 7,9 4,10 1,9 0,7
J 2,0 10,0 / 7,0 7,8 5,10 2,10 0,8
K 0,0 0,10 / 9,0 0,6 / 3,4 9,10
K 0,0 0,10 / 8,0 0,6 9,10
K 0,0 0,10 / 7,0 0,5.5 / 0.5,5 8,10
L 0,0 0,10 8,10
M 0,10 1,0 5,7 9,0 10,10
M 0,10 0,0 5,5 10,0 10,10
N 0,10 0,0 9,10 9,0
O 5,0 2,1 0,4 0,6 2,9 5,10 8,9 10,6 10,4 8,1 5,0
P 0,10 0,0 / 0,0 6,0 9,1 9,4 6,5 0,5
Q 5,0 2,1 0,4 0,6 2,9 5,10 8,9 10,6 10,4 8,1 5,0 / 6,7 10,11
R 0,10 0,0 / 0,0 6,0 9,1 9,4 6,5 0,5 / 4,5 9,10
R 0,10 0,0 5,0 7,1.5 7,3.5 5,5 0,5 / 1,5 7,10
R 0,10 0,0 6,0 8,2 6,5 0,5 8,10
S 9,1 6,0 3,0 1,2 2,4 7,6 9,8 7,10 3,10 0,9
T 0,0 10,0 / 5,0 5,10
U 0,0 0,7 2,9 5,10 8,9 10,7 10,0
V 0,0 5,10 10,0
W 0,0 2,10 5,3 8,10 10,0
X 0,0 9,10 / 9,0 0,10
Y 0,0 5,5 10,0 / 5,5 5,10
Y 0,0 5,5 / 10,0 3,10
Z 0,0 9,0 0,10 9,10
0 3,0 1,1 0,4 0,6 1,9 3,10 5,9 6,6 6,4 5,1 3,0
1 2,2.5 5,0 5,10
1 3,1.5 5,0 5,10
1 2,2 5,0 5,10 / 2,10 8,10
1 5,0 5,10
2 0,2.5 1,0.7 3.5,0 6,0.8 7,3 5,6 0,10 7,10
2 0,2 3,0 6.5,1.5 6,4.5 1,9 0.5,10 2,9 4,9.5 7,10
3 0,1 3,0 6,1 7,2.5 5,4.5 2,5 5,5.3 7,7 6,9 3,10 0,9
3 0,0 7,0 3,4 6,5 7,7.5 5,10 0,9
4 1,0 0,6 8,6 / 6,2 6,10
4 6,10 6,0 0,7 8,7
4 4,0 0,6.5 8,6.5 / 6,4 6,10
5 7,0 1,0 0.5,4.5 4,4 7,5.5 7,8 4,10 0,9
5 1,0 0.7,4.5 4,4 7,6 6.5,9 3,10 0,9 / 1,0 7,0
6 6,0 2,3 0,7 2,10 5,10 7,8 6,5.5 3,5 0.5,7
6 5,0 1,3.5 0,7.5 2,10 5,9.5 6,7.5 4,5.5 0.5,7
7 0,0 7,0 3,10
7 0,0 7,0 3,10 / 1.5,5 7,5
7 0,1.5 0,0 7,0 3,10
8 7,1.5 4,0 1,1.5 2,4 6,6 7,8.5 4,10 1,8.5 2,6 6,4 7,1.5
8 3.5,5 1,3.5 1,1 3.5,0 6,1 6,3.5 3.5,5 0.5,7 0.5,9 3.5,10 6.5,9 6.5,7 3.5,5
9 7,2.5 6,5 2,5 0,3 1.5,0.5 5,0 7,2 7,6 6,10
9 6.5,1 3.5,0 0,2 1,5 4,5 6.5,2 6.5,10
9 7,2.5 5,5 1,4.5 0,2.5 2,0 5,0 7,2 7,6 5,10 1,9.5
""".strip().split("\n"):
    strokes = [[tuple(map(float, p.split(","))) for p in s.split()] for s in line[2:].split("/")]
    SHAPES.setdefault(line[0], []).append(strokes)

GRID = np.stack(np.meshgrid(np.arange(16) + 0.5, np.arange(16) + 0.5), axis=-1).reshape(256, 1, 2)

def to_image(strokes, pen=1.2):
    """Turn pen strokes into 16 x 16 pixels. The drawing is centred and made the same size first."""
    pts = np.concatenate(strokes)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    scale = 11 / max((hi - lo).max(), 1e-6)
    a = np.concatenate([s[:-1] for s in strokes])
    b = np.concatenate([s[1:] for s in strokes])
    a, b = [(p - (lo + hi) / 2) * scale + 8 for p in (a, b)]
    d = b - a
    t = np.clip(((GRID - a) * d).sum(-1) / ((d * d).sum(-1) + 1e-9), 0, 1)
    far = np.sqrt(((GRID - a - t[..., None] * d) ** 2).sum(-1)).min(axis=1)
    return np.clip(pen - far, 0, 1)                  # distance to the nearest line, as brightness

def scribble(letter, rng):
    """One letter written a little differently every time."""
    ways = SHAPES[letter]
    turn, lean = rng.normal(0, 0.1), rng.normal(0, 0.15)
    wide = np.exp(rng.normal(0, 0.18))
    M = np.array([[wide * np.cos(turn), np.sin(turn)], [lean - np.sin(turn), np.cos(turn)]])
    wave, start = rng.normal(0, 0.35, 2), rng.uniform(0, 6, 2)
    soft, out = rng.integers(0, 4), []
    for s in ways[rng.integers(len(ways))]:
        s = np.array(s) + rng.normal(0, 0.4, (len(s), 2))
        k = np.linspace(0, len(s) - 1, 4 * (len(s) - 1) + 1)
        s = np.stack([np.interp(k, np.arange(len(s)), s[:, i]) for i in (0, 1)], axis=1)
        for _ in range(soft):                        # round the corners
            s[1:-1] = (s[:-2] + 2 * s[1:-1] + s[2:]) / 4
        s = s + wave * np.sin(s[:, ::-1] * 0.5 + start)
        out.append(s @ M)
    return out

def make_letters(n, rng, signs=LETTERS):
    """n pictures of random signs, and the position of each one in signs, so 0 is A."""
    y = rng.integers(0, len(signs), n).astype(int)
    X = np.stack([to_image(scribble(signs[i], rng), rng.uniform(0.9, 1.6)) for i in y])
    return X, y
` },
  walk: { what: 'The Walker game', code: String.raw`class Walker:
    """A player on a 20 x 10 field who has to walk to the flag and stand still there."""
    ACTIONS = ["stand still", "left", "right", "up", "down"]
    MOVES = [(0, 0), (-0.25, 0), (0.25, 0), (0, -0.25), (0, 0.25)]

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.x, self.y, self.waited, self.score = 10.0, 5.0, 0, 0
        self.new_flag()

    def new_flag(self):
        self.fx, self.fy = self.rng.uniform(1, 19), self.rng.uniform(1, 9)

    def inputs(self):
        return np.array([(self.fx - self.x) / 10, (self.fy - self.y) / 10])

    def step(self, action):
        dx, dy = self.MOVES[action]
        self.x, self.y = min(19.5, max(0.5, self.x + dx)), min(9.5, max(0.5, self.y + dy))
        there = abs(self.fx - self.x) < 0.5 and abs(self.fy - self.y) < 0.5
        self.waited = self.waited + 1 if there and action == 0 else 0
        if self.waited == 15:                        # stood still long enough
            self.score, self.waited = self.score + 1, 0
            self.new_flag()

    def frame(self):
        return [("circle", self.fx, self.fy, 0.7, "yellow"), ("box", self.x - 0.4, self.y - 0.4, 0.8, 0.8, "blue"),
                ("text", 0.4, 0.9, f"flags: {self.score}")]
` },
  jump: { what: 'The Jumper game', code: String.raw`class Jumper:
    """Boxes come towards the player. Jump over the ones on the ground and stay down for the flying ones."""
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.y, self.vy, self.speed, self.score = 0.0, 0.0, 0.3, 0
        self.boxes = [[14.0, 0], [25.0, 1]]          # how far away, and 1 if it flies

    def inputs(self):
        far, flies = min(b for b in self.boxes if b[0] > -1)
        return np.array([far / 10, flies, self.y / 3, self.speed])

    def step(self, jump):
        """Move the game on by one frame. Returns False when the player hits a box."""
        if jump and self.y == 0:
            self.vy = 0.55
        self.y = max(0.0, self.y + self.vy)
        self.vy = self.vy - 0.05 if self.y > 0 else 0.0
        self.boxes = [[far - self.speed, flies] for far, flies in self.boxes]
        if self.boxes[0][0] < -4:
            self.boxes = [self.boxes[1], [self.boxes[1][0] + self.rng.uniform(8, 16), int(self.rng.integers(2))]]
        self.speed += 0.0002
        self.score += 1
        return not any(abs(far) < 0.9 and (self.y > 0.7 if flies else self.y < 0.9) for far, flies in self.boxes)

    def frame(self):
        shapes = [("line", 0, 8.5, 20, 8.5, "grey"), ("box", 3, 7.5 - self.y, 1, 1, "blue")]
        return shapes + [("box", 3 + far, 7.5 - 1.8 * flies, 1, 1, "red") for far, flies in self.boxes if far < 17]
` },
  pole: { what: 'The Poles game', code: String.raw`class Poles:
    """Many carts at once, each with a pole that wants to fall over."""
    def __init__(self, n, seed=0):
        self.s = np.random.default_rng(seed).uniform(-0.05, 0.05, (n, 4))   # place, speed, angle, turning speed

    def inputs(self):
        return self.s * np.array([0.4, 0.5, 5.0, 0.5])

    def step(self, action):
        """action: 0 pushes left, 1 does nothing, 2 pushes right. Returns which poles are still up."""
        x, v, a, w = self.s.T
        push = (action - 1) * 10.0
        t = (push + 0.05 * w ** 2 * np.sin(a)) / 1.1
        wa = (9.8 * np.sin(a) - np.cos(a) * t) / (0.5 * (4 / 3 - 0.1 * np.cos(a) ** 2 / 1.1))
        va = t - 0.05 * wa * np.cos(a) / 1.1
        self.s = np.stack([x + 0.02 * v, v + 0.02 * va, a + 0.02 * w, w + 0.02 * wa], axis=1)
        return (abs(self.s[:, 0]) < 2.4) & (abs(self.s[:, 2]) < 0.21)

    def frame(self, i=0):
        x, _, a, _ = self.s[i]
        cx = 10 + 3.5 * x
        return [("line", 0, 9, 20, 9, "grey"), ("box", cx - 1, 8.2, 2, 0.8, "blue"),
                ("line", cx, 8.2, cx + 5 * np.sin(a), 8.2 - 5 * np.cos(a), "yellow")]
` },
  catch: { what: 'The Catch game', code: String.raw`class Catch:
    """A ball falls down a 7 x 8 field, and the paddle at the bottom has to be under it."""
    def __init__(self, rng):
        self.rng = rng
        self.reset()

    def reset(self):
        self.ball, self.row, self.me = self.rng.integers(0, 7), 0, self.rng.integers(0, 7)
        return self.inputs()

    def inputs(self):
        return np.array([self.ball / 3 - 1, self.row / 4 - 1, self.me / 3 - 1])

    def step(self, action):
        """action: 0 left, 1 stand still, 2 right. Returns the new inputs, the reward and if the ball is down."""
        self.me = min(6, max(0, self.me + action - 1))
        self.row += 1
        done = self.row == 7
        reward = (1.0 if self.ball == self.me else -1.0) if done else -0.02 * (action != 1)
        return self.inputs(), reward, done

    def frame(self):
        return [("circle", 2 * self.ball + 4, self.row + 1.5, 0.5, "yellow"), ("box", 2 * self.me + 3, 9, 2, 0.5, "blue")]
` },
  drawing: { what: "drawing, your letter as 16 × 16 numbers (an A until you draw something)", show: "drawing = ...    # what you drew on the pad\n", code: `drawing = to_image([np.array([(0, 10), (5, 0), (10, 10)]), np.array([(2, 6.5), (8, 6.5)])]).reshape(16, 16)\n` },
  mine: { what: "my_letters, the drawings you saved, as pairs of a letter and 256 pixels", show: "my_letters = [...]\n", code: "my_letters = []\n" },
  moves: { what: "my_moves, what you did in the game: (inputs, inputs, action) for every moment", show: "my_moves = [...]\n", code: "my_moves = []\n" },
};
const helperCode = (pre) => (pre || "").split(" ").filter(Boolean).map((k) => HELPERS[k].code).join("\n");
