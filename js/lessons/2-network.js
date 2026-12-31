lesson({ id: "layer", stage: 1, title: "A layer of neurons",
  about: "Many neurons at once, with one line of NumPy.", mins: 20,
  body: `One neuron gives one number. To get several, you let several neurons look at the same inputs, each with its own weights. That group is a *layer*. If you put the outputs of one layer into the next, you have a network.

With loops this gets slow and hard to read, so people write the weights as a table. Each column holds the weights of one neuron, and there's one row for each input. Multiplying the inputs with this table does all the sums of all the neurons in one go. In NumPy the sign for it is ~@~, and a whole layer is ~x @ W + b~.

It helps to keep an eye on the shapes. If ~x~ has 3 numbers and ~W~ has the shape 3 × 2, the result has 2 numbers. The two numbers that touch have to be the same, here the 3 and the 3, and what's left is the shape of the result.

You can also push many examples through together. If ~x~ has 100 rows with 3 inputs each, ~x @ W~ has 100 rows with 2 outputs each. The code stays the same, and it's much faster than doing them one after another. Such a group of examples is a *batch*.

NumPy arrays also let you do things to every number at once. ~np.maximum(0, x)~ is ReLU for a whole table.`,
  code: [{ t: "The same layer twice", c: String.raw`import numpy as np

x = np.array([1.0, 2.0, 0.5])            # 3 inputs
W = np.array([[ 0.5, -1.0],              # 3 rows, one for each input
              [ 1.0,  0.5],              # 2 columns, one for each neuron
              [-2.0,  4.0]])
b = np.array([0.5, -1.0])

slow = []                                # with loops
for n in range(2):
    total = b[n]
    for i in range(3):
        total += x[i] * W[i, n]
    slow.append(float(total))
print("with loops:", slow)

print("with @:    ", (x @ W + b).tolist())

batch = np.array([[1.0, 2.0, 0.5], [0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [-1.0, 1.0, 0.0]])
out = np.maximum(0, batch @ W + b)
print("shapes:", batch.shape, "@", W.shape, "=", out.shape)
print(out)` }],
  traps: ["Most errors in neural net code are shapes that don't fit. Print the ~.shape~ of both sides when ~@~ fails.", "~*~ multiplies number by number, and ~@~ multiplies tables. If you mix them up, you sometimes get an answer without an error, and it's wrong."],
  quiz: [
    { q: "A batch has the shape 64 × 10 and W has the shape 10 × 5. What's the shape of ~batch @ W~?", o: ["64 × 5", "10 × 10", "5 × 64"], a: 0, w: "The two tens meet and disappear, and 64 × 5 is left." },
    { q: "How many biases does a layer with 32 neurons have?", o: ["1", "32", "32 times the number of inputs"], a: 1, w: "Each neuron has one bias of its own." }],
  ex: { p: "Write ~layer(x, W, b)~ for NumPy arrays. Return the output of the layer with ReLU. It should work for one example and for a whole batch.",
    starter: String.raw`import numpy as np

def layer(x, W, b):
    return x`,
    hint: "~np.maximum(0, ...)~ around ~x @ W + b~ is all you need.",
    tests: [["layer(np.array([1.0, 2.0]), np.array([[1.0, -1.0], [1.0, -1.0]]), np.array([0.5, 0.5]))", "[3.5, 0.0]"], ["layer(np.array([[1.0], [2.0], [3.0]]), np.array([[2.0]]), np.array([-3.0]))", "[[0.0], [1.0], [3.0]]"]],
    sol: String.raw`import numpy as np

def layer(x, W, b):
    return np.maximum(0, x @ W + b)` },
  do: [
    { id: "count-weights", t: "Count the weights", d: "Easy", p: "Write ~count(sizes)~. ~sizes~ lists the number of inputs and then the neurons in each layer, such as ~[256, 64, 26]~. Return how many numbers the net has to learn, weights and biases together.",
      starter: "def count(sizes):\n    return 0", hint: "Each pair of neighbours a and b adds ~a * b~ weights and ~b~ biases.",
      tests: [["count([2, 1])", "3"], ["count([3, 4, 2])", "26"], ["count([256, 64, 26])", "18138"]],
      sol: "def count(sizes):\n    return sum(a * b + b for a, b in zip(sizes, sizes[1:]))" },
    { id: "two-layers", t: "Two layers in a row", d: "Easy", p: "Write ~network(x, W1, b1, W2, b2)~. The first layer has ReLU, and the second one doesn't.",
      starter: "import numpy as np\n\ndef network(x, W1, b1, W2, b2):\n    return x", hint: "The output of the first layer is the input of the second.",
      tests: [["network(np.array([2.0]), np.array([[1.0, -1.0]]), np.zeros(2), np.array([[3.0], [5.0]]), np.array([1.0]))", "[7.0]"], ["network(np.array([-2.0]), np.array([[1.0, -1.0]]), np.zeros(2), np.array([[3.0], [-5.0]]), np.array([1.0]))", "[-9.0]"]],
      sol: "import numpy as np\n\ndef network(x, W1, b1, W2, b2):\n    return np.maximum(0, x @ W1 + b1) @ W2 + b2" },
  ] });

lesson({ id: "hidden", stage: 1, title: "Why one layer isn't enough",
  about: "Some simple rules are impossible for a single neuron, and two layers can do them.", mins: 20,
  body: `Imagine a door with two switches that opens when exactly one of them is on. It's an easy rule to say, but no single neuron can learn it. If either switch alone is enough to push the total above 0, then both together push it even higher, and the door opens when it should stay shut.

The way out is to add a layer in between. Its neurons don't give the answer. They work out something useful on the way there, and because you never see their results directly, it's called a *hidden layer*. For the door, one hidden neuron can count how many switches are on, and another can react only when both are on. The output then takes the count and subtracts the second one twice.

This only works because of the ReLU between the layers. Two layers without it can always be merged into one, since multiplying by one table and then by another is the same as multiplying by a single third table. The bend in the ReLU is what lets the second layer build something new.

With enough hidden neurons, a net can copy almost any shape, because each ReLU adds one more bend. In practice you start with something like 16 or 64 hidden neurons and add more if the net can't learn its examples.`,
  code: [{ t: "A door with two switches", slow: 1, c: String.raw`import numpy as np

switches = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
opens = np.array([0, 1, 1, 0])

# try very many single neurons
best = 0
values = np.linspace(-2, 2, 21)
for w1 in values:
    for w2 in values:
        for b in values:
            right = ((switches @ [w1, w2] + b > 0) == opens).sum()
            best = max(best, right)
print("best single neuron:", best, "of 4 right")

# two hidden neurons with ReLU, then one output
W1, b1 = np.array([[1, 1], [1, 1]]), np.array([0, -1])
W2 = np.array([1, -2])
hidden = np.maximum(0, switches @ W1 + b1)
print("hidden layer:", hidden.tolist())
print("output:      ", (hidden @ W2).tolist())

# the output for all values in between, bright means open
grid = np.array([[[x, y] for x in np.linspace(0, 1, 40)] for y in np.linspace(0, 1, 40)])
pictures([np.maximum(0, grid @ W1 + b1) @ W2], labels=["open between the corners"])` }],
  traps: ["Leave out the activation on the last layer if the output can be any number. With ReLU there, it could never be negative.", "More layers aren't automatically better. One or two hidden layers are enough for everything in this course."],
  quiz: [
    { q: "What happens if you remove the ReLU between two layers?", o: ["The net gets faster and stays as good", "The two layers can do no more than one", "The code crashes"], a: 1, w: "Without a bend in between, two tables can always be merged into one." }],
  ex: { p: "Write ~door(a, b)~ with ReLU and no ~if~. ~a~ and ~b~ are 0 or 1. Use two hidden neurons: the first is ReLU of ~a + b~, the second is ReLU of ~a + b - 1~. The output is the first one minus twice the second.",
    starter: String.raw`def relu(x):
    return max(0, x)

def door(a, b):
    return relu(a + b)`,
    hint: "Save the two hidden values in variables before you combine them.",
    tests: [["door(0, 0)", "0"], ["door(1, 0)", "1"], ["door(0, 1)", "1"], ["door(1, 1)", "0"]],
    sol: String.raw`def relu(x):
    return max(0, x)

def door(a, b):
    any_on = relu(a + b)
    both_on = relu(a + b - 1)
    return any_on - 2 * both_on` },
  do: [
    { id: "relu-bump", t: "Build a hill", d: "Medium", p: "Write ~hill(x)~ using only ReLUs, multiplying and adding. It should be 0 up to x = 0, rise to 1 at x = 1, fall back to 0 at x = 2 and stay 0 after that.",
      starter: "def relu(x):\n    return max(0, x)\n\ndef hill(x):\n    return relu(x)", hint: "~relu(x)~ starts to rise at 0. Subtract ~2 * relu(x - 1)~ to make it fall. What do you add so that it stops falling at 2?",
      tests: [["[hill(x) for x in [-1, 0, 1, 2, 3, 10]]", "[0, 0, 1, 0, 0, 0]"], ["hill(0.5)", "0.5"], ["hill(1.25)", "0.75"]],
      sol: "def relu(x):\n    return max(0, x)\n\ndef hill(x):\n    return relu(x) - 2 * relu(x - 1) + relu(x - 2)" },
    { id: "leaky-relu", t: "Leaky ReLU", d: "Easy", p: "A neuron whose total is always negative gives 0 forever and stops learning. *Leaky ReLU* lets a little through. Write ~leaky(x)~ for a NumPy array, where positive numbers stay the same and negative ones are multiplied by 0.1.",
      starter: "import numpy as np\n\ndef leaky(x):\n    return np.maximum(0, x)", hint: "~np.where(condition, a, b)~ picks from two arrays.",
      tests: [["leaky(np.array([3.0, 0.0, -2.0]))", "[3.0, 0.0, -0.2]"], ["leaky(np.array([[-10.0], [1.0]]))", "[[-1.0], [1.0]]"]],
      sol: "import numpy as np\n\ndef leaky(x):\n    return np.where(x > 0, x, 0.1 * x)" },
  ] });

lesson({ id: "backprop", stage: 1, title: "Going backwards",
  about: "How to find the slope for a weight that's deep inside the net.", mins: 30,
  body: `For one neuron you had a formula for the slopes. In a network, a weight in the first layer changes the hidden value, which changes the output, which changes the loss. You need the slope over this whole chain.

The rule for it is simple. If the hidden value changes 3 times as fast as the weight, and the output changes 2 times as fast as the hidden value, then the output changes 6 times as fast as the weight. Along a chain you multiply the slopes. This is the *chain rule*.

So you start at the end, with the slope of the loss for the output, and walk back through the net. At each step you multiply by the slope of that step, and you get the slope for everything you pass. This walk is called *backpropagation*, or backprop for short.

There are only three kinds of steps you need:
- For y = w × x + b, the slope for w is x, the slope for x is w, and the slope for b is 1.
- For ReLU, the slope is 1 if the input was positive and 0 if it wasn't.
- For the squared difference, the slope is 2 × the difference.

The good thing is that one walk back gives you all the slopes, whether the net has 4 weights or 4 million. If you nudged each weight to try it out, you'd need a new run through the net for each of them. Nudging is still very handy for checking whether your backprop is right, and the example does that at the end.`,
  code: [{ t: "Backprop by hand, and a check", c: String.raw`x, right = 2.0, 3.0                       # one example
w1, b1, w2, b2 = 0.5, 0.1, -1.0, 0.4      # one hidden neuron, one output

def loss_of(w1, b1, w2, b2):
    h = max(0, w1 * x + b1)
    return (w2 * h + b2 - right) ** 2

# forwards, keeping the values in between
total = w1 * x + b1
h = max(0, total)
y = w2 * h + b2
loss = (y - right) ** 2

# backwards, from the loss to the first weight
d_y = 2 * (y - right)
d_w2 = d_y * h
d_b2 = d_y
d_h = d_y * w2
d_total = d_h * (1 if total > 0 else 0)
d_w1 = d_total * x
d_b1 = d_total
print("backprop:", [round(v, 3) for v in (d_w1, d_b1, d_w2, d_b2)])

# the same four slopes by nudging
values, nudged = [w1, b1, w2, b2], []
for i in range(4):
    up, down = values[:], values[:]
    up[i] += 0.0001
    down[i] -= 0.0001
    nudged.append((loss_of(*up) - loss_of(*down)) / 0.0002)
print("nudging: ", [round(v, 3) for v in nudged])` }],
  traps: ["Save the values from the way forwards. The slope for a weight needs the input that this weight was multiplied with.", "If something is used in two places, its slopes from both places are added."],
  quiz: [
    { q: "y changes 4 times as fast as h, and h changes 0.5 times as fast as w. How fast does y change with w?", o: ["4.5 times as fast", "2 times as fast", "8 times as fast"], a: 1, w: "Along a chain you multiply: 4 × 0.5 is 2." },
    { q: "A ReLU got -1 on the way forwards. What slope comes out on the way back?", o: ["0", "-1", "The same slope that went in"], a: 0, w: "It gave 0 and would still give 0 after a nudge, so nothing before it matters for this example." }],
  ex: { p: "Write ~slopes(x, right, w1, w2)~ for a net without biases: h = ReLU(w1 × x), y = w2 × h, loss = (y - right)². Return the slopes for w1 and w2 as a tuple.",
    starter: String.raw`def slopes(x, right, w1, w2):
    h = max(0, w1 * x)
    y = w2 * h
    return 0.0, 0.0`,
    hint: "Start with ~d_y = 2 * (y - right)~. For w2 multiply it by h. For w1 multiply it by w2, by 1 or 0 for the ReLU, and by x.",
    tests: [["slopes(1.0, 0.0, 2.0, 3.0)", "(36.0, 24.0)"], ["slopes(1.0, 5.0, -2.0, 3.0)", "(0.0, 0.0)"], ["slopes(2.0, 1.0, 0.5, 1.0)", "(0.0, 0.0)"], ["slopes(2.0, 1.0, 1.0, 1.0)", "(4.0, 4.0)"]],
    sol: String.raw`def slopes(x, right, w1, w2):
    h = max(0, w1 * x)
    y = w2 * h
    d_y = 2 * (y - right)
    d_w2 = d_y * h
    d_w1 = d_y * w2 * (1 if h > 0 else 0) * x
    return float(d_w1), float(d_w2)` },
  do: [
    { id: "chain-slopes", t: "Multiply along the chain", d: "Easy", p: "Write ~chain(slopes)~. ~slopes~ lists how fast each step of a calculation changes with the one before it. Return how fast the end changes with the start.",
      starter: "def chain(slopes):\n    return 0", hint: "Start with 1 and multiply by each slope.",
      tests: [["chain([3, 2])", "6"], ["chain([4, 0, 9])", "0"], ["chain([0.5, -2, 3])", "-3.0"], ["chain([])", "1"]],
      sol: "def chain(slopes):\n    total = 1\n    for s in slopes:\n        total *= s\n    return total" },
    { id: "used-twice", t: "One weight, two uses", d: "Medium", p: "The weight w is used twice here: h = w × x, and then y = w × h. Write ~slope_w(x, w)~, which returns how fast y changes with w. Find the slope for each use and add them.",
      starter: "def slope_w(x, w):\n    return w * x", hint: "In y = w × h, the slope for w is h. The other way goes through h: w × x.",
      tests: [["slope_w(3, 2)", "12"], ["slope_w(1, 5)", "10"], ["slope_w(-2, 1)", "-4"]],
      sol: "def slope_w(x, w):\n    h = w * x\n    return h + w * x" },
  ] });

lesson({ id: "net-class", stage: 1, title: "Your own Net class",
  about: "The 40 lines you'll use for the rest of the course, and in your own projects.", mins: 35,
  body: `Now you put everything into a class that works for any number of layers. ~Net([2, 16, 3])~ makes a net with 2 inputs, 16 hidden neurons and 3 outputs. You'll use this class for letters and for games, without changing it.

~__init__~ makes the tables. The weights start as small random numbers. If they were all 0, all the neurons in a layer would do the same and learn the same, so you'd only ever have one neuron many times over. The size matters too. Dividing 2 by the number of inputs and taking the square root keeps the values about equally large from layer to layer, and that makes learning much easier.

~forward~ is the loop over the layers. It keeps what goes into each layer in ~self.seen~, since you need that on the way back.

~backward~ gets the slope of the loss for the outputs and does the steps from the last lesson for whole tables. The slope for ~W~ is ~x.T @ grad~, where ~.T~ swaps rows and columns. This is the same input times slope as before, added up over all examples in the batch. The slope for ~b~ is the sum over the batch, and to get to the layer before, you multiply by ~W.T~. In front of that is a ReLU, so you set the slopes to 0 where the input wasn't positive.

At the end, the example compares one of the slopes with a nudge. If you write a net in another language, do this check first. A wrong sign in backprop often doesn't crash, the net just learns badly, and that's hard to find later.`,
  code: [{ t: "The whole class, with a check", slow: 1, c: String.raw`import numpy as np

class Net:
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

net = Net([2, 5, 3])
rng = np.random.default_rng(1)
x, right = rng.normal(size=(4, 2)), rng.normal(size=(4, 3))
print("output shape:", net.forward(x).shape)

grads = net.backward(2 * (net.forward(x) - right))   # slope of the squared difference

W, h = net.W[0], 0.0001                              # nudge one weight of the first layer
W[1, 2] += h
up = ((net.forward(x) - right) ** 2).sum()
W[1, 2] -= 2 * h
down = ((net.forward(x) - right) ** 2).sum()
W[1, 2] += h
print("backprop:", round(grads[0][1, 2], 5), "  nudging:", round((up - down) / (2 * h), 5))` }],
  traps: ["Always pass a batch with two dimensions when you train, even for a single example. ~x[None]~ turns one row into a batch of one.", "Call ~forward~ before ~backward~, and with the same examples. The way back uses the values that the last way forwards left behind."],
  quiz: [
    { q: "Why don't the weights start at 0?", o: ["NumPy can't multiply zeros", "All neurons in a layer would stay the same", "The loss would be 0"], a: 1, w: "They'd get the same slopes in each step, so they'd never become different." },
    { q: "x has the shape 4 × 2 and grad has the shape 4 × 5. What's the shape of ~x.T @ grad~?", o: ["2 × 5, the same as W", "4 × 4", "5 × 2"], a: 0, w: "2 × 4 times 4 × 5 gives 2 × 5. A slope always has the same shape as its weights." }],
  ex: { p: "Write ~layer_back(x, W, grad)~ for one layer without ReLU. ~x~ is the batch that went in, and ~grad~ is the slope of the loss for the outputs. Return three arrays: the slopes for W, for b and for x.",
    starter: String.raw`import numpy as np

def layer_back(x, W, grad):
    return W, grad[0], x`,
    hint: "The three results are ~x.T @ grad~, ~grad.sum(axis=0)~ and ~grad @ W.T~.",
    tests: [["layer_back(np.array([[1.0, 2.0]]), np.array([[1.0], [3.0]]), np.array([[2.0]]))", "([[2.0], [4.0]], [2.0], [[2.0, 6.0]])"], ["layer_back(np.array([[1.0], [2.0]]), np.array([[1.0, -1.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]))", "([[1.0, 2.0]], [1.0, 1.0], [[1.0], [-1.0]])"]],
    sol: String.raw`import numpy as np

def layer_back(x, W, grad):
    return x.T @ grad, grad.sum(axis=0), grad @ W.T` },
  do: [
    { id: "relu-back", t: "Back through ReLU", d: "Easy", p: "Write ~relu_back(x, grad)~. ~x~ is what went into the ReLU, and ~grad~ has the same shape. Return the slopes for ~x~.",
      starter: "import numpy as np\n\ndef relu_back(x, grad):\n    return grad", hint: "~x > 0~ gives True and False, and they count as 1 and 0 when you multiply.",
      tests: [["relu_back(np.array([1.0, -1.0, 0.0]), np.array([5.0, 6.0, 7.0]))", "[5.0, 0.0, 0.0]"], ["relu_back(np.array([[2.0], [-3.0]]), np.array([[-1.0], [-1.0]]))", "[[-1.0], [0.0]]"]],
      sol: "import numpy as np\n\ndef relu_back(x, grad):\n    return grad * (x > 0)" },
    { id: "check-slope", t: "Check a slope by nudging", d: "Medium", p: "Write ~nudge(f, W, i, j)~. ~f()~ returns the loss for the current values in the table ~W~. Return the slope for ~W[i, j]~ by nudging it up and down by 0.0001. Afterwards ~W~ has to be as it was.",
      setup: "\nimport numpy as np\nT = np.array([[1.0, 2.0], [3.0, 4.0]])\n",
      starter: "def nudge(f, W, i, j):\n    return 0.0", hint: "Save the old value first and put it back at the end.",
      tests: [["nudge(lambda: (T ** 2).sum(), T, 1, 0)", "6.0"], ["nudge(lambda: T[0, 0] * T[0, 1], T, 0, 0)", "2.0"], ["T", "[[1.0, 2.0], [3.0, 4.0]]"]],
      sol: "def nudge(f, W, i, j):\n    old, h = W[i, j], 0.0001\n    W[i, j] = old + h\n    up = f()\n    W[i, j] = old - h\n    down = f()\n    W[i, j] = old\n    return (up - down) / (2 * h)" },
  ] });

lesson({ id: "train-net", stage: 1, title: "Train your net",
  about: "The training loop, and a picture of what the net has learned.", mins: 25,
  body: `Training a net is the same loop as for one neuron. You take some examples, go forwards, work out the loss and its slope, go backwards, and move the weights a little against their slopes.

The difference is that you don't use all the examples in each step. You pick a random group of maybe 32 or 64, which is called a *mini-batch*. The slopes from it are a bit rough, but they're good enough, and you can take many more steps in the same time. When the net has seen as many examples as you have in total, that's one *epoch*.

In this example a drone may only fly in a safe zone shaped like a ring. Too close to the tower is dangerous, and too far away is too. The net gets a position and has to say if it's safe. A single neuron can only draw one straight border, so it would fail here.

The pictures show the net's answer for the whole field, where bright means safe. At the start there's just a random pattern, and after the training you can see the ring. Nobody told the net about circles. It put one together from the bends of its hidden neurons.

Try ~Net([2, 4, 1])~ and look at the picture again. With only 4 hidden neurons there aren't enough bends for a round shape.`,
  code: [{ t: "Learn a safe zone", pre: "net", slow: 1, limit: 30, c: String.raw`rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, (2000, 2))                    # positions on the field
far = np.sqrt((X ** 2).sum(axis=1))
y = ((far > 0.35) & (far < 0.8)).astype(float)       # 1 in the ring, 0 outside

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def field(net):                                      # the answer for every place, as a picture
    line = np.linspace(-1, 1, 48)
    places = np.array([[a, b] for b in line for a in line])
    return sigmoid(net.forward(places)).reshape(48, 48)

net = Net([2, 32, 1])
before, losses = field(net), []

for step in range(3001):
    pick = rng.integers(0, len(X), 64)               # a random mini-batch
    p = sigmoid(net.forward(X[pick]))[:, 0]
    loss = -np.log(np.where(y[pick] == 1, p, 1 - p) + 1e-9).mean()
    grads = net.backward((p - y[pick])[:, None] / 64)
    for weights, slope in zip(net.params(), grads):
        weights -= 0.5 * slope
    losses.append(loss)
    if step % 1000 == 0:
        right = ((sigmoid(net.forward(X))[:, 0] > 0.5) == y).mean()
        print(f"step {step:4}   loss {loss:.3f}   right {right:.0%}")

pictures([before, field(net)], labels=["before", "after training"])
plot([np.mean(losses[i:i + 50]) for i in range(0, 3000, 50)], labels=["loss"])` }],
  traps: ["Use ~weights -= ...~ and not ~weights = weights - ...~ in the loop. The first one changes the net's table, and the second only makes a new one that's thrown away.", "The loss jumps up and down with mini-batches. Look at the average over many steps, not at single values."],
  quiz: [
    { q: "You have 6,000 examples and a batch size of 60. How many steps is one epoch?", o: ["60", "100", "6,000"], a: 1, w: "6,000 divided by 60 is 100." },
    { q: "The loss stays high from the start, and even the training examples come out wrong. What do you try first?", o: ["More hidden neurons or another learning rate", "Fewer examples", "Removing the ReLU"], a: 0, w: "If the net can't even learn its examples, it's either too small or it's stepping badly." }],
  ex: { pre: "net", p: "Write ~train_step(net, x, right, rate)~ for the squared difference. Go forwards, work out the average of the squared differences, go backwards with 2 × the difference divided by the number of values in ~right~, and change the weights. Return the loss from before the change.",
    starter: String.raw`def train_step(net, x, right, rate):
    return 0.0`,
    hint: "~right.size~ is the number of values. Loop over ~zip(net.params(), grads)~ and use ~-=~.",
    setup: "\ndef demo(steps):\n    net = Net([1, 1])\n    net.W[0][:] = 1.0\n    out = [float(train_step(net, np.array([[1.0], [2.0]]), np.array([[3.0], [5.0]]), 0.1)) for _ in range(steps)]\n    return out[-1]\n",
    tests: [["demo(1)", "6.5"], ["demo(2)", "0.65"], ["demo(500) < 0.001", "True"]],
    sol: String.raw`def train_step(net, x, right, rate):
    wrong_by = net.forward(x) - right
    loss = (wrong_by ** 2).mean()
    grads = net.backward(2 * wrong_by / right.size)
    for weights, slope in zip(net.params(), grads):
        weights -= rate * slope
    return loss` },
  do: [
    { id: "make-batches", t: "Cut examples into batches", d: "Easy", p: "Write ~batches(examples, size)~. It returns a list of batches with ~size~ examples each, in order. The last one may be shorter.",
      starter: "def batches(examples, size):\n    return [examples]", hint: "~range(0, len(examples), size)~ gives you the start of each batch.",
      tests: [["batches([1, 2, 3, 4, 5], 2)", "[[1, 2], [3, 4], [5]]"], ["batches([1, 2], 5)", "[[1, 2]]"], ["batches([], 3)", "[]"]],
      sol: "def batches(examples, size):\n    return [examples[i:i + size] for i in range(0, len(examples), size)]" },
    { id: "standardise", t: "Give inputs the same size", d: "Medium", p: "Write ~standardise(X)~ for a table with one example per row. Subtract the average from each column and divide it by its standard deviation, so that all inputs are about equally large. Return the new table.",
      starter: "import numpy as np\n\ndef standardise(X):\n    return X", hint: "~X.mean(axis=0)~ and ~X.std(axis=0)~ work on the columns.",
      tests: [["standardise(np.array([[0.0, 100.0], [2.0, 300.0]]))", "[[-1.0, -1.0], [1.0, 1.0]]"], ["standardise(np.array([[1.0], [2.0], [3.0]]))", "[[-1.2247449], [0.0], [1.2247449]]"]],
      sol: "import numpy as np\n\ndef standardise(X):\n    return (X - X.mean(axis=0)) / X.std(axis=0)" },
  ] });
