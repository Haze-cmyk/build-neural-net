lesson({ id: "what-is-a-net", stage: 0, title: "What a neural net does",
  about: "Numbers go in, numbers come out, and the part in between is learned.", mins: 15,
  body: `Draw a capital letter or a digit on the pad below, and a neural net tells you what it thinks it is. Nobody wrote rules like "an A has two slanted lines" for it. It was shown thousands of examples together with the right answers, and it adjusted itself until its guesses were good.

A *neural net* is a function. You give it numbers, it does a lot of multiplying and adding, and it gives you numbers back. For the drawings, the input is 256 numbers, one for the brightness of each pixel, and the output is 36 numbers, one score for each letter and digit. The highest score is the guess.

You can use the same thing for very different jobs, because all that changes is what the numbers stand for. In a game, the inputs could be the distance to the next obstacle and your speed, and the outputs could be scores for jumping and for standing still.

The numbers inside the net that it multiplies with are called *weights*. Learning means changing the weights a little at a time until the outputs are useful. In the example below there's no learning yet. I picked the weights by hand, for a player who has to jump over a box. In the next lessons you make the computer find them.`,
  code: [{ t: "Try the finished net, then run a tiny one", widget: "guess", c: String.raw`def think(distance, speed):
    # each input times its weight, plus a fixed number
    return distance * -1.0 + speed * 4.0 + 1.0

for distance in [8, 5, 2, 1]:
    score = think(distance, speed=0.5)
    action = "jump" if score > 0 else "stand still"
    print(f"box is {distance} away: score {score:4.1f}, {action}")` }],
  traps: ["A net only knows what it was trained on. If you draw a small letter or a heart, this one still picks one of the 26 capital letters or 10 digits.", "The scores aren't facts. The net can be very sure and still be wrong."],
  quiz: [
    { q: "What changes when a net learns?", o: ["The weights inside it", "The Python code", "The number of inputs"], a: 0, w: "The code stays the same. Only the numbers it multiplies with change." },
    { q: "A net for a game gets the distance to an enemy and the player's health. How many inputs is that?", o: ["1", "2", "26"], a: 1, w: "Every number you pass in is one input." }],
  ex: { p: "Write ~decide(distance, speed)~. The score is ~-2~ times the distance plus ~10~ times the speed. Return ~'jump'~ if the score is above 0, and ~'stand still'~ if it isn't.",
    starter: String.raw`def decide(distance, speed):
    return "stand still"`,
    hint: "Work out the score in one line first, then use ~if~.",
    tests: [["decide(1, 0.5)", "'jump'"], ["decide(5, 0.5)", "'stand still'"], ["decide(2.5, 0.5)", "'stand still'"], ["decide(5, 1.5)", "'jump'"]],
    sol: String.raw`def decide(distance, speed):
    score = -2 * distance + 10 * speed
    return "jump" if score > 0 else "stand still"` },
  do: [
    { id: "best-score", t: "Pick the highest score", d: "Easy", p: "Write ~choose(scores)~. ~scores~ is a dictionary with an action and its score, such as ~{'left': 0.2, 'right': 1.5}~. Return the action with the highest score.",
      starter: "def choose(scores):\n    return ''", hint: "~max(scores, key=scores.get)~ looks at the values and gives you the key.",
      tests: [["choose({'left': 0.2, 'right': 1.5})", "'right'"], ["choose({'jump': -3, 'stand still': -1, 'duck': -2})", "'stand still'"]],
      sol: "def choose(scores):\n    return max(scores, key=scores.get)" },
    { id: "how-often-right", t: "How often is it right?", d: "Easy", p: "Write ~accuracy(guesses, answers)~ for two lists of the same length. Return the share of guesses that are right, as a decimal between 0 and 1.",
      starter: "def accuracy(guesses, answers):\n    return 0.0", hint: "~zip~ goes through both lists together. Count the pairs that are equal and divide by the length.",
      tests: [["accuracy(['A', 'B', 'C', 'D'], ['A', 'B', 'O', 'D'])", "0.75"], ["accuracy([1, 1], [0, 0])", "0.0"], ["accuracy([5], [5])", "1.0"]],
      sol: "def accuracy(guesses, answers):\n    return sum(g == a for g, a in zip(guesses, answers)) / len(answers)" },
  ] });

lesson({ id: "neuron", stage: 0, title: "A single neuron",
  about: "The small calculation that every net is made of.", mins: 15,
  body: `A *neuron* takes some inputs, multiplies each one by its own weight, adds everything up, and adds one more number called the *bias*. That's the whole calculation, and it's what you did by hand in the last lesson.

The weights say how much each input matters and in which direction. If a weight is positive, a bigger input pushes the result up. If it's negative, a bigger input pushes it down, and a weight of 0 means the input is ignored. The bias moves the result up or down no matter what the inputs are, so it decides how easily the neuron says yes.

Take a guard in a game who has to decide whether to chase the player. Seeing the player is a strong reason to run, being far away speaks against it, and a guard with little health is more careful. Each of these becomes one input with one weight.

After the sum, most neurons pass the result through a small function called the *activation*. The one you'll use most is *ReLU*, which turns negative numbers into 0 and leaves the others alone. On its own this looks pointless, but two lessons into the next stage you'll see that a net can't do much without it.`,
  code: [{ t: "Should the guard chase the player?", c: String.raw`def neuron(inputs, weights, bias):
    total = bias
    for x, w in zip(inputs, weights):
        total += x * w
    return total

def relu(x):
    return max(0, x)

weights = [3.0, -0.5, 1.0]        # sees the player, distance, health
bias = -1.0

guards = [("close and healthy", [1, 2, 1.0]),
          ("far away",          [1, 9, 1.0]),
          ("sees nobody",       [0, 2, 1.0]),
          ("close but hurt",    [1, 2, 0.1])]

for name, inputs in guards:
    total = neuron(inputs, weights, bias)
    print(f"{name:18} total {total:5.1f}   after ReLU {relu(total):.1f}")` }],
  traps: ["Inputs with very different sizes cause trouble. A distance of 900 pixels drowns out a health value between 0 and 1, so scale everything to roughly -1 to 1 first.", "Don't forget the bias. Without it, a neuron always gives 0 when all its inputs are 0."],
  quiz: [
    { q: "A neuron has the weight -2 for the input \"distance\". What happens when the distance grows?", o: ["The result goes up", "The result goes down", "Nothing"], a: 1, w: "A negative weight turns more input into a smaller result." },
    { q: "What is ReLU of -4?", o: ["-4", "4", "0"], a: 2, w: "ReLU replaces every negative number with 0." }],
  ex: { p: "Write ~neuron(inputs, weights, bias)~ yourself, with the ReLU at the end. It returns the sum of each input times its weight, plus the bias, or 0 if that's negative.",
    starter: String.raw`def neuron(inputs, weights, bias):
    return bias`,
    hint: "Start with ~total = bias~ and add ~x * w~ for each pair from ~zip(inputs, weights)~.",
    tests: [["neuron([1, 2], [3, 4], 5)", "16"], ["neuron([1, 2], [3, -4], 1)", "0"], ["neuron([], [], 2)", "2"], ["neuron([0.5], [4.0], -1.0)", "1.0"]],
    sol: String.raw`def neuron(inputs, weights, bias):
    total = bias
    for x, w in zip(inputs, weights):
        total += x * w
    return max(0, total)` },
  do: [
    { id: "scale-input", t: "Bring an input into range", d: "Easy", p: "Write ~scale(value, low, high)~. It turns a value between ~low~ and ~high~ into one between -1 and 1. The lowest value becomes -1, the middle becomes 0 and the highest becomes 1.",
      starter: "def scale(value, low, high):\n    return value", hint: "Get a number from 0 to 1 first with ~(value - low) / (high - low)~.",
      tests: [["scale(0, 0, 800)", "-1.0"], ["scale(400, 0, 800)", "0.0"], ["scale(800, 0, 800)", "1.0"], ["scale(75, 50, 100)", "0.0"]],
      sol: "def scale(value, low, high):\n    return 2 * (value - low) / (high - low) - 1" },
    { id: "and-gate", t: "Find weights for AND", d: "Medium", p: "A treasure chest opens only if the player has the key and the guard is asleep. Both inputs are 0 or 1. Write ~weights()~ so that it returns two weights and a bias for a neuron whose total is above 0 only when both inputs are 1.",
      setup: "\ndef opens(brain, a, b):\n    w1, w2, bias = brain\n    return a * w1 + b * w2 + bias > 0\n",
      starter: "def weights():\n    return 0, 0, 0        # first weight, second weight, bias", hint: "With both weights at 1, the total without the bias is 0, 1 or 2. Which bias leaves only the 2 above 0?",
      tests: [["opens(weights(), 1, 1)", "True"], ["opens(weights(), 1, 0)", "False"], ["opens(weights(), 0, 1)", "False"], ["opens(weights(), 0, 0)", "False"]],
      sol: "def weights():\n    return 1, 1, -1.5" },
  ] });

lesson({ id: "mistakes", stage: 0, title: "Learning from mistakes",
  about: "Measure how wrong the neuron is, and move every weight in the direction that helps.", mins: 25,
  body: `To let the computer find the weights, you need examples with the right answers and a way to measure how wrong the neuron is. That measure is the *loss*. A common one takes the difference between the output and the right answer, squares it, and averages this over all examples. A loss of 0 means every answer is perfect.

Now you can ask a useful question. If I make this weight a tiny bit bigger, does the loss go up or down, and how quickly? The answer is a number called the *slope*, or gradient. If the slope is positive, a bigger weight makes things worse, so you make the weight smaller. If it's negative, you make it bigger.

Doing that again and again is *gradient descent*. Each time you work out the slope for each weight and take a small step the other way. How small is set by the *learning rate*. If it's too low, learning takes forever, and if it's too high, you jump past the best value and the loss explodes.

You can find a slope by trying it out, which means nudging the weight and looking at the loss again. For squared differences there's also a formula. The slope for a weight is 2 × the difference × the input, averaged over the examples, and for the bias it's the same without the input.

In the example, a catapult needs the right power for each distance. The rule behind the numbers is 2 × distance + 1. The neuron doesn't know that, and it finds the 2 and the 1 by itself.`,
  code: [{ t: "One neuron finds the rule", c: String.raw`examples = [(0.0, 1.0), (0.5, 2.0), (1.0, 3.0), (1.5, 4.0), (2.0, 5.0)]   # distance, right power

w, b = 0.0, 0.0
rate = 0.1
losses = []

for step in range(201):
    loss = slope_w = slope_b = 0
    for x, right in examples:
        wrong_by = (w * x + b) - right
        loss += wrong_by ** 2 / len(examples)
        slope_w += 2 * wrong_by * x / len(examples)
        slope_b += 2 * wrong_by / len(examples)
    losses.append(loss)
    if step % 40 == 0:
        print(f"step {step:3}   w {w:.3f}   b {b:.3f}   loss {loss:.5f}")
    w -= rate * slope_w                 # a small step against the slope
    b -= rate * slope_b

print("power for distance 3:", round(w * 3 + b, 2))
plot(losses, labels=["loss"])` }],
  traps: ["If the loss gets bigger and bigger or turns into nan, the learning rate is too high. Divide it by 10 and try again.", "Work out all the slopes before you change any weight. Otherwise the later slopes belong to a different neuron."],
  quiz: [
    { q: "The slope of the loss for a weight is -3. What should you do with the weight?", o: ["Make it a bit bigger", "Make it a bit smaller", "Set it to -3"], a: 0, w: "A negative slope means the loss falls when the weight grows." },
    { q: "Your loss goes 4, 9, 60, 800. What's the likely reason?", o: ["Too few examples", "The learning rate is too high", "The bias is missing"], a: 1, w: "Each step jumps past the lowest point and lands further away." }],
  ex: { p: "Write ~slope(f, x)~, which finds out how quickly ~f~ changes at ~x~ by trying it. Compare ~f~ a tiny bit to the right and a tiny bit to the left, and divide the difference by the distance between the two. Use 0.0001 for the tiny bit.",
    starter: String.raw`def slope(f, x):
    return 0.0`,
    hint: "The distance between the two points is ~2 * 0.0001~.",
    tests: [["slope(lambda x: x * x, 3.0)", "6.0"], ["slope(lambda x: 5 * x + 2, 1.0)", "5.0"], ["slope(lambda x: (x - 2) ** 2, 2.0)", "0.0"]],
    sol: String.raw`def slope(f, x):
    h = 0.0001
    return (f(x + h) - f(x - h)) / (2 * h)` },
  do: [
    { id: "squared-loss", t: "Measure the loss", d: "Easy", p: "Write ~loss(w, b, examples)~ for one neuron with one input. ~examples~ is a list of (input, right answer). Return the average of the squared differences.",
      starter: "def loss(w, b, examples):\n    return 0.0", hint: "The output for one example is ~w * x + b~.",
      tests: [["loss(0, 0, [(1, 2), (1, 4)])", "10.0"], ["loss(2, 1, [(1, 3), (2, 5)])", "0.0"], ["loss(1, 0, [(2, 5)])", "9.0"]],
      sol: "def loss(w, b, examples):\n    return sum((w * x + b - right) ** 2 for x, right in examples) / len(examples)" },
    { id: "fit-a-line", t: "Train a neuron", d: "Medium", p: "Write ~train(examples, steps, rate)~. Start with w and b at 0, take ~steps~ steps of gradient descent and return ~(w, b)~.",
      starter: "def train(examples, steps, rate):\n    w, b = 0.0, 0.0\n    return w, b", hint: "It's the loop from the example, without the printing.",
      tests: [["train([(0, 1), (1, 3), (2, 5)], 2000, 0.1)", "(2.0, 1.0)"], ["train([(0, 4), (1, 1)], 3000, 0.1)", "(-3.0, 4.0)"], ["train([(1, 2)], 1, 0.1)", "(0.4, 0.4)"]],
      sol: "def train(examples, steps, rate):\n    w, b = 0.0, 0.0\n    for _ in range(steps):\n        gw = gb = 0\n        for x, right in examples:\n            d = w * x + b - right\n            gw += 2 * d * x / len(examples)\n            gb += 2 * d / len(examples)\n        w -= rate * gw\n        b -= rate * gb\n    return w, b" },
  ] });

lesson({ id: "yes-or-no", stage: 0, title: "Yes or no",
  about: "Turning a score into a chance, so a neuron can learn decisions.", mins: 20,
  body: `The catapult needed a number, but many jobs need a decision, such as jump or don't jump. The examples then have only 1 for yes and 0 for no as the right answer.

A neuron's total can be any number, so you squeeze it into the range from 0 to 1 with a function called *sigmoid*. Large positive totals come out close to 1, large negative ones close to 0, and a total of 0 gives exactly 0.5. You can read the result as how sure the neuron is that the answer is yes.

For these answers there's a better loss than the squared difference. If the right answer is yes, the loss is the negative logarithm of the output. It's 0 when the neuron was completely sure and grows quickly the more it was sure of the wrong thing. For no, you use 1 minus the output.

This loss has a slope that's easy to remember. For each weight it's the output minus the right answer, times the input. So if the neuron says 0.9 and the answer was 0, every weight moves by an amount that depends on 0.9 and on its own input.

Below, a neuron learns when to jump by watching 300 moments from a player who jumps when the box will arrive in less than about 6 frames. It ends up with a negative weight for the distance and a positive one for the speed, as you'd expect.`,
  code: [{ t: "Learn when to jump", slow: 1, c: String.raw`import math, random
random.seed(1)

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

# 300 moments: (distance / 10, speed), and 1 if the player jumped
examples = []
for _ in range(300):
    distance, speed = random.uniform(0, 10), random.uniform(0.2, 1.0)
    examples.append(((distance / 10, speed), 1 if distance / speed < 6 else 0))

w, b, rate = [0.0, 0.0], 0.0, 1.0
for step in range(1001):
    slopes, slope_b, loss = [0.0, 0.0], 0.0, 0.0
    for x, right in examples:
        p = sigmoid(w[0] * x[0] + w[1] * x[1] + b)
        loss -= math.log(p if right else 1 - p) / len(examples)
        for i in range(2):
            slopes[i] += (p - right) * x[i] / len(examples)
        slope_b += (p - right) / len(examples)
    w = [w[i] - rate * slopes[i] for i in range(2)]
    b -= rate * slope_b
    if step % 250 == 0:
        print(f"step {step:4}   loss {loss:.3f}")

print("weights:", [round(v, 1) for v in w], " bias:", round(b, 1))
right_ones = sum((sigmoid(w[0] * x[0] + w[1] * x[1] + b) > 0.5) == bool(r) for x, r in examples)
print(f"{right_ones} of {len(examples)} decisions are right")` }],
  traps: ["~math.exp~ fails for very large numbers. If a total can get below about -700, limit it before you use sigmoid.", "Look at what share of your examples is yes. If only 1 in 100 moments is a jump, a neuron that never jumps is right 99% of the time and still useless."],
  quiz: [
    { q: "What does sigmoid give for a total of 0?", o: ["0", "0.5", "1"], a: 1, w: "0 is right in the middle, so the neuron can't decide." },
    { q: "The answer is yes. Which output has the biggest loss?", o: ["0.9", "0.5", "0.01"], a: 2, w: "It was very sure of no, and that's the most expensive mistake." }],
  ex: { p: "Write ~sigmoid(z)~. It returns 1 / (1 + e^(-z)). For a ~z~ below -500, return 0.0, so that it never crashes.",
    starter: String.raw`import math

def sigmoid(z):
    return 0.5`,
    hint: "e^(-z) is ~math.exp(-z)~. Check for very small ~z~ first.",
    tests: [["sigmoid(0)", "0.5"], ["sigmoid(2)", "0.8807971"], ["sigmoid(-2)", "0.1192029"], ["sigmoid(-1000)", "0.0"]],
    sol: String.raw`import math

def sigmoid(z):
    if z < -500:
        return 0.0
    return 1 / (1 + math.exp(-z))` },
  do: [
    { id: "log-loss", t: "The loss for yes or no", d: "Easy", p: "Write ~log_loss(p, right)~. ~p~ is the output between 0 and 1. If ~right~ is 1, return -ln(p), and if it's 0, return -ln(1 - p).",
      starter: "import math\n\ndef log_loss(p, right):\n    return 0.0", hint: "~math.log~ is the natural logarithm.",
      tests: [["log_loss(0.5, 1)", "math.log(2)"], ["log_loss(0.9, 1)", "0.1053605"], ["log_loss(0.9, 0)", "2.3025851"]],
      sol: "import math\n\ndef log_loss(p, right):\n    return -math.log(p if right else 1 - p)" },
    { id: "one-step", t: "One step of learning", d: "Medium", p: "Write ~learn(w, b, x, right, rate)~ for a neuron with a sigmoid. ~w~ and ~x~ are lists of the same length. Work out the output for this one example, then return the new list of weights and the new bias as a tuple.",
      starter: "import math\n\ndef learn(w, b, x, right, rate):\n    return w, b", hint: "The slope for weight i is ~(p - right) * x[i]~, and for the bias it's ~p - right~.",
      tests: [["learn([0.0, 0.0], 0.0, [1.0, 2.0], 1, 1.0)", "([0.5, 1.0], 0.5)"], ["learn([0.0], 0.0, [3.0], 0, 0.1)", "([-0.15], -0.05)"]],
      sol: "import math\n\ndef learn(w, b, x, right, rate):\n    p = 1 / (1 + math.exp(-(sum(a * c for a, c in zip(w, x)) + b)))\n    d = p - right\n    return [a - rate * d * c for a, c in zip(w, x)], b - rate * d" },
  ] });
