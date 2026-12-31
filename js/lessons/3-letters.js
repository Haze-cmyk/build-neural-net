lesson({ id: "pixels", stage: 2, title: "A drawing as numbers",
  about: "What the net gets to see when you draw a letter.", mins: 15,
  body: `A net only takes numbers, so a drawing has to become numbers first. You lay a grid over it and write down how bright each square is, from 0 for empty to 1 for full ink. With a grid of 16 × 16 that makes 256 numbers, and you put the rows one after another to get one long list. That list is the input.

16 × 16 looks coarse, but it's enough to tell letters apart, and it keeps the net small. The best known collection of handwritten digits, MNIST, uses 28 × 28.

Before that, there's a step that helps more than a bigger net would. If one person writes a small A in the corner and another a huge one in the middle, completely different squares light up. So you cut out the part with ink, scale it until the longer side has a fixed length, and put it in the middle. Now all the As lie roughly on top of each other, and the net doesn't have to learn that size and place don't matter.

The rule to remember for your own projects is that everything you do to the training examples, you also have to do to the real input. If the training letters are centred and the drawings from your game aren't, the net gets something it has never seen.

Draw something and press Run. The first picture is what the net sees, and the second shows how the first row of numbers would go in.`,
  code: [{ t: "Look at your own drawing", pre: "net letters drawing", widget: "draw", slow: 1, c: String.raw`print("shape:", drawing.shape, " as one list:", drawing.reshape(256).shape)

for row in drawing:                                  # brightness as characters
    print("".join(" .:*#"[int(v * 4)] for v in row))

ink = (drawing > 0.5).mean()
print(f"{ink:.0%} of the squares have ink")
print("row 5:", drawing[5].round(1).tolist())

pictures([drawing, drawing[5:6]], labels=["what the net sees", "row 5 as brightness"])` }],
  traps: ["Check if your pictures are white on black or black on white. If the training letters have ink as 1 and your drawing has ink as 0, the guesses are nonsense.", "Pixels from image files usually go from 0 to 255. Divide them by 255 first."],
  quiz: [
    { q: "How many inputs does a net need for pictures of 28 × 28 pixels?", o: ["28", "56", "784"], a: 2, w: "28 × 28 is 784, one input per pixel." },
    { q: "Why do you centre a letter before the net sees it?", o: ["It looks nicer", "The same letter then lights up nearly the same squares", "Otherwise the picture is too large"], a: 1, w: "The net has less to learn if the same thing always arrives in the same place." }],
  ex: { p: "Write ~crop(image)~ for a 2D NumPy array. Return only the part with ink, which means the smallest rectangle that contains every value above 0.",
    starter: String.raw`import numpy as np

def crop(image):
    return image`,
    hint: "~np.where((image > 0).any(axis=1))[0]~ lists the rows with ink. The first and the last one tell you where to cut. Use ~axis=0~ for the columns.",
    tests: [["crop(np.array([[0, 0, 0], [0, 5, 6], [0, 0, 7]]))", "[[5, 6], [0, 7]]"], ["crop(np.array([[0, 0], [0, 3]]))", "[[3]]"], ["crop(np.array([[1, 0, 2]]))", "[[1, 0, 2]]"]],
    sol: String.raw`import numpy as np

def crop(image):
    rows = np.where((image > 0).any(axis=1))[0]
    cols = np.where((image > 0).any(axis=0))[0]
    return image[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]` },
  do: [
    { id: "shrink-image", t: "Make a picture smaller", d: "Medium", p: "Write ~halve(image)~ for a 2D array with an even number of rows and columns. Return a picture of half the size, where each pixel is the average of a square of 2 × 2 pixels.",
      starter: "import numpy as np\n\ndef halve(image):\n    return image", hint: "~image[0::2, 0::2]~ takes every second pixel. Add the four versions that start at 0 or 1 and divide by 4.",
      tests: [["halve(np.array([[0.0, 4.0], [4.0, 0.0]]))", "[[2.0]]"], ["halve(np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 4.0]]))", "[[1.0, 1.0]]"]],
      sol: "import numpy as np\n\ndef halve(image):\n    return (image[0::2, 0::2] + image[1::2, 0::2] + image[0::2, 1::2] + image[1::2, 1::2]) / 4" },
    { id: "invert-image", t: "Fix the colours", d: "Easy", p: "Someone gives you black letters on white paper, with values from 0 (black) to 255 (white). Write ~fix(image)~ so that ink becomes 1.0 and paper becomes 0.0.",
      starter: "import numpy as np\n\ndef fix(image):\n    return image / 255", hint: "Bring the values to 0 to 1 first, then turn them around with ~1 - ...~.",
      tests: [["fix(np.array([[0, 255], [51, 255]]))", "[[1.0, 0.0], [0.8, 0.0]]"]],
      sol: "import numpy as np\n\ndef fix(image):\n    return 1 - image / 255" },
  ] });

lesson({ id: "softmax", stage: 2, title: "One answer out of many",
  about: "Turning 26 scores into chances, and the loss that goes with them.", mins: 20,
  body: `For letters, the net needs one output per letter, so the last layer has 26 neurons. Each gives a score, and the highest score is the guess. The scores can be any numbers, though, and for training you need to know how sure the net is.

*Softmax* turns the scores into chances. You take e to the power of each score, which makes them all positive, and then divide by the sum, so they add up to 1. A score that's a little higher than the others gets a clearly bigger share. It's the same idea as sigmoid, only for more than two answers.

The loss only looks at one of these chances, the one for the right letter. It's the negative logarithm of it. If the net gave the right letter 100%, the loss is 0. If it spreads its guess evenly over 26 letters, the loss is ln(26), which is about 3.26. So when you start to train and the loss is near 3.3, everything is as it should be.

The slope is as simple as it was for yes or no. For each score it's the chance minus 1 if it's the right letter, and just the chance if it isn't. The right score gets pushed up, and all the others get pushed down, the more the surer the net was of them.

These two functions are ready to use in the lessons that follow, as ~softmax~ and ~softmax_loss~. You can use them for actions in a game in exactly the same way.`,
  code: [{ t: "From scores to a loss", c: String.raw`import numpy as np

def softmax(scores):
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))   # subtracting the highest avoids huge numbers
    return e / e.sum(axis=-1, keepdims=True)

def softmax_loss(scores, targets):
    p, rows = softmax(scores), np.arange(len(targets))
    loss = -np.log(p[rows, targets] + 1e-12).mean()
    p[rows, targets] -= 1                                      # chance - 1 for the right one
    return loss, p / len(targets)

scores = np.array([[2.0, 1.0, -1.0],      # sure of the first answer
                   [0.0, 0.0, 0.0]])      # no idea
targets = np.array([0, 2])

print("chances:")
print(softmax(scores).round(2))
loss, slopes = softmax_loss(scores, targets)
print("loss:", round(loss, 3))
print("slopes:")
print(slopes.round(2))
print("loss for a blind guess with 26 letters:", round(np.log(26), 2))` }],
  traps: ["Don't put ReLU or sigmoid on the scores before softmax. It needs the raw numbers.", "Subtract the highest score before ~np.exp~. Otherwise a score of 800 becomes infinity and the result is nan."],
  quiz: [
    { q: "All 26 scores are the same. What chance does each letter get?", o: ["0", "1", "1/26"], a: 2, w: "Equal scores share the total of 1 equally." },
    { q: "You add 5 to every score. What happens to the chances?", o: ["They stay the same", "They all grow", "The highest one grows"], a: 0, w: "Only the differences between the scores matter to softmax." }],
  ex: { p: "Write ~softmax(scores)~ for a plain list of numbers, without NumPy. Return a list of chances that add up to 1. It also has to work for scores like 1000.",
    starter: String.raw`import math

def softmax(scores):
    return scores`,
    hint: "Subtract ~max(scores)~ from each score first. Then use ~math.exp~ and divide by the sum.",
    tests: [["softmax([0, 0])", "[0.5, 0.5]"], ["softmax([1.0, 2.0, 3.0])", "[0.0900306, 0.2447285, 0.6652410]"], ["softmax([1000, 1000, 0])", "[0.5, 0.5, 0.0]"]],
    sol: String.raw`import math

def softmax(scores):
    top = max(scores)
    e = [math.exp(s - top) for s in scores]
    return [v / sum(e) for v in e]` },
  do: [
    { id: "top-three", t: "The best three guesses", d: "Easy", p: "Write ~top3(chances, letters)~. ~chances~ is a list of numbers, and ~letters~ is a string with one letter for each. Return the three most likely letters as one string, the best one first.",
      starter: "def top3(chances, letters):\n    return letters[:3]", hint: "Sort the pairs from ~zip(chances, letters)~ with ~reverse=True~.",
      tests: [["top3([0.1, 0.5, 0.05, 0.35], 'ABCD')", "'BDA'"], ["top3([0.2, 0.3, 0.5], 'XYZ')", "'ZYX'"]],
      sol: "def top3(chances, letters):\n    best = sorted(zip(chances, letters), reverse=True)\n    return ''.join(l for _, l in best[:3])" },
    { id: "not-sure", t: "Say when you don't know", d: "Easy", p: "Write ~answer(chances, letters, least)~. Return the letter with the highest chance, but if that chance is below ~least~, return ~'?'~. A game can then ask the player to draw it again.",
      starter: "def answer(chances, letters, least):\n    return letters[0]", hint: "~chances.index(max(chances))~ is the position of the best one.",
      tests: [["answer([0.1, 0.9], 'AB', 0.6)", "'B'"], ["answer([0.45, 0.55], 'AB', 0.6)", "'?'"], ["answer([1.0], 'Q', 1.0)", "'Q'"]],
      sol: "def answer(chances, letters, least):\n    best = max(chances)\n    return letters[chances.index(best)] if best >= least else '?'" },
  ] });

lesson({ id: "letter-data", stage: 2, title: "Making training letters",
  about: "Where thousands of examples come from when you have none.", mins: 20,
  body: `A net needs many examples, usually far more than you'd want to draw by hand. Here you can let the computer draw them. Each letter is stored as a few pen strokes, so an A is one line that goes up and down again and a second one across the middle. Some letters have several versions, because people write an I or a G in different ways.

If you only used those clean shapes, the net would learn to recognise exactly them and fail on everything else. So every copy is changed at random. It's turned and slanted a little, made wider or narrower, the points are moved, the corners are rounded, and the pen is thicker or thinner. This is called *data augmentation*, and it's one of the most useful tricks when you don't have much data.

The changes should look like what will really happen. A letter that's turned by 5 degrees is still how someone might write it. If you turned it by 180 degrees, an M would look like a W, and you'd be teaching the net something wrong.

Examples made by a program are never quite like real ones, and you'll test that with your own handwriting two lessons from now. For games you often don't have this problem at all, since the game itself can produce as many examples as you like.

Always keep some examples aside that the net never trains on. This *validation set* is the only honest way to find out how good it is.`,
  code: [{ t: "Six versions of each letter", pre: "net letters", slow: 1, c: String.raw`rng = np.random.default_rng(0)

images, labels = [], []
for letter in "ABGRZ":
    for _ in range(6):
        strokes = scribble(letter, rng)              # pen strokes with random changes
        images.append(to_image(strokes, pen=rng.uniform(0.9, 1.6)))
        labels.append(letter)
pictures(images, labels=labels)

X, y = make_letters(500, rng)                        # the same for random letters
print("inputs:", X.shape, " answers:", y.shape)
print("the first ten letters:", "".join(LETTERS[i] for i in y[:10]))
print("how often each letter comes up:", np.bincount(y, minlength=26).tolist())` }],
  traps: ["Look at your examples before you train. A mistake in the data is easy to see in a picture and almost impossible to see in the loss.", "Don't change examples so much that a person couldn't read them any more. The net can't either."],
  quiz: [
    { q: "Which change is a bad idea for training letters?", o: ["Turning them by a few degrees", "Mirroring them", "Making the lines thicker"], a: 1, w: "A mirrored letter is usually wrong, and nobody writes like that." },
    { q: "What is the validation set for?", o: ["To train faster", "To test the net on examples it hasn't seen", "To choose the first weights"], a: 1, w: "A net can be perfect on its training examples and still be bad at new ones." }],
  ex: { p: "Write ~shift(image, dx, dy)~ for a 2D array. It moves the picture ~dx~ pixels to the right and ~dy~ pixels down. Negative numbers move it left and up. Pixels that leave the picture are lost, and the empty space is filled with 0.",
    starter: String.raw`import numpy as np

def shift(image, dx, dy):
    return image`,
    hint: "Start with ~np.zeros_like(image)~ and copy each pixel (r, c) to (r + dy, c + dx), if that's still inside.",
    tests: [["shift(np.array([[1, 2], [3, 4]]), 1, 0)", "[[0, 1], [0, 3]]"], ["shift(np.array([[1, 2], [3, 4]]), 0, -1)", "[[3, 4], [0, 0]]"], ["shift(np.array([[1, 2], [3, 4]]), 0, 0)", "[[1, 2], [3, 4]]"], ["shift(np.array([[1, 2], [3, 4]]), 5, 0)", "[[0, 0], [0, 0]]"]],
    sol: String.raw`import numpy as np

def shift(image, dx, dy):
    out = np.zeros_like(image)
    h, w = image.shape
    for r in range(h):
        for c in range(w):
            if 0 <= r + dy < h and 0 <= c + dx < w:
                out[r + dy, c + dx] = image[r, c]
    return out` },
  do: [
    { id: "split-data", t: "Keep some aside", d: "Easy", p: "Write ~split(examples, share)~. Return two lists: the examples for training, and the last ~share~ of them for validation. With 10 examples and a share of 0.2, the second list has 2. Round the number down.",
      starter: "def split(examples, share):\n    return examples, []", hint: "~n = int(len(examples) * share)~ is how many to keep aside. Cut the list at ~len(examples) - n~.",
      tests: [["split([1, 2, 3, 4, 5], 0.2)", "([1, 2, 3, 4], [5])"], ["split(list(range(10)), 0.35)", "([0, 1, 2, 3, 4, 5, 6], [7, 8, 9])"], ["split([1, 2], 0)", "([1, 2], [])"]],
      sol: "def split(examples, share):\n    cut = len(examples) - int(len(examples) * share)\n    return examples[:cut], examples[cut:]" },
    { id: "balance-check", t: "Is anything missing?", d: "Easy", p: "Write ~rare(labels, least)~. ~labels~ is a string with one letter for each example. Return the letters that appear fewer than ~least~ times, sorted, as one string. Only look at letters that appear at least once.",
      starter: "def rare(labels, least):\n    return ''", hint: "~set(labels)~ gives you each letter once, and ~labels.count(l)~ counts one.",
      tests: [["rare('AABBBC', 2)", "'C'"], ["rare('AABBBC', 3)", "'AC'"], ["rare('AA', 1)", "''"]],
      sol: "def rare(labels, least):\n    return ''.join(sorted(l for l in set(labels) if labels.count(l) < least))" },
  ] });

lesson({ id: "read-letters", stage: 2, title: "Teach it to read",
  about: "Train the net on 4,000 letters and digits, then draw one and see what it says.", mins: 30,
  body: `You have all the parts now, and you can put them together. The net should read the digits as well, since they're drawn in exactly the same way. ~SIGNS~ is a string with the 26 letters and the 10 digits, so the net has 256 inputs for the pixels, 64 hidden neurons and 36 outputs. The training loop is the one you know, with ~softmax_loss~ in the middle.

One thing is new. Instead of taking the plain step against the slope, the code uses *Adam*. It keeps an average of the last slopes for each weight, so it doesn't change direction at every bump, and it also keeps track of how large the slopes usually are and adjusts the step for each weight. You could train without it, but you'd have to look for a good learning rate much more carefully. With Adam, something around 0.003 works for most small nets.

Press Run and wait a few seconds. First the computer draws the letters and digits, and then the net trains on them. After that you get a drawing pad. Draw a capital letter or a single digit, and the net you've just trained tells you what it sees, with its three best guesses. The small picture is your drawing as the net gets it.

Some signs look the same when you write them by hand, such as O and 0, or I and a 1 without the small stroke at the top. The net can't know which one you meant, so in these cases look at the second guess too. If your project only needs digits, train it on ~"0123456789"~ instead of ~SIGNS~, and the problem is gone.

Below that are some examples from the validation set that it got wrong. Most of them are hard to read for a person too, and that's a good sign.

Change things and run it again. With 8 hidden neurons it makes more than twice as many mistakes. If you train for only 50 steps, you can watch it mix up signs that look alike, such as 8 and B.`,
  code: [{ t: "Train it, then draw", pre: "net loss adam letters", slow: 1, limit: 90, c: String.raw`rng = np.random.default_rng(0)
print("drawing the training examples...")
X, y = make_letters(4000, rng, SIGNS)                # letters and digits
X_val, y_val = make_letters(500, rng, SIGNS)         # never used for training

net = Net([256, 64, len(SIGNS)])
opt = Adam(net.params(), lr=0.003)
losses = []

for step in range(1, 801):
    pick = rng.integers(0, len(X), 64)
    loss, grad = softmax_loss(net.forward(X[pick]), y[pick])
    opt.step(net.backward(grad))
    losses.append(loss)
    if step in (1, 50, 200, 800):
        right = (net.forward(X_val).argmax(axis=1) == y_val).mean()
        print(f"step {step:3}   loss {loss:.3f}   new ones right: {right:.0%}")

try_letters(net, SIGNS)                              # the pad

guess = net.forward(X_val).argmax(axis=1)
wrong = np.where(guess != y_val)[0][:8]
pictures(X_val[wrong], labels=[f"{SIGNS[y_val[i]]}, it said {SIGNS[guess[i]]}" for i in wrong])` }],
  traps: ["Judge the net by examples it hasn't seen. The loss on the training examples goes to almost 0 and tells you little.", "It reads one sign at a time. For a number like 42, cut the drawing into its digits first and give them to the net one by one."],
  quiz: [
    { q: "You want it to read the 26 small letters as well. What has to change in ~Net([256, 64, 36])~?", o: ["36 becomes 62", "256 becomes 282", "64 becomes 90"], a: 0, w: "Each possible answer needs an output of its own, and the picture stays the same size." },
    { q: "What does Adam do differently from the plain step?", o: ["It uses all the examples at once", "It adjusts the size of the step for each weight", "It doesn't need slopes"], a: 1, w: "It uses averages of past slopes to find a good step for each weight." }],
  ex: { pre: "net", p: "Write ~read(net, image, letters)~. ~image~ is a list of pixels. Send it through ~net.forward~ and return the letter with the highest score.",
    starter: String.raw`def read(net, image, letters):
    return letters[0]`,
    hint: "~np.array(image)~ makes it ready for ~forward~, and ~argmax()~ gives you the position of the highest score.",
    setup: "\ntiny = Net([2, 3])\ntiny.W[0][:] = [[1, 0, -1], [0, 1, -1]]\n",
    tests: [["read(tiny, [5, 1], 'ABC')", "'A'"], ["read(tiny, [1, 5], 'ABC')", "'B'"], ["read(tiny, [-1, -2], 'ABC')", "'C'"]],
    sol: String.raw`def read(net, image, letters):
    scores = net.forward(np.array(image))
    return letters[scores.argmax()]` },
  do: [
    { id: "confused-pair", t: "Which letters get mixed up?", d: "Medium", p: "Write ~mixed_up(guesses, answers)~ for two strings of the same length. Return the mistake that happens most often, as a tuple (right letter, guessed letter). If there are no mistakes, return ~None~.",
      starter: "def mixed_up(guesses, answers):\n    return ('', '')", hint: "Collect the pairs where the two letters differ. ~max(set(pairs), key=pairs.count)~ finds the most common one.",
      tests: [["mixed_up('QQOAB', 'OOOAB')", "('O', 'Q')"], ["mixed_up('ABC', 'ABC')", "None"], ["mixed_up('VUVI', 'UUUL')", "('U', 'V')"]],
      sol: "def mixed_up(guesses, answers):\n    pairs = [(a, g) for g, a in zip(guesses, answers) if g != a]\n    return max(set(pairs), key=pairs.count) if pairs else None" },
    { id: "adam-step", t: "One step of Adam", d: "Hard", p: "Write ~adam(w, slope, m, v, t, rate)~ for a single weight. First m += 0.1 × (slope - m) and v += 0.01 × (slope² - v). Then correct both for the slow start: m / (1 - 0.9^t) and v / (1 - 0.99^t). The new weight is w - rate × corrected m / √(corrected v). Return ~(w, m, v)~.",
      starter: "import math\n\ndef adam(w, slope, m, v, t, rate):\n    return w - rate * slope, m, v", hint: "Keep the corrected values in new variables, because you return the uncorrected m and v.",
      tests: [["adam(1.0, 4.0, 0.0, 0.0, 1, 0.1)", "(0.9, 0.4, 0.16)"], ["adam(1.0, -0.01, 0.0, 0.0, 1, 0.1)", "(1.1, -0.001, 0.000001)"], ["adam(0.9, 4.0, 0.4, 0.16, 2, 0.1)", "(0.8, 0.76, 0.3184)"]],
      sol: "import math\n\ndef adam(w, slope, m, v, t, rate):\n    m += 0.1 * (slope - m)\n    v += 0.01 * (slope ** 2 - v)\n    m_hat = m / (1 - 0.9 ** t)\n    v_hat = v / (1 - 0.99 ** t)\n    return w - rate * m_hat / math.sqrt(v_hat), m, v" },
  ] });

lesson({ id: "your-handwriting", stage: 2, title: "Your own handwriting",
  about: "Find the letters it gets wrong for you, and teach it how you write them.", mins: 25,
  body: `The net learned from letters drawn by a program. When you use it, it gets letters drawn by you, and those are a little different. This gap between training and real use is one of the most common reasons why a net that looked great in testing disappoints later.

You can close it with real examples, and you need surprisingly few. Choose a letter or digit, draw it and save it, about five times for each one you want to improve. Start with the ones that went wrong in the last lesson. The drawings are stored in this browser only.

The code first trains the net on computer-made letters, as before. Then it splits your drawings in two halves. One half goes into the training, and the other is only used to test, so you can see whether the net really understands your writing better or has only memorised the drawings it was shown.

Your drawings are few compared to the 4,000 others, so each one is used many times. In half of the examples in every batch, the code picks from your drawings and shifts them by up to one pixel. The computer-made letters stay in as well. Otherwise the net would quickly forget the letters you haven't drawn, which is called *catastrophic forgetting*.

Training a finished net a bit more on special examples is known as *fine-tuning*. It works the same for a big model as for this small one.`,
  code: [{ t: "Fine-tune it on your letters", pre: "net loss adam letters mine", widget: "collect", slow: 1, limit: 90, c: String.raw`rng = np.random.default_rng(0)
X, y = make_letters(4000, rng, SIGNS)
net = Net([256, 64, len(SIGNS)])
opt = Adam(net.params(), lr=0.003)

def train(steps, extra_X=None, extra_y=None):
    for _ in range(steps):
        pick = rng.integers(0, len(X), 64)
        bx, by = X[pick], y[pick]
        if extra_X is not None:                      # half of the batch is yours
            mine = rng.integers(0, len(extra_X), 32)
            moved = np.roll(extra_X[mine].reshape(-1, 16, 16), rng.integers(-1, 2, 2), axis=(1, 2))
            bx = np.concatenate([bx[:32], moved.reshape(-1, 256)])
            by = np.concatenate([by[:32], extra_y[mine]])
        loss, grad = softmax_loss(net.forward(bx), by)
        opt.step(net.backward(grad))

train(600)
if len(my_letters) < 4:
    print("Save at least 4 drawings above, then run this again.")
else:
    MX = np.array([pixels for _, pixels in my_letters])
    My = np.array([SIGNS.index(letter) for letter, _ in my_letters])
    test, learn = np.arange(len(My)) % 2 == 0, np.arange(len(My)) % 2 == 1
    right = lambda: f"{(net.forward(MX[test]).argmax(axis=1) == My[test]).sum()} of {test.sum()}"
    print("your test letters, before:", right())
    train(400, MX[learn], My[learn])
    print("your test letters, after: ", right())
    pictures(MX, labels=[SIGNS[i] for i in net.forward(MX).argmax(axis=1)])

try_letters(net, SIGNS)` }],
  traps: ["Don't test on the drawings you trained with. The net will get them right even if it learned nothing useful.", "Save drawings with the right letter chosen. One wrong label in ten examples does a lot of damage."],
  quiz: [
    { q: "Why do the computer-made letters stay in the training?", o: ["To make it slower", "So the net doesn't forget the other letters", "Because yours have no labels"], a: 1, w: "If it only saw your five letters, nothing would stop it from losing the rest." }],
  ex: { p: "Write ~mix(old, new, size)~. It builds one batch with ~size~ examples from two lists. The first half comes from the start of ~old~. The second half comes from ~new~, and if ~new~ is too short, start again from its beginning. ~size~ is an even number.",
    starter: String.raw`def mix(old, new, size):
    return old[:size]`,
    hint: "~new[i % len(new)]~ goes back to the start when i gets too large.",
    tests: [["mix([1, 2, 3, 4], ['a'], 4)", "[1, 2, 'a', 'a']"], ["mix([1, 2, 3], ['a', 'b', 'c'], 4)", "[1, 2, 'a', 'b']"], ["mix([1, 2, 3], ['a', 'b'], 6)", "[1, 2, 3, 'a', 'b', 'a']"]],
    sol: String.raw`def mix(old, new, size):
    half = size // 2
    return old[:half] + [new[i % len(new)] for i in range(half)]` },
  do: [
    { id: "worst-letter", t: "What should you practise?", d: "Medium", p: "Write ~worst(guesses, answers)~ for two strings. Work out for each letter in ~answers~ how often it was guessed right, and return the letter with the lowest share. If two are equally bad, return the one that comes first in the alphabet.",
      starter: "def worst(guesses, answers):\n    return answers[0]", hint: "Go through ~sorted(set(answers))~ and use ~min~ with a function that works out the share for one letter.",
      tests: [["worst('AABO', 'AABB')", "'B'"], ["worst('XBCC', 'ABCD')", "'A'"], ["worst('AB', 'AB')", "'A'"]],
      sol: "def worst(guesses, answers):\n    def share(l):\n        got = [g == a for g, a in zip(guesses, answers) if a == l]\n        return sum(got) / len(got)\n    return min(sorted(set(answers)), key=share)" },
    { id: "word-from-letters", t: "Read a whole word", d: "Medium", p: "Write ~best_word(chances, words)~. ~chances~ has one dictionary per drawn letter, with the chance for each letter, such as ~{'C': 0.6, 'G': 0.4}~. Return the word from the list with the highest product of its chances. A letter that's not in the dictionary has the chance 0.001. Only words with the right length count.",
      starter: "def best_word(chances, words):\n    return words[0]", hint: "~math.prod~ multiplies everything together, and ~d.get(letter, 0.001)~ handles missing letters.",
      tests: [["best_word([{'C': 0.4, 'G': 0.6}, {'A': 1.0}, {'T': 0.9}], ['GAP', 'CAT', 'CATS'])", "'CAT'"], ["best_word([{'O': 0.7, 'D': 0.3}, {'N': 0.9}], ['DO', 'ON'])", "'ON'"]],
      sol: "import math\n\ndef best_word(chances, words):\n    fits = [w for w in words if len(w) == len(chances)]\n    return max(fits, key=lambda w: math.prod(d.get(l, 0.001) for d, l in zip(chances, w)))" },
  ] });

lesson({ id: "memorising", stage: 2, title: "Learning or memorising",
  about: "How to notice that a net only knows its examples by heart.", mins: 20,
  body: `If a net has many weights and few examples, it can simply store the examples. It gets every training letter right and does badly on new ones. This is called *overfitting*, and it happens to everyone who trains nets.

You notice it by watching two losses, one on the training examples and one on the validation set. In the beginning, both fall. At some point the validation loss stops falling and starts to rise, while the training loss keeps getting better. From there on, the net is learning details that only belong to its own examples.

In the code, the same net trains once on 80 letters and once on 2,000. With 80 it knows every training letter after a short time, but it only reads part of the new ones. With 2,000 it can't get away with memorising, and it has to find what the letters have in common.

These things help, and the first one is by far the best:
- Get more examples, or make more with random changes.
- Stop when the validation loss is at its lowest. This is called *early stopping*.
- Use a smaller net.
- Pull all weights a little towards 0 in each step, which is called *weight decay*.

The opposite problem is *underfitting*. If the net can't even learn its training examples, it's too small, or it hasn't trained long enough.`,
  code: [{ t: "80 letters against 2,000", pre: "net loss adam letters", slow: 1, limit: 90, c: String.raw`rng = np.random.default_rng(0)
X, y = make_letters(2000, rng)
X_val, y_val = make_letters(500, rng)

def train(n):
    net = Net([256, 64, 26])
    opt = Adam(net.params(), lr=0.003)
    curve = []
    for step in range(601):
        pick = rng.integers(0, n, 64)                # only the first n letters
        loss, grad = softmax_loss(net.forward(X[pick]), y[pick])
        opt.step(net.backward(grad))
        if step % 20 == 0:
            curve.append(softmax_loss(net.forward(X_val), y_val)[0])
    seen = (net.forward(X[:n]).argmax(axis=1) == y[:n]).mean()
    new = (net.forward(X_val).argmax(axis=1) == y_val).mean()
    print(f"{n:4} letters:  training {seen:.0%} right,  new letters {new:.0%} right")
    return curve

few, many = train(80), train(2000)
plot(few, many, labels=["validation loss with 80 letters", "with 2,000 letters"])` }],
  traps: ["If you change your settings many times and always keep what's best on the validation set, you slowly overfit to that set too. Keep a third group of examples for one last test.", "Near-copies in both groups make the result look too good. If the same drawing, moved by one pixel, is in training and validation, the test is worth little."],
  quiz: [
    { q: "Training: 100% right. New examples: 60% right. What's going on?", o: ["Overfitting", "Underfitting", "Everything is fine"], a: 0, w: "It knows its own examples by heart and hasn't learned what they have in common." },
    { q: "Training: 40% right. New examples: 39% right. What helps?", o: ["A smaller net", "A bigger net or more training", "Early stopping"], a: 1, w: "It can't even do its training examples yet, so it needs more room or more time." }],
  ex: { p: "Write ~stop_at(losses, patience)~. ~losses~ is the validation loss after each epoch. Training stops when there has been no new lowest loss for ~patience~ epochs in a row. Return the position of the lowest loss that was found before stopping.",
    starter: String.raw`def stop_at(losses, patience):
    return len(losses) - 1`,
    hint: "Remember the position of the best loss so far. Stop when ~i - best~ reaches ~patience~.",
    tests: [["stop_at([5, 4, 3, 4, 5, 6], 2)", "2"], ["stop_at([5, 4, 6, 6, 1], 2)", "1"], ["stop_at([5, 4, 6, 6, 1], 3)", "4"], ["stop_at([3, 2, 1], 1)", "2"]],
    sol: String.raw`def stop_at(losses, patience):
    best = 0
    for i, loss in enumerate(losses):
        if loss < losses[best]:
            best = i
        elif i - best >= patience:
            break
    return best` },
  do: [
    { id: "what-is-wrong", t: "Find the problem", d: "Easy", p: "Write ~problem(train, new)~ for two shares between 0 and 1. If ~train~ is below 0.8, return ~'underfitting'~. Otherwise, if ~new~ is more than 0.1 lower than ~train~, return ~'overfitting'~. If neither is true, return ~'fine'~.",
      starter: "def problem(train, new):\n    return 'fine'", hint: "Check ~train~ first.",
      tests: [["problem(1.0, 0.6)", "'overfitting'"], ["problem(0.5, 0.3)", "'underfitting'"], ["problem(0.97, 0.95)", "'fine'"]],
      sol: "def problem(train, new):\n    if train < 0.8:\n        return 'underfitting'\n    return 'overfitting' if train - new > 0.1 else 'fine'" },
    { id: "decay-weights", t: "Weight decay", d: "Easy", p: "Write ~step(w, slope, rate, decay)~ for NumPy arrays. Besides the normal step against the slope, take away ~rate * decay~ times the weight itself. Return the new weights.",
      starter: "import numpy as np\n\ndef step(w, slope, rate, decay):\n    return w - rate * slope", hint: "Both parts use the old value of ~w~.",
      tests: [["step(np.array([1.0, -2.0]), np.array([0.0, 0.0]), 0.1, 0.5)", "[0.95, -1.9]"], ["step(np.array([1.0]), np.array([2.0]), 0.1, 0.0)", "[0.8]"]],
      sol: "import numpy as np\n\ndef step(w, slope, rate, decay):\n    return w - rate * slope - rate * decay * w" },
  ] });
