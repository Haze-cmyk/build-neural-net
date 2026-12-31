lesson({ id: "convolution", stage: 5, title: "Looking for shapes",
  about: "Convolution, the idea behind nets that work on real photos.", mins: 25,
  body: `Your letter net connects every pixel with every hidden neuron. That's fine for 256 pixels. For a photo with a million pixels, a single layer with 64 neurons would already have 64 million weights. It would also have to learn the same thing again for every place in the picture, because a line on the left uses completely different weights from a line on the right.

*Convolution* solves both problems. You take a small window of 3 × 3 weights, called a *filter*, and slide it over the whole picture. At each place you multiply the 9 weights with the 9 pixels under them and add everything up. The result is a new picture that's bright wherever the filter found what it's looking for.

One filter can react to horizontal lines and another to vertical ones. In the example I wrote the filters by hand, so you can see what they do. In a real net they're weights like all the others, and backprop finds them.

After a layer of filters, the picture is usually made smaller. The common way is *max pooling*, which keeps only the brightest of every 2 × 2 pixels. The next layer of filters then sees a larger part of the original picture. The first layer finds lines, the next one finds corners and curves made of lines, and later ones find whole things such as eyes or wheels.

A net built like this is a *convolutional neural network*, or CNN. For your centred 16 × 16 letters it hardly makes a difference. For photos, or for a game where the net gets the screen as its input, it's the way to go.`,
  code: [{ t: "Two filters on a letter", pre: "net letters drawing", widget: "draw", slow: 1, c: String.raw`def convolve(image, weights):
    k = len(weights)
    size = len(image) - k + 1
    out = np.zeros((size, size))
    for r in range(size):
        for c in range(size):
            out[r, c] = (image[r:r + k, c:c + k] * weights).sum()
    return out

def pool(image):
    n = len(image) // 2 * 2
    blocks = image[:n, :n].reshape(n // 2, 2, n // 2, 2)
    return blocks.max(axis=(1, 3))                   # the brightest of every 2 x 2 pixels

flat_lines = np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]])
upright_lines = flat_lines.T

a = np.maximum(0, convolve(drawing, flat_lines)) / 6
b = np.maximum(0, convolve(drawing, upright_lines)) / 6
print("drawing:", drawing.shape, "  after a filter:", a.shape, "  after pooling:", pool(a).shape)
print("weights in one filter:", flat_lines.size, "  in one neuron of your letter net:", drawing.size)
pictures([drawing, a, b, pool(a), pool(b)], labels=["drawing", "flat lines", "upright lines", "flat, pooled", "upright, pooled"])` }],
  traps: ["The picture gets a little smaller with each filter, because the window can't hang over the edge. If you want to keep the size, add a border of zeros first. This is called *padding*.", "Don't use convolution for inputs without neighbours, such as health, speed and distance. It only helps if things next to each other belong together."],
  quiz: [
    { q: "How many weights does a 3 × 3 filter have for a picture with one million pixels?", o: ["9", "9 million", "1 million"], a: 0, w: "The same 9 weights are used at every place." },
    { q: "What does max pooling do?", o: ["It makes the picture smaller and keeps the strongest answers", "It makes the picture brighter", "It finds the best filter"], a: 0, w: "It keeps the largest of each small group of pixels." }],
  ex: { p: "Write ~convolve(image, weights)~ for 2D NumPy arrays, where ~weights~ is square and the image can have any shape. Slide the window over all the places where it fits completely, and return the sums.",
    starter: String.raw`import numpy as np

def convolve(image, weights):
    return image`,
    hint: "The result has ~rows - k + 1~ rows and ~columns - k + 1~ columns. ~image[r:r + k, c:c + k]~ is the part under the window.",
    tests: [["convolve(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), np.array([[1.0, 0.0], [0.0, 1.0]]))", "[[6.0, 8.0]]"], ["convolve(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[2.0]]))", "[[2.0, 4.0], [6.0, 8.0]]"], ["convolve(np.ones((4, 4)), np.ones((3, 3)))", "[[9.0, 9.0], [9.0, 9.0]]"]],
    sol: String.raw`import numpy as np

def convolve(image, weights):
    k = len(weights)
    rows, cols = image.shape[0] - k + 1, image.shape[1] - k + 1
    out = np.zeros((rows, cols))
    for r in range(rows):
        for c in range(cols):
            out[r, c] = (image[r:r + k, c:c + k] * weights).sum()
    return out` },
  do: [
    { id: "max-pool", t: "Max pooling", d: "Medium", p: "Write ~pool(image)~ for a list of rows, without NumPy. The number of rows and columns is even. Return the largest value of every block of 2 × 2.",
      starter: "def pool(image):\n    return image", hint: "Step through the rows and the columns with ~range(0, len(image), 2)~.",
      tests: [["pool([[1, 2, 5, 0], [3, 4, 1, 1]])", "[[4, 5]]"], ["pool([[-1, -2], [-3, -4]])", "[[-1]]"], ["pool([[1, 0], [0, 0], [0, 0], [0, 7]])", "[[1], [7]]"]],
      sol: "def pool(image):\n    return [[max(image[r][c], image[r][c + 1], image[r + 1][c], image[r + 1][c + 1])\n             for c in range(0, len(image[0]), 2)] for r in range(0, len(image), 2)]" },
    { id: "conv-size", t: "How large is the result?", d: "Easy", p: "Write ~size_after(n, layers)~. ~n~ is the width of a square picture. ~layers~ is a list with the size of a filter, such as 3, or the word ~'pool'~. A filter of size k makes the width k - 1 smaller, and a pool halves it, rounded down. Return the width at the end.",
      starter: "def size_after(n, layers):\n    return n", hint: "Go through the layers and change ~n~ each time.",
      tests: [["size_after(28, [3, 'pool', 3, 'pool'])", "5"], ["size_after(16, [3, 'pool'])", "7"], ["size_after(10, [])", "10"]],
      sol: "def size_after(n, layers):\n    for l in layers:\n        n = n // 2 if l == 'pool' else n - l + 1\n    return n" },
  ] });

lesson({ id: "real-handwriting", stage: 5, title: "Real handwriting with PyTorch",
  about: "The same ideas with a library, a GPU and more than 100,000 real letters.", mins: 40,
  body: `You know now what a library does for you, so it's a good time to use one. *PyTorch* works out the slopes by itself, runs on a graphics card, and has ready-made layers. ~nn.Linear~ is your ~x @ W + b~, ~nn.Conv2d~ is the sliding filter, ~loss.backward()~ is your ~backward~, and ~torch.optim.Adam~ is your ~Adam~.

The letters come from *EMNIST*, a collection of real handwritten letters from hundreds of people, with 28 × 28 pixels each. It mixes capital and small letters, so an A and an a have the same label. The pictures are stored lying on their side, which is why the code swaps rows and columns.

Open Google Colab, choose a GPU under Runtime and Change runtime type, and paste the code into a cell. It should end up with more than 90% of the test letters right. It can't reach 100%, because some letters look the same when you write them, for example a small l and a capital I.

If you want to take a PyTorch net into a game, there are two ways. For nets made of ~nn.Linear~ and ReLU, you can save the weights as JSON and use the code you already have. PyTorch stores the table the other way round, so swap rows and columns with ~.T~. For bigger ones there's *ONNX*, a file format for nets that many engines and browsers can run.

That's the end of the course. You've written a net from nothing, taught it to read and to play, and you know how to get it into another program. The best next step is a small project of your own. Take a game you've made, find one decision that a character has to take, and write down its inputs and outputs. You've got everything else.`,
  code: [{ t: "A CNN for real letters", where: "Google Colab, with a GPU", c: String.raw`import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"

upright = transforms.Compose([transforms.ToTensor(), lambda x: x.transpose(1, 2)])   # EMNIST lies on its side
train = datasets.EMNIST("data", split="letters", train=True, download=True, transform=upright)
test = datasets.EMNIST("data", split="letters", train=False, download=True, transform=upright)
train_batches = DataLoader(train, batch_size=128, shuffle=True, num_workers=2)
test_batches = DataLoader(test, batch_size=512, num_workers=2)

net = nn.Sequential(
    nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),       # 28 x 28 becomes 14 x 14
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),      # and then 7 x 7
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(128, 26),
).to(device)
opt = torch.optim.Adam(net.parameters(), lr=0.001)

for epoch in range(5):
    net.train()
    for x, y in train_batches:
        x, y = x.to(device), y.to(device) - 1                         # the labels go from 1 to 26
        loss = F.cross_entropy(net(x), y)                             # softmax_loss, with the slopes built in
        opt.zero_grad()
        loss.backward()
        opt.step()

    net.eval()
    right = 0
    with torch.no_grad():
        for x, y in test_batches:
            right += (net(x.to(device)).argmax(dim=1).cpu() == y - 1).sum().item()
    print(f"epoch {epoch + 1}   test letters right: {right / len(test):.1%}")

torch.save(net.state_dict(), "letters.pt")` }],
  traps: ["Call ~opt.zero_grad()~ in every step. PyTorch adds new slopes to the old ones if you don't.", "~F.cross_entropy~ wants the raw scores. If you put softmax in front, the net learns much worse and there's no error.", "~net.train()~ and ~net.eval()~ switch dropout on and off. If you forget ~eval~, the test results are worse than they should be."],
  quiz: [
    { q: "Which part of your own code does ~loss.backward()~ replace?", o: ["~forward~", "~backward~", "~Adam~"], a: 1, w: "It walks back through the whole net and works out every slope." },
    { q: "Why does the code use ~y - 1~?", o: ["To make the loss smaller", "EMNIST counts the letters from 1, and the outputs are counted from 0", "Because of the GPU"], a: 1, w: "Label 1 is A, and A is output 0." }],
  ex: { p: "Write ~from_torch(layers)~. ~layers~ is a list of (table, biases), where each table is a NumPy array as PyTorch stores it, with one row per neuron. Return a dictionary with ~'W'~ and ~'b'~ like the one your JSON code uses: plain lists, with one row per input.",
    starter: String.raw`import numpy as np

def from_torch(layers):
    return {"W": [], "b": []}`,
    hint: "~w.T.tolist()~ swaps rows and columns and turns the array into lists.",
    tests: [["from_torch([(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), np.array([0.0, 1.0, 2.0]))])", "{'W': [[[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]], 'b': [[0.0, 1.0, 2.0]]}"], ["from_torch([])", "{'W': [], 'b': []}"]],
    sol: String.raw`import numpy as np

def from_torch(layers):
    return {"W": [w.T.tolist() for w, _ in layers], "b": [b.tolist() for _, b in layers]}` },
  do: [
    { id: "conv-weights", t: "Count the weights of a CNN", d: "Medium", p: "Write ~conv_count(pictures_in, filters, k)~ for one convolution layer. Each filter has k × k weights for every picture that comes in, plus one bias. For example, 32 filters of 3 × 3 on one picture have 320 numbers.",
      starter: "def conv_count(pictures_in, filters, k):\n    return 0", hint: "Work out the numbers in one filter first, then multiply by ~filters~.",
      tests: [["conv_count(1, 32, 3)", "320"], ["conv_count(32, 64, 3)", "18496"], ["conv_count(3, 1, 1)", "4"]],
      sol: "def conv_count(pictures_in, filters, k):\n    return (pictures_in * k * k + 1) * filters" },
    { id: "plan-a-net", t: "Plan your own net", d: "Easy", p: "Write ~plan(inputs, actions, hidden, layers)~. ~inputs~ and ~actions~ are lists of names. Return the list of sizes for ~Net~, with ~layers~ hidden layers of ~hidden~ neurons each.",
      starter: "def plan(inputs, actions, hidden, layers):\n    return []", hint: "Lists can be joined with ~+~ and repeated with ~*~.",
      tests: [["plan(['distance', 'speed'], ['jump', 'stand still'], 16, 1)", "[2, 16, 2]"], ["plan(['x', 'y', 'health'], ['left', 'right', 'attack', 'wait'], 32, 2)", "[3, 32, 32, 4]"]],
      sol: "def plan(inputs, actions, hidden, layers):\n    return [len(inputs)] + [hidden] * layers + [len(actions)]" },
  ] });
