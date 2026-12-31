lesson({ id: "game-brain", stage: 4, title: "Give a character a brain",
  about: "The loop that every game AI has: look, think, act.", mins: 20,
  body: `A character in a game does the same three things over and over. It looks at the world, decides on an action, and carries it out. Then the game moves on a little, and it starts again. The deciding part can be a few rules, or it can be a net, and the rest of the game doesn't notice the difference.

What the character sees at one moment is called the *state*. Here it's only two numbers, which say how far the flag is to the right and how far it's down. The *actions* are standing still, left, right, up and down. So the brain is a function from 2 numbers to 5 scores, and the highest score wins.

Standing still is an action like any other, and it's easy to forget. If a net can only choose between directions, the character trembles on the spot when it has arrived, because it always has to go somewhere.

In this lesson the brain is made of rules, so you can see the loop without any learning. The player walks along the longer distance first and stops when it's close to the flag. If it stands still there for a moment, it gets a point and a new flag appears. In the next lesson you replace ~rules~ with a net, and ~play~ stays as it is.

~movie~ shows a list of frames as a small film. You can use it in the playground for your own games too.`,
  code: [{ t: "A character that follows rules", pre: "net walk", slow: 1, c: String.raw`def rules(state):
    right, down = state                              # distances to the flag, divided by 10
    if abs(right) < 0.03 and abs(down) < 0.03:
        return 0                                     # stand still
    if abs(right) > abs(down):
        return 2 if right > 0 else 1
    return 4 if down > 0 else 3

def play(brain, steps=600):
    game, frames = Walker(seed=3), []
    for _ in range(steps):
        state = game.inputs()                        # look
        action = brain(state)                        # think
        game.step(action)                            # act
        frames.append(game.frame())
    return game.score, frames

score, frames = play(rules)
print("flags with rules:", score)
print("flags when it only stands still:", play(lambda state: 0)[0])

rng = np.random.default_rng(0)
print("flags with random steps:", play(lambda state: rng.integers(5))[0])
movie(frames)` }],
  traps: ["Give the brain the state from before the step. If you mix up the order, it always reacts to the past.", "Don't hide things from the net that matter. If the character needs to know whether it can jump right now, that has to be an input."],
  quiz: [
    { q: "What does the brain get, and what does it give back?", o: ["The state, and an action", "An action, and a reward", "The score, and the state"], a: 0, w: "It looks at the state and chooses one of the actions." },
    { q: "Your character shakes when it reaches its goal. What's probably missing?", o: ["More hidden neurons", "An action for standing still", "A higher speed"], a: 1, w: "Without it, the best it can do is step back and forth." }],
  ex: { p: "Write ~pick(scores, allowed)~. ~scores~ has one number per action, and ~allowed~ is a list of ~True~ and ~False~ of the same length. Return the position of the highest score among the allowed actions. This way a net never walks into a wall, no matter what it wants.",
    starter: String.raw`def pick(scores, allowed):
    return scores.index(max(scores))`,
    hint: "Collect the positions that are allowed, then use ~max(positions, key=lambda i: scores[i])~.",
    tests: [["pick([1.0, 5.0, 3.0], [True, False, True])", "2"], ["pick([1.0, 5.0, 3.0], [True, True, True])", "1"], ["pick([-1.0, -5.0], [False, True])", "1"]],
    sol: String.raw`def pick(scores, allowed):
    positions = [i for i, ok in enumerate(allowed) if ok]
    return max(positions, key=lambda i: scores[i])` },
  do: [
    { id: "red-light", t: "Red light, green light", d: "Medium", p: "The player may only move while the light is green. Write ~play(brain, lights)~. ~lights~ is a string such as ~'GGRG'~. For each light, call ~brain(light, place)~, which returns 1 to step forward or 0 to stand still. A step on red ends the game at once, and that step doesn't count. Return how many steps the player got.",
      starter: "def play(brain, lights):\n    return 0", hint: "Keep ~place~ in a variable that starts at 0, and return it as soon as there's a step on ~'R'~.",
      tests: [["play(lambda light, place: int(light == 'G'), 'GGRG')", "3"], ["play(lambda light, place: 1, 'GGRG')", "2"], ["play(lambda light, place: 0, 'GGG')", "0"], ["play(lambda light, place: int(place < 2), 'GGGG')", "2"]],
      sol: "def play(brain, lights):\n    place = 0\n    for light in lights:\n        if brain(light, place):\n            if light == 'R':\n                return place\n            place += 1\n    return place" },
    { id: "guard-rules", t: "A guard with rules", d: "Easy", p: "Write ~guard(distance, health)~. If the health is below 0.3, return ~'run away'~. Otherwise return ~'attack'~ for a distance below 2, ~'chase'~ below 8, and ~'stand still'~ for everything else.",
      starter: "def guard(distance, health):\n    return 'stand still'", hint: "Check the health first, then the distances from small to large.",
      tests: [["guard(1, 1.0)", "'attack'"], ["guard(5, 1.0)", "'chase'"], ["guard(20, 1.0)", "'stand still'"], ["guard(1, 0.1)", "'run away'"]],
      sol: "def guard(distance, health):\n    if health < 0.3:\n        return 'run away'\n    if distance < 2:\n        return 'attack'\n    return 'chase' if distance < 8 else 'stand still'" },
  ] });

lesson({ id: "imitate", stage: 4, title: "Learn by watching you",
  about: "You play for a minute, and the net learns to play like you.", mins: 25,
  body: `The easiest way to teach a net to play is to show it. You play the game yourself, and the computer writes down what the state was and what you did, many times per second. Each of these moments is an example with a right answer, so you can train the net exactly as you did with the letters. This is called *imitation learning*.

Press Play and collect about ten flags with the arrow keys or the buttons. Let go when you're on the flag, because the net should also learn when to stand still. Then press Stop and Run. If you don't play, the code uses a recording of the rules from the last lesson instead.

The net has 2 inputs, 32 hidden neurons and 5 outputs, and the loss is ~softmax_loss~. After the training, the net plays alone, and you can watch it. It will copy your habits. If you always walk sideways first and then up, so will the net.

Ten flags aren't many examples, so the code uses each moment four times: as you played it, mirrored left to right, mirrored top to bottom, and both. It also doesn't always take the action with the highest score. You don't let go at exactly the same spot every time, and next to the flag, walking on and standing still can be almost equally likely. A net that always takes the highest score can then stop just before the flag and stay there forever. If it picks by chance instead, using the numbers from softmax, it soon takes the step that was missing.

Imitation has a weak spot. The net only knows situations that you got into. If it makes a small mistake and ends up somewhere you never were, it doesn't know what to do and may drift off further. So make some mistakes on purpose while you record, and show how you get out of them.

It also can't become better than you. For that it has to try things by itself, and that's what the rest of this stage is about.`,
  code: [{ t: "Copy the player", pre: "net loss adam walk moves", widget: "walk", slow: 1, limit: 60, c: String.raw`def rules(state):
    right, down = state
    if abs(right) < 0.03 and abs(down) < 0.03:
        return 0
    if abs(right) > abs(down):
        return 2 if right > 0 else 1
    return 4 if down > 0 else 3

if len(my_moves) < 200:                              # no recording of you: use the rules
    print("Using a recording of the rules. Play above to use your own.")
    game = Walker(seed=1)
    for _ in range(4000):
        state = game.inputs()
        action = rules(state)
        my_moves.append((*state, action))
        game.step(action)

data = np.array(my_moves)
X, y = data[:, :2] * 3, data[:, 2].astype(int)       # times 3, so small distances are easier to see
print(len(X), "moments. How often each action was used:")
for name, n in zip(Walker.ACTIONS, np.bincount(y, minlength=5)):
    print(f"  {name:12} {n}")

X = np.concatenate([X, X * [-1, 1]])                 # everything again, left and right swapped
y = np.concatenate([y, np.array([0, 2, 1, 3, 4])[y]])
X = np.concatenate([X, X * [1, -1]])                 # and again, up and down swapped
y = np.concatenate([y, np.array([0, 1, 2, 4, 3])[y]])

rng = np.random.default_rng(0)
net = Net([2, 32, 5])
opt = Adam(net.params(), lr=0.01)
for step in range(2001):
    pick = rng.integers(0, len(X), 128)
    loss, grad = softmax_loss(net.forward(X[pick]), y[pick])
    opt.step(net.backward(grad))
same = (net.forward(X).argmax(axis=1) == y).mean()
print(f"The net does the same as the player in {same:.0%} of the moments.")

game, frames = Walker(seed=7), []
for _ in range(900):
    chances = softmax(net.forward(game.inputs() * 3))
    game.step(rng.choice(5, p=chances))              # pick by chance, as the player isn't always the same
    frames.append(game.frame())
print("flags the net got alone:", game.score)
movie(frames)` }],
  traps: ["If nearly all moments are the same action, the net may choose it all the time. Leave out some of those moments, or record more of the others.", "Record the state at the moment of the decision, before the character has moved."],
  quiz: [
    { q: "The net plays well at first, then walks into a corner and stays there. Why?", o: ["It learned too slowly", "The recording never showed that corner", "It has too few outputs"], a: 1, w: "It has no example for that situation, so what it does there is a guess." }],
  ex: { p: "Write ~thin_out(moves, action, keep)~. ~moves~ is a list of (state, action). Keep all the moves with other actions, but of those with the given action only keep every ~keep~-th one, starting with the first. The order stays the same.",
    starter: String.raw`def thin_out(moves, action, keep):
    return moves`,
    hint: "Count the moves with that action, and keep one when ~count % keep == 0~.",
    tests: [["thin_out([(1, 'stay'), (2, 'stay'), (3, 'left'), (4, 'stay'), (5, 'stay')], 'stay', 2)", "[(1, 'stay'), (3, 'left'), (4, 'stay')]"], ["thin_out([(1, 'a'), (2, 'a')], 'b', 5)", "[(1, 'a'), (2, 'a')]"], ["thin_out([(1, 'a'), (2, 'a'), (3, 'a')], 'a', 3)", "[(1, 'a')]"]],
    sol: String.raw`def thin_out(moves, action, keep):
    out, count = [], 0
    for state, a in moves:
        if a == action:
            count += 1
            if (count - 1) % keep:
                continue
        out.append((state, a))
    return out` },
  do: [
    { id: "mirror-moves", t: "Twice the data for free", d: "Medium", p: "If the flag is on the left, you'd do the mirrored thing. Write ~mirror(moves)~ for a list of (right, down, action), with the actions 0 stand still, 1 left, 2 right, 3 up, 4 down. Return the original moves followed by the same moves mirrored left to right.",
      starter: "def mirror(moves):\n    return moves", hint: "The first number changes its sign, and the actions 1 and 2 are swapped. A small dictionary ~{1: 2, 2: 1}~ helps.",
      tests: [["mirror([(0.5, 0.1, 2)])", "[(0.5, 0.1, 2), (-0.5, 0.1, 1)]"], ["mirror([(-0.2, 0.3, 4), (0.4, 0.0, 1)])", "[(-0.2, 0.3, 4), (0.4, 0.0, 1), (0.2, 0.3, 4), (-0.4, 0.0, 2)]"]],
      sol: "def mirror(moves):\n    swap = {1: 2, 2: 1}\n    return moves + [(-r, d, swap.get(a, a)) for r, d, a in moves]" },
    { id: "last-moments", t: "Give it a memory", d: "Medium", p: "From one moment you can't see which way a ball is flying. Write ~with_past(states, k)~. ~states~ is a list of lists. For each moment from the k-th on, join the last ~k~ states into one long list, the oldest first.",
      starter: "def with_past(states, k):\n    return states", hint: "For position i, join ~states[i - k + 1 : i + 1]~.",
      tests: [["with_past([[1], [2], [3]], 2)", "[[1, 2], [2, 3]]"], ["with_past([[1, 0], [2, 0]], 1)", "[[1, 0], [2, 0]]"], ["with_past([[1], [2]], 3)", "[]"]],
      sol: "def with_past(states, k):\n    return [sum(states[i - k + 1:i + 1], []) for i in range(k - 1, len(states))]" },
  ] });

lesson({ id: "evolve", stage: 4, title: "Evolution",
  about: "Let 30 random nets play, keep the best, change them a little, and repeat.", mins: 25,
  body: `You don't always have someone who can show the right moves. Often you can only say afterwards how well it went, for example how far the player got. That's enough for a method that works without any slopes.

You start with a group of nets with random weights and let every one of them play. Most do something silly, but a few get a bit further than the others. You keep those and throw the rest away. Then you fill the group up again with copies of the good ones, and change all the weights in each copy by a small random amount. Now you let them play again. This is *evolution*, and each round is a *generation*.

In this game the player runs, and boxes come towards it. Some lie on the ground and have to be jumped over. Others fly, and there the right thing is to stay down and do nothing. The net gets four inputs: how far away the next box is, whether it flies, how high the player is at the moment, and the speed. It has one output, and above 0 means jump.

The best net of each generation goes on without changes, so a good one can't get lost. Each net plays three games, because one game can be luck.

Evolution is easy to add to a game, since you only need the score. It works well for small nets with maybe a few hundred weights. For larger ones, random changes hardly ever hit something useful, and methods with slopes are much faster.`,
  code: [{ t: "Evolve a jumper", pre: "net jump", slow: 1, limit: 120, c: String.raw`rng = np.random.default_rng(0)

def play(net, seed, limit=1500):
    game = Jumper(seed)
    while game.score < limit and game.step(net.forward(game.inputs())[0] > 0):
        pass
    return game.score

def child(parent):
    net = Net(parent.sizes)
    for new, old in zip(net.params(), parent.params()):
        new[...] = old + rng.normal(0, 0.2, old.shape)       # a copy with small changes
    return net

group = [Net([4, 8, 1], seed=i) for i in range(30)]
first = group[0]
best_scores = []
for generation in range(12):
    scores = [np.mean([play(net, 100 * generation + k) for k in range(3)]) for net in group]
    order = np.argsort(scores)[::-1]                         # the best ones first
    best = [group[i] for i in order[:6]]
    best_scores.append(max(scores))
    print(f"generation {generation:2}   best {max(scores):5.0f}   average {np.mean(scores):5.0f}")
    group = best[:2] + [child(best[rng.integers(6)]) for _ in range(28)]

plot(best_scores, labels=["best score"])
for name, net in [("random net", first), ("after evolution", best[0])]:
    game, frames, alive = Jumper(5), [], True
    while alive and len(frames) < 700:
        alive = game.step(net.forward(game.inputs())[0] > 0)
        frames.append(game.frame() + [("text", 0.4, 0.9, name)])
    print(name, "lasted", len(frames), "frames")
    movie(frames)` }],
  traps: ["You get exactly what you score. If you only count how long the player survives, it may find a safe corner and stay there forever.", "If the changes are too large, the children forget what their parents could do. If they're too small, nothing happens for many generations."],
  quiz: [
    { q: "What does evolution need from the game?", o: ["The right action for each moment", "Only a score at the end", "The slope of the score"], a: 1, w: "It compares scores and never asks why one net was better." },
    { q: "Why do the best two nets go on unchanged?", o: ["To save time", "So that a good net can't get lost through a bad change", "They can't be copied"], a: 1, w: "Most random changes make a good net worse." }],
  ex: { pre: "", p: "Write ~next_group(group, scores, keep, change)~. Keep the ~keep~ members with the highest scores, the best one first. Then fill the group up to its old size with ~change(parent)~, taking the parents in turn: the best, the second best and so on, and then the best again.",
    starter: String.raw`def next_group(group, scores, keep, change):
    return group`,
    hint: "Sort the positions with ~sorted(range(len(group)), key=lambda i: -scores[i])~. For the i-th child use ~best[i % keep]~.",
    tests: [["next_group([1, 2, 3, 4], [5, 9, 1, 7], 2, lambda p: p * 10)", "[2, 4, 20, 40]"], ["next_group(['a', 'b', 'c'], [0, 1, 2], 1, lambda p: p + '!')", "['c', 'c!', 'c!']"]],
    sol: String.raw`def next_group(group, scores, keep, change):
    order = sorted(range(len(group)), key=lambda i: -scores[i])
    best = [group[i] for i in order[:keep]]
    return best + [change(best[i % keep]) for i in range(len(group) - keep)]` },
  do: [
    { id: "cross-over", t: "Two parents", d: "Easy", p: "A child can also get its weights from two parents. Write ~cross(a, b, coins)~ for three lists of the same length. Where ~coins~ is 1, take the weight from ~a~, and where it's 0, take it from ~b~.",
      starter: "def cross(a, b, coins):\n    return a", hint: "~zip(a, b, coins)~ goes through all three together.",
      tests: [["cross([1, 2, 3], [7, 8, 9], [1, 0, 1])", "[1, 8, 3]"], ["cross([1], [2], [0])", "[2]"]],
      sol: "def cross(a, b, coins):\n    return [x if c else y for x, y, c in zip(a, b, coins)]" },
    { id: "good-score", t: "Design a score", d: "Medium", p: "A racing AI should drive far without crashing, and not stand around. Write ~score(distance, crashes, seconds_still)~. It's the distance, minus 50 for each crash, minus 2 for each second it stood still, but never less than 0.",
      starter: "def score(distance, crashes, seconds_still):\n    return distance", hint: "~max(0, ...)~ sets the lower limit.",
      tests: [["score(500, 2, 10)", "380"], ["score(20, 1, 0)", "0"], ["score(100, 0, 0)", "100"]],
      sol: "def score(distance, crashes, seconds_still):\n    return max(0, distance - 50 * crashes - 2 * seconds_still)" },
  ] });

lesson({ id: "q-table", stage: 4, title: "Learning from rewards",
  about: "A character finds the way by itself, with nothing but points for reaching the goal.", mins: 30,
  body: `Evolution only looks at the final score. *Reinforcement learning* uses more of what happens during the game. The character does something, gets a *reward*, which can be positive or negative, and learns which actions were good in which state.

The difficulty is that rewards often come late. If the goal is ten steps away, the first nine steps bring nothing, although they were right. *Q-learning* solves this by asking how much reward you can expect in total if you do this action here and play well afterwards. That number is called the *Q-value*, and there's one for each state and action.

They all start at 0. After each step you correct the one you've just used. The better estimate is the reward you got plus the best Q-value of the state you landed in. That second part is multiplied by a number a little below 1, so rewards that are further away count a bit less. Then you move the old value a part of the way towards the new estimate.

This way, the value of the goal spreads backwards. First the step right before the goal becomes valuable, then the one before it, and after some rounds there's a trail that leads to the goal from everywhere.

The character also has to try things out, or it would never find the goal in the first place. So at the beginning it often takes a random step, and later more and more the best one it knows. This is the balance between *exploring* and using what you've learned.`,
  code: [{ t: "Find the way past the lava", slow: 1, c: String.raw`import random
random.seed(3)

FIELD = ["S...#",                          # S start, G goal, # wall, x lava
         ".#...",
         ".#.x.",
         "...x.",
         ".x..G"]
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right

def step(place, action):
    r, c = place[0] + MOVES[action][0], place[1] + MOVES[action][1]
    if not (0 <= r < 5 and 0 <= c < 5) or FIELD[r][c] == "#":
        return place, -0.05, False          # bumped into something
    if FIELD[r][c] == "x":
        return (r, c), -1.0, True
    if FIELD[r][c] == "G":
        return (r, c), 1.0, True
    return (r, c), -0.02, False             # every step costs a little

Q = {(r, c): [0.0] * 4 for r in range(5) for c in range(5)}
won = 0
for game in range(1, 601):
    place, done, explore = (0, 0), False, max(0.05, 1 - game / 300)
    for _ in range(50):
        q = Q[place]
        action = random.randrange(4) if random.random() < explore else q.index(max(q))
        new, reward, done = step(place, action)
        better = reward + (0 if done else 0.95 * max(Q[new]))
        q[action] += 0.3 * (better - q[action])
        place = new
        if done:
            won += reward > 0
            break
    if game % 100 == 0:
        print(f"games {game - 99:3} to {game}: reached the goal {won} times")
        won = 0

place, frames, path, done = (0, 0), [], ["S"], False
while not done and len(path) < 20:
    action = Q[place].index(max(Q[place]))
    path.append("up down left right".split()[action])
    place, _, done = step(place, action)
print(" ".join(path[1:]))
pictures([[[max(Q[(r, c)]) for c in range(5)] for r in range(5)]], labels=["the best Q-value of each field"])` }],
  traps: ["Without a small cost per step, wandering around is as good as walking straight to the goal.", "If a game ends, there's nothing to come afterwards. Forgetting this and adding the next Q-value anyway is the most common mistake here."],
  quiz: [
    { q: "A step gives a reward of 0, and the best Q-value in the new state is 0.8. The factor is 0.9. What's the new estimate?", o: ["0.72", "0.8", "0"], a: 0, w: "0 + 0.9 × 0.8 is 0.72." },
    { q: "What happens if the character never explores?", o: ["It learns faster", "It repeats the first thing that worked and may miss something better", "Nothing changes"], a: 1, w: "It never finds out what the other actions would have brought." }],
  ex: { p: "Write ~update(q, action, reward, q_next, done, rate, factor)~. ~q~ and ~q_next~ are lists with the Q-values of the old and the new state. The better estimate is the reward, plus ~factor~ times the highest value in ~q_next~ unless the game is ~done~. Return a new list where the value of the action has moved towards the estimate by the share ~rate~.",
    starter: String.raw`def update(q, action, reward, q_next, done, rate, factor):
    return q`,
    hint: "Copy the list with ~q[:]~. Then ~new[action] += rate * (better - q[action])~.",
    tests: [["update([0.0, 0.0], 1, 1.0, [5.0, 5.0], True, 0.5, 0.9)", "[0.0, 0.5]"], ["update([1.0, 0.0], 0, 0.0, [2.0, 3.0], False, 1.0, 0.9)", "[2.7, 0.0]"], ["update([1.0, 2.0], 0, -1.0, [0.0, 0.0], False, 0.1, 0.9)", "[0.8, 2.0]"]],
    sol: String.raw`def update(q, action, reward, q_next, done, rate, factor):
    better = reward + (0 if done else factor * max(q_next))
    new = q[:]
    new[action] += rate * (better - q[action])
    return new` },
  do: [
    { id: "total-reward", t: "Rewards that come later", d: "Medium", p: "Write ~returns(rewards, factor)~. For each step, return the reward of that step, plus ~factor~ times the next one, plus ~factor~² times the one after that, and so on until the end.",
      starter: "def returns(rewards, factor):\n    return rewards", hint: "Go backwards. The total at a step is its reward plus ~factor~ times the total of the step after it.",
      tests: [["returns([0, 0, 1], 0.5)", "[0.25, 0.5, 1.0]"], ["returns([1, 1, 1], 1.0)", "[3.0, 2.0, 1.0]"], ["returns([], 0.9)", "[]"]],
      sol: "def returns(rewards, factor):\n    out, total = [], 0.0\n    for r in reversed(rewards):\n        total = r + factor * total\n        out.append(total)\n    return out[::-1]" },
    { id: "explore-less", t: "Explore less over time", d: "Easy", p: "Write ~explore(game, games, least)~. It returns the chance for a random step. It starts at 1.0 for game 0, falls evenly and reaches 0 after half of all games, but it never goes below ~least~.",
      starter: "def explore(game, games, least):\n    return 1.0", hint: "Without the limit, it's ~1 - game / (games / 2)~.",
      tests: [["explore(0, 100, 0.05)", "1.0"], ["explore(25, 100, 0.05)", "0.5"], ["explore(80, 100, 0.05)", "0.05"]],
      sol: "def explore(game, games, least):\n    return max(least, 1 - game / (games / 2))" },
  ] });

lesson({ id: "deep-q", stage: 4, title: "A net instead of a table",
  about: "Q-learning for games with too many states to list them all.", mins: 35,
  body: `The last game had 25 fields, so a table was enough. In most games you can't list every state, because positions and speeds can be anything. The solution is to let a net estimate the Q-values. The state goes in, and there's one output for each action. This is a *deep Q-network*, or DQN, and in 2013 it became famous for learning Atari games from the pixels on the screen.

The game here is about catching. A ball falls down, and the paddle at the bottom can go left, stand still or go right. A catch gives 1, a miss gives -1, and moving costs a tiny bit, so the net learns to stand still when it's already in the right place.

The training is close to what you know. For the action that was used, the right answer is the reward plus the best Q-value of the next state. The other two outputs have no right answer, so their slope is 0.

Two additions keep it stable. The first is a memory. The net stores the moments it went through and trains on random ones from it, since moments that follow each other are too similar. The second is a copy of the net that only gets updated every 500 steps, and the right answers are worked out with this copy. Without it, the net would chase its own changing guesses.

At the start it catches about as often as you would by moving at random. Watch how the share goes up when it explores less.`,
  code: [{ t: "Learn to catch", pre: "net adam catch", slow: 1, limit: 120, c: String.raw`rng = np.random.default_rng(0)
game = Catch(rng)
net, copy = Net([3, 48, 3]), Net([3, 48, 3])
opt = Adam(net.params(), lr=0.003)
memory, caught = [], []

state = game.reset()
for step in range(1, 12001):
    explore = max(0.05, 1 - step / 6000)
    action = int(rng.integers(3)) if rng.random() < explore else int(net.forward(state).argmax())
    new, reward, done = game.step(action)
    memory.append((state, action, reward, new, done))
    state = new
    if done:
        caught.append(reward > 0)
        state = game.reset()

    if step % 500 == 1:                              # bring the copy up to date
        for old, now in zip(copy.params(), net.params()):
            old[...] = now

    if step > 200 and step % 4 == 0:
        pick = rng.integers(max(0, len(memory) - 5000), len(memory), 64)
        S, A, R, S2, D = map(np.array, zip(*[memory[i] for i in pick]))
        better = R + 0.95 * copy.forward(S2).max(axis=1) * (1 - D)
        q, rows = net.forward(S), np.arange(64)
        grad = np.zeros_like(q)
        grad[rows, A] = np.clip(q[rows, A] - better, -1, 1) / 64     # only for the action it took
        opt.step(net.backward(grad))

    if step % 2000 == 0:
        print(f"step {step:5}   caught {np.mean(caught[-200:]):.0%} of the last 200 balls")

frames, hits = [], 0
for _ in range(20):                                  # now without random steps
    state, done = game.reset(), False
    while not done:
        frames += [game.frame()] * 4
        state, reward, done = game.step(int(net.forward(state).argmax()))
    frames += [game.frame()] * 10
    hits += reward > 0
print("without random steps:", hits, "of 20")
movie(frames)` }],
  traps: ["DQN is moody. The same code can work with one random seed and fail with another, so try three or four before you give up on your settings.", "Keep the rewards small, between about -1 and 1. A reward of 1,000 makes the slopes explode."],
  quiz: [
    { q: "Why does the net train on random moments from a memory?", o: ["Moments that follow each other are too similar", "It saves memory", "The game runs faster"], a: 0, w: "A batch with 64 nearly equal moments teaches it little and makes it forget the others." }],
  ex: { p: "Write ~targets(rewards, next_best, done, factor)~ for three NumPy arrays of the same length. Return the reward plus ~factor~ times ~next_best~, but only the reward where ~done~ is 1.",
    starter: String.raw`import numpy as np

def targets(rewards, next_best, done, factor):
    return rewards`,
    hint: "~(1 - done)~ is 0 for finished games, so multiply the second part by it.",
    tests: [["targets(np.array([1.0, 0.0]), np.array([5.0, 2.0]), np.array([1, 0]), 0.9)", "[1.0, 1.8]"], ["targets(np.array([-1.0]), np.array([1.0]), np.array([0]), 0.5)", "[-0.5]"]],
    sol: String.raw`import numpy as np

def targets(rewards, next_best, done, factor):
    return rewards + factor * next_best * (1 - done)` },
  do: [
    { id: "ring-memory", t: "A memory with a limit", d: "Medium", p: "Write a class ~Memory(limit)~ with ~add(moment)~ and an attribute ~items~. When it's full, a new moment replaces the oldest one. The replacement goes into the place of the old one, so ~items~ isn't always in order.",
      starter: "class Memory:\n    def __init__(self, limit):\n        self.items = []\n\n    def add(self, moment):\n        self.items.append(moment)", hint: "Keep a position that goes up by 1 each time, and use ~position % limit~ once the list is full.",
      setup: "\ndef fill(limit, moments):\n    m = Memory(limit)\n    for x in moments:\n        m.add(x)\n    return m.items\n",
      tests: [["fill(3, [1, 2])", "[1, 2]"], ["fill(3, [1, 2, 3, 4])", "[4, 2, 3]"], ["fill(2, [1, 2, 3, 4, 5])", "[5, 4]"]],
      sol: "class Memory:\n    def __init__(self, limit):\n        self.items, self.limit, self.at = [], limit, 0\n\n    def add(self, moment):\n        if len(self.items) < self.limit:\n            self.items.append(moment)\n        else:\n            self.items[self.at % self.limit] = moment\n        self.at += 1" },
    { id: "slow-copy", t: "Move the copy slowly", d: "Easy", p: "Instead of copying the net from time to time, you can move the copy a little towards it in every step. Write ~follow(copy, net, share)~ for two lists of numbers. Return the copy, moved by ~share~ of the difference.",
      starter: "def follow(copy, net, share):\n    return net", hint: "For each pair it's ~c + share * (n - c)~.",
      tests: [["follow([0.0, 10.0], [1.0, 0.0], 0.1)", "[0.1, 9.0]"], ["follow([2.0], [4.0], 1.0)", "[4.0]"]],
      sol: "def follow(copy, net, share):\n    return [c + share * (n - c) for c, n in zip(copy, net)]" },
  ] });

lesson({ id: "balance", stage: 4, title: "Keep your balance",
  about: "Policy gradients: do more of what went well and less of what didn't.", mins: 30,
  body: `The last method learned how good each action is and then took the best one. You can also skip that step and train the net to choose directly. Its outputs become chances with softmax, and the character picks an action at random according to them. This is called a *policy*, and the method is a *policy gradient*.

The task is to keep a pole upright on a cart. In each moment the net can push left, do nothing or push right. It sees the position and the speed of the cart, and the angle of the pole and how fast it's turning. If the pole tips too far, or the cart leaves the field, the game is over.

You let 24 carts play at once and write down every state and action. Afterwards you work out for each moment how long the pole stayed up from then on, where moments further away count a little less. If that's more than average, the action was probably good, and you make it more likely. If it's less, you make it less likely.

In code it's the letter training with a small change. You pretend that the action it took was the right answer, use the slope from softmax, and multiply it by how much better than average it went. A negative number turns the slope around.

At first the poles fall after about 25 frames, which is half a second. After 60 rounds nearly all of them stay up for the full 200 frames. Balancing things, keeping a distance or holding a car on the road all work in the same way.`,
  code: [{ t: "Learn to balance", pre: "net loss adam pole", slow: 1, limit: 120, c: String.raw`rng = np.random.default_rng(5)
net = Net([4, 16, 3], seed=5)
net.W[-1] *= 0.1                                     # start with nearly equal chances
opt = Adam(net.params(), lr=0.02)
history = []

for turn in range(1, 61):
    game, up = Poles(24, seed=turn), np.ones(24, bool)
    states, actions, alive = [], [], []
    for _ in range(200):
        state = game.inputs()
        chances = softmax(net.forward(state))
        action = (chances.cumsum(axis=1) > rng.random((24, 1))).argmax(axis=1)   # pick by chance
        states.append(state)
        actions.append(action)
        alive.append(up.copy())
        up &= game.step(action)
        if not up.any():
            break

    alive = np.array(alive, float)
    total, later = np.zeros_like(alive), 0
    for i in reversed(range(len(alive))):            # how long it stayed up from here on
        later = alive[i] * (1 + 0.98 * later)
        total[i] = later

    used = alive > 0                                 # leave out carts that had already lost
    S, A, T = np.array(states)[used], np.array(actions)[used], total[used]
    better = (T - T.mean()) / (T.std() + 1e-8)       # above or below average
    slope = softmax(net.forward(S))
    slope[np.arange(len(A)), A] -= 1                 # as if the action had been right
    opt.step(net.backward(slope * better[:, None] / len(A)))

    history.append(alive.sum(axis=0).mean())
    if turn in (1, 10, 20, 40, 60):
        print(f"round {turn:2}   the poles stay up for {history[-1]:.0f} frames")

plot(history, labels=["frames"])
game, frames, up = Poles(1, seed=99), [], True
while up and len(frames) < 500:
    up = bool(game.step(net.forward(game.inputs()).argmax(axis=1))[0])
    frames.append(game.frame())
print("one more try, always with the best action:", len(frames), "frames")
movie(frames, fps=50)` }],
  traps: ["Compare with the average. If every reward is positive and you don't subtract it, bad actions get more likely too, only a bit slower.", "Choose by chance while you train. If you always take the best action, the net never finds out if another one would have been better."],
  quiz: [
    { q: "An action went much worse than average. What does the training do?", o: ["It makes the action less likely", "It leaves everything as it is", "It ends the game"], a: 0, w: "The number is negative, so the slope is turned around." },
    { q: "What do the outputs of a policy mean?", o: ["The expected reward", "The chance to choose each action", "The next state"], a: 1, w: "They're turned into chances with softmax, and one action is drawn from them." }],
  ex: { p: "Write ~choose(chances, r)~. ~chances~ is a list that adds up to 1, and ~r~ is a random number from 0 up to 1. Add up the chances from the left and return the first position where the sum is above ~r~.",
    starter: String.raw`def choose(chances, r):
    return 0`,
    hint: "Keep a running total and use ~enumerate~. Return the last position at the end, in case of rounding.",
    tests: [["choose([0.2, 0.5, 0.3], 0.1)", "0"], ["choose([0.2, 0.5, 0.3], 0.2)", "1"], ["choose([0.2, 0.5, 0.3], 0.95)", "2"], ["choose([0.0, 1.0], 0.0)", "1"]],
    sol: String.raw`def choose(chances, r):
    total = 0
    for i, p in enumerate(chances):
        total += p
        if total > r:
            return i
    return len(chances) - 1` },
  do: [
    { id: "better-than-average", t: "Better than average", d: "Easy", p: "Write ~advantage(totals)~ for a NumPy array. Subtract the average and divide by the standard deviation. If all values are the same, return zeros.",
      starter: "import numpy as np\n\ndef advantage(totals):\n    return totals", hint: "Check if ~totals.std()~ is 0 before you divide.",
      tests: [["advantage(np.array([1.0, 3.0]))", "[-1.0, 1.0]"], ["advantage(np.array([4.0, 4.0]))", "[0.0, 0.0]"]],
      sol: "import numpy as np\n\ndef advantage(totals):\n    d = totals - totals.mean()\n    return d / totals.std() if totals.std() > 0 else d" },
    { id: "policy-slope", t: "The slope for one action", d: "Medium", p: "Write ~policy_slope(chances, action, better)~ for a list of chances. The slope for each score is its chance, minus 1 for the action that was taken, all multiplied by ~better~.",
      starter: "def policy_slope(chances, action, better):\n    return chances", hint: "~(i == action)~ counts as 1 or 0.",
      tests: [["policy_slope([0.5, 0.5], 0, 1.0)", "[-0.5, 0.5]"], ["policy_slope([0.2, 0.8], 1, -2.0)", "[-0.4, 0.4]"]],
      sol: "def policy_slope(chances, action, better):\n    return [(p - (i == action)) * better for i, p in enumerate(chances)]" },
  ] });

lesson({ id: "in-your-game", stage: 4, title: "Put it into your game",
  about: "Thinking less often, reacting like a person, and setting the difficulty.", mins: 25,
  body: `A trained net is only one part of a good opponent. What's left is mostly about how the game uses it.

First, choose how to train. If you can play well yourself, record yourself. If you only have a score, use evolution or rewards. For evolution and rewards the net has to play thousands of games, so write a simple copy of your game in Python, with the same rules and without graphics, and train there. Then save the net and load it in the real game, as in the lesson "Save your net". If a copy is too much work, you can evolve inside the game itself with many characters at once.

Second, don't ask the net in every frame. Ten decisions per second are enough for most characters, and the last action simply goes on in between. That saves time, and the movement looks calmer.

Third, a net reacts at once and never gets tired, which feels unfair to play against. Give it the state from a moment ago, and it reacts more like a person. To make it easier to beat, let it take a random action from time to time. Then you have a setting for the difficulty without training a new net. Don't overdo the delay, though. If you set it to 6 in the code below, the walker runs past the flag every time, because it stops too late. For a long delay, the net has to be trained with that delay as well.

And keep some rules. Whether a character may shoot through a wall or leave the map is for an ~if~ to decide. The net picks among the things that are allowed.

The code trains a walker quickly and then plays with different settings. The last part is a script for a character in Roblox that comes to you and stands still when it's close.`,
  code: [
    { t: "The same net at three levels", pre: "net loss adam walk", slow: 1, limit: 60, c: String.raw`rng = np.random.default_rng(0)

def rules(state):                                    # the teacher from the last lessons
    right, down = state
    if abs(right) < 0.03 and abs(down) < 0.03:
        return 0
    if abs(right) > abs(down):
        return 2 if right > 0 else 1
    return 4 if down > 0 else 3

X = rng.uniform(-1.8, 1.8, (6000, 2)) * rng.random((6000, 1)) ** 2     # many states close to the flag
y = np.array([rules(s) for s in X])
net = Net([2, 32, 5])
opt = Adam(net.params(), lr=0.01)
for _ in range(2000):
    pick = rng.integers(0, 6000, 128)
    loss, grad = softmax_loss(net.forward(3 * X[pick]), y[pick])
    opt.step(net.backward(grad))

def play(every, delay, mistakes, steps=1500):
    game, seen, action, frames = Walker(seed=2), [], 0, []
    for frame in range(steps):
        seen.append(game.inputs())
        if frame % every == 0:                       # think only now and then
            old = seen[max(0, frame - delay)]        # what it saw a moment ago
            action = int(net.forward(3 * old).argmax())
            if rng.random() < mistakes:
                action = int(rng.integers(5))
        game.step(action)
        frames.append(game.frame())
    return game.score, frames

for name, settings in [("perfect", (1, 0, 0)), ("like a person", (2, 1, 0.05)), ("easy to beat", (2, 1, 0.4))]:
    score, frames = play(*settings)
    print(f"{name:14} {score} flags")
movie(frames)` },
    { t: "A Roblox character that follows you", where: "Roblox Studio, in a Script inside the character", python: false, c: String.raw`local Players = game:GetService("Players")
local Net = require(game.ServerScriptService.Net)                     -- from the lesson "Run it in any language"
local brain = Net.load(require(game.ServerScriptService.BrainText))   -- a ModuleScript that returns your JSON text

local character = script.Parent
local humanoid = character:WaitForChild("Humanoid")
local root = character:WaitForChild("HumanoidRootPart")

-- in the same order as in Python: stand still, left, right, up, down
local MOVES = { Vector3.zero, Vector3.new(-1, 0, 0), Vector3.new(1, 0, 0), Vector3.new(0, 0, -1), Vector3.new(0, 0, 1) }

while humanoid.Health > 0 do
	local nearest, distance = nil, 60
	for _, player in Players:GetPlayers() do
		local target = player.Character and player.Character:FindFirstChild("HumanoidRootPart")
		if target and (target.Position - root.Position).Magnitude < distance then
			nearest, distance = target, (target.Position - root.Position).Magnitude
		end
	end

	local action = 1                                              -- stand still if nobody is near
	if nearest and distance > 6 then                              -- a rule: don't run into the player
		local d = (nearest.Position - root.Position) / 40           -- scaled for the net
		action = Net.best(Net.run(brain, { 3 * d.X, 3 * d.Z }))
	end
	humanoid:Move(MOVES[action])
	task.wait(0.1)                                                -- ten decisions per second
end` },
  ],
  traps: ["In an online game, run the brain on the server. If it runs on a player's computer, that player can change it.", "Your Python copy and the real game are never quite the same. If a net works in one and not in the other, compare the inputs of both, number by number.", "Test against real players early. A net that beats your copy of the game can still be boring to play against."],
  quiz: [
    { q: "How do you make an opponent easier without training again?", o: ["Give it fewer inputs", "Add a delay and some random actions", "Delete some weights"], a: 1, w: "Both make it act more like a tired person, and you can set how much." },
    { q: "Where should most of the training happen?", o: ["In a simple, fast copy of the game", "On the phones of the players", "In the main menu"], a: 0, w: "Without graphics you can play thousands of games in a minute." }],
  ex: { p: "Write a class ~Delayed(brain, wait)~ with a method ~act(state)~. Each call remembers the new state and returns ~brain(...)~ for the state from ~wait~ calls ago. As long as there aren't enough states yet, use the oldest one.",
    starter: String.raw`class Delayed:
    def __init__(self, brain, wait):
        self.brain = brain

    def act(self, state):
        return self.brain(state)`,
    hint: "Keep a list of states. The one you need is at position ~max(0, len(self.seen) - 1 - self.wait)~.",
    setup: "\ndef run(wait, states):\n    d = Delayed(lambda s: s * 10, wait)\n    return [d.act(s) for s in states]\n",
    tests: [["run(0, [1, 2, 3])", "[10, 20, 30]"], ["run(2, [1, 2, 3, 4, 5])", "[10, 10, 10, 20, 30]"], ["run(1, [1, 2, 3])", "[10, 10, 20]"]],
    sol: String.raw`class Delayed:
    def __init__(self, brain, wait):
        self.brain, self.wait, self.seen = brain, wait, []

    def act(self, state):
        self.seen.append(state)
        return self.brain(self.seen[max(0, len(self.seen) - 1 - self.wait)])` },
  do: [
    { id: "hold-action", t: "Think only now and then", d: "Easy", p: "Write ~actions(brain, states, every)~. Ask ~brain(state)~ only for the states at the positions 0, ~every~, 2 × ~every~ and so on, and repeat the last answer in between. Return one action per state.",
      starter: "def actions(brain, states, every):\n    return [brain(s) for s in states]", hint: "Ask when ~i % every == 0~, and keep the answer in a variable.",
      setup: "\ncalls = []\ndef spy(s):\n    calls.append(s)\n    return s * 2\n",
      tests: [["actions(spy, [1, 2, 3, 4, 5], 2)", "[2, 2, 6, 6, 10]"], ["calls", "[1, 3, 5]"]],
      sol: "def actions(brain, states, every):\n    out, action = [], None\n    for i, s in enumerate(states):\n        if i % every == 0:\n            action = brain(s)\n        out.append(action)\n    return out" },
    { id: "auto-level", t: "Difficulty that adapts", d: "Medium", p: "Write ~adjust(mistakes, results)~. ~results~ is a list of ~True~ (the player won) and ~False~. If the player won more than 60% of the games, lower ~mistakes~ by 0.05, and if it was less than 40%, raise it by 0.05. The result always stays between 0 and 0.5.",
      starter: "def adjust(mistakes, results):\n    return mistakes", hint: "~sum(results) / len(results)~ is the share of wins.",
      tests: [["adjust(0.2, [True, True, True, False])", "0.15"], ["adjust(0.2, [False, False, True])", "0.25"], ["adjust(0.2, [True, False])", "0.2"], ["adjust(0.02, [True])", "0.0"], ["adjust(0.5, [False])", "0.5"]],
      sol: "def adjust(mistakes, results):\n    share = sum(results) / len(results)\n    if share > 0.6:\n        mistakes -= 0.05\n    elif share < 0.4:\n        mistakes += 0.05\n    return float(max(0, min(0.5, mistakes)))" },
  ] });
