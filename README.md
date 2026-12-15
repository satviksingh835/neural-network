# hm

A neural network written from scratch in C++17 — a hand-rolled `Matrix`, no
linear algebra or machine learning libraries. It reads a handwritten number off
a photograph and prints it.

```text
$ ./bin/main read page.png

5890

  digit   position        size          confidence
  5       x=22,y=34       55x66         1.00
  8       x=103,y=41      46x63         1.00
  9       x=175,y=40      34x64         0.92
  0       x=272,y=45      58x49         1.00
```

## Quick start

```sh
bash SETUP_ONCE.sh     # once: checks for, and if it can installs, the optional GLFW
make exe               # builds ./bin/main
./bin/main             # prints the list of commands
```

Then read a number:

```sh
./bin/main read photo.jpg          # print the number written in the photo
./bin/main read photo.jpg --art    # also draw each digit as the network saw it
./bin/main selftest                # quick end-to-end check, about two seconds
```

A trained model, `digits.model`, is committed, so `read` works straight after
`make exe`. Nothing needs downloading.

### Requirements

- A C++17 compiler and `make`. The Makefile uses `clang++`.
- **Nothing else for `./bin/main`.** It links only the standard library; the
  image decoder (stb) is vendored under [external/](external/).
- GLFW is optional, and only needed for `make plot` and `make digits`, which draw
  a training-loss window. `SETUP_ONCE.sh` installs it with `apt` or `brew` where
  it can, and carries on if it cannot.

## All commands

| Command | What it does | Needs a dataset |
| --- | --- | --- |
| `./bin/main read <image> [--art]` | read the number in a JPEG or PNG photo | no |
| `./bin/main selftest` | train briefly on a few images, check the loss falls and a saved model reloads identically | `archive/` |
| `./bin/main sheet <out.png> [number] [seed]` | build a test page of dataset digits; the same seed gives the same page | `archive/` |
| `./bin/main show <image>` | print one image as the 28x28 field the network receives | no |
| `./bin/main show <label> <count>` | the same, for `count` dataset images of one digit | `archive/` |
| `./bin/main check [per_class]` | report what preprocessing had to clean out of the dataset | `archive/` |
| `./bin/main dump <image> <directory>` | write each digit found in a photo out as a 28x28 PNG | no |
| `./bin/main train [per_class] [epochs] [learning_rate] [batch_size]` | train on `archive/` alone and write `digits.model` | `archive/` |
| `./bin/main train-combined [dida_per_class] [epochs] [learning_rate] [batch_size]` | train on all three datasets, validate on unseen writers; this is how the committed model was made | all three |

Both `train` commands keep the model they replace as `digits.model.previous`.

### Other make targets

```sh
make run-bench   # ./bench: 15 correctness checks, a gradient check, and timings
make plot        # ./main: the XNOR demo, with a loss-plot window (needs GLFW)
make digits      # ./digits: the same as bin/main, plus the loss plot after training (needs GLFW)
make clean
```

### Datasets

None are in the repository; they are hundreds of megabytes, and gitignored.
Only training and the dataset commands above need them.

| Directory | Source | Layout |
| --- | --- | --- |
| `archive/` | handwritten digits, 21,555 images | `archive/<digit>/*.jpg` |
| `cvl-single-digits/` | CVL single digits | label is the filename prefix, `4-0050-04-03.png` |
| `archive 2/250000/250000_Final/` | DIDA, 250,000 digits | `<digit>/*.jpg` |

`train-combined` validates on `cvl-single-digits/valid`, which its readme states
is written by different people from its training split.

## Getting a good read

From testing on real photographs:

- **Blank, unlined paper.** Digits that touch a printed line are welded to it,
  and to every other digit on that line.
- **A thick dark marker**, not pencil. Pencil breaks up where the lead skips the
  grain of the paper, and one digit arrives in pieces.
- **A clear gap between digits.** Touching digits form one blob and are read as
  one digit.
- **Large digits that fill the frame**, square on, evenly lit.

`--art` is the quickest way to see why a read went wrong: it shows exactly what
each digit looked like by the time it reached the network.

## How well it works

Measured on the committed model:

| Test | Result |
| --- | --- |
| CVL single digits, writers never trained on | 85.6% |
| CVL digit strings, digits read correctly | 75.6% |
| CVL digit strings, whole number exactly right | 21.6% |
| generated test pages, whole number exactly right | 80.0% |
| ORAND bank cheques, digits read correctly | 63.7% |

Whole numbers fall away quickly even when each digit is reliable: a six-digit
number needs six correct reads in a row.

The limit is **segmentation**, cutting the page into separate digits, not
recognising them. Only about half of CVL's strings are cut into the right number
of pieces, and a whole number can't be read right if it was cut wrong. A
benchmark CNN that read 98% of single digits correctly still only read 12.5% of
the same strings exactly. The known failures are digits that touch, and digits
drawn in two strokes that don't (a `4` written as a hook and a separate line).

## How it reads a page

1. **Load** the image, laying any transparency over white, and invert it so ink
   is the high value ([Image.cpp](Image.cpp)).
2. **Threshold** each pixel against the average of its own neighbourhood, so an
   unevenly lit photo still separates ink from paper ([Segment.hpp](Segment.hpp)).
3. **Find the strokes** by flood fill, after closing hairline breaks in them.
   Specks, and anything spanning the whole frame (the edge of a desk, a shadow),
   are set aside.
4. **Keep the richest line of writing**, judged by how many like-sized pieces it
   holds. This is what stops a notebook's spiral binding being read as digits.
5. **Group strokes into digits.** A digit isn't always one connected run of ink
   (the bar of a 7, the lid of a 5), so pieces sharing a column or standing flush
   are joined; a piece far wider than the page's typical digit is cut at its
   thinnest column. Where width alone can't decide, the classifier does: a cut or
   join is kept only if the result reads more confidently.
6. **Normalise** each digit: crop to the ink, shear it upright, scale into a
   20-pixel box keeping the aspect ratio, centre it by centre of mass in a 28x28
   field, and bring the strokes to a common thickness.
7. **Classify** each 784-pixel field several times, shifted and turned slightly,
   and average the answers.

## The dataset needs cleaning

Two things in `archive/` are handled during loading, and both would hurt
accuracy otherwise:

- **A black bar** runs down one edge of about one image in six, left over from
  how the sheets were cut. It isn't spread evenly (a third of the zeros carry one,
  against one in fifteen of the ones), so a network could learn the bar instead
  of the digit.
- **Specks** of dust and stray pen dots appear in over half the images, and a
  single stray pixel drags the crop out to meet it.

`./bin/main check` reports both over a sample.

## The XNOR demo

`make plot` builds and runs `./main`, which trains a 2-4-1 network on the XNOR
truth table and then opens a plot of the loss.

```text
Initial mean squared loss 0.358959
0, 0 -> 1
0, 1 -> 8.32667e-17
1, 0 -> 1.80411e-16
1, 1 -> 1
Final mean squared loss 9.87039e-33
```

## How the network works

**Forward** — `z = Wx + b`, `a = activation(z)`, layer by layer. Every
intermediate is kept in a `ForwardResult` for the backward pass to reuse.

**Backward** — the loss is the squared error, so the output delta is
`2(ŷ − y)` scaled by the activation's derivative, propagated back through `Wᵀ`:

```text
δ_last = 2(ŷ − y) ⊙ activation'(z_last)
δ_i    = (W_{i+1}ᵀ δ_{i+1}) ⊙ activation'(z_i)
∇W_i   = δ_i xᵀ        ∇b_i = δ_i
```

**Training** ([Network.hpp](Network.hpp)) uses mini-batch stochastic gradient
descent with momentum. Each training image is also shown shifted, turned and
scaled slightly, which teaches the network that a digit is a shape rather than a
position. Training stops once accuracy on writers it has never seen stops
improving, and keeps the best epoch rather than the last.

## Files

| File | Purpose |
| --- | --- |
| [Matrix.hpp](Matrix.hpp) | matrix that owns its buffer: operators, transpose, LU, inverse, rref |
| [Activation.hpp](Activation.hpp) | ReLU, LeakyReLU, Sigmoid, Identity, each with its derivative |
| [Layer.hpp](Layer.hpp) | weights, biases and an activation |
| [Network.hpp](Network.hpp) | forward, backward, both optimisers, saving and loading |
| [Image.hpp](Image.hpp), [Image.cpp](Image.cpp) | loading, cropping, deslanting, normalising, ASCII rendering |
| [Segment.hpp](Segment.hpp) | thresholding, flood fill, grouping strokes into digits |
| [Dataset.hpp](Dataset.hpp) | reading the datasets, one-hot targets, augmentation |
| [Tally.hpp](Tally.hpp) | `median` and `Tally`, a counting template over `std::map` |
| [digits.cpp](digits.cpp) | the commands; builds `./bin/main` |
| [main.cpp](main.cpp) | the XNOR demo |
| [LossPlot.hpp](LossPlot.hpp), [LossPlot.cpp](LossPlot.cpp), [LossPlotUI.cpp](LossPlotUI.cpp) | the loss plot (GLFW, OpenGL, ImPlot) |
| [bench.cpp](bench.cpp) | correctness checks, gradient check, timings |
| [stb_image_impl.cpp](stb_image_impl.cpp) | the one file that compiles the vendored image decoder |
| [SETUP_ONCE.sh](SETUP_ONCE.sh) | installs the optional GLFW |
| `digits.model` | the trained network, in plain text |

## Checks

`make run-bench` runs fifteen of them. Thirteen check properties of the matrix
code (that `A·A⁻¹` is the identity, that `P·A = L·U`, that transposing twice is
a no-op), and two compare the gradients the backward pass reports against the
slope of the loss measured by finite difference. They agree to 1e-8.

That gradient check is the one worth having. A wrong gradient still trains, just
towards nothing in particular, and nothing else here would notice.
