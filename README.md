# hm

A neural network written from scratch in C++17 — a hand-rolled `Matrix`, no
linear algebra or machine learning libraries. It trains on two things: the XNOR
truth table, and 21,555 images of handwritten digits, which it then reads off a
page of handwriting and prints as a number.

```
./digits read page.png
4071
```

## Build

Needs a C++17 compiler and GLFW, which the loss plot draws through.

```sh
brew install glfw            # macOS
sudo apt install libglfw3-dev # Debian/Ubuntu
```

Then:

```sh
make           # the XNOR demo -> ./main
make digits    # the digit recogniser -> ./digits
make bench     # timings and correctness checks -> ./bench
make clean
```

imgui, implot and stb are vendored under [external/](external/); there are no
submodules to initialise.

## The digit recogniser

The dataset is not in the repository. It is expected under `archive/`, one
directory per label:

    archive/0/*.jpg   archive/1/*.jpg   ...   archive/9/*.jpg

```sh
./digits train                   # train on everything, write digits.model
./digits train 300 40            # 300 images per class, at most 40 epochs
./digits read page.png           # read the number written on a page
./digits read page.png --art     # and show what the network was given
./digits sheet out.png 4071 7    # build a test page showing 4071, seed 7
./digits check                   # report what preprocessing had to clean up
./digits selftest                # end-to-end check on a handful of images
```

A trained model is committed, so `read` works without training first.

### How well it works

Measured over 121 generated test pages, using seeds the code was not tuned
against:

| | |
| --- | --- |
| digits recognised, on the held-out split of the dataset | 91.3% |
| pages split into the right number of digits | 92% |
| digits read correctly, where the page was split correctly | 90.2% |
| whole numbers read exactly right | 58% |

The last row is the first three multiplied together: a six-digit number needs
six consecutive correct reads, so the end-to-end figure falls away quickly even
when each piece is reliable.

Digits that touch each other are the known failure. They form one connected run
of ink, so they are read as a single wrong digit rather than two right ones.
Leave a gap between them.

### How it reads a page

1. **Load** the image and invert it, so ink is the high value and blank paper is
   zero ([Image.cpp](Image.cpp)).
2. **Threshold** each pixel against the average of its neighbourhood rather than
   one value for the whole page, so a photograph lit unevenly still binarises
   ([Segment.hpp](Segment.hpp)).
3. **Find the strokes** by flood fill, then group them into digits. A digit is
   often not one connected run of ink — the bar of a 7, the lid of a 5 — so
   blobs sharing a column, standing flush, or shaped like no digit are merged.
   What keeps two neighbours apart is a guard: a box markedly wider than tall
   holds two digits, so no merge may produce one.
4. **Normalise** each digit the way MNIST does: crop to the ink, scale into a
   20-pixel box keeping the aspect ratio, and centre that in a 28x28 field by
   centre of mass. Both the dataset and your handwriting go through this, which
   is what lets one be compared with the other.
5. **Classify** each 784-pixel field, and print the digits in order.

### The dataset needs cleaning

Two things in it are handled during loading, and both would hurt accuracy if
they were not:

- **A black bar** runs down one edge of about one image in six, left over from
  how the sheets were cut. It is not spread evenly — a third of the zeros carry
  one against one in fifteen of the ones — so a network could learn the bar
  instead of the digit and score well while being useless on real handwriting.
- **Specks** of dust and stray pen dots appear in over half the images. A single
  stray pixel in a corner drags the crop out to meet it and shrinks the digit.

`./digits check` reports both over a sample.

## The XNOR demo

`./main` trains a 2-4-1 network on the XNOR truth table and then opens a plot of
the loss. Four hidden units where two would do: a ReLU that starts negative on
every input has no gradient to recover by and is dead for good, so there are a
few spare.

```
Initial mean squared loss 0.358959
0, 0 -> 1
0, 1 -> 8.32667e-17
1, 0 -> 1.80411e-16
1, 1 -> 1
Final mean squared loss 9.87039e-33
```

Hyperparameters sit at the top of `main()`: learning rate 0.05, momentum 0.9,
5000 epochs.

## How the network works

**Forward** — `z = Wx + b`, `a = activation(z)`, layer by layer. Every
intermediate is kept in a `ForwardResult` for the backward pass to reuse.

**Backward** — the loss is the squared error, so the output delta is
`2(ŷ − y)` scaled by the activation's derivative, and it propagates back
through `Wᵀ`:

```
δ_last = 2(ŷ − y) ⊙ activation'(z_last)
δ_i    = (W_{i+1}ᵀ δ_{i+1}) ⊙ activation'(z_i)
∇W_i   = δ_i xᵀ        ∇b_i = δ_i
```

**Two optimisers** ([Network.hpp](Network.hpp)). `gradient_descent` sums over
every example and takes one step per epoch. `stochastic_gradient_descent` steps
every `batch_size` examples, which on a dataset of thousands is the difference
between one update an epoch and hundreds. On a ten-class test the batched
version reached 100% accuracy where the full batch reached 96.3%, in the same
time, and tolerated a wider range of learning rates.

**Choosing when to stop** — `digits train` watches accuracy on data it is not
training on and stops when that has not improved for eight epochs, keeping the
best epoch's weights rather than the last. Training loss is the wrong signal: it
keeps falling well past the point where the network has started memorising.

## Files

| File | Purpose |
| --- | --- |
| [Matrix.hpp](Matrix.hpp) | matrix in one contiguous buffer: `+ − ×`, transpose, LU, inverse, rref |
| [Activation.hpp](Activation.hpp) | ReLU, LeakyReLU, Sigmoid, Identity, each with its derivative |
| [Layer.hpp](Layer.hpp) | weights, biases and an activation |
| [Network.hpp](Network.hpp) | forward, backward, both optimisers, saving and loading |
| [Image.hpp](Image.hpp) | loading, cropping, scaling, normalising, ASCII rendering |
| [Segment.hpp](Segment.hpp) | adaptive threshold, flood fill, grouping strokes into digits |
| [Dataset.hpp](Dataset.hpp) | reading `archive/`, one-hot targets, train and test split |
| [digits.cpp](digits.cpp) | the digit recogniser's commands |
| [main.cpp](main.cpp) | the XNOR demo |
| [bench.cpp](bench.cpp) | timings, matrix property checks, gradient check |

## Checks

`make run-bench` runs them. Thirteen properties of the matrix code — that
`A·A⁻¹` is the identity, that `P·A = L·U`, that transposing twice is a no-op —
and a gradient check comparing what the backward pass reports against the slope
of the loss measured by finite difference. They agree to 1e-8.

That check is the one worth having. A wrong gradient still trains, just towards
nothing in particular, and nothing else here would notice.
