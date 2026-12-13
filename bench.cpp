// Correctness checks and timings for Matrix and the training inner loop.
//
//     make bench && ./bench
//
// The checks come first: a faster Matrix that computes the wrong thing is worth
// nothing, so every run verifies the linear algebra before reporting a number.
// Properties are checked rather than hand-computed constants, so the same file
// works against any storage layout.

#include "Matrix.hpp"
#include "Activation.hpp"
#include "Layer.hpp"
#include "Network.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace std;
typedef unsigned int uint;

namespace {

// The dimensions the digit network will use: 28x28 pixels in, one hidden layer,
// ten classes out. Timings only mean something at the size they are meant for.
constexpr uint INPUTS = 784;
constexpr uint HIDDEN = 128;
constexpr uint OUTPUTS = 10;

int failures = 0;

void check(bool condition, const string& what) {
    cout << (condition ? "  ok   " : "  FAIL ") << what << '\n';
    if (!condition) failures++;
}

bool near(double a, double b, double tol = 1e-9) { return abs(a - b) <= tol; }

bool matrices_match(const Matrix& a, const Matrix& b, double tol = 1e-9) {
    if (a.get_rows() != b.get_rows() || a.get_cols() != b.get_cols()) return false;
    for (uint i = 0; i < a.get_rows(); i++) {
        for (uint j = 0; j < a.get_cols(); j++) {
            if (!near(a[i][j], b[i][j], tol)) return false;
        }
    }
    return true;
}

bool is_identity(const Matrix& m, double tol = 1e-9) {
    if (m.get_rows() != m.get_cols()) return false;
    for (uint i = 0; i < m.get_rows(); i++) {
        for (uint j = 0; j < m.get_cols(); j++) {
            if (!near(m[i][j], i == j ? 1.0 : 0.0, tol)) return false;
        }
    }
    return true;
}

Matrix filled(uint rows, uint cols, mt19937& gen) {
    normal_distribution<double> dist(0.0, 1.0);
    Matrix m(rows, cols);
    for (uint i = 0; i < rows; i++) {
        vector<double> row(cols);
        for (double& x : row) x = dist(gen);
        m.modify_row(i, row);
    }
    return m;
}

void run_checks() {
    cout << "Matrix correctness\n";

    // A fixed, invertible 4x4. Keeping it fixed means a failure is reproducible.
    Matrix a(4, 4);
    a.modify_row(0, {4.0, 7.0, 2.0, 1.0});
    a.modify_row(1, {3.0, 6.0, 1.0, 5.0});
    a.modify_row(2, {2.0, 1.0, 8.0, 3.0});
    a.modify_row(3, {1.0, 2.0, 4.0, 9.0});

    Matrix b(4, 4);
    b.modify_row(0, {1.0, 0.0, 2.0, 3.0});
    b.modify_row(1, {0.0, 5.0, 1.0, 2.0});
    b.modify_row(2, {3.0, 1.0, 0.0, 4.0});
    b.modify_row(3, {2.0, 2.0, 1.0, 1.0});

    // Multiplication against a hand-computed row, so the whole check does not
    // rest on identities that a broken implementation might satisfy trivially.
    const Matrix product = a * b;
    check(near(product[0][0], 4.0 * 1.0 + 7.0 * 0.0 + 2.0 * 3.0 + 1.0 * 2.0), "multiply, first entry");
    check(near(product[2][3], 2.0 * 3.0 + 1.0 * 2.0 + 8.0 * 4.0 + 3.0 * 1.0), "multiply, interior entry");
    check(product.get_rows() == 4 && product.get_cols() == 4, "multiply, shape");

    check(matrices_match(a.T().T(), a), "transpose is its own inverse");
    check(matrices_match((a * b).T(), b.T() * a.T()), "transpose of a product");
    check(matrices_match(a + b - b, a), "add then subtract");
    check(matrices_match(2.0 * a, a + a), "scalar multiply");

    Matrix reduced = a;
    reduced.rref();
    check(is_identity(reduced), "rref of an invertible matrix is the identity");

    check(is_identity(a * a.inverse(), 1e-9), "A * inverse(A) is the identity");
    check(matrices_match(a.permutation() * a, a.lower_left() * a.upper_right(), 1e-9), "P*A == L*U");

    // Non-square shapes, where a row-major layout is easiest to get wrong.
    mt19937 gen(7);
    const Matrix tall = filled(5, 3, gen);
    const Matrix wide = filled(3, 5, gen);
    check((tall * wide).get_rows() == 5 && (tall * wide).get_cols() == 5, "tall times wide shape");
    check(matrices_match((tall * wide).T(), wide.T() * tall.T()), "transpose of a non-square product");
    const vector<double> column = tall.get_col(2);
    check(column.size() == 5 && near(column[3], tall[3][2]), "get_col");
}

// The gradients backward() reports, checked against the slope of the loss
// measured directly. This is the check that matters for the rewrite: a wrong
// gradient still trains, just towards nothing in particular.
void run_gradient_check() {
    cout << "\nGradient check (analytic against finite difference)\n";

    mt19937 gen(31);
    constexpr uint IN = 6, HID = 5, OUT = 3;

    Matrix w1 = filled(HID, IN, gen), b1 = filled(HID, 1, gen);
    Matrix w2 = filled(OUT, HID, gen), b2 = filled(OUT, 1, gen);
    Network net;
    // LeakyReLU rather than ReLU: a finite difference across the kink at zero
    // measures a slope the derivative does not claim to have, which would make
    // a correct gradient look wrong.
    net.add_layer(Layer(w1, b1, Activation::LeakyReLU));
    net.add_layer(Layer(w2, b2, Activation::Identity));

    vector<Example> examples;
    for (uint i = 0; i < 4; i++) {
        examples.push_back({filled(IN, 1, gen), filled(OUT, 1, gen)});
    }

    // Sum of the per-example gradients, which is what gradient_descent steps on.
    BackwardResult analytic = net.zero_gradients();
    for (const Example& example : examples) {
        const ForwardResult results = net.forward(example.x);
        const Matrix error = results.activation_results.back() - example.y;
        net.accumulate_gradients(results, error, analytic);
    }

    const double step = 1e-6;
    double worstWeight = 0.0, worstBias = 0.0;
    for (uint layer = 0; layer < 2; layer++) {
        const Matrix& weights = (layer == 0) ? w1 : w2;
        for (uint i = 0; i < weights.get_rows(); i++) {
            for (uint j = 0; j < weights.get_cols(); j++) {
                Matrix up = weights, down = weights;
                up[i][j] += step;
                down[i][j] -= step;

                Network high, low;
                high.add_layer(Layer(layer == 0 ? up : w1, b1, Activation::LeakyReLU));
                high.add_layer(Layer(layer == 0 ? w2 : up, b2, Activation::Identity));
                low.add_layer(Layer(layer == 0 ? down : w1, b1, Activation::LeakyReLU));
                low.add_layer(Layer(layer == 0 ? w2 : down, b2, Activation::Identity));

                // mean_squared_loss divides by the example count; the gradient
                // does not, so scale the slope back up to match.
                const double count = static_cast<double>(examples.size());
                const double slope = (high.mean_squared_loss(examples) - low.mean_squared_loss(examples)) * count / (2.0 * step);
                worstWeight = max(worstWeight, abs(slope - analytic.weights[layer][i][j]));
            }
        }
    }

    for (uint layer = 0; layer < 2; layer++) {
        const Matrix& biases = (layer == 0) ? b1 : b2;
        for (uint i = 0; i < biases.get_rows(); i++) {
            Matrix up = biases, down = biases;
            up[i][0] += step;
            down[i][0] -= step;

            Network high, low;
            high.add_layer(Layer(w1, layer == 0 ? up : b1, Activation::LeakyReLU));
            high.add_layer(Layer(w2, layer == 0 ? b2 : up, Activation::Identity));
            low.add_layer(Layer(w1, layer == 0 ? down : b1, Activation::LeakyReLU));
            low.add_layer(Layer(w2, layer == 0 ? b2 : down, Activation::Identity));

            const double count = static_cast<double>(examples.size());
            const double slope = (high.mean_squared_loss(examples) - low.mean_squared_loss(examples)) * count / (2.0 * step);
            worstBias = max(worstBias, abs(slope - analytic.biases[layer][i][0]));
        }
    }

    cout << "  largest weight gradient error " << worstWeight << '\n';
    cout << "  largest bias gradient error   " << worstBias << '\n';
    check(worstWeight < 1e-4, "weight gradients match the measured slope");
    check(worstBias < 1e-4, "bias gradients match the measured slope");
}

// A 784 -> 128 -> 10 network with He-initialised weights, matching how main.cpp
// sets its own up.
Network build_network(mt19937& gen) {
    Matrix w1(HIDDEN, INPUTS), b1(HIDDEN, 1);
    Matrix w2(OUTPUTS, HIDDEN), b2(OUTPUTS, 1);

    normal_distribution<double> dist1(0.0, sqrt(2.0 / w1.get_cols()));
    normal_distribution<double> dist2(0.0, sqrt(2.0 / w2.get_cols()));
    for (uint i = 0; i < w1.get_rows(); i++) {
        vector<double> row(w1.get_cols());
        for (double& w : row) w = dist1(gen);
        w1.modify_row(i, row);
    }
    for (uint i = 0; i < w2.get_rows(); i++) {
        vector<double> row(w2.get_cols());
        for (double& w : row) w = dist2(gen);
        w2.modify_row(i, row);
    }

    Network net;
    net.add_layer(Layer(w1, b1, Activation::LeakyReLU));
    net.add_layer(Layer(w2, b2, Activation::Identity));
    return net;
}

double seconds_since(const chrono::steady_clock::time_point& start) {
    return chrono::duration<double>(chrono::steady_clock::now() - start).count();
}

void report_projection(const string& label, double perExample) {
    cout << "  " << left << setw(26) << label;
    for (uint count : {1500u, 5000u, 21555u}) {
        cout << setw(12) << (to_string(static_cast<int>(perExample * count * 100) / 100.0).substr(0, 6) + "s");
    }
    cout << '\n';
}

void run_timings() {
    mt19937 gen(11);
    Network net = build_network(gen);

    vector<Matrix> inputs;
    for (uint i = 0; i < 200; i++) inputs.push_back(filled(INPUTS, 1, gen));
    const Matrix target = filled(OUTPUTS, 1, gen);

    cout << "\nTimings (" << INPUTS << " -> " << HIDDEN << " -> " << OUTPUTS << ")\n";

    // Touch every input once before timing anything. Without this the first
    // loop measured pays the page faults for all of `inputs` and the second
    // loop finds them warm, which made backward look cheaper than forward.
    for (const Matrix& x : inputs) {
        const ForwardResult results = net.forward(x);
        const Matrix error = results.activation_results.back() - target;
        volatile double sink = net.backward(results, error).weights[0][0][0];
        (void)sink;
    }

    // Each pass is tens of microseconds, so one lap over 200 inputs is short
    // enough that scheduling noise swamps the difference between them. Run
    // repeatedly until at least a third of a second has gone by, and take the
    // best of several rounds: the fastest round is the one least interrupted.
    const auto measure = [&inputs](const auto& body) {
        double best = 0.0;
        for (uint round = 0; round < 5; round++) {
            uint done = 0;
            const auto start = chrono::steady_clock::now();
            while (seconds_since(start) < 0.3) {
                for (const Matrix& x : inputs) {
                    body(x);
                    done++;
                }
            }
            const double per = seconds_since(start) / done;
            if (round == 0 || per < best) best = per;
        }
        return best;
    };

    const double forwardPer = measure([&](const Matrix& x) {
        volatile double sink = net.forward(x).activation_results.back()[0][0];
        (void)sink;
    });

    // Forward plus backward, which is what one training example actually costs.
    const double trainPer = measure([&](const Matrix& x) {
        const ForwardResult results = net.forward(x);
        const Matrix error = results.activation_results.back() - target;
        const BackwardResult gradients = net.backward(results, error);
        volatile double sink = gradients.weights[0][0][0];
        (void)sink;
    });

    // The authoritative number. Everything above is header-inline, so the
    // compiler is free to drop gradient work whose result is barely read; a
    // real epoch mutates the network's weights and cannot be elided.
    vector<Example> examples;
    for (uint i = 0; i < 400; i++) {
        examples.push_back({inputs[i % inputs.size()], target});
    }
    Network trainee = build_network(gen);
    const auto epochStart = chrono::steady_clock::now();
    constexpr int ROUNDS = 3;
    // loss_interval above the epoch count keeps the measurement to the training
    // pass alone, with no second pass over the data to compute the loss.
    trainee.gradient_descent(examples, 0.01, 0.9, ROUNDS, ROUNDS + 1);
    const double epochPer = seconds_since(epochStart) / ROUNDS / examples.size();

    cout << fixed << setprecision(3);
    cout << "  forward            " << forwardPer * 1000.0 << " ms/example\n";
    cout << "  forward + backward " << trainPer * 1000.0 << " ms/example\n";
    cout << "  real training epoch" << string(1, ' ') << epochPer * 1000.0 << " ms/example\n";

    cout << "\nProjected seconds per epoch\n";
    cout << "  " << left << setw(26) << "examples" << setw(12) << "1,500" << setw(12) << "5,000" << setw(12) << "21,555" << '\n';
    report_projection("training pass", epochPer);
    report_projection("+ loss pass every epoch", epochPer + forwardPer);
}

// Ten Gaussian clusters in 784 dimensions, one per class: a learnable stand-in
// for the digit set that needs no files on disk. Comparing the two optimisers
// here says how they will behave on the real data without training on it.
vector<Example> make_clusters(uint perClass, mt19937& gen) {
    // Entries stay in [0, 1] like the normalised pixels the real inputs will
    // be. Unit-normal features at this width make the weighted sums an order
    // of magnitude larger and the same learning rate diverges, which says
    // nothing about the optimiser and everything about the scale.
    uniform_real_distribution<double> pixel(0.0, 1.0);
    normal_distribution<double> noise(0.0, 0.15);

    vector<Matrix> centres;
    for (uint c = 0; c < OUTPUTS; c++) {
        Matrix centre(INPUTS, 1);
        for (uint j = 0; j < INPUTS; j++) centre[j][0] = pixel(gen);
        centres.push_back(centre);
    }

    vector<Example> examples;
    for (uint c = 0; c < OUTPUTS; c++) {
        for (uint i = 0; i < perClass; i++) {
            Matrix x(INPUTS, 1);
            for (uint j = 0; j < INPUTS; j++) {
                x[j][0] = std::min(1.0, std::max(0.0, centres[c][j][0] + noise(gen)));
            }
            Matrix y(OUTPUTS, 1);
            y[c][0] = 1.0;
            examples.push_back({x, y});
        }
    }
    shuffle(examples.begin(), examples.end(), gen);
    return examples;
}

double accuracy(const Network& net, const vector<Example>& examples) {
    uint correct = 0;
    for (const Example& example : examples) {
        // Hold the whole result: binding a reference to .back() of a temporary
        // leaves it dangling as soon as the statement ends.
        const ForwardResult results = net.forward(example.x);
        const Matrix& prediction = results.activation_results.back();
        uint best = 0, want = 0;
        for (uint i = 1; i < prediction.get_rows(); i++) {
            if (prediction[i][0] > prediction[best][0]) best = i;
        }
        for (uint i = 1; i < example.y.get_rows(); i++) {
            if (example.y[i][0] > example.y[want][0]) want = i;
        }
        if (best == want) correct++;
    }
    return 100.0 * correct / examples.size();
}

void run_convergence() {
    mt19937 gen(23);
    const vector<Example> examples = make_clusters(60, gen);
    constexpr int EPOCHS = 20;
    // 0.05 diverges to nan within three epochs at this width, and 0.01 still
    // does for the full batch. Both optimisers are stable here, so the
    // comparison is between them and not between two step sizes.
    constexpr double LEARNING_RATE = 0.005;
    constexpr double MOMENTUM = 0.9;

    cout << "\nConvergence over " << EPOCHS << " epochs on " << examples.size()
         << " synthetic examples (10 classes, chance = 10%)\n";
    cout << "  " << left << setw(24) << "optimiser" << setw(14) << "updates"
         << setw(14) << "seconds" << setw(14) << "loss" << "accuracy\n";

    {
        mt19937 initGen(5);
        Network net = build_network(initGen);
        const auto start = chrono::steady_clock::now();
        const vector<double> history = net.gradient_descent(examples, LEARNING_RATE, MOMENTUM, EPOCHS, EPOCHS + 1);
        const double elapsed = seconds_since(start);
        cout << "  " << setw(24) << "full batch" << setw(14) << EPOCHS << setw(14)
             << (to_string(elapsed).substr(0, 5) + "s") << setw(14)
             << (history.empty() ? string("-") : to_string(history.back()).substr(0, 7))
             << accuracy(net, examples) << "%\n";
    }

    for (uint batch : {32u, 64u}) {
        mt19937 initGen(5);
        Network net = build_network(initGen);
        const auto start = chrono::steady_clock::now();
        const vector<double> history = net.stochastic_gradient_descent(examples, LEARNING_RATE, MOMENTUM, EPOCHS, batch, 1, EPOCHS + 1);
        const double elapsed = seconds_since(start);
        const uint updates = EPOCHS * ((examples.size() + batch - 1) / batch);
        cout << "  " << setw(24) << ("mini batch " + to_string(batch)) << setw(14) << updates << setw(14)
             << (to_string(elapsed).substr(0, 5) + "s") << setw(14)
             << (history.empty() ? string("-") : to_string(history.back()).substr(0, 7))
             << accuracy(net, examples) << "%\n";
    }
}

}  // namespace

int main() {
    run_checks();
    run_gradient_check();
    if (failures > 0) {
        cout << "\n" << failures << " check(s) failed, skipping timings.\n";
        return 1;
    }
    run_timings();
    run_convergence();
    return 0;
}
