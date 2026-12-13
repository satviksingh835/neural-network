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

}  // namespace

int main() {
    run_checks();
    if (failures > 0) {
        cout << "\n" << failures << " check(s) failed, skipping timings.\n";
        return 1;
    }
    run_timings();
    return 0;
}
