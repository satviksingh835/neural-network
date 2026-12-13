#include "Matrix.hpp"
#include "Activation.hpp"
#include "Layer.hpp"
#include "Network.hpp"
#include "LossPlot.hpp"
#include <iostream>
#include <random>
#include <cmath>
using namespace std;
typedef unsigned int uint;

double predict(const Network& net, const Matrix& x);
double mean_loss(const Network& net, const vector<Example>& examples);

int main() {
    // Hidden units. 2 is the minimum for XNOR, but a ReLU that starts negative
    // on every input is dead for good, so keep a few spare.
    constexpr uint hidden = 4;
    Matrix W1(hidden, 2), b1(hidden, 1);
    Matrix W2(1, hidden), b2(1, 1);

    random_device rd;
    mt19937 gen(rd());
    // He (Kaiming) initialization: W ~ N(0, 2/n_in), where n_in is the layer's
    // fan-in (its column count). Biases start at zero.
    normal_distribution<double> dist1(0.0, sqrt(2.0 / W1.get_cols()));
    normal_distribution<double> dist2(0.0, sqrt(2.0 / W2.get_cols()));

    for (uint i = 0; i < W1.get_rows(); i++) {
        vector<double> row(W1.get_cols());
        for (double& w : row) w = dist1(gen);
        W1.modify_row(i, row);
        b1[i][0] = 0;
    }
    vector<double> row2(W2.get_cols());
    for (double& w : row2) w = dist2(gen);
    W2.modify_row(0, row2);
    b2[0][0] = 0;

    Network neuralNetwork;
    neuralNetwork.add_layer(Layer(W1, b1, Activation::LeakyReLU));
    neuralNetwork.add_layer(Layer(W2, b2, Activation::Identity));

    constexpr int data[][3] = { {0, 0, 1},
                                {0, 1, 0},
                                {1, 0, 0},
                                {1, 1, 1} };
    vector<Example> examples;
    for (const auto& [x1, x2, target] : data) {
        Matrix x(2, 1), y(1, 1);
        x[0][0] = x1;
        x[1][0] = x2;
        y[0][0] = target;
        examples.push_back({x, y});
    }
    constexpr double learning_rate = 0.05;
    constexpr double momentum = 0.9;
    constexpr int epochs = 5000;
    cout << "Initial mean squared loss " << mean_loss(neuralNetwork, examples) << '\n';

    const vector<double> loss_history = neuralNetwork.gradient_descent(examples, learning_rate, momentum, epochs);

    for (const Example& e : examples) {
        cout << e.x[0][0] << ", " << e.x[1][0] << " -> " << predict(neuralNetwork, e.x) << '\n';
    }
    cout << "Final mean squared loss " << mean_loss(neuralNetwork, examples) << '\n';

    if (!showLossPlotWindow(loss_history)) {
        cerr << "Could not open the training loss plot window.\n";
        return 1;
    }
}

double predict(const Network& net, const Matrix& x) {
    return net.forward(x).activation_results.back()[0][0];
}

double mean_loss(const Network& net, const vector<Example>& examples) {
    double total = 0.0;
    for (const Example& e : examples) {
        const double error = predict(net, e.x) - e.y[0][0];
        total += error * error;
    }
    return total / examples.size();
}
