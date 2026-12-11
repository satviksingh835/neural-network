#include "Matrix.hpp"
#include "Layer.hpp"
#include "Network.hpp"
#include <iostream>
using namespace std;
typedef unsigned int uint;

double squared_loss(double prediction, double target);

double ReLU(double z) { return z > 0.0 ? z : 0.0; }
double ReLU_derivative(double z) { return z > 0.0 ? 1.0 : 0.0; }
double iden(double z) { return z; }
double identity_derivative(double) { return 1.0; }

double predict(const Network& net, const Matrix& x) {
    return net.forward(x).activation_results.back()[0][0];
}

double mean_loss(const Network& net, const vector<Example>& examples) {
    double total = 0.0;
    for (const Example& e : examples) {
        total += squared_loss(predict(net, e.x), e.y[0][0]);
    }
    return total / examples.size();
}

int main() {
    Matrix W1(2, 2), b1(2, 1);
    Matrix W2(1, 2), b2(1, 1);
    // Start with distinct weights and give each ReLU an active example.
    W1.modify_row(0, {0.4, 0.5});// start at random weights
    W1.modify_row(1, {0.5, 0.45});// start at random weights
    b1[0][0] = 0.1;// start at random weights
    b1[1][0] = -0.65;// start at random weights
    W2.modify_row(0, {-0.5, 0.6});// start at random weights
    b2[0][0] = 1;// start at random weights

    Network neuralNetwork;
    neuralNetwork.add_layer(Layer(W1, b1, ReLU, ReLU_derivative));
    neuralNetwork.add_layer(Layer(W2, b2, iden, identity_derivative));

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
    constexpr int epochs = 500;
    cout << "Initial mean squared loss " << mean_loss(neuralNetwork, examples) << '\n';

    neuralNetwork.gradient_descent(examples, learning_rate, momentum, epochs);

    for (const Example& e : examples) {
        cout << e.x[0][0] << ", " << e.x[1][0] << " -> " << predict(neuralNetwork, e.x) << '\n';
    }
    cout << "Final mean squared loss " << mean_loss(neuralNetwork, examples) << '\n';
}

double squared_loss(double prediction, double target) {
    const double error = prediction - target;
    return error * error;
}
