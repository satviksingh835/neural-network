#include "Matrix.hpp"
#include "Layer.hpp"
#include <iterator>
#include <iostream>
using namespace std;
typedef unsigned int uint;

struct ForwardResult {
    Matrix z1;
    Matrix a1;
    Matrix z2;
    Matrix w2;
    Matrix x;
};

struct gradients{
    Matrix w1;
    Matrix b1;
    Matrix w2;
    Matrix b2;
};

ForwardResult forward(const Matrix& x, const Matrix& W1, const Matrix& b1, const Matrix& W2, const Matrix& b2);
gradients backward(const ForwardResult& forward, Matrix error);
void gradient_descent(Matrix& W1, Matrix& b1, Matrix& W2, Matrix& b2, const int (&examples)[4][3], double learning_rate,double momentum, int epochs);
double squared_loss(double prediction, double target);
double ReLU(double val);

int main() {
    Matrix W1(2, 2), b1(2, 1);
    Matrix W2(1, 2), b2(1, 1);
    // Start with distinct weights and give each ReLU an active example.
    W1.modify_row(0, {0.4, 0.5});
    W1.modify_row(1, {0.5, 0.45});
    b1[0][0] = 0.1;
    b1[1][0] = -0.65;
    W2.modify_row(0, {-0.5, 0.6});
    b2.modify_row(0, {1});

    constexpr int examples[][3] = { {0, 0, 1},
                                    {0, 1, 0},
                                    {1, 0, 0}, 
                                    {1, 1, 1}};
    constexpr double learning_rate = 0.05;
    constexpr double momentum = 0.9;
    constexpr int epochs = 500;
    Matrix x(2, 1);
    double initial_loss = 0.0;
    for (const auto& [x1, x2, target] : examples) {
        x[0][0] = x1;
        x[1][0] = x2;
        const double prediction = forward(x, W1, b1, W2, b2).z2[0][0];
        initial_loss += squared_loss(prediction, target);
    }
    cout << "Initial mean squared loss " << initial_loss / size(examples) << '\n';

    gradient_descent(W1, b1, W2, b2, examples, learning_rate, momentum, epochs);

    double final_loss = 0.0;
    for (const auto& [x1, x2, target] : examples) {
        x[0][0] = x1;
        x[1][0] = x2;
        const double prediction = forward(x, W1, b1, W2, b2).z2[0][0];
        final_loss += squared_loss(prediction, target);
        cout << x1 << ", " << x2 << " -> " << prediction << '\n';
    }
    cout << "Final mean squared loss " << final_loss / size(examples) << '\n';
}

void gradient_descent(Matrix& W1, Matrix& b1, Matrix& W2, Matrix& b2, const int (&examples)[4][3], double learning_rate,double momentum, int epochs) {
    const double step_scale = learning_rate / size(examples);
    gradients velocity{Matrix(2, 2), Matrix(2, 1), Matrix(1, 2), Matrix(1, 1)};

    Matrix x(2, 1);
    for (int epoch = 0; epoch < epochs; ++epoch) {
        gradients sum{Matrix(2, 2), Matrix(2, 1), Matrix(1, 2), Matrix(1, 1)};
        for (const auto& [x1, x2, target] : examples) {
            x[0][0] = x1;
            x[1][0] = x2;
            const ForwardResult result = forward(x, W1, b1, W2, b2);
            Matrix error(1, 1);
            error[0][0] = result.z2[0][0] - target;

            const gradients sample = backward(result, error);
            sum.w1 = sum.w1 + sample.w1;
            sum.b1 = sum.b1 + sample.b1;
            sum.w2 = sum.w2 + sample.w2;
            sum.b2 = sum.b2 + sample.b2;
        }

        // Apply momentum once per batch using the mean gradient.
        velocity.w1 = momentum * velocity.w1 - step_scale * sum.w1;
        velocity.b1 = momentum * velocity.b1 - step_scale * sum.b1;
        velocity.w2 = momentum * velocity.w2 - step_scale * sum.w2;
        velocity.b2 = momentum * velocity.b2 - step_scale * sum.b2;
        W1 = W1 + velocity.w1;
        b1 = b1 + velocity.b1;
        W2 = W2 + velocity.w2;
        b2 = b2 + velocity.b2;
    }
}

double squared_loss(double prediction, double target) {
    const double error = prediction - target;
    return error * error;
}

ForwardResult forward(const Matrix& x, const Matrix& W1, const Matrix& b1, const Matrix& W2, const Matrix& b2) {
    Matrix z1 = W1 * x + b1;
    Matrix a1 = Matrix(z1.get_rows(), z1.get_cols());
    for (uint i = 0; i < a1.get_rows(); ++i) {
        a1[i][0] = ReLU(z1[i][0]);
    }
    return {z1, a1, W2 * a1 + b2, W2, x};
}

// error is the prediction minus the target.
gradients backward(const ForwardResult& forward, Matrix error){
    Matrix diag = Matrix(forward.z1.get_rows(), forward.z1.get_rows());
    for (uint i = 0; i < diag.get_rows(); ++i) {
        diag[i][i] = forward.z1[i][0] > 0.0 ? 1.0 : 0.0;
    }
    Matrix delta2 = 2.0 * error;
    Matrix delta1 = diag * (forward.w2.T() * delta2);
    return {delta1 * forward.x.T(), delta1, delta2 * forward.a1.T(), delta2};
}

double ReLU(double val){
    if (val <= 0.0) return 0;
    return val;
}
