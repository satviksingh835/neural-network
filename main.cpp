#include "Matrix.hpp"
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
double ReLU(double val);

int main() {
    Matrix W1(2, 2), b1(2, 1);
    Matrix W2(1, 2), b2(1, 1);
    W1.modify_row(0, {1, 1});
    W1.modify_row(1, {1, 1});
    b1[1][0] = -1;
    W2.modify_row(0, {1, -2});

    Matrix x(2, 1);
    for (int x1 = 0; x1 <= 1; ++x1) {
        for (int x2 = 0; x2 <= 1; ++x2) {
            x[0][0] = x1;
            x[1][0] = x2;
            const ForwardResult result = forward(x, W1, b1, W2, b2);
            cout << x1 << ", " << x2 << " -> " << result.z2[0][0] << '\n';
        }
    }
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
    for (uint i = 0; i < diag.get_rows(); ++i){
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
