#include "Matrix.hpp"
#include <algorithm>
#include <iostream>

Matrix forward(const Matrix& x, const Matrix& W1, const Matrix& b1, const Matrix& W2, const Matrix& b2);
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
            const Matrix prediction = forward(x, W1, b1, W2, b2);
            std::cout << x1 << ", " << x2 << " -> " << prediction[0][0] << '\n';
        }
    }
}


Matrix forward(const Matrix& x, const Matrix& W1, const Matrix& b1, const Matrix& W2, const Matrix& b2) {
    Matrix z1 = W1 * x + b1;
    Matrix a1 = z1;

    for (int i = 0; i < a1.get_rows(); ++i) {
        a1[i][0] = ReLU(z1[i][0]);
    }

    return W2 * a1 + b2;
}

double ReLU(double val){
    if (val <= 0.0) return 0;
    return val;
}