#pragma once

#include <cmath>
#include <functional>


enum class Activation { ReLU, LeakyReLU, Identity, Sigmoid };
inline constexpr double leaky_relu_slope = 0.01;

struct ActivationPair {
    std::function<double(double)> f;
    std::function<double(double)> df;
};

inline ActivationPair activation_pair(Activation kind) {
    switch (kind) {
        case Activation::ReLU:
            return { [](double z) { return z > 0.0 ? z : 0.0; },
                    [](double z) { return z > 0.0 ? 1.0 : 0.0; } };
        case Activation::LeakyReLU:
            return { [](double z) { return z > 0.0 ? z : leaky_relu_slope * z; },
                    [](double z) { return z > 0.0 ? 1.0 : leaky_relu_slope; } };
        case Activation::Sigmoid:
            // Written through the derivative of the output rather than of z, so
            // the exponential is evaluated once. Ten one-hot targets under the
            // squared error want an output bounded to [0, 1]; Identity would
            // let a prediction run negative or past one and still be punished
            // for it, which wastes most of the gradient.
            return { [](double z) { return 1.0 / (1.0 + std::exp(-z)); },
                    [](double z) {
                        const double a = 1.0 / (1.0 + std::exp(-z));
                        return a * (1.0 - a);
                    } };
        case Activation::Identity:
            break;
    }
    // Identity, and the fallback for any kind not handled above
    return { [](double z) { return z; },
            [](double)   { return 1.0; } };
}
