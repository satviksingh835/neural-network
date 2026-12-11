#pragma once

#include <functional>


enum class Activation { ReLU, LeakyReLU, Identity };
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
        case Activation::Identity:
            break;
    }
    // Identity, and the fallback for any kind not handled above
    return { [](double z) { return z; },
            [](double)   { return 1.0; } };
}
