#pragma once

#include <functional>

enum class Activation { ReLU, Identity };

struct ActivationPair {
    std::function<double(double)> f;
    std::function<double(double)> df;
};

inline ActivationPair activation_pair(Activation kind) {
    switch (kind) {
        case Activation::ReLU:
            return { [](double z) { return z > 0.0 ? z : 0.0; },
                    [](double z) { return z > 0.0 ? 1.0 : 0.0; } };
        case Activation::Identity:
            break;
    }
    return { [](double z) { return z; },
            [](double)   { return 1.0; } };
}
