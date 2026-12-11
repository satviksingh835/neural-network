#pragma once

#include <functional>
#include <utility>
#include "Matrix.hpp"

struct LayerOutput { Matrix z; Matrix a; };

class Layer {
    private:
        Matrix weights;
        Matrix biases;
        std::function<double(double)> activation;
        std::function<double(double)> activation_derivative;

    public:
        Layer(Matrix Weights, Matrix Biases, std::function<double(double)> activation, std::function<double(double)> derivative) :
            weights(std::move(Weights)),
            biases(std::move(Biases)),
            activation(std::move(activation)),
            activation_derivative(std::move(derivative)) {}

        const Matrix& get_weights() const { return weights; }
        const Matrix& get_biases() const { return biases; }
        double derivative(double z) const { return activation_derivative(z); }
        void update_weights(const Matrix& new_weights) { weights = new_weights; }
        void update_biases(const Matrix& new_biases) { biases = new_biases; }

        LayerOutput forward(const Matrix& x) const {
            Matrix z = weights * x + biases;
            Matrix a(z.get_rows(), z.get_cols());
            for (uint i = 0; i < z.get_rows(); i++) {
                a[i][0] = activation(z[i][0]);
            }
            return {z, a};
        }


};