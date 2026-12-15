#pragma once

#include <vector>
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include "Matrix.hpp"
#include "Layer.hpp"

struct ForwardResult {
    std::vector<Matrix> weighted_results;
    std::vector<Matrix> activation_results;
    Matrix x;
};

struct BackwardResult {
    std::vector<Matrix> weights;
    std::vector<Matrix> biases;
};

struct Example { Matrix x; Matrix y; };

class Network {
    private:
        std::vector<Layer> layers;
    
    public:
        void add_layer(Layer layer) { layers.push_back(std::move(layer)); }

        ForwardResult forward(const Matrix& x) const {
            Matrix a = x;
            std::vector<Matrix> weighted_results;
            std::vector<Matrix> activation_results;

            for (const Layer& layer : layers) {
                LayerOutput output = layer.forward(a);
                a = output.a;
                activation_results.push_back(a);
                weighted_results.push_back(output.z);
            }

            return {std::move(weighted_results), std::move(activation_results), x};
        }

        double mean_squared_loss(const std::vector<Example>& examples) const {
            if (examples.empty()) {
                throw std::invalid_argument("Empty dataset, can't calculate loss");
            }

            double total = 0.0;
            for (const Example& example : examples) {
                const ForwardResult results = forward(example.x);
                const Matrix& prediction = results.activation_results.back();
                for (unsigned int i = 0; i < prediction.get_rows(); ++i) {
                    for (unsigned int j = 0; j < prediction.get_cols(); ++j) {
                        const double error = prediction[i][j] - example.y[i][j];
                        total += error * error;
                    }
                }
            }
            return total / examples.size();
        }

        // hardcoded for ReLU for now -- incomplete too
        BackwardResult backward(const ForwardResult& forward, const Matrix& error) const {
            std::vector<Matrix> weightGrads;
            std::vector<Matrix> biasGrads;

            Matrix deltaLast = 2.0 * error; // needs to be changed if we switch to a different loss function
            for (unsigned int j = 0; j < deltaLast.get_rows(); ++j) {
                deltaLast[j][0] *= layers.back().derivative(forward.weighted_results.back()[j][0]);
            }
            biasGrads.push_back(deltaLast);

            int i = layers.size() - 2;
            Matrix lastLayerInput = forward.activation_results[i];
            weightGrads.push_back(deltaLast * lastLayerInput.T());

            Matrix deltaI = Matrix();

            for (int i = layers.size() - 2; i >= 0; i--) {
                Matrix diag = Matrix(forward.weighted_results[i].get_rows(), forward.weighted_results[i].get_rows());
                for (unsigned int j = 0; j < diag.get_rows(); ++j) {
                    diag[j][j] = layers[i].derivative(forward.weighted_results[i][j][0]);
                }
                deltaI = diag * (layers[i + 1].get_weights().T() * deltaLast);
                deltaLast = deltaI;

                // Calculate weight gradients
                const Matrix& input = (i == 0) ? forward.x : forward.activation_results[i-1];
                weightGrads.push_back(deltaI * input.T());

                // Calculate bias gradients
                biasGrads.push_back(deltaI);
            }

            // Reverse order
            std::reverse(weightGrads.begin(), weightGrads.end());
            std::reverse(biasGrads.begin(), biasGrads.end());

            return {weightGrads, biasGrads};
        }

        std::vector<double> gradient_descent(const std::vector<Example>& examples, double learning_rate, double momentum, int epochs) {
            if (examples.size() == 0) {
                return {};
            }
            const double step_scale = learning_rate / examples.size();
            std::vector<double> loss_history;
            if (epochs > 0) {
                loss_history.reserve(static_cast<std::size_t>(epochs));
            }

            BackwardResult velocity;
            for (const Layer& layer : layers) {
                const Matrix& W = layer.get_weights();
                const Matrix& b = layer.get_biases();
                velocity.weights.push_back(Matrix(W.get_rows(), W.get_cols()));
                velocity.biases.push_back(Matrix(b.get_rows(), b.get_cols()));
            }

            for (int epoch = 0; epoch < epochs; ++epoch) {
                BackwardResult sum;
                for (const Layer& layer : layers) {
                    const Matrix& W = layer.get_weights();
                    const Matrix& b = layer.get_biases();
                    sum.weights.push_back(Matrix(W.get_rows(), W.get_cols()));
                    sum.biases.push_back(Matrix(b.get_rows(), b.get_cols()));
                }

                for (const Example& example : examples) {
                    ForwardResult results = forward(example.x);
                    Matrix error = results.activation_results.back() - example.y;
                    BackwardResult gradients = backward(results, error);

                    // add grads into this epochs sum
                    for (size_t i = 0; i < layers.size(); ++i) {
                        sum.weights[i] = sum.weights[i] + gradients.weights[i];
                        sum.biases[i] = sum.biases[i] + gradients.biases[i];
                    }
                }

                // momentum update using the sum
                for (size_t i = 0; i < layers.size(); ++i) {
                    velocity.weights[i] = momentum * velocity.weights[i] - step_scale * sum.weights[i];
                    velocity.biases[i] = momentum * velocity.biases[i] - step_scale * sum.biases[i];

                    // Update weights and biases
                    layers[i].update_weights(layers[i].get_weights() + velocity.weights[i]);
                    layers[i].update_biases(layers[i].get_biases() + velocity.biases[i]);
                }

                loss_history.push_back(mean_squared_loss(examples));
            }
            return loss_history;
        }


};