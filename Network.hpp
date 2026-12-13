#pragma once

#include <vector>
#include <algorithm>
#include <cstddef>
#include <fstream>
#include <functional>
#include <iomanip>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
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

        const std::vector<Layer>& get_layers() const { return layers; }

        // Plain text, one layer at a time: its shape, which activation it uses,
        // then the weights row by row and the biases. Text rather than raw
        // bytes so a saved model can be read, diffed and committed; seventeen
        // significant digits is what a double needs to survive the round trip
        // exactly.
        void save(const std::string& path) const {
            std::ofstream file(path);
            if (!file) {
                throw std::runtime_error("could not write the model to " + path);
            }
            file << std::setprecision(17);
            file << "network 1\n";
            file << "layers " << layers.size() << '\n';
            for (const Layer& layer : layers) {
                const Matrix& W = layer.get_weights();
                const Matrix& b = layer.get_biases();
                file << "layer " << W.get_rows() << ' ' << W.get_cols() << ' '
                     << static_cast<int>(layer.get_activation()) << '\n';
                for (uint i = 0; i < W.get_rows(); ++i) {
                    for (uint j = 0; j < W.get_cols(); ++j) {
                        file << W[i][j] << (j + 1 == W.get_cols() ? '\n' : ' ');
                    }
                }
                for (uint i = 0; i < b.get_rows(); ++i) {
                    file << b[i][0] << (i + 1 == b.get_rows() ? '\n' : ' ');
                }
            }
            if (!file) {
                throw std::runtime_error("the model was not written completely to " + path);
            }
        }

        static Network load(const std::string& path) {
            std::ifstream file(path);
            if (!file) {
                throw std::runtime_error("could not read a model from " + path);
            }

            std::string word;
            int version = 0;
            if (!(file >> word >> version) || word != "network" || version != 1) {
                throw std::runtime_error(path + " is not a model file this build understands");
            }

            std::size_t layerCount = 0;
            if (!(file >> word >> layerCount) || word != "layers") {
                throw std::runtime_error(path + " does not say how many layers it has");
            }

            Network net;
            for (std::size_t layer = 0; layer < layerCount; ++layer) {
                uint rows = 0, cols = 0;
                int kind = 0;
                if (!(file >> word >> rows >> cols >> kind) || word != "layer") {
                    throw std::runtime_error(path + " is missing the header for layer " + std::to_string(layer));
                }

                Matrix W(rows, cols), b(rows, 1);
                for (uint i = 0; i < rows; ++i) {
                    for (uint j = 0; j < cols; ++j) {
                        if (!(file >> W[i][j])) {
                            throw std::runtime_error(path + " ran out of weights in layer " + std::to_string(layer));
                        }
                    }
                }
                for (uint i = 0; i < rows; ++i) {
                    if (!(file >> b[i][0])) {
                        throw std::runtime_error(path + " ran out of biases in layer " + std::to_string(layer));
                    }
                }
                net.add_layer(Layer(W, b, static_cast<Activation>(kind)));
            }
            return net;
        }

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
                for (uint i = 0; i < prediction.get_rows(); ++i) {
                    for (uint j = 0; j < prediction.get_cols(); ++j) {
                        const double error = prediction[i][j] - example.y[i][j];
                        total += error * error;
                    }
                }
            }
            return total / examples.size();
        }

        // A zeroed set of gradient matrices shaped like the network's own
        // weights and biases, ready to accumulate into.
        BackwardResult zero_gradients() const {
            BackwardResult zero;
            for (const Layer& layer : layers) {
                const Matrix& W = layer.get_weights();
                const Matrix& b = layer.get_biases();
                zero.weights.push_back(Matrix(W.get_rows(), W.get_cols()));
                zero.biases.push_back(Matrix(b.get_rows(), b.get_cols()));
            }
            return zero;
        }

        // Adds one example's gradients straight into `sum`. Training spends most
        // of its time here, and the weight gradient is the biggest matrix in the
        // pass, so it is accumulated in place: handing back a fresh set per
        // example would allocate and free it millions of times over a run.
        void accumulate_gradients(const ForwardResult& forward, const Matrix& error, BackwardResult& sum) const {
            if (layers.empty()) {
                return;
            }
            const size_t last = layers.size() - 1;

            // delta starts as the derivative of the loss, so this line is what
            // changes if we switch away from the squared error.
            Matrix delta = 2.0 * error;
            for (uint j = 0; j < delta.get_rows(); ++j) {
                delta[j][0] *= layers[last].derivative(forward.weighted_results[last][j][0]);
            }
            const Matrix& lastInput = (layers.size() >= 2) ? forward.activation_results[last - 1] : forward.x;
            sum.weights[last].add_outer_product(delta, lastInput);
            sum.biases[last] += delta;

            for (int i = static_cast<int>(layers.size()) - 2; i >= 0; i--) {
                // The old code built a full diagonal matrix of derivatives and
                // multiplied by it. That is an n-by-n allocation and n*n
                // multiplies to do the work of n scalings, so scale in place.
                Matrix propagated = layers[i + 1].get_weights().transpose_times(delta);
                for (uint j = 0; j < propagated.get_rows(); ++j) {
                    propagated[j][0] *= layers[i].derivative(forward.weighted_results[i][j][0]);
                }
                delta = std::move(propagated);

                const Matrix& input = (i == 0) ? forward.x : forward.activation_results[i - 1];
                sum.weights[i].add_outer_product(delta, input);
                sum.biases[i] += delta;
            }
        }

        BackwardResult backward(const ForwardResult& forward, const Matrix& error) const {
            BackwardResult gradients = zero_gradients();
            accumulate_gradients(forward, error, gradients);
            return gradients;
        }

        // loss_interval controls how often the loss is measured. Measuring it is
        // a second pass over the whole dataset, which on anything bigger than a
        // truth table costs as much as the training pass itself, so it is worth
        // doing every few epochs instead of every one.
        std::vector<double> gradient_descent(const std::vector<Example>& examples, double learning_rate, double momentum, int epochs, int loss_interval = 1) {
            if (examples.size() == 0) {
                return {};
            }
            const double step_scale = learning_rate / examples.size();
            std::vector<double> loss_history;
            if (epochs > 0) {
                loss_history.reserve(static_cast<std::size_t>(epochs));
            }

            BackwardResult velocity = zero_gradients();
            // Allocated once and zeroed per epoch, rather than rebuilt each time.
            BackwardResult sum = zero_gradients();

            for (int epoch = 0; epoch < epochs; ++epoch) {
                for (size_t i = 0; i < layers.size(); ++i) {
                    sum.weights[i].fill_zero();
                    sum.biases[i].fill_zero();
                }

                for (const Example& example : examples) {
                    ForwardResult results = forward(example.x);
                    Matrix error = results.activation_results.back() - example.y;
                    accumulate_gradients(results, error, sum);
                }

                // momentum update using the sum
                for (size_t i = 0; i < layers.size(); ++i) {
                    velocity.weights[i] *= momentum;
                    velocity.weights[i] -= step_scale * sum.weights[i];
                    velocity.biases[i] *= momentum;
                    velocity.biases[i] -= step_scale * sum.biases[i];

                    // Update weights and biases
                    layers[i].update_weights(layers[i].get_weights() + velocity.weights[i]);
                    layers[i].update_biases(layers[i].get_biases() + velocity.biases[i]);
                }

                const bool measure = loss_interval <= 1 || epoch % loss_interval == 0 || epoch == epochs - 1;
                if (measure) {
                    loss_history.push_back(mean_squared_loss(examples));
                }
            }
            return loss_history;
        }

        // Mini-batch stochastic gradient descent. See the overload below.
        //
        // gradient_descent sums over every example and then takes a single step,
        // so on a dataset of thousands one epoch buys one update and converging
        // takes hundreds of epochs. Here the step is taken every batch_size
        // examples, which turns one epoch over 21,555 images into hundreds of
        // updates and gets to the same place in a fraction of the passes. The
        // order is reshuffled each epoch so the batches differ between them.
        // `watch`, if given, is called at the end of each epoch with the epoch
        // number and the loss, and returns false to stop early. Knowing when to
        // stop needs a look at how the network is doing on data it was not
        // trained on, which only the caller has.
        std::vector<double> stochastic_gradient_descent(const std::vector<Example>& examples, double learning_rate, double momentum, int epochs, unsigned int batch_size, unsigned int seed = 0, int loss_interval = 1, const std::function<bool(int, double)>& watch = nullptr) {
            if (examples.empty() || batch_size == 0) {
                return {};
            }
            std::vector<double> loss_history;
            if (epochs > 0) {
                loss_history.reserve(static_cast<std::size_t>(epochs));
            }

            BackwardResult velocity = zero_gradients();
            BackwardResult sum = zero_gradients();

            std::vector<std::size_t> order(examples.size());
            std::iota(order.begin(), order.end(), 0);
            std::mt19937 gen(seed);

            for (int epoch = 0; epoch < epochs; ++epoch) {
                std::shuffle(order.begin(), order.end(), gen);

                for (std::size_t start = 0; start < order.size(); start += batch_size) {
                    const std::size_t stop = std::min(order.size(), start + batch_size);
                    for (std::size_t i = 0; i < layers.size(); ++i) {
                        sum.weights[i].fill_zero();
                        sum.biases[i].fill_zero();
                    }

                    for (std::size_t k = start; k < stop; ++k) {
                        const Example& example = examples[order[k]];
                        ForwardResult results = forward(example.x);
                        Matrix error = results.activation_results.back() - example.y;
                        accumulate_gradients(results, error, sum);
                    }

                    // Scale by this batch's size, not batch_size, so the last
                    // batch of an uneven split does not take an outsized step.
                    const double step_scale = learning_rate / static_cast<double>(stop - start);
                    for (std::size_t i = 0; i < layers.size(); ++i) {
                        velocity.weights[i] *= momentum;
                        velocity.weights[i] -= step_scale * sum.weights[i];
                        velocity.biases[i] *= momentum;
                        velocity.biases[i] -= step_scale * sum.biases[i];

                        layers[i].update_weights(layers[i].get_weights() + velocity.weights[i]);
                        layers[i].update_biases(layers[i].get_biases() + velocity.biases[i]);
                    }
                }

                const bool measure = loss_interval <= 1 || epoch % loss_interval == 0 || epoch == epochs - 1;
                double loss = 0.0;
                if (measure) {
                    loss = mean_squared_loss(examples);
                    loss_history.push_back(loss);
                }
                if (watch && !watch(epoch, loss)) {
                    break;
                }
            }
            return loss_history;
        }


};