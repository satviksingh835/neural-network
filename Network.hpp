#pragma once

#include <vector>
#include <algorithm>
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

        // hardcoded for ReLU for now -- incomplete too
        BackwardResult backward(const ForwardResult& forward, const Matrix& error) const {
            std::vector<Matrix> weightGrads;
            std::vector<Matrix> biasGrads;

            Matrix deltaLast = 2.0 * error;
            biasGrads.push_back(deltaLast);

            int i = layers.size() - 2;
            Matrix lastLayerInput = forward.activation_results[i];
            weightGrads.push_back(deltaLast * lastLayerInput.T());

            Matrix deltaI = Matrix();

            for (int i = layers.size() - 2; i >= 0; i--) {
                Matrix diag = Matrix(forward.weighted_results[i].get_rows(), forward.weighted_results[i].get_rows());
                for (uint j = 0; j < diag.get_rows(); ++j) {
                    diag[j][j] = forward.weighted_results[i][j][0] > 0.0 ? 1.0 : 0.0;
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


};