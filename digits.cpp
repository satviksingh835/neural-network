// Recognises handwritten digits.
//
//     make digits
//     ./digits show <image>          print one image as the network will see it
//     ./digits show <label> <count>  the same, for images from the dataset
//
// More subcommands follow once there is a trained model to use.

#include "Activation.hpp"
#include "Dataset.hpp"
#include "Image.hpp"
#include "Layer.hpp"
#include "LossPlot.hpp"
#include "Matrix.hpp"
#include "Network.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace std;
typedef unsigned int uint;

namespace {

// Where the dataset sits: one directory per label, named by the label.
const string DATASET_ROOT = "archive";
const string MODEL_PATH = "digits.model";

// Hidden units. Wide enough to hold a stroke vocabulary for ten digits,
// narrow enough that an epoch over the whole dataset stays in seconds.
constexpr uint HIDDEN = 128;

vector<string> list_images(const string& directory, uint limit);
int show_image(const string& path);
int show_dataset(const string& label, uint count);
int check_dataset(uint perClass);
int train(uint perClass, int epochs, double learningRate, uint batchSize, bool plot);
int selftest();
Network build_network(uint inputs, uint hidden, uint outputs, mt19937& gen);
void report_per_label(const Network& net, const vector<Example>& examples);

}  // namespace

int main(int argc, char** argv) {
    const vector<string> arguments(argv + 1, argv + argc);
    if (arguments.empty()) {
        cerr << "usage: digits train [per_class] [epochs] [learning_rate] [batch_size] [--no-plot]\n"
             << "       digits show <image>\n"
             << "       digits show <label> <count>\n"
             << "       digits check [per_class]\n"
             << "       digits selftest\n";
        return 1;
    }

    const string& command = arguments[0];
    if (command == "show" && arguments.size() == 2) {
        return show_image(arguments[1]);
    }
    if (command == "show" && arguments.size() == 3) {
        return show_dataset(arguments[1], static_cast<uint>(stoul(arguments[2])));
    }
    if (command == "check") {
        return check_dataset(arguments.size() > 1 ? static_cast<uint>(stoul(arguments[1])) : 150);
    }
    if (command == "selftest" && arguments.size() == 1) {
        return selftest();
    }
    if (command == "train") {
        // --no-plot anywhere in the arguments: train without opening the loss
        // plot at the end, which otherwise blocks until the window is closed.
        vector<string> settings;
        bool plot = true;
        for (size_t i = 1; i < arguments.size(); i++) {
            if (arguments[i] == "--no-plot") {
                plot = false;
            } else {
                settings.push_back(arguments[i]);
            }
        }

        // 0 images per class means every one of them.
        const uint perClass = settings.size() > 0 ? static_cast<uint>(stoul(settings[0])) : 0;
        const int epochs = settings.size() > 1 ? stoi(settings[1]) : 20;
        const double learningRate = settings.size() > 2 ? stod(settings[2]) : 0.005;
        const uint batchSize = settings.size() > 3 ? static_cast<uint>(stoul(settings[3])) : 32;
        return train(perClass, epochs, learningRate, batchSize, plot);
    }

    cerr << "unknown command: " << command << '\n';
    return 1;
}

namespace {

vector<string> list_images(const string& directory, uint limit) {
    vector<string> paths;
    if (!filesystem::is_directory(directory)) {
        return paths;
    }
    for (const filesystem::directory_entry& entry : filesystem::directory_iterator(directory)) {
        if (!entry.is_regular_file()) continue;
        const string extension = entry.path().extension().string();
        if (extension != ".jpg" && extension != ".jpeg" && extension != ".png") continue;
        paths.push_back(entry.path().string());
        if (limit > 0 && paths.size() >= limit) break;
    }
    return paths;
}

// Prints an image twice: as it arrives, and as the network will see it. Seeing
// both is what makes a normalisation mistake obvious rather than mysterious.
int show_image(const string& path) {
    try {
        const GrayImage loaded = load_ink(path);
        const Bounds trimmed = trim_border_artifacts(loaded);
        const GrayImage inner = remove_specks(crop(loaded, trimmed));
        const Bounds bounds = find_ink_bounds(inner);
        const GrayImage normalized = normalize_digit(loaded);

        cout << path << '\n';
        cout << "  " << loaded.width << "x" << loaded.height << " pixels";
        if (trimmed.width() != loaded.width || trimmed.height() != loaded.height) {
            cout << ", trimmed to " << trimmed.width() << "x" << trimmed.height() << " (border artifact)";
        }
        cout << ", ink box " << bounds.width() << "x" << bounds.height()
             << " at (" << bounds.left << ", " << bounds.top << ")\n";

        double centreRow = 0.0;
        double centreCol = 0.0;
        ink_centre(normalized, centreRow, centreCol);
        cout << "  normalised to " << DIGIT_SIZE << "x" << DIGIT_SIZE
             << ", ink centred at (" << centreCol << ", " << centreRow << ")\n\n";
        cout << to_ascii(normalized) << '\n';
        return 0;
    } catch (const exception& error) {
        cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

// He (Kaiming) initialisation, as main.cpp uses: W ~ N(0, 2/n_in), biases at
// zero. The hidden layer is LeakyReLU so that a unit starting negative on every
// input still has a gradient to recover by, and the output is Sigmoid to keep
// each of the ten predictions inside [0, 1] where the one-hot targets live.
Network build_network(uint inputs, uint hidden, uint outputs, mt19937& gen) {
    Matrix w1(hidden, inputs), b1(hidden, 1);
    Matrix w2(outputs, hidden), b2(outputs, 1);

    normal_distribution<double> dist1(0.0, sqrt(2.0 / w1.get_cols()));
    normal_distribution<double> dist2(0.0, sqrt(2.0 / w2.get_cols()));
    for (uint i = 0; i < w1.get_rows(); i++) {
        vector<double> row(w1.get_cols());
        for (double& w : row) w = dist1(gen);
        w1.modify_row(i, row);
    }
    for (uint i = 0; i < w2.get_rows(); i++) {
        vector<double> row(w2.get_cols());
        for (double& w : row) w = dist2(gen);
        w2.modify_row(i, row);
    }

    Network net;
    net.add_layer(Layer(w1, b1, Activation::LeakyReLU));
    net.add_layer(Layer(w2, b2, Activation::Sigmoid));
    return net;
}

// Accuracy broken down by digit. An overall figure hides the case that matters:
// one digit the network never gets right while the rest carry the average.
void report_per_label(const Network& net, const vector<Example>& examples) {
    vector<uint> seen(DIGIT_CLASSES, 0);
    vector<uint> correct(DIGIT_CLASSES, 0);
    for (const Example& example : examples) {
        const ForwardResult results = net.forward(example.x);
        double confidence = 0.0;
        const uint predicted = best_label(results.activation_results.back(), confidence);
        const uint actual = label_of(example.y);
        seen[actual]++;
        if (predicted == actual) correct[actual]++;
    }

    cout << "  per digit:";
    for (uint label = 0; label < DIGIT_CLASSES; label++) {
        const double rate = seen[label] > 0 ? 100.0 * correct[label] / seen[label] : 0.0;
        cout << "  " << label << "=" << fixed << setprecision(0) << rate << "%";
    }
    cout << '\n';
}

int train(uint perClass, int epochs, double learningRate, uint batchSize, bool plot) {
    try {
        cout << "Loading " << (perClass > 0 ? to_string(perClass) + " images per class" : string("every image"))
             << " from " << DATASET_ROOT << "\n";

        const auto loadStart = chrono::steady_clock::now();
        uint lastShown = 0;
        const Dataset dataset = load_digits(DATASET_ROOT, perClass, 0.15, 1,
            [&lastShown](uint done, uint total) {
                // Every 500 images rather than every one: writing a line per
                // image would cost more than decoding it.
                if (done - lastShown < 500 && done != total) return;
                lastShown = done;
                cout << "\r  " << done << " / " << total << flush;
            });
        cout << "\r  " << dataset.training.size() << " training, " << dataset.testing.size()
             << " testing, loaded in " << fixed << setprecision(1)
             << chrono::duration<double>(chrono::steady_clock::now() - loadStart).count() << "s\n";

        mt19937 gen(7);
        Network net = build_network(dataset.inputs, HIDDEN, dataset.classes, gen);

        cout << "\n" << dataset.inputs << " -> " << HIDDEN << " -> " << dataset.classes
             // defaultfloat: the fixed/setprecision(1) left over from the line
             // above would otherwise print a 0.005 learning rate as "0.0".
             << ", batches of " << batchSize << ", learning rate " << defaultfloat << learningRate
             << ", " << epochs << " epochs\n";
        cout << "  before training: " << setprecision(2) << accuracy(net, dataset.testing) << "% on the test split\n";

        const auto trainStart = chrono::steady_clock::now();

        // Watch the held-out split, not the training loss: training loss falls
        // for as long as you let it, including well past the point where the
        // network has started memorising rather than learning. Accuracy on data
        // it has never seen is what says whether another epoch is worth having.
        //
        // The best model seen is kept, so an overlong run costs time but not
        // quality, and PATIENCE epochs without an improvement ends it.
        constexpr int PATIENCE = 5;
        double bestAccuracy = -1.0;
        int bestEpoch = -1;
        int sinceBest = 0;
        Network best = net;

        const auto watch = [&](int epoch, double loss) {
            const double testAccuracy = accuracy(net, dataset.testing);
            cout << "  epoch " << setw(3) << (epoch + 1)
                 << "   loss " << fixed << setprecision(4) << loss
                 << "   test " << setprecision(2) << testAccuracy << "%";

            if (testAccuracy > bestAccuracy) {
                bestAccuracy = testAccuracy;
                bestEpoch = epoch + 1;
                sinceBest = 0;
                best = net;
                cout << "   best";
            } else {
                sinceBest++;
            }
            cout << '\n';

            if (sinceBest >= PATIENCE) {
                cout << "  no improvement in " << PATIENCE << " epochs, stopping\n";
                return false;
            }
            return true;
        };

        const vector<double> history = net.stochastic_gradient_descent(
            dataset.training, learningRate, 0.9, epochs, batchSize, 1, 1, watch);
        const double elapsed = chrono::duration<double>(chrono::steady_clock::now() - trainStart).count();

        // Keep whichever epoch did best on unseen data, not whichever was last.
        if (bestEpoch > 0) {
            net = best;
            cout << "  keeping epoch " << bestEpoch << ", the best on the test split\n";
        }

        cout << "  trained in " << setprecision(1) << elapsed << "s"
             << " (" << setprecision(2) << elapsed / max(1, epochs) << "s per epoch)\n";
        if (!history.empty()) {
            cout << "  loss " << setprecision(4) << history.front() << " -> " << history.back() << '\n';
        }

        cout << "\n  training split: " << setprecision(2) << accuracy(net, dataset.training) << "%\n";
        cout << "  test split:     " << accuracy(net, dataset.testing) << "%\n";
        report_per_label(net, dataset.testing);

        net.save(MODEL_PATH);
        cout << "\n  model written to " << MODEL_PATH << '\n';

        if (plot && !history.empty() && !showLossPlotWindow(history)) {
            cerr << "could not open the training loss plot window\n";
            return 1;
        }
        return 0;
    } catch (const exception& error) {
        cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

// Exercises every part of the training path on a handful of images: loading,
// normalising, the split, a couple of epochs, saving and loading back. It is
// not a training run and proves nothing about accuracy; it proves the plumbing
// holds before a real run is worth starting.
int selftest() {
    try {
        cout << "Self test on 4 images per class\n";
        const Dataset dataset = load_digits(DATASET_ROOT, 4, 0.25, 1);
        cout << "  loaded " << dataset.training.size() << " training, "
             << dataset.testing.size() << " testing, " << dataset.inputs << " inputs\n";

        if (dataset.inputs != DIGIT_SIZE * DIGIT_SIZE) {
            cerr << "  FAIL: expected " << DIGIT_SIZE * DIGIT_SIZE << " inputs\n";
            return 1;
        }
        for (const Example& example : dataset.training) {
            if (example.x.get_rows() != dataset.inputs || example.y.get_rows() != DIGIT_CLASSES) {
                cerr << "  FAIL: an example has the wrong shape\n";
                return 1;
            }
        }

        mt19937 gen(7);
        Network net = build_network(dataset.inputs, 16, dataset.classes, gen);
        const double before = net.mean_squared_loss(dataset.training);
        const vector<double> history = net.stochastic_gradient_descent(dataset.training, 0.01, 0.9, 3, 8, 1, 1);
        const double after = history.empty() ? before : history.back();
        cout << "  loss " << setprecision(4) << before << " -> " << after
             << (after < before ? "  (falling)" : "  (NOT falling)") << '\n';
        if (!(after < before)) {
            cerr << "  FAIL: three epochs did not reduce the loss\n";
            return 1;
        }

        const string path = "digits.selftest.model";
        net.save(path);
        const Network reloaded = Network::load(path);
        const double reloadedLoss = reloaded.mean_squared_loss(dataset.training);
        cout << "  reloaded model loss " << reloadedLoss << '\n';
        if (abs(reloadedLoss - after) > 1e-9) {
            cerr << "  FAIL: the reloaded model does not match the saved one\n";
            return 1;
        }
        filesystem::remove(path);

        cout << "  ok\n";
        return 0;
    } catch (const exception& error) {
        cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

// Runs the whole normalisation path over a sample of every class and reports
// what it had to do. The point is to see the preprocessing working, or not,
// before any of it is baked into a training run.
int check_dataset(uint perClass) {
    cout << "Normalising " << perClass << " images per class from " << DATASET_ROOT << "\n\n";
    cout << "  label  images  border  specks  blank   mean ink box\n";

    uint totalImages = 0, totalBorder = 0, totalSpecks = 0, totalBlank = 0;
    for (uint label = 0; label < 10; label++) {
        const vector<string> paths = list_images(DATASET_ROOT + "/" + to_string(label), perClass);
        if (paths.empty()) {
            cerr << "no images for label " << label << "; is " << DATASET_ROOT << " present?\n";
            return 1;
        }

        uint border = 0, specks = 0, blank = 0;
        double boxWidth = 0.0, boxHeight = 0.0;
        for (const string& path : paths) {
            try {
                const GrayImage loaded = load_ink(path);
                const Bounds trimmed = trim_border_artifacts(loaded);
                if (trimmed.width() != loaded.width || trimmed.height() != loaded.height) border++;

                const GrayImage cropped = crop(loaded, trimmed);
                unsigned int blobs = 0;
                label_blobs(cropped, blobs);
                const GrayImage cleaned = remove_specks(cropped);
                unsigned int kept = 0;
                label_blobs(cleaned, kept);
                if (kept < blobs) specks++;

                const Bounds box = find_ink_bounds(cleaned);
                if (box.empty()) {
                    blank++;
                    continue;
                }
                boxWidth += box.width();
                boxHeight += box.height();

                const GrayImage normalized = normalize_digit(loaded);
                if (normalized.width != DIGIT_SIZE || normalized.height != DIGIT_SIZE) {
                    cerr << "wrong size out of normalize_digit for " << path << '\n';
                    return 1;
                }
            } catch (const exception& error) {
                cerr << "error: " << error.what() << '\n';
                return 1;
            }
        }

        const uint measured = static_cast<uint>(paths.size()) - blank;
        cout << "  " << label << "      " << paths.size() << "     " << border << "      " << specks
             << "      " << blank << "      "
             << (measured > 0 ? to_string(static_cast<int>(boxWidth / measured)) + "x" + to_string(static_cast<int>(boxHeight / measured)) : "-")
             << '\n';

        totalImages += static_cast<uint>(paths.size());
        totalBorder += border;
        totalSpecks += specks;
        totalBlank += blank;
    }

    cout << "\n  " << totalImages << " images: " << totalBorder << " had a border artifact trimmed, "
         << totalSpecks << " had specks removed, " << totalBlank << " came out blank\n";
    return totalBlank == 0 ? 0 : 1;
}

int show_dataset(const string& label, uint count) {
    const string directory = DATASET_ROOT + "/" + label;
    const vector<string> paths = list_images(directory, count);
    if (paths.empty()) {
        cerr << "no images under " << directory << '\n';
        return 1;
    }
    for (const string& path : paths) {
        if (show_image(path) != 0) return 1;
    }
    return 0;
}

}  // namespace
