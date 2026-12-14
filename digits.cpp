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
#include "Segment.hpp"

#include <algorithm>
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

// Below this, the output the network settled on was barely ahead of the others.
// A sigmoid output near 0.5 means it is unconvinced, and that usually means the
// segment it was handed was not a clean digit.
constexpr double WEAK_CONFIDENCE = 0.5;

vector<string> list_images(const string& directory, uint limit);
int show_image(const string& path);
int show_dataset(const string& label, uint count);
int check_dataset(uint perClass);
int train(uint perClass, int epochs, double learningRate, uint batchSize, bool plot);
int selftest();
int make_sheet(const string& path, const string& wanted, unsigned int seed);
int train_combined(uint didaPerClass, int epochs, double learningRate, uint batchSize);
int read_number(const string& path, bool art);
int dump_segments(const string& path, const string& directory);
Network build_network(uint inputs, uint hidden, uint outputs, mt19937& gen);
void report_per_label(const Network& net, const vector<Example>& examples);

}  // namespace

int main(int argc, char** argv) {
    const vector<string> arguments(argv + 1, argv + argc);
    if (arguments.empty()) {
        cerr << "usage: digits read <image> [--art]\n"
             << "       digits sheet <out.png> [number] [seed]\n"
             << "       digits train [per_class] [epochs] [learning_rate] [batch_size] [--no-plot]\n"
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
    if (command == "train-combined") {
        const uint didaPerClass = arguments.size() > 1 ? static_cast<uint>(stoul(arguments[1])) : 2500;
        const int epochs = arguments.size() > 2 ? stoi(arguments[2]) : 60;
        const double learningRate = arguments.size() > 3 ? stod(arguments[3]) : 0.005;
        const uint batchSize = arguments.size() > 4 ? static_cast<uint>(stoul(arguments[4])) : 32;
        return train_combined(didaPerClass, epochs, learningRate, batchSize);
    }
    if (command == "read" && arguments.size() >= 2) {
        const bool art = find(arguments.begin(), arguments.end(), "--art") != arguments.end();
        return read_number(arguments[1], art);
    }
    if (command == "dump" && arguments.size() == 3) {
        return dump_segments(arguments[1], arguments[2]);
    }
    if (command == "sheet" && arguments.size() >= 2) {
        const string wanted = arguments.size() > 2 ? arguments[2] : string();
        const uint seed = arguments.size() > 3 ? static_cast<uint>(stoul(arguments[3])) : 0;
        return make_sheet(arguments[1], wanted, seed);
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
        // 8 rather than 5: on a 3,000-image probe the gains arrived every five
        // or six epochs, slowing but never stopping, and a patience of 5 ended
        // a run that was still learning.
        constexpr int PATIENCE = 8;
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
            // Flushed, not just newlined: redirected to a file, stdout is
            // block buffered, so a long run would show nothing until its
            // buffer filled and there would be no way to watch it.
            cout << endl;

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

        // Keep the model this one replaces. A short run started to check
        // something unrelated will otherwise quietly overwrite the result of a
        // long one, and the only sign is the demo suddenly reading badly.
        if (filesystem::exists(MODEL_PATH)) {
            const string previous = MODEL_PATH + ".previous";
            filesystem::remove(previous);
            filesystem::rename(MODEL_PATH, previous);
            cout << "\n  previous model kept as " << previous << '\n';
        } else {
            cout << '\n';
        }
        net.save(MODEL_PATH);
        cout << "  model written to " << MODEL_PATH << '\n';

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

// Trains on several datasets at once and validates on writers none of them
// contain.
//
// The previous model scored 92.94% on a split of archive/ and 64% on CVL's
// unseen writers. That 29 point gap is the whole point of this: a split taken
// from inside one dataset shares its writers between training and testing, so
// what it measures is the network recognising a hand it already knows.
int train_combined(uint didaPerClass, int epochs, double learningRate, uint batchSize) {
    try {
        const string DIDA_ROOT = "archive 2/250000/250000_Final";
        vector<DigitSource> sources;
        sources.push_back({DATASET_ROOT, DigitLayout::DirectoryPerLabel, 0, "archive"});
        if (filesystem::is_directory("cvl-single-digits/train")) {
            sources.push_back({"cvl-single-digits/train", DigitLayout::LabelInFilename, 0, "CVL train"});
        }
        if (filesystem::is_directory(DIDA_ROOT)) {
            sources.push_back({DIDA_ROOT, DigitLayout::DirectoryPerLabel, didaPerClass, "DIDA"});
        }

        cout << "Training sources:\n";
        for (const DigitSource& source : sources) {
            cout << "  " << left << setw(12) << source.name << source.root
                 << (source.per_class > 0 ? "  (capped at " + to_string(source.per_class) + " per class)" : "")
                 << '\n';
        }

        uint lastShown = 0;
        const auto show = [&lastShown](uint done, uint total) {
            if (done - lastShown < 2000 && done != total) return;
            lastShown = done;
            cout << "\r  loading " << done << " / " << total << flush;
        };

        const auto loadStart = chrono::steady_clock::now();
        const Dataset training = load_digit_sources(sources, 1, show);
        cout << "\r  " << training.training.size() << " training images loaded in "
             << fixed << setprecision(1)
             << chrono::duration<double>(chrono::steady_clock::now() - loadStart).count() << "s\n";

        // Validation is CVL's own validation split, which its readme states is
        // written by different people than its training split.
        if (!filesystem::is_directory("cvl-single-digits/valid")) {
            cerr << "error: cvl-single-digits/valid is needed to validate on unseen writers\n";
            return 1;
        }
        const Dataset validation = load_digit_sources({{"cvl-single-digits/valid", DigitLayout::LabelInFilename, 0, "CVL valid"}}, 2);
        cout << "  " << validation.training.size() << " validation images, writers in none of the above\n";

        mt19937 gen(7);
        Network net = build_network(training.inputs, HIDDEN, DIGIT_CLASSES, gen);
        cout << "\n" << training.inputs << " -> " << HIDDEN << " -> " << DIGIT_CLASSES
             << ", batches of " << batchSize << ", learning rate " << defaultfloat << learningRate
             << ", at most " << epochs << " epochs\n";
        cout << "  before training: " << fixed << setprecision(2)
             << accuracy(net, validation.training) << "% on unseen writers\n";

        constexpr int PATIENCE = 8;
        double bestAccuracy = -1.0;
        int bestEpoch = -1;
        int sinceBest = 0;
        Network best = net;

        const auto watch = [&](int epoch, double loss) {
            const double unseen = accuracy(net, validation.training);
            cout << "  epoch " << setw(3) << (epoch + 1)
                 << "   loss " << fixed << setprecision(4) << loss
                 << "   unseen writers " << setprecision(2) << unseen << "%";
            if (unseen > bestAccuracy) {
                bestAccuracy = unseen;
                bestEpoch = epoch + 1;
                sinceBest = 0;
                best = net;
                cout << "   best";
            } else {
                sinceBest++;
            }
            // Flushed, not just newlined: redirected to a file, stdout is
            // block buffered, so a long run would show nothing until its
            // buffer filled and there would be no way to watch it.
            cout << endl;
            if (sinceBest >= PATIENCE) {
                cout << "  no improvement in " << PATIENCE << " epochs, stopping\n";
                return false;
            }
            return true;
        };

        const auto trainStart = chrono::steady_clock::now();
        const vector<double> history = net.stochastic_gradient_descent(
            training.training, learningRate, 0.9, epochs, batchSize, 1, 1, watch);
        const double elapsed = chrono::duration<double>(chrono::steady_clock::now() - trainStart).count();

        if (bestEpoch > 0) {
            net = best;
            cout << "  keeping epoch " << bestEpoch << ", the best on unseen writers\n";
        }
        cout << "  trained in " << setprecision(1) << elapsed << "s\n";
        if (!history.empty()) {
            cout << "  loss " << setprecision(4) << history.front() << " -> " << history.back() << '\n';
        }

        cout << "\n  training set:   " << setprecision(2) << accuracy(net, training.training) << "%\n";
        cout << "  unseen writers: " << accuracy(net, validation.training) << "%\n";
        report_per_label(net, validation.training);

        if (filesystem::exists(MODEL_PATH)) {
            const string previous = MODEL_PATH + ".previous";
            filesystem::remove(previous);
            filesystem::rename(MODEL_PATH, previous);
            cout << "\n  previous model kept as " << previous << '\n';
        } else {
            cout << '\n';
        }
        net.save(MODEL_PATH);
        cout << "  model written to " << MODEL_PATH << '\n';
        return 0;
    } catch (const exception& error) {
        cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

// Builds a page of digits from the dataset, so the whole reading path can be
// tested before a photograph of real handwriting exists. The digits are laid
// out with clear gaps between them, which is the case the segmenter handles;
// a photograph of touching handwriting is a harder case and a known limit.
int make_sheet(const string& path, const string& wanted, unsigned int seed) {
    try {
        // A given seed draws the same digit images at the same sizes, so a
        // sheet that segments wrongly can be looked at twice.
        mt19937 gen(seed != 0 ? seed : random_device{}());

        string number = wanted;
        if (number.empty()) {
            uniform_int_distribution<int> length(4, 6);
            uniform_int_distribution<int> digit(0, 9);
            const int count = length(gen);
            for (int i = 0; i < count; i++) number += static_cast<char>('0' + digit(gen));
        }
        for (char c : number) {
            if (c < '0' || c > '9') {
                cerr << "error: '" << number << "' is not a number\n";
                return 1;
            }
        }

        // Generous margins and spacing: the point is a clean sheet, not a hard
        // one. Scale is per digit so they are not all the same size, which a
        // real hand would not be either.
        constexpr uint CELL = 160;
        constexpr uint GAP = 40;
        constexpr uint MARGIN = 60;
        const uint width = MARGIN * 2 + static_cast<uint>(number.size()) * CELL + (static_cast<uint>(number.size()) - 1) * GAP;
        const uint height = MARGIN * 2 + CELL;
        GrayImage sheet(width, height);

        uniform_real_distribution<double> scale(0.72, 1.0);
        uniform_int_distribution<int> jitter(-18, 18);

        for (size_t i = 0; i < number.size(); i++) {
            const string directory = DATASET_ROOT + "/" + string(1, number[i]);
            const vector<string> paths = list_images(directory, 0);
            if (paths.empty()) {
                cerr << "error: no images under " << directory << '\n';
                return 1;
            }
            uniform_int_distribution<size_t> pick(0, paths.size() - 1);
            const GrayImage source = load_ink(paths[pick(gen)]);

            // Through the same crop and speck removal the training images get,
            // so a dataset border bar does not end up drawn onto the sheet.
            const GrayImage cleaned = remove_specks(crop(source, trim_border_artifacts(source)));
            const Bounds box = find_ink_bounds(cleaned);
            if (box.empty()) continue;
            const GrayImage tight = crop(cleaned, box);

            const double factor = CELL * scale(gen) / max(tight.width, tight.height);
            const GrayImage drawn = scale_to(tight,
                                             max(1u, static_cast<uint>(tight.width * factor)),
                                             max(1u, static_cast<uint>(tight.height * factor)));

            const int left = static_cast<int>(MARGIN + i * (CELL + GAP) + (CELL - drawn.width) / 2) + jitter(gen);
            const int top = static_cast<int>(MARGIN + (CELL - drawn.height) / 2) + jitter(gen);
            for (uint row = 0; row < drawn.height; row++) {
                for (uint col = 0; col < drawn.width; col++) {
                    const int pageRow = top + static_cast<int>(row);
                    const int pageCol = left + static_cast<int>(col);
                    if (pageRow < 0 || pageCol < 0 || pageRow >= static_cast<int>(height) || pageCol >= static_cast<int>(width)) continue;
                    double& target = sheet.at(static_cast<uint>(pageRow), static_cast<uint>(pageCol));
                    target = max(target, drawn.at(row, col));
                }
            }
        }

        save_ink_png(sheet, path);
        cout << "wrote " << path << " (" << width << "x" << height << ") showing " << number << '\n';
        return 0;
    } catch (const exception& error) {
        cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

// The framings each digit is shown in: as it came, then shifted a pixel each
// way and turned a few degrees either side. Small enough that every one is
// still plainly the same digit, which is the point: where the network is sure,
// they agree and the average changes nothing, and where it is not, they
// disagree and the average is steadier than any single one of them.
struct Nudge { double col; double row; double degrees; };
const vector<Nudge> VIEWS = {
    {0.0, 0.0, 0.0},
    {-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0},
    {0.0, -1.0, 0.0}, {0.0, 1.0, 0.0},
    {0.0, 0.0, -7.0}, {0.0, 0.0, 7.0},
};

// Averages the network's answer over those framings.
Matrix classify(const Network& net, const GrayImage& digit) {
    Matrix total(DIGIT_CLASSES, 1);
    for (const Nudge& view : VIEWS) {
        const GrayImage framed = (view.col == 0.0 && view.row == 0.0 && view.degrees == 0.0)
            ? digit : nudge(digit, view.col, view.row, view.degrees);
        const ForwardResult results = net.forward(to_column(framed));
        total += results.activation_results.back();
    }
    return total * (1.0 / VIEWS.size());
}

// Writes each segmented digit out as a 28x28 image, in reading order.
//
// Here so that a different classifier can be measured on exactly the segments
// this one is given. Comparing two classifiers that each did their own
// segmenting would say nothing about either.
int dump_segments(const string& path, const string& directory) {
    try {
        const GrayImage page = load_ink(path);
        const vector<Segment> segments = segment_digits(page);
        filesystem::create_directories(directory);
        for (size_t i = 0; i < segments.size(); i++) {
            char name[32];
            snprintf(name, sizeof(name), "%02zu.png", i);
            save_ink_png(segments[i].digit, directory + "/" + name);
        }
        cout << segments.size() << '\n';
        return 0;
    } catch (const exception& error) {
        cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

// The demo: find the digits on a page, read each one, print the number.
int read_number(const string& path, bool art) {
    try {
        if (!filesystem::exists(MODEL_PATH)) {
            cerr << "error: no model at " << MODEL_PATH << "; run `digits train` first\n";
            return 1;
        }
        const Network net = Network::load(MODEL_PATH);
        const GrayImage page = load_ink(path);
        const vector<Segment> segments = segment_digits(page);

        if (segments.empty()) {
            cerr << "found no digits in " << path << '\n';
            return 1;
        }

        string number;
        vector<double> confidences;
        for (const Segment& segment : segments) {
            const Matrix averaged = classify(net, segment.digit);
            double confidence = 0.0;
            const uint predicted = best_label(averaged, confidence);
            number += static_cast<char>('0' + predicted);
            confidences.push_back(confidence);
        }

        cout << '\n' << number << "\n\n";

        cout << "  " << left << setw(8) << "digit" << setw(16) << "position"
             << setw(14) << "size" << "confidence\n";
        for (size_t i = 0; i < segments.size(); i++) {
            const Bounds& box = segments[i].bounds;
            cout << "  " << setw(8) << number[i]
                 << setw(16) << ("x=" + to_string(box.left) + ",y=" + to_string(box.top))
                 << setw(14) << (to_string(box.width()) + "x" + to_string(box.height()))
                 << fixed << setprecision(2) << confidences[i]
                 // Marked rather than hidden: the digit is still the best guess
                 // available, but it is the one to doubt if the number is wrong.
                 << (confidences[i] < WEAK_CONFIDENCE ? "   unsure" : "") << '\n';
        }

        // A low confidence is the signal worth acting on: it says the network
        // was unsure, which usually means the segment it was given was not a
        // clean digit.
        const double weakest = *min_element(confidences.begin(), confidences.end());
        if (weakest < WEAK_CONFIDENCE) {
            cout << "\n  the weakest reading is " << setprecision(2) << weakest
                 << "; run again with --art to see what the network was given\n";
        }

        if (art) {
            for (size_t i = 0; i < segments.size(); i++) {
                cout << "\n  read as " << number[i] << ", confidence "
                     << fixed << setprecision(2) << confidences[i] << '\n';
                cout << to_ascii(segments[i].digit);
            }
        }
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
