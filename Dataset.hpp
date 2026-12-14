#pragma once

#include <algorithm>
#include <filesystem>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "Image.hpp"
#include "Matrix.hpp"
#include "Network.hpp"

// Loading the handwritten digit images into Examples the Network can train on.
//
// The layout expected under `root` is one directory per label, named by the
// label itself:
//
//     root/0/*.jpg   root/1/*.jpg   ...   root/9/*.jpg

inline constexpr unsigned int DIGIT_CLASSES = 10;

struct Dataset {
    std::vector<Example> training;
    std::vector<Example> testing;
    unsigned int inputs = 0;
    unsigned int classes = DIGIT_CLASSES;
    // How many images were read for each label, before the split.
    std::vector<unsigned int> per_label;
};

// Where a labelled digit image sits, and how its label is written down. The
// datasets disagree: archive/ and DIDA put each label in its own directory,
// while CVL names the file after it.
enum class DigitLayout {
    DirectoryPerLabel,  // root/7/anything.jpg
    LabelInFilename     // root/7-0042-03-01.png
};

struct DigitSource {
    std::string root;
    DigitLayout layout = DigitLayout::DirectoryPerLabel;
    unsigned int per_class = 0;  // 0 reads everything
    std::string name;            // for reporting
};

// Every labelled image a source offers, paired with its label.
inline std::vector<std::pair<std::string, unsigned int>> list_labeled_images(const DigitSource& source) {
    std::vector<std::pair<std::string, unsigned int>> found;
    const auto usable = [](const std::filesystem::path& path) {
        const std::string extension = path.extension().string();
        return extension == ".jpg" || extension == ".jpeg" || extension == ".png";
    };

    if (source.layout == DigitLayout::DirectoryPerLabel) {
        for (unsigned int label = 0; label < DIGIT_CLASSES; label++) {
            const std::string directory = source.root + "/" + std::to_string(label);
            if (!std::filesystem::is_directory(directory)) continue;
            for (const auto& entry : std::filesystem::directory_iterator(directory)) {
                if (entry.is_regular_file() && usable(entry.path())) {
                    found.emplace_back(entry.path().string(), label);
                }
            }
        }
    } else {
        if (!std::filesystem::is_directory(source.root)) return found;
        for (const auto& entry : std::filesystem::directory_iterator(source.root)) {
            if (!entry.is_regular_file() || !usable(entry.path())) continue;
            const std::string stem = entry.path().filename().string();
            // The label is everything before the first dash. More than one
            // character means a digit string, which is not a labelled digit.
            const size_t dash = stem.find('-');
            if (dash != 1) continue;
            const char digit = stem[0];
            if (digit < '0' || digit > '9') continue;
            found.emplace_back(entry.path().string(), static_cast<unsigned int>(digit - '0'));
        }
    }
    return found;
}

// The target the network is trained towards: 1.0 in the row for this label and
// 0.0 everywhere else.
inline Matrix one_hot(unsigned int label, unsigned int classes = DIGIT_CLASSES) {
    if (label >= classes) {
        throw std::invalid_argument("label " + std::to_string(label) + " is outside the class count");
    }
    Matrix target(classes, 1);
    target[label][0] = 1.0;
    return target;
}

inline std::vector<std::string> list_digit_images(const std::string& directory) {
    std::vector<std::string> paths;
    if (!std::filesystem::is_directory(directory)) {
        return paths;
    }
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(directory)) {
        if (!entry.is_regular_file()) continue;
        const std::string extension = entry.path().extension().string();
        if (extension != ".jpg" && extension != ".jpeg" && extension != ".png") continue;
        paths.push_back(entry.path().string());
    }
    // directory_iterator gives no order of its own, so sort: without this the
    // same seed would pick different images on a different machine.
    std::sort(paths.begin(), paths.end());
    return paths;
}

// Reads up to per_class images from every label, normalises each one, and
// splits them into a training and a testing set.
//
// The split is taken per label rather than over the whole pile, so both sets
// hold every digit in the proportion the dataset has them; a split over the
// shuffled whole can leave a class thin in the test set purely by chance, and
// the accuracy it reports then says more about the draw than the network.
//
// per_class of 0 reads everything. progress, if given, is called with the
// number of images read so far and the total expected.
inline Dataset load_digits(const std::string& root,
                           unsigned int per_class = 0,
                           double test_fraction = 0.15,
                           unsigned int seed = 1,
                           const std::function<void(unsigned int, unsigned int)>& progress = nullptr) {
    if (test_fraction < 0.0 || test_fraction >= 1.0) {
        throw std::invalid_argument("the test fraction must be at least 0 and below 1");
    }

    std::vector<std::vector<std::string>> chosen(DIGIT_CLASSES);
    unsigned int expected = 0;
    for (unsigned int label = 0; label < DIGIT_CLASSES; label++) {
        std::vector<std::string> paths = list_digit_images(root + "/" + std::to_string(label));
        if (paths.empty()) {
            throw std::runtime_error("no images found for label " + std::to_string(label) + " under " + root);
        }
        // Shuffle before capping, so a smaller run is a fair sample of the
        // class rather than whichever files sort first.
        std::mt19937 gen(seed + label);
        std::shuffle(paths.begin(), paths.end(), gen);
        if (per_class > 0 && paths.size() > per_class) {
            paths.resize(per_class);
        }
        expected += static_cast<unsigned int>(paths.size());
        chosen[label] = std::move(paths);
    }

    Dataset dataset;
    dataset.inputs = DIGIT_SIZE * DIGIT_SIZE;
    dataset.per_label.assign(DIGIT_CLASSES, 0);

    unsigned int done = 0;
    for (unsigned int label = 0; label < DIGIT_CLASSES; label++) {
        const Matrix target = one_hot(label);
        std::vector<Example> examples;
        examples.reserve(chosen[label].size());

        for (const std::string& path : chosen[label]) {
            const GrayImage normalized = normalize_digit(load_ink(path));
            examples.push_back({to_column(normalized), target});
            done++;
            if (progress) progress(done, expected);
        }

        const size_t testCount = static_cast<size_t>(examples.size() * test_fraction);
        for (size_t i = 0; i < examples.size(); i++) {
            if (i < testCount) {
                dataset.testing.push_back(std::move(examples[i]));
            } else {
                dataset.training.push_back(std::move(examples[i]));
            }
        }
        dataset.per_label[label] = static_cast<unsigned int>(chosen[label].size());
    }

    // The training set is still grouped by label at this point. Full-batch
    // training would not care, but a mini-batch walking it in order would see
    // whole batches of a single digit and lurch towards it.
    std::mt19937 gen(seed);
    std::shuffle(dataset.training.begin(), dataset.training.end(), gen);
    std::shuffle(dataset.testing.begin(), dataset.testing.end(), gen);
    return dataset;
}

// How many altered copies of each image to add to the training set.
//
// A hand varies between one writing of a digit and the next, and the network
// only ever sees each image once as it was scanned. Shifting, turning and
// scaling it slightly makes more of the same digit without needing more paper,
// and teaches the network that a digit is a shape rather than a position.
inline constexpr unsigned int AUGMENTED_COPIES = 2;

// Reads several sources into one training set, capping each per class so that
// a large source does not drown a small one.
//
// Everything read here is training data. Validation is a source of its own,
// read the same way, so that it can be writers the network has never seen:
// a split taken from inside one dataset shares its writers between both
// halves, and the accuracy it reports is the network recognising a hand it
// was trained on rather than recognising digits.
inline Dataset load_digit_sources(const std::vector<DigitSource>& sources,
                                  unsigned int seed = 1,
                                  const std::function<void(unsigned int, unsigned int)>& progress = nullptr,
                                  unsigned int augmented = 0) {
    Dataset dataset;
    dataset.inputs = DIGIT_SIZE * DIGIT_SIZE;
    dataset.per_label.assign(DIGIT_CLASSES, 0);

    std::vector<std::pair<std::string, unsigned int>> chosen;
    unsigned int offset = 0;
    for (const DigitSource& source : sources) {
        std::vector<std::pair<std::string, unsigned int>> found = list_labeled_images(source);
        if (found.empty()) {
            throw std::runtime_error("no labelled images under " + source.root);
        }
        // Sorted before shuffling: directory order is not promised, so without
        // this the same seed picks different images on a different machine.
        std::sort(found.begin(), found.end());

        std::vector<std::vector<std::string>> byLabel(DIGIT_CLASSES);
        for (const auto& entry : found) byLabel[entry.second].push_back(entry.first);

        for (unsigned int label = 0; label < DIGIT_CLASSES; label++) {
            std::mt19937 gen(seed + offset + label);
            std::shuffle(byLabel[label].begin(), byLabel[label].end(), gen);
            if (source.per_class > 0 && byLabel[label].size() > source.per_class) {
                byLabel[label].resize(source.per_class);
            }
            for (const std::string& path : byLabel[label]) {
                chosen.emplace_back(path, label);
            }
        }
        offset += DIGIT_CLASSES;
    }

    const unsigned int expected = static_cast<unsigned int>(chosen.size());
    unsigned int done = 0;
    std::mt19937 shake(seed + 991);
    std::uniform_real_distribution<double> shift(-2.0, 2.0);
    std::uniform_real_distribution<double> turn(-10.0, 10.0);
    for (const auto& entry : chosen) {
        const GrayImage normalized = normalize_digit(load_ink(entry.first));
        const Matrix target = one_hot(entry.second);
        dataset.training.push_back({to_column(normalized), target});
        dataset.per_label[entry.second]++;

        for (unsigned int copy = 0; copy < augmented; copy++) {
            const GrayImage altered = nudge(normalized, shift(shake), shift(shake), turn(shake));
            dataset.training.push_back({to_column(altered), target});
        }

        done++;
        if (progress) progress(done, expected);
    }

    std::mt19937 gen(seed);
    std::shuffle(dataset.training.begin(), dataset.training.end(), gen);
    return dataset;
}

// The label the network thinks an input is: the output row with the largest
// activation, with its value as a rough confidence.
inline unsigned int best_label(const Matrix& prediction, double& confidence) {
    unsigned int best = 0;
    for (unsigned int i = 1; i < prediction.get_rows(); i++) {
        if (prediction[i][0] > prediction[best][0]) best = i;
    }
    confidence = prediction[best][0];
    return best;
}

inline unsigned int label_of(const Matrix& target) {
    double ignored = 0.0;
    return best_label(target, ignored);
}

inline double accuracy(const Network& net, const std::vector<Example>& examples) {
    if (examples.empty()) {
        return 0.0;
    }
    unsigned int correct = 0;
    for (const Example& example : examples) {
        // Hold the result: a reference bound to .back() of a temporary dies at
        // the end of the statement.
        const ForwardResult results = net.forward(example.x);
        double confidence = 0.0;
        if (best_label(results.activation_results.back(), confidence) == label_of(example.y)) {
            correct++;
        }
    }
    return 100.0 * correct / examples.size();
}
