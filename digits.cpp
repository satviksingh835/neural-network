// Recognises handwritten digits.
//
//     make digits
//     ./digits show <image>          print one image as the network will see it
//     ./digits show <label> <count>  the same, for images from the dataset
//
// More subcommands follow once there is a trained model to use.

#include "Image.hpp"

#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
using namespace std;
typedef unsigned int uint;

namespace {

// Where the dataset sits: one directory per label, named by the label.
const string DATASET_ROOT = "archive";

vector<string> list_images(const string& directory, uint limit);
int show_image(const string& path);
int show_dataset(const string& label, uint count);
int check_dataset(uint perClass);

}  // namespace

int main(int argc, char** argv) {
    const vector<string> arguments(argv + 1, argv + argc);
    if (arguments.empty()) {
        cerr << "usage: digits show <image>\n"
             << "       digits show <label> <count>\n";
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
