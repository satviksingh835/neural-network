// Decoding lives here so that stb_image.h, which is eight thousand lines, is
// included once rather than by every file that touches an image.

#include "Image.hpp"

#include <stdexcept>
#include <vector>

#include "stb/stb_image.h"
#include "stb/stb_image_write.h"

GrayImage load_ink(const std::string& path) {
    int width = 0;
    int height = 0;
    int channels = 0;
    // 1 asks stb for a single greyscale channel, whatever the file holds, so
    // colour photographs and the dataset's RGB jpegs arrive the same way.
    unsigned char* decoded = stbi_load(path.c_str(), &width, &height, &channels, 1);
    if (decoded == nullptr) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error("could not read image " + path + ": " + (reason != nullptr ? reason : "unknown"));
    }
    if (width <= 0 || height <= 0) {
        stbi_image_free(decoded);
        throw std::runtime_error("image " + path + " has no pixels");
    }

    GrayImage image(static_cast<unsigned int>(width), static_cast<unsigned int>(height));
    for (size_t i = 0; i < image.pixels.size(); i++) {
        // Inverted: the dataset is dark ink on white paper, and the network
        // should see ink as signal rather than as the absence of it.
        image.pixels[i] = 1.0 - decoded[i] / 255.0;
    }
    stbi_image_free(decoded);
    return image;
}

void save_ink_png(const GrayImage& image, const std::string& path) {
    if (image.empty()) {
        throw std::runtime_error("cannot write an empty image to " + path);
    }

    std::vector<unsigned char> bytes(image.pixels.size());
    for (size_t i = 0; i < bytes.size(); i++) {
        // Back to dark ink on white paper, the way load_ink found it.
        const double value = 1.0 - image.pixels[i];
        const double clamped = value < 0.0 ? 0.0 : (value > 1.0 ? 1.0 : value);
        bytes[i] = static_cast<unsigned char>(clamped * 255.0 + 0.5);
    }

    const int written = stbi_write_png(path.c_str(), static_cast<int>(image.width), static_cast<int>(image.height),
                                       1, bytes.data(), static_cast<int>(image.width));
    if (written == 0) {
        throw std::runtime_error("could not write " + path);
    }
}
