// Decoding lives here so that stb_image.h, which is eight thousand lines, is
// included once rather than by every file that touches an image.

#include "Image.hpp"

#include <stdexcept>

#include "stb/stb_image.h"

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
