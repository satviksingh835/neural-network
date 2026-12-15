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
    // Grey plus alpha, whatever the file holds, so colour photographs, the
    // dataset's RGB jpegs and a cut-out PNG all arrive the same way.
    //
    // Asking for grey alone drops the alpha, and a transparent pixel is
    // usually black underneath: a digit cut out of its background then arrives
    // as a sheet of ink with the digit invisible inside it.
    unsigned char* decoded = stbi_load(path.c_str(), &width, &height, &channels, 2);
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
        const double grey = decoded[i * 2] / 255.0;
        const double alpha = decoded[i * 2 + 1] / 255.0;
        // Laid over white, so that whatever was transparent reads as paper.
        const double overWhite = grey * alpha + (1.0 - alpha);
        // Inverted: the dataset is dark ink on white paper, and the network
        // should see ink as signal rather than as the absence of it.
        image.pixels[i] = 1.0 - overWhite;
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
