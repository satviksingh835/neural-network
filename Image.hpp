#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "Matrix.hpp"

// Greyscale images held as ink intensity: 1.0 is a fully inked pixel and 0.0 is
// blank paper. The dataset is dark ink on white, so loading inverts; carrying
// ink as the high value means a blank pixel contributes nothing to the first
// weighted sum, which is what the network should see.

// The network's input is a DIGIT_SIZE by DIGIT_SIZE field. The digit itself is
// scaled into DIGIT_BOX and centred in it, leaving a margin: MNIST does the
// same, and it means a stroke near the edge is not clipped by a slightly
// different crop.
inline constexpr unsigned int DIGIT_SIZE = 28;
inline constexpr unsigned int DIGIT_BOX = 20;

// Pixels at or above this count as ink when looking for a digit's extent.
inline constexpr double INK_THRESHOLD = 0.35;

// An edge row or column this thoroughly inked is taken to be a scanning
// artifact rather than part of a digit. Around one image in six in the dataset
// carries a solid black bar down one side, left over from how the sheets were
// cut, and the rate differs sharply by class: roughly a third of the zeros
// against one in fifteen of the ones. Left in, it would widen the ink box to
// the whole frame and shrink the digit inside it, and worse, it is a feature
// the network could learn instead of the digit's shape.
inline constexpr double BORDER_INK_FRACTION = 0.8;

struct GrayImage {
    unsigned int width = 0;
    unsigned int height = 0;
    std::vector<double> pixels;

    GrayImage() = default;
    GrayImage(unsigned int width, unsigned int height)
        : width(width), height(height), pixels(static_cast<size_t>(width) * height, 0.0) {}

    double& at(unsigned int row, unsigned int col) { return pixels[static_cast<size_t>(row) * width + col]; }
    double at(unsigned int row, unsigned int col) const { return pixels[static_cast<size_t>(row) * width + col]; }
    bool empty() const { return width == 0 || height == 0; }
};

// A half-open pixel rectangle: rows [top, bottom) and columns [left, right).
struct Bounds {
    unsigned int left = 0;
    unsigned int top = 0;
    unsigned int right = 0;
    unsigned int bottom = 0;

    unsigned int width() const { return right > left ? right - left : 0; }
    unsigned int height() const { return bottom > top ? bottom - top : 0; }
    bool empty() const { return width() == 0 || height() == 0; }
};

// Declared here and defined in Image.cpp so that stb_image's header, which is
// enormous, is not pulled into every translation unit that handles an image.
GrayImage load_ink(const std::string& path);

// Writes the image back out as a PNG, converting ink intensity to dark pixels
// on white paper so the file looks like what it came from. Used to build test
// sheets; the network never reads one back through this.
void save_ink_png(const GrayImage& image, const std::string& path);

// Stretches the image so its faintest pixel is blank and its darkest is full
// ink.
//
// Datasets disagree wildly about contrast: the images under archive/ average
// 244 of 255, near-white paper, while DIDA's historical scans average 130 and
// CVL's pencil sits somewhere between. A fixed ink threshold cannot serve all
// three, and training on their mixture without this teaches the network that
// one source's paper is another source's ink.
//
// An image with almost no range is left alone: it holds no digit, and
// stretching it would turn its noise into strokes.
inline GrayImage normalize_contrast(const GrayImage& image, double minimumRange = 0.1) {
    if (image.empty()) {
        return image;
    }
    double lowest = image.pixels[0];
    double highest = image.pixels[0];
    for (double value : image.pixels) {
        lowest = std::min(lowest, value);
        highest = std::max(highest, value);
    }
    if (highest - lowest < minimumRange) {
        return image;
    }

    GrayImage stretched = image;
    const double scale = 1.0 / (highest - lowest);
    for (double& value : stretched.pixels) {
        value = (value - lowest) * scale;
    }
    return stretched;
}

// Peels off edge rows and columns that are almost entirely ink, which is what a
// scanning bar looks like and what a digit does not: a stroke reaching the edge
// of the frame touches part of it, not nearly all of it. Works inwards from all
// four sides until the outermost line of each is a plausible part of an image.
inline Bounds trim_border_artifacts(const GrayImage& image, double threshold = INK_THRESHOLD) {
    Bounds bounds{0, 0, image.width, image.height};
    if (image.empty()) {
        return bounds;
    }

    const auto rowInkFraction = [&](unsigned int row, const Bounds& within) {
        unsigned int inked = 0;
        for (unsigned int col = within.left; col < within.right; col++) {
            if (image.at(row, col) >= threshold) inked++;
        }
        return within.width() > 0 ? static_cast<double>(inked) / within.width() : 0.0;
    };
    const auto colInkFraction = [&](unsigned int col, const Bounds& within) {
        unsigned int inked = 0;
        for (unsigned int row = within.top; row < within.bottom; row++) {
            if (image.at(row, col) >= threshold) inked++;
        }
        return within.height() > 0 ? static_cast<double>(inked) / within.height() : 0.0;
    };

    bool trimming = true;
    while (trimming && bounds.width() > 2 && bounds.height() > 2) {
        trimming = false;
        if (rowInkFraction(bounds.top, bounds) >= BORDER_INK_FRACTION) {
            bounds.top++;
            trimming = true;
        }
        if (rowInkFraction(bounds.bottom - 1, bounds) >= BORDER_INK_FRACTION) {
            bounds.bottom--;
            trimming = true;
        }
        if (colInkFraction(bounds.left, bounds) >= BORDER_INK_FRACTION) {
            bounds.left++;
            trimming = true;
        }
        if (colInkFraction(bounds.right - 1, bounds) >= BORDER_INK_FRACTION) {
            bounds.right--;
            trimming = true;
        }
    }
    return bounds;
}

// Labels each run of touching ink pixels and returns, for every pixel, which
// blob it belongs to; 0 means no ink. Pixels touch if they share an edge or a
// corner, so a stroke that steps diagonally stays one blob.
//
// The flood fill is driven by an explicit stack rather than recursion: a digit
// photographed at any size can run to tens of thousands of pixels, which is
// enough to exhaust the call stack.
inline std::vector<unsigned int> label_blobs(const GrayImage& image, unsigned int& count, double threshold = INK_THRESHOLD) {
    std::vector<unsigned int> labels(image.pixels.size(), 0);
    std::vector<size_t> pending;
    count = 0;

    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            const size_t start = static_cast<size_t>(row) * image.width + col;
            if (labels[start] != 0 || image.pixels[start] < threshold) continue;

            count++;
            labels[start] = count;
            pending.push_back(start);
            while (!pending.empty()) {
                const size_t index = pending.back();
                pending.pop_back();
                const unsigned int r = static_cast<unsigned int>(index / image.width);
                const unsigned int c = static_cast<unsigned int>(index % image.width);

                for (int dr = -1; dr <= 1; dr++) {
                    for (int dc = -1; dc <= 1; dc++) {
                        if (dr == 0 && dc == 0) continue;
                        const int nr = static_cast<int>(r) + dr;
                        const int nc = static_cast<int>(c) + dc;
                        if (nr < 0 || nc < 0 || nr >= static_cast<int>(image.height) || nc >= static_cast<int>(image.width)) continue;
                        const size_t neighbour = static_cast<size_t>(nr) * image.width + static_cast<unsigned int>(nc);
                        if (labels[neighbour] != 0 || image.pixels[neighbour] < threshold) continue;
                        labels[neighbour] = count;
                        pending.push_back(neighbour);
                    }
                }
            }
        }
    }
    return labels;
}

// Blanks every blob smaller than `fraction` of the largest one. Scanned sheets
// carry specks of dust and pen dots, and a single stray pixel in a corner drags
// the ink box out to meet it, shrinking the digit that matters.
inline GrayImage remove_specks(const GrayImage& image, double fraction = 0.05) {
    unsigned int count = 0;
    const std::vector<unsigned int> labels = label_blobs(image, count);
    if (count <= 1) {
        return image;
    }

    std::vector<unsigned int> areas(count + 1, 0);
    for (unsigned int label : labels) areas[label]++;
    areas[0] = 0;

    const unsigned int largest = *std::max_element(areas.begin(), areas.end());
    const unsigned int floor = static_cast<unsigned int>(largest * fraction);

    GrayImage cleaned = image;
    for (size_t i = 0; i < cleaned.pixels.size(); i++) {
        if (labels[i] != 0 && areas[labels[i]] < floor) {
            cleaned.pixels[i] = 0.0;
        }
    }
    return cleaned;
}

// The tightest rectangle containing every pixel at or above `threshold`, or an
// empty rectangle if the image has no ink at all.
inline Bounds find_ink_bounds(const GrayImage& image, double threshold = INK_THRESHOLD) {
    Bounds bounds;
    bool found = false;
    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            if (image.at(row, col) < threshold) continue;
            if (!found) {
                bounds.left = bounds.right = col;
                bounds.top = bounds.bottom = row;
                found = true;
            }
            bounds.left = std::min(bounds.left, col);
            bounds.right = std::max(bounds.right, col);
            bounds.top = std::min(bounds.top, row);
            bounds.bottom = std::max(bounds.bottom, row);
        }
    }
    if (!found) {
        return Bounds();
    }
    // Stored inclusive above; return the half-open form.
    bounds.right += 1;
    bounds.bottom += 1;
    return bounds;
}

inline GrayImage crop(const GrayImage& image, const Bounds& bounds) {
    if (bounds.empty()) {
        return GrayImage();
    }
    if (bounds.right > image.width || bounds.bottom > image.height) {
        throw std::invalid_argument("crop rectangle falls outside the image");
    }
    GrayImage cropped(bounds.width(), bounds.height());
    for (unsigned int row = 0; row < cropped.height; row++) {
        for (unsigned int col = 0; col < cropped.width; col++) {
            cropped.at(row, col) = image.at(bounds.top + row, bounds.left + col);
        }
    }
    return cropped;
}

// Resamples by averaging over the source rectangle each target pixel covers.
// Shrinking a 90x140 digit to around 20 pixels throws away most of the image,
// and point sampling would keep whichever pixel it happened to land on: thin
// strokes drop out entirely. Averaging keeps them as grey.
inline GrayImage scale_to(const GrayImage& image, unsigned int width, unsigned int height) {
    if (image.empty() || width == 0 || height == 0) {
        return GrayImage();
    }
    GrayImage scaled(width, height);
    const double rowStep = static_cast<double>(image.height) / height;
    const double colStep = static_cast<double>(image.width) / width;

    for (unsigned int row = 0; row < height; row++) {
        const double rowStart = row * rowStep;
        const double rowStop = (row + 1) * rowStep;
        for (unsigned int col = 0; col < width; col++) {
            const double colStart = col * colStep;
            const double colStop = (col + 1) * colStep;

            double total = 0.0;
            double covered = 0.0;
            const unsigned int firstRow = static_cast<unsigned int>(rowStart);
            const unsigned int lastRow = std::min(image.height - 1, static_cast<unsigned int>(std::ceil(rowStop) - 1));
            const unsigned int firstCol = static_cast<unsigned int>(colStart);
            const unsigned int lastCol = std::min(image.width - 1, static_cast<unsigned int>(std::ceil(colStop) - 1));

            for (unsigned int r = firstRow; r <= lastRow; r++) {
                // How much of this source row the target row overlaps, so a
                // target pixel straddling two source rows weights them fairly.
                const double rowOverlap = std::min(rowStop, static_cast<double>(r + 1)) - std::max(rowStart, static_cast<double>(r));
                if (rowOverlap <= 0.0) continue;
                for (unsigned int c = firstCol; c <= lastCol; c++) {
                    const double colOverlap = std::min(colStop, static_cast<double>(c + 1)) - std::max(colStart, static_cast<double>(c));
                    if (colOverlap <= 0.0) continue;
                    const double weight = rowOverlap * colOverlap;
                    total += weight * image.at(r, c);
                    covered += weight;
                }
            }
            scaled.at(row, col) = covered > 0.0 ? total / covered : 0.0;
        }
    }
    return scaled;
}

// Where the ink balances, in pixels. Used to centre a digit by its mass rather
// than by its bounding box: a 1 with a long tail has its box centred somewhere
// its strokes are not.
inline void ink_centre(const GrayImage& image, double& centreRow, double& centreCol) {
    double total = 0.0;
    double rowSum = 0.0;
    double colSum = 0.0;
    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            const double value = image.at(row, col);
            total += value;
            rowSum += value * row;
            colSum += value * col;
        }
    }
    if (total <= 0.0) {
        centreRow = image.height / 2.0;
        centreCol = image.width / 2.0;
        return;
    }
    centreRow = rowSum / total;
    centreCol = colSum / total;
}

// The strongest slant that will be corrected, as a horizontal shift per unit of
// height. Beyond this the measurement is more likely to be describing a digit
// that genuinely leans, a 1 or a 7, than a hand that writes at an angle.
inline constexpr double MAX_DESLANT = 0.6;

// Shears the digit upright.
//
// Handwriting leans, and by how much is a property of the writer rather than of
// the digit: the same 5 from two people can differ more in slant than a 5
// differs from a 6. Measuring the lean from the ink and taking it out leaves
// the shape, which is the part worth comparing.
//
// The lean comes from the second moments of the ink. cov(x, y) over var(y) is
// how far the ink shifts sideways for each row it rises, which is exactly the
// shear that undoes it.
inline GrayImage deslant(const GrayImage& image) {
    if (image.empty()) {
        return image;
    }

    double total = 0.0, meanRow = 0.0, meanCol = 0.0;
    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            const double value = image.at(row, col);
            total += value;
            meanRow += value * row;
            meanCol += value * col;
        }
    }
    if (total <= 0.0) {
        return image;
    }
    meanRow /= total;
    meanCol /= total;

    double covariance = 0.0, varianceRow = 0.0;
    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            const double value = image.at(row, col);
            covariance += value * (col - meanCol) * (row - meanRow);
            varianceRow += value * (row - meanRow) * (row - meanRow);
        }
    }
    if (varianceRow <= 0.0) {
        return image;
    }

    double shear = -covariance / varianceRow;
    shear = std::max(-MAX_DESLANT, std::min(MAX_DESLANT, shear));
    if (std::abs(shear) < 0.02) {
        return image;  // already upright; resampling would only blur it
    }

    // Widened to hold the sheared digit, since straightening a lean pushes the
    // top and bottom out past the original frame.
    const unsigned int margin = static_cast<unsigned int>(std::abs(shear) * image.height / 2.0) + 1;
    GrayImage straight(image.width + 2 * margin, image.height);

    for (unsigned int row = 0; row < image.height; row++) {
        const double shift = shear * (row - meanRow);
        for (unsigned int col = 0; col < straight.width; col++) {
            // Where this output pixel came from, sampled linearly between the
            // two source columns it falls between.
            const double source = static_cast<double>(col) - margin - shift;
            if (source < 0.0 || source >= image.width - 1.0) continue;
            const unsigned int left = static_cast<unsigned int>(source);
            const double fraction = source - left;
            straight.at(row, col) = image.at(row, left) * (1.0 - fraction)
                                  + image.at(row, left + 1) * fraction;
        }
    }
    return straight;
}

// The stroke width every digit is brought to, in pixels of the DIGIT_SIZE
// field. Measured across the training sets, a digit there is drawn with a
// stroke of roughly this.
inline constexpr double TARGET_STROKE = 2.6;

// How far the width may be pushed, so that a bad measurement cannot dissolve a
// digit or fill it in solid.
inline constexpr double MAX_STROKE_STEPS = 1.5;

// Roughly how thick the strokes are, from the ink's area against its outline.
//
// A stroke is long and thin, so its area is about its length times its width
// while its outline is about twice its length: twice the area over the
// perimeter recovers the width, without having to find the strokes themselves.
inline double stroke_width(const GrayImage& image, double threshold = INK_THRESHOLD) {
    unsigned int area = 0;
    unsigned int edge = 0;
    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            if (image.at(row, col) < threshold) continue;
            area++;
            const bool onEdge = row == 0 || col == 0 || row + 1 == image.height || col + 1 == image.width
                || image.at(row - 1, col) < threshold || image.at(row + 1, col) < threshold
                || image.at(row, col - 1) < threshold || image.at(row, col + 1) < threshold;
            if (onEdge) edge++;
        }
    }
    if (edge == 0) {
        return 0.0;
    }
    return 2.0 * area / edge;
}

// One step of thickening (the brightest neighbour wins) or thinning (the
// faintest does), over the four neighbours that share an edge.
inline GrayImage grow_strokes(const GrayImage& image, bool thicken) {
    GrayImage grown = image;
    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            double value = image.at(row, col);
            if (row > 0) value = thicken ? std::max(value, image.at(row - 1, col)) : std::min(value, image.at(row - 1, col));
            if (col > 0) value = thicken ? std::max(value, image.at(row, col - 1)) : std::min(value, image.at(row, col - 1));
            if (row + 1 < image.height) value = thicken ? std::max(value, image.at(row + 1, col)) : std::min(value, image.at(row + 1, col));
            if (col + 1 < image.width) value = thicken ? std::max(value, image.at(row, col + 1)) : std::min(value, image.at(row, col + 1));
            grown.at(row, col) = value;
        }
    }
    return grown;
}

// Brings a digit's strokes to a common thickness.
//
// How hard someone presses, and with what, is theirs rather than the digit's:
// archive/ is drawn in thick marker and the test photographs in a fine pen, so
// the same 4 arrives as a bold shape from one and a wire frame from the other.
// Each whole step changes the width by about two pixels, so the remainder is
// blended, which also keeps the change gentle where the measurement is shaky.
inline GrayImage normalize_stroke(const GrayImage& image) {
    const double width = stroke_width(image);
    if (width <= 0.0) {
        return image;
    }
    double steps = (TARGET_STROKE - width) / 2.0;
    steps = std::max(-MAX_STROKE_STEPS, std::min(MAX_STROKE_STEPS, steps));
    if (std::abs(steps) < 0.1) {
        return image;
    }

    const bool thicken = steps > 0.0;
    double remaining = std::abs(steps);
    GrayImage shaped = image;
    while (remaining >= 1.0) {
        shaped = grow_strokes(shaped, thicken);
        remaining -= 1.0;
    }
    if (remaining > 0.01) {
        const GrayImage partial = grow_strokes(shaped, thicken);
        for (size_t i = 0; i < shaped.pixels.size(); i++) {
            shaped.pixels[i] = shaped.pixels[i] * (1.0 - remaining) + partial.pixels[i] * remaining;
        }
    }
    return shaped;
}

// Crop to the ink, scale into DIGIT_BOX keeping the aspect ratio, then centre
// by centre of mass in a DIGIT_SIZE field.
//
// Keeping the aspect ratio is what lets a digit cut from a photo be compared
// with one from the dataset: the dataset's are 90x140, so squashing both to a
// square would stretch a wide 7 and a narrow 1 by quite different amounts, and
// the network would see two different shapes for the same digit.
inline GrayImage normalize_digit(const GrayImage& image) {
    // Contrast first, so the thresholds below mean the same thing whatever the
    // image came from.
    const GrayImage stretched = normalize_contrast(image);
    // Strip any scanning bar next, or the ink box below would stretch to the
    // whole frame and the digit would be scaled down to fit beside it.
    const GrayImage trimmed = crop(stretched, trim_border_artifacts(stretched));
    if (trimmed.empty()) {
        return GrayImage(DIGIT_SIZE, DIGIT_SIZE);
    }
    // Specks next, so a fleck of dust in a corner does not set the ink box.
    const GrayImage inner = remove_specks(trimmed);
    const Bounds bounds = find_ink_bounds(inner);
    if (bounds.empty()) {
        return GrayImage(DIGIT_SIZE, DIGIT_SIZE);
    }
    // Deslanted after cropping, so the lean is measured from the digit alone
    // and not from whatever space surrounded it, and before scaling, while
    // there are still pixels enough to shear without tearing the strokes.
    const GrayImage straightened = deslant(crop(inner, bounds));
    const Bounds straightBounds = find_ink_bounds(straightened);
    const GrayImage cropped = straightBounds.empty() ? straightened : crop(straightened, straightBounds);

    const double longest = std::max(cropped.width, cropped.height);
    const double factor = DIGIT_BOX / longest;
    const unsigned int scaledWidth = std::max(1u, static_cast<unsigned int>(std::lround(cropped.width * factor)));
    const unsigned int scaledHeight = std::max(1u, static_cast<unsigned int>(std::lround(cropped.height * factor)));
    const GrayImage scaled = scale_to(cropped, scaledWidth, scaledHeight);

    double centreRow = 0.0;
    double centreCol = 0.0;
    ink_centre(scaled, centreRow, centreCol);

    // Offset so the centre of mass sits at the middle of the field, then hold
    // the digit inside the bounds in case its mass is far off to one side.
    const double middle = DIGIT_SIZE / 2.0;
    int rowOffset = static_cast<int>(std::lround(middle - centreRow));
    int colOffset = static_cast<int>(std::lround(middle - centreCol));
    rowOffset = std::max(0, std::min(rowOffset, static_cast<int>(DIGIT_SIZE - scaledHeight)));
    colOffset = std::max(0, std::min(colOffset, static_cast<int>(DIGIT_SIZE - scaledWidth)));

    GrayImage field(DIGIT_SIZE, DIGIT_SIZE);
    for (unsigned int row = 0; row < scaledHeight; row++) {
        for (unsigned int col = 0; col < scaledWidth; col++) {
            field.at(static_cast<unsigned int>(rowOffset) + row, static_cast<unsigned int>(colOffset) + col) = scaled.at(row, col);
        }
    }
    // Last, on the finished field, so the target width is in the pixels the
    // network actually sees rather than in whatever scale the source was.
    return normalize_stroke(field);
}

// The image shifted and turned a little, sampled linearly, keeping its size.
//
// Used to ask the network the same question several ways: a digit sitting a
// pixel or two off centre, or leaning a degree or two further, is the same
// digit, and where the network is unsure those answers disagree. Averaging them
// is steadier than trusting the one framing the segmenter happened to produce.
inline GrayImage nudge(const GrayImage& image, double shiftCol, double shiftRow, double degrees) {
    if (image.empty()) {
        return image;
    }
    const double radians = degrees * 3.14159265358979323846 / 180.0;
    const double cosine = std::cos(radians);
    const double sine = std::sin(radians);
    const double centreCol = (image.width - 1) / 2.0;
    const double centreRow = (image.height - 1) / 2.0;

    GrayImage moved(image.width, image.height);
    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            // Worked backwards, from each output pixel to where it came from,
            // so every one of them is filled.
            const double x = col - centreCol - shiftCol;
            const double y = row - centreRow - shiftRow;
            const double sourceCol = cosine * x + sine * y + centreCol;
            const double sourceRow = -sine * x + cosine * y + centreRow;
            if (sourceCol < 0.0 || sourceRow < 0.0 ||
                sourceCol > image.width - 1.0 || sourceRow > image.height - 1.0) continue;

            const unsigned int left = static_cast<unsigned int>(sourceCol);
            const unsigned int top = static_cast<unsigned int>(sourceRow);
            const unsigned int right = std::min(image.width - 1, left + 1);
            const unsigned int bottom = std::min(image.height - 1, top + 1);
            const double fx = sourceCol - left;
            const double fy = sourceRow - top;

            moved.at(row, col) = image.at(top, left) * (1 - fx) * (1 - fy)
                               + image.at(top, right) * fx * (1 - fy)
                               + image.at(bottom, left) * (1 - fx) * fy
                               + image.at(bottom, right) * fx * fy;
        }
    }
    return moved;
}

// Flattened row by row into the column vector the network takes as input.
inline Matrix to_column(const GrayImage& image) {
    Matrix column(image.width * image.height, 1);
    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            column[row * image.width + col][0] = image.at(row, col);
        }
    }
    return column;
}

// The image as text, so what the network is actually being fed can be read off
// the terminal rather than guessed at.
inline std::string to_ascii(const GrayImage& image) {
    static const std::string SHADES = " .:-=+*#%@";
    std::string art;
    for (unsigned int row = 0; row < image.height; row++) {
        for (unsigned int col = 0; col < image.width; col++) {
            const double value = std::min(1.0, std::max(0.0, image.at(row, col)));
            const size_t shade = static_cast<size_t>(value * (SHADES.size() - 1) + 0.5);
            // Doubled because a terminal cell is about twice as tall as wide,
            // and a 28x28 field drawn one cell per pixel looks squashed.
            art += SHADES[shade];
            art += SHADES[shade];
        }
        art += '\n';
    }
    return art;
}
