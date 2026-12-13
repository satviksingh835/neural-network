#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include "Image.hpp"

// Finding the individual digits written on a page.
//
// The input is a whole sheet: several digits side by side, possibly
// photographed, so unevenly lit and noisy. The output is one normalised 28x28
// field per digit, in the order they are written.

struct Segment {
    Bounds bounds;       // where it sat on the page
    GrayImage digit;     // DIGIT_SIZE square, ready for the network
    unsigned int area = 0;  // inked pixels, before normalising
};

// A pixel is ink if it is this much above the average of its neighbourhood.
//
// 0.02 rather than the 0.12 this started at, which suited only the one dataset
// it was chosen on. Faint pencil never cleared 0.12 and whole strokes were
// discarded before the network saw anything.
//
// Scaling this by the local standard deviation was tried, so that it would set
// itself from the noise rather than be chosen. It does not work: the window is
// only a few pixels across on a small image, so it sits inside a stroke, where
// the deviation is large because of the ink itself. The offset then rises to
// meet the stroke and erases it, taking CVL's single digits from 80% to 26%.
inline constexpr double ADAPTIVE_OFFSET = 0.02;

// The neighbourhood is this fraction of the shorter side of the page. It has to
// be wide enough to span a stroke and its surrounding paper, or the middle of a
// thick stroke reads as "average" and hollows out.
inline constexpr double ADAPTIVE_WINDOW_FRACTION = 0.08;

// Blobs smaller than this share of the largest are taken to be noise.
inline constexpr double SEGMENT_NOISE_FRACTION = 0.08;

// A blob this many times larger than the typical one is not a digit but the
// scene around them.
//
// A photograph of a page catches more than the page: the desk beyond its edge,
// a shadow across a corner, the dark band where the paper stops. Any of those
// thresholds into one enormous blob, and because the noise floor above is a
// share of the largest blob, that one region then deletes every real digit as
// though it were a speck. Discarding the outsized blobs first means the floor
// is set by a digit, which is what it was always meant to measure.
inline constexpr double SEGMENT_BACKGROUND_MULTIPLE = 60.0;

// Blobs this small a share of the largest are specks, not strokes. Deliberately
// tiny: this only has to clear the one and two pixel flecks a camera leaves
// across a sheet of paper, and anything more ambitious would eat the separated
// strokes that the grouping rules are there to put back together.
inline constexpr double SEGMENT_SPECK_FRACTION = 0.001;

// A blob reaching this far across the whole image, and this deep into it, is
// the scene rather than a digit.
//
// Area alone cannot tell the two apart. The dark band along the top of a
// photographed sheet is some twenty times a digit, while the swirled security
// printing on a cheque throws off blobs of every size up to sixty times one; no
// single multiple keeps the digits on a cheque and still discards the desk
// behind a photograph. What the band has and the swirls do not is reach: it
// runs the full width of the frame, which no digit does, because a digit shares
// its line with the others.
//
// Width alone, with no requirement on thickness. The band along the top of the
// test photograph is the full 2268 wide and only 72 deep, under two percent of
// the frame: asking scenery to also be tall would have missed it entirely.
inline constexpr double SEGMENT_SPAN_FRACTION = 0.9;

// Two blobs are taken to be strokes of the same digit when they share this much
// of the narrower one's width.
//
// A digit is not always one connected run of ink: the bar of a 7, the lid of a
// 5, the serif on a 1 are often separate strokes, and each would otherwise be
// read as a digit of its own.
//
// The threshold is low on purpose. Digits written along a line sit beside each
// other, never above each other, so two blobs sharing any real part of a column
// are nearly always one digit seen in pieces. What stops this from swallowing a
// neighbour is not this number but SEGMENT_MAX_ASPECT below, which refuses any
// merge that would leave a box wider than a digit ever is.
inline constexpr double SEGMENT_MERGE_OVERLAP = 0.15;

// A blob this much smaller than another, and lying within SEGMENT_MERGE_GAP of
// it, is taken to be a stroke of it rather than a digit of its own.
//
// The column rule above catches a stroke sitting above or below its digit, but
// not one reaching out sideways: the lid of a 5 drawn as a separate bar starts
// at the stem and runs right, overlapping the stem's column barely at all. It
// is far too small to be a digit, though, and far too close to be a different
// one.
inline constexpr double SEGMENT_STROKE_AREA = 0.25;
inline constexpr double SEGMENT_MERGE_GAP = 0.3;

// Blobs standing this close, measured against their height, are one digit.
//
// Strokes of the same digit sit flush against each other; a 4 drawn in two
// strokes leaves no gap at all between them. Digits written side by side leave
// a real one. This catches the pair that neither rule above does: two strokes
// of similar size, side by side, overlapping by almost nothing.
inline constexpr double SEGMENT_TOUCHING_GAP = 0.08;

// No merge may produce a box wider than this against its height.
//
// Handwritten digits are taller than they are wide, so a box that comes out
// markedly wider than tall holds two of them. This is the guard that keeps the
// rules above from running two neighbours together: without it, a pair of wide
// digits that happen to be written close would merge into one.
inline constexpr double SEGMENT_MAX_ASPECT = 1.1;

// Thresholds each pixel against the mean of the window around it, rather than
// against one value for the whole image.
//
// A photograph of a page is rarely lit evenly: one corner falls into shadow,
// and a single global threshold either loses the digits there or turns the
// bright side into solid ink. Comparing each pixel with its own neighbourhood
// tracks the lighting instead of fighting it.
//
// The window means are taken from a summed-area table, so the cost does not
// grow with the window size; a wide window over a phone photograph would
// otherwise be the slowest thing here by a long way.
inline GrayImage adaptive_threshold(const GrayImage& page,
                                    double offset = ADAPTIVE_OFFSET,
                                    double windowFraction = ADAPTIVE_WINDOW_FRACTION) {
    if (page.empty()) {
        return GrayImage();
    }

    const unsigned int shorter = std::min(page.width, page.height);
    unsigned int radius = static_cast<unsigned int>(shorter * windowFraction / 2.0);
    radius = std::max(2u, radius);

    // One row and column of zeros on the top and left, so the area of any
    // rectangle is four lookups without bounds checks on the edges.
    const size_t stride = page.width + 1;
    std::vector<double> sums(stride * (page.height + 1), 0.0);
    for (unsigned int row = 0; row < page.height; row++) {
        double rowTotal = 0.0;
        for (unsigned int col = 0; col < page.width; col++) {
            rowTotal += page.at(row, col);
            sums[(row + 1) * stride + col + 1] = sums[row * stride + col + 1] + rowTotal;
        }
    }

    GrayImage mask(page.width, page.height);
    for (unsigned int row = 0; row < page.height; row++) {
        const unsigned int top = row > radius ? row - radius : 0;
        const unsigned int bottom = std::min(page.height - 1, row + radius);
        for (unsigned int col = 0; col < page.width; col++) {
            const unsigned int left = col > radius ? col - radius : 0;
            const unsigned int right = std::min(page.width - 1, col + radius);

            const double total = sums[(bottom + 1) * stride + right + 1]
                               - sums[top * stride + right + 1]
                               - sums[(bottom + 1) * stride + left]
                               + sums[top * stride + left];
            const double count = static_cast<double>(bottom - top + 1) * (right - left + 1);
            const double mean = count > 0.0 ? total / count : 0.0;
            mask.at(row, col) = page.at(row, col) > mean + offset ? page.at(row, col) : 0.0;
        }
    }
    return mask;
}

// Splits a page into its digits, left to right.
//
// Each digit is cut out on its own blob rather than on its bounding box: boxes
// overlap when handwriting slants, and cutting on the box would paste a slice
// of the neighbouring digit into this one.
//
// Touching digits are a known limit. Two digits joined by a stroke are one
// blob, and come back as a single wrong answer rather than two right ones.
inline std::vector<Segment> segment_digits(const GrayImage& page,
                                           double noiseFraction = SEGMENT_NOISE_FRACTION) {
    std::vector<Segment> segments;
    if (page.empty()) {
        return segments;
    }

    const GrayImage mask = adaptive_threshold(page);
    unsigned int count = 0;
    const std::vector<unsigned int> labels = label_blobs(mask, count);
    if (count == 0) {
        return segments;
    }

    std::vector<unsigned int> areas(count + 1, 0);
    std::vector<Bounds> boxes(count + 1);
    std::vector<bool> started(count + 1, false);
    for (unsigned int row = 0; row < page.height; row++) {
        for (unsigned int col = 0; col < page.width; col++) {
            const unsigned int label = labels[static_cast<size_t>(row) * page.width + col];
            if (label == 0) continue;
            areas[label]++;
            Bounds& box = boxes[label];
            if (!started[label]) {
                box.left = box.right = col;
                box.top = box.bottom = row;
                started[label] = true;
            }
            box.left = std::min(box.left, col);
            box.right = std::max(box.right, col);
            box.top = std::min(box.top, row);
            box.bottom = std::max(box.bottom, row);
        }
    }

    unsigned int biggest = 0;
    for (unsigned int label = 1; label <= count; label++) {
        if (started[label]) biggest = std::max(biggest, areas[label]);
    }

    // Specks first. A photograph of paper throws off thousands of one and two
    // pixel blobs, and they have to go before anything is measured: any
    // statistic taken across them describes the grain of the paper rather than
    // the writing on it.
    std::vector<unsigned int> substantial;
    const unsigned int speck = std::max(3u, static_cast<unsigned int>(biggest * SEGMENT_SPECK_FRACTION));
    for (unsigned int label = 1; label <= count; label++) {
        if (started[label] && areas[label] >= speck) substantial.push_back(label);
    }
    if (substantial.empty()) {
        return segments;
    }

    // Everything below needs several blobs to compare against each other. An
    // image holding one cropped digit offers no such comparison, and that digit
    // may well fill its frame in either direction, so judging it against the
    // frame would throw away the only thing in the picture.
    if (substantial.size() >= 3) {
        // Anything reaching right across the frame is scenery: the edge of the
        // desk, the band where the paper stops. Width only, and only here,
        // where other blobs prove this one is not simply the subject.
        const auto spansTheFrame = [&](const Bounds& box) {
            const double width = box.right - box.left + 1;
            return width >= page.width * SEGMENT_SPAN_FRACTION;
        };
        std::vector<unsigned int> onThePage;
        for (unsigned int label : substantial) {
            if (!spansTheFrame(boxes[label])) onThePage.push_back(label);
        }
        if (onThePage.size() >= 3) substantial = onThePage;
    }

    unsigned int ceiling = biggest;
    if (substantial.size() >= 3) {
        std::vector<unsigned int> sortedAreas;
        for (unsigned int label : substantial) sortedAreas.push_back(areas[label]);
        std::sort(sortedAreas.begin(), sortedAreas.end());
        const unsigned int typical = sortedAreas[sortedAreas.size() / 2];
        ceiling = static_cast<unsigned int>(typical * SEGMENT_BACKGROUND_MULTIPLE);
    }

    // Only now is the largest blob a digit rather than a desk, so only now does
    // a share of it make a sensible floor.
    unsigned int largest = 0;
    for (unsigned int label : substantial) {
        if (areas[label] <= ceiling) largest = std::max(largest, areas[label]);
    }
    const unsigned int floor = static_cast<unsigned int>(largest * noiseFraction);

    std::vector<unsigned int> kept;
    for (unsigned int label : substantial) {
        if (areas[label] >= floor && areas[label] <= ceiling) kept.push_back(label);
    }
    if (kept.empty()) {
        return segments;
    }

    // Gather the blobs that share a column into one digit each. Repeated until
    // nothing moves, because merging two blobs widens the group and can bring a
    // third into reach that did not overlap either on its own.
    std::vector<std::vector<unsigned int>> groups;
    std::vector<Bounds> groupBoxes;
    std::vector<unsigned int> groupAreas;
    for (unsigned int label : kept) {
        groups.push_back({label});
        groupBoxes.push_back(boxes[label]);
        groupAreas.push_back(areas[label]);
    }

    // A shape no digit has: a flat bar, or a hairline. The lid of a 5 drawn as
    // a separate stroke is the first; a sliver split off by thresholding is the
    // second. Neither can stand as a digit, so neither is held to the rules
    // that keep two real digits apart. A 1 is thin but nowhere near this thin,
    // which is what the generous factor leaves room for.
    const auto implausible = [](const Bounds& box) {
        const double width = box.right - box.left + 1;
        const double height = box.bottom - box.top + 1;
        return width > height * 3.0 || height > width * 6.0;
    };

    // The gap between two boxes along one axis, zero where they overlap.
    const auto gapBetween = [](unsigned int lowStart, unsigned int lowEnd,
                               unsigned int highStart, unsigned int highEnd) -> unsigned int {
        if (highStart > lowEnd) return highStart - lowEnd;
        if (lowStart > highEnd) return lowStart - highEnd;
        return 0;
    };

    bool merged = true;
    while (merged) {
        merged = false;
        for (size_t a = 0; a < groups.size() && !merged; a++) {
            for (size_t b = a + 1; b < groups.size() && !merged; b++) {
                const Bounds& first = groupBoxes[a];
                const Bounds& second = groupBoxes[b];

                const unsigned int left = std::max(first.left, second.left);
                const unsigned int right = std::min(first.right, second.right);
                const unsigned int overlap = right >= left ? right - left + 1 : 0;
                const unsigned int narrower = std::min(first.right - first.left + 1,
                                                       second.right - second.left + 1);
                const bool sharesColumn = overlap >= narrower * SEGMENT_MERGE_OVERLAP;

                // Or: one is a small stroke lying right beside the other.
                const unsigned int smaller = std::min(groupAreas[a], groupAreas[b]);
                const unsigned int bigger = std::max(groupAreas[a], groupAreas[b]);
                // Reach is measured from the longest side of either box, not of
                // the larger-area one: a hairline has almost no area but spans
                // the digit it was split from.
                const unsigned int span = std::max(
                    std::max(first.right - first.left + 1, first.bottom - first.top + 1),
                    std::max(second.right - second.left + 1, second.bottom - second.top + 1));
                const unsigned int reach = static_cast<unsigned int>(span * SEGMENT_MERGE_GAP);
                const unsigned int columnGap = gapBetween(first.left, first.right, second.left, second.right);
                const unsigned int rowGap = gapBetween(first.top, first.bottom, second.top, second.bottom);

                const bool eitherImplausible = implausible(first) || implausible(second);
                const bool isStroke = (smaller < bigger * SEGMENT_STROKE_AREA || eitherImplausible)
                    && columnGap <= reach && rowGap <= reach;

                // Or: two strokes standing flush against each other.
                const unsigned int taller = std::max(first.bottom - first.top + 1,
                                                     second.bottom - second.top + 1);
                const bool isTouching = columnGap <= taller * SEGMENT_TOUCHING_GAP
                    && rowGap <= taller * SEGMENT_TOUCHING_GAP;

                if (!sharesColumn && !isStroke && !isTouching) continue;

                // Refuse a merge that would leave a box wider than a digit ever
                // is: that is two digits, not one. Unless one of the two could
                // not be a digit in the first place, in which case the merge is
                // putting a stroke back where it came from and the resulting
                // width says nothing.
                const unsigned int mergedWidth = std::max(first.right, second.right) - std::min(first.left, second.left) + 1;
                const unsigned int mergedHeight = std::max(first.bottom, second.bottom) - std::min(first.top, second.top) + 1;
                if (!eitherImplausible && mergedWidth > mergedHeight * SEGMENT_MAX_ASPECT) continue;

                groupAreas[a] += groupAreas[b];
                groups[a].insert(groups[a].end(), groups[b].begin(), groups[b].end());
                groupBoxes[a].left = std::min(first.left, second.left);
                groupBoxes[a].right = std::max(first.right, second.right);
                groupBoxes[a].top = std::min(first.top, second.top);
                groupBoxes[a].bottom = std::max(first.bottom, second.bottom);
                groups.erase(groups.begin() + static_cast<long>(b));
                groupBoxes.erase(groupBoxes.begin() + static_cast<long>(b));
                groupAreas.erase(groupAreas.begin() + static_cast<long>(b));
                merged = true;
            }
        }
    }

    for (size_t group = 0; group < groups.size(); group++) {
        Bounds box = groupBoxes[group];

        // A flat bar that joined no digit is not one: the dash written after an
        // amount on a cheque, an underline, a strikethrough. Left in, it is
        // classified anyway, and confidently, inserting a digit that was never
        // written. Only the flat case is dropped; a hairline could still be a 1.
        if (box.right - box.left + 1 > (box.bottom - box.top + 1) * 3.0) {
            continue;
        }

        box.right += 1;
        box.bottom += 1;

        unsigned int area = 0;
        for (unsigned int label : groups[group]) area += areas[label];

        // Copy out only the pixels belonging to this digit's own strokes, not
        // everything inside its box: boxes overlap when handwriting slants, and
        // copying the box would paste in a slice of the neighbouring digit.
        GrayImage digit(box.width(), box.height());
        for (unsigned int row = 0; row < digit.height; row++) {
            for (unsigned int col = 0; col < digit.width; col++) {
                const unsigned int pageRow = box.top + row;
                const unsigned int pageCol = box.left + col;
                const unsigned int label = labels[static_cast<size_t>(pageRow) * page.width + pageCol];
                if (label != 0 && std::find(groups[group].begin(), groups[group].end(), label) != groups[group].end()) {
                    digit.at(row, col) = page.at(pageRow, pageCol);
                }
            }
        }

        segments.push_back({box, normalize_digit(digit), area});
    }

    // Reading order. Sorting on the left edge is enough for digits written in a
    // line; it would need a line-grouping pass before it to handle several rows.
    std::sort(segments.begin(), segments.end(), [](const Segment& a, const Segment& b) {
        return a.bounds.left < b.bounds.left;
    });
    return segments;
}
