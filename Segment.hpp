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
    // The ink as it was cut from the page, before normalising. Kept so that a
    // caller holding a classifier can try cutting a piece again and see
    // whether the halves are read more confidently than the whole; geometry
    // alone cannot tell a wide digit from two narrow ones.
    GrayImage ink;
    // What one digit measures on the page this came from, for the same reason.
    double typical_width = 0.0;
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

// Erasing printed rules was tried here and removed. A run was taken to be a
// rule when it was long and thin, which fails twice over: the rules on a
// photographed page slope with the perspective, so no row holds a long run of
// one, and on a cropped digit a few dozen pixels wide "long and thin" is a
// description of the digit's own strokes, which it duly erased. Ruled paper
// needs the page deskewed before its lines can be found, which is a larger
// piece of work than this file should grow.

// A blob this much wider than the page's typical digit is holding more than
// one. Generous, because cutting a digit that was whole turns one right answer
// into two wrong ones, while leaving two joined costs only the one.
inline constexpr double SPLIT_WIDTH_RATIO = 2.1;

// A piece this much narrower than the page's typical digit is a fragment of
// one, not a digit of its own.
inline constexpr double NARROW_FRAGMENT = 0.5;

// A piece smaller than this against the typical digit is a fleck, not a digit.
inline constexpr double SPECK_WIDTH = 0.3;
inline constexpr double SPECK_HEIGHT = 0.6;

// Where to cut a blob holding several digits: at the columns carrying least
// ink, which is where two digits meet.
//
// How many to cut it into comes from the page, not from the blob's shape. Most
// of a page segments correctly even when part of it does not, so the width of
// the digits that worked says how many are packed into the one that did not.
inline std::vector<unsigned int> find_split_columns(const GrayImage& digit, double typicalWidth) {
    std::vector<unsigned int> cuts;
    if (digit.empty() || typicalWidth <= 0.0 || digit.width < typicalWidth * SPLIT_WIDTH_RATIO) {
        return cuts;
    }

    const unsigned int pieces = static_cast<unsigned int>(std::lround(digit.width / typicalWidth));
    if (pieces < 2) {
        return cuts;
    }

    std::vector<double> inkPerColumn(digit.width, 0.0);
    for (unsigned int row = 0; row < digit.height; row++) {
        for (unsigned int col = 0; col < digit.width; col++) {
            inkPerColumn[col] += digit.at(row, col);
        }
    }

    // One cut near each boundary between equal shares, nudged to the thinnest
    // column nearby. Searching only near the expected boundary keeps a cut out
    // of the hollow inside a 0 or the gap between the strokes of a 4, which
    // carry little ink but are not boundaries.
    const double share = static_cast<double>(digit.width) / pieces;
    const unsigned int window = std::max(1u, static_cast<unsigned int>(share * 0.35));
    for (unsigned int piece = 1; piece < pieces; piece++) {
        const unsigned int centre = static_cast<unsigned int>(piece * share);
        const unsigned int from = centre > window ? centre - window : 1;
        const unsigned int to = std::min(digit.width - 1, centre + window);

        unsigned int best = centre;
        double least = -1.0;
        for (unsigned int col = from; col < to; col++) {
            if (least < 0.0 || inkPerColumn[col] < least) {
                least = inkPerColumn[col];
                best = col;
            }
        }
        if (cuts.empty() || best > cuts.back()) cuts.push_back(best);
    }
    return cuts;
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
    // Blobs are found on a slightly thickened copy, while the pixels that make
    // up each digit are still read from the page itself.
    //
    // Pencil on textured paper does not threshold into whole strokes: it comes
    // out in pieces, broken wherever the lead skipped the grain. The pieces are
    // then separate blobs, and one digit arrives as two or three. Thickening by
    // a pixel closes those hairline breaks, and a pixel is far less than the
    // space between digits, so it joins a digit to itself and not to its
    // neighbour.
    // How far to reach is set by how thick the strokes are. A break is a gap in
    // a stroke, so it scales with the stroke: a pencil line on a photographed
    // page is tens of pixels wide and skips by several, while a digit on a
    // cheque is three pixels wide and has no room to skip at all. Three fixed
    // steps mend the photographs and merge a cheque's whole amount into one
    // blob, which took ORAND from 6% to nothing.
    GrayImage connected = mask;
    // Bounded twice over. By the stroke width, because a break is a gap in a
    // stroke and scales with it; and by the height of the image, because that
    // is what sets how much clear paper lies between one digit and the next.
    // A cheque's amount is 44 pixels tall and its digits almost touch, so there
    // is no room to reach at all, and reaching anyway merged the whole amount
    // into one blob and took ORAND from 6% to nothing.
    const unsigned int reach = std::min({3u,
                                         static_cast<unsigned int>(stroke_width(mask) / 2.0),
                                         static_cast<unsigned int>(mask.height / 65)});
    for (unsigned int step = 0; step < reach; step++) {
        connected = grow_strokes(connected, true);
    }
    unsigned int count = 0;
    const std::vector<unsigned int> labels = label_blobs(connected, count);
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

    // Keep only the richest line of writing.
    //
    // Size cannot be trusted to find the digits. A photograph of a notebook
    // offers the rings of its spiral binding, which are larger than the digits,
    // all much of a size, and numerous: any rule asking which blobs look alike
    // picks the binding. What separates them is arrangement. A number is
    // written along a line, so its digits share a band of rows, while the
    // binding runs down the margin and its rings share nothing but a column.
    //
    // This also settles what to do with a page carrying several lines: read the
    // one with the most on it, rather than gathering digits from all of them
    // into a number nobody wrote.
    // Only where the image is wide enough to hold a line of digits in the
    // first place. An image a couple of blob-widths across is a crop of one
    // glyph, and its strokes may well not overlap each other vertically; asking
    // which line they belong to and keeping one answer keeps half a digit.
    std::vector<unsigned int> widths;
    for (unsigned int label : substantial) {
        widths.push_back(boxes[label].right - boxes[label].left + 1);
    }
    std::sort(widths.begin(), widths.end());
    const unsigned int typicalWidth = widths.empty() ? 1 : std::max(1u, widths[widths.size() / 2]);
    const bool holdsALine = page.width >= typicalWidth * 3;

    if (holdsALine && substantial.size() >= 3) {
        std::vector<std::vector<unsigned int>> lines;
        std::vector<Bounds> lineBoxes;
        std::vector<unsigned int> byTop = substantial;
        std::sort(byTop.begin(), byTop.end(), [&](unsigned int a, unsigned int b) {
            return boxes[a].top < boxes[b].top;
        });

        for (unsigned int label : byTop) {
            const Bounds& box = boxes[label];
            const unsigned int height = box.bottom - box.top + 1;
            bool placed = false;
            for (size_t line = 0; line < lines.size() && !placed; line++) {
                const Bounds& extent = lineBoxes[line];
                const unsigned int top = std::max(extent.top, box.top);
                const unsigned int bottom = std::min(extent.bottom, box.bottom);
                if (bottom < top) continue;
                const unsigned int shared = bottom - top + 1;
                const unsigned int shorter = std::min(height, extent.bottom - extent.top + 1);
                if (shared * 2 < shorter) continue;  // less than half: a different line

                lines[line].push_back(label);
                lineBoxes[line].top = std::min(extent.top, box.top);
                lineBoxes[line].bottom = std::max(extent.bottom, box.bottom);
                lineBoxes[line].left = std::min(extent.left, box.left);
                lineBoxes[line].right = std::max(extent.right, box.right);
                placed = true;
            }
            if (!placed) {
                lines.push_back({label});
                lineBoxes.push_back(box);
            }
        }

        // Richest by how many blobs on it are of a height with each other,
        // not by how many there are. Scenery can out-number a number: the
        // patterned screen behind the test photograph breaks into more pieces
        // along its top edge than the page has digits. What it cannot do is
        // match their uniformity, because those pieces are 48 to 340 pixels
        // tall while handwritten digits on one line are all much of a height.
        const auto uniformity = [&](const std::vector<unsigned int>& line) {
            std::vector<unsigned int> heights;
            for (unsigned int label : line) {
                heights.push_back(boxes[label].bottom - boxes[label].top + 1);
            }
            std::sort(heights.begin(), heights.end());
            const double middle = heights[heights.size() / 2];
            // Weighed by ink, not counted. The ticks printed down the foot of a
            // notebook page are small, many and all alike, so counting hands
            // them the page over the four digits written at the top; they carry
            // almost no ink between them, which is what tells them apart.
            unsigned long alike = 0;
            for (unsigned int label : line) {
                const unsigned int height = boxes[label].bottom - boxes[label].top + 1;
                if (height >= middle * 0.6 && height <= middle * 1.7) alike += areas[label];
            }
            return alike;
        };

        size_t richest = 0;
        unsigned long bestScore = 0;
        for (size_t line = 0; line < lines.size(); line++) {
            const unsigned long score = uniformity(lines[line]);
            if (score > bestScore) {
                bestScore = score;
                richest = line;
            }
        }
        // Three, not two: a cropped single digit whose strokes do not overlap
        // vertically reads as two lines, and keeping one of them keeps half a
        // digit. Three blobs in a row is a number; two is a coincidence.
        if (!lines.empty() && lines[richest].size() >= 3) {
            substantial = lines[richest];
        }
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

    // Collected first, before being normalised, because deciding whether one
    // of them holds two digits needs to see all the others.
    struct RawSegment { Bounds box; GrayImage ink; unsigned int area; };
    std::vector<RawSegment> raw;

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
        GrayImage ink(box.width(), box.height());
        for (unsigned int row = 0; row < ink.height; row++) {
            for (unsigned int col = 0; col < ink.width; col++) {
                const unsigned int pageRow = box.top + row;
                const unsigned int pageCol = box.left + col;
                const unsigned int label = labels[static_cast<size_t>(pageRow) * page.width + pageCol];
                if (label != 0 && std::find(groups[group].begin(), groups[group].end(), label) != groups[group].end()) {
                    ink.at(row, col) = page.at(pageRow, pageCol);
                }
            }
        }

        raw.push_back({box, std::move(ink), area});
    }
    if (raw.empty()) {
        return segments;
    }

    // What one digit looks like on this page, taken as the middle width. Most
    // of a page segments correctly even when some of it does not, so the ones
    // that worked are the measure for the ones that did not. A fixed shape
    // cannot do this job: a digit's width against its height varies enough
    // between hands that any threshold either misses joined digits or cuts
    // single ones in half.
    // The middle width of the blobs found. Estimating it from height instead
    // was tried, on the theory that joined digits inflate the median width;
    // it over-splits badly, taking the right-count rate from 48% to 38%,
    // because a digit's width against its height varies far more between hands
    // than the median width does between pages.
    std::vector<unsigned int> segmentWidths;
    for (const RawSegment& piece : raw) segmentWidths.push_back(piece.box.width());
    std::sort(segmentWidths.begin(), segmentWidths.end());
    // The middle width. Reading it from the upper quarter instead was tried,
    // since fragments drag the median below any real digit, and it does help a
    // fragmented page; but it over-estimates on pages that are cut correctly
    // and costs more elsewhere than it gains, CVL strings falling from 14.0%
    // to 12.4%.
    const double typicalSegmentWidth = segmentWidths[segmentWidths.size() / 2];

    for (const RawSegment& piece : raw) {
        const std::vector<unsigned int> cuts =
            (raw.size() >= 2) ? find_split_columns(piece.ink, typicalSegmentWidth) : std::vector<unsigned int>();
        if (cuts.empty()) {
            segments.push_back({piece.box, normalize_digit(piece.ink), piece.area, piece.ink, typicalSegmentWidth});
            continue;
        }

        std::vector<unsigned int> edges;
        edges.push_back(0);
        edges.insert(edges.end(), cuts.begin(), cuts.end());
        edges.push_back(piece.ink.width);
        for (size_t part = 0; part + 1 < edges.size(); part++) {
            const unsigned int from = edges[part];
            const unsigned int to = edges[part + 1];
            if (to <= from) continue;

            GrayImage slice(to - from, piece.ink.height);
            unsigned int sliceArea = 0;
            for (unsigned int row = 0; row < piece.ink.height; row++) {
                for (unsigned int col = from; col < to; col++) {
                    slice.at(row, col - from) = piece.ink.at(row, col);
                    if (piece.ink.at(row, col) >= INK_THRESHOLD) sliceArea++;
                }
            }
            const Bounds partBox{piece.box.left + from, piece.box.top, piece.box.left + to, piece.box.bottom};
            segments.push_back({partBox, normalize_digit(slice), sliceArea, slice, typicalSegmentWidth});
        }
    }

    // Reading order first, because joining fragments needs to know which piece
    // sits beside which.
    std::sort(segments.begin(), segments.end(), [](const Segment& a, const Segment& b) {
        return a.bounds.left < b.bounds.left;
    });

    // Specks that reached this far are dropped first. A piece a quarter the
    // width of a digit and half its height is not one, however confidently it
    // is classified: on one test page an eight by sixteen fleck was read as a
    // digit and added to the end of the number.
    segments.erase(std::remove_if(segments.begin(), segments.end(), [&](const Segment& piece) {
        return segments.size() > 1
            && piece.bounds.width() < typicalSegmentWidth * SPECK_WIDTH
            && piece.bounds.height() < typicalSegmentWidth * SPECK_HEIGHT;
    }), segments.end());

    // Then the opposite of splitting: fragments put back together.
    //
    // 23% of pages come out with too many pieces, against 30% with too few, so
    // the same calibration serves both ways round. Two neighbours that are each
    // far narrower than the page's typical digit, and that together come to
    // about one, are one digit that arrived in two parts.
    if (segments.size() >= 3) {
        bool joined = true;
        while (joined && segments.size() >= 2) {
            joined = false;
            for (size_t i = 0; i + 1 < segments.size() && !joined; i++) {
                const Bounds& left = segments[i].bounds;
                const Bounds& right = segments[i + 1].bounds;
                const double together = std::max(left.right, right.right) - std::min(left.left, right.left);
                const bool bothNarrow = left.width() < typicalSegmentWidth * NARROW_FRAGMENT
                                     && right.width() < typicalSegmentWidth * NARROW_FRAGMENT;
                const bool makesOne = together <= typicalSegmentWidth * SPLIT_WIDTH_RATIO;
                if (!bothNarrow || !makesOne) continue;

                Bounds merged{std::min(left.left, right.left), std::min(left.top, right.top),
                              std::max(left.right, right.right), std::max(left.bottom, right.bottom)};
                GrayImage field(merged.width(), merged.height());
                for (const Segment* part : {&segments[i], &segments[i + 1]}) {
                    // Re-cut from the page, since each piece was normalised and
                    // its original pixels are no longer available.
                    for (unsigned int row = part->bounds.top; row < part->bounds.bottom && row < page.height; row++) {
                        for (unsigned int col = part->bounds.left; col < part->bounds.right && col < page.width; col++) {
                            if (mask.at(row, col) >= INK_THRESHOLD) {
                                field.at(row - merged.top, col - merged.left) = page.at(row, col);
                            }
                        }
                    }
                }
                segments[i] = {merged, normalize_digit(field), segments[i].area + segments[i + 1].area, field, typicalSegmentWidth};
                segments.erase(segments.begin() + static_cast<long>(i) + 1);
                joined = true;
            }
        }
    }
    return segments;
}
