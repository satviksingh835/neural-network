#pragma once

#include <algorithm>
#include <map>
#include <stdexcept>
#include <vector>

// Small counting and ordering helpers, written once and used for several
// different types rather than copied per type.

// The middle value, by size.
//
// A function template because the same question is asked of several different
// things here and the answer does not depend on what they are: the middle width
// of the pieces cut from a page is an unsigned int, the middle ink level of a
// window is a double, and the segmenter asked both before this existed, with
// the sort and the index written out each time.
//
// Taken by value on purpose. Finding the middle means putting them in order,
// and the caller's own order is usually still wanted afterwards.
template <typename T>
T median(std::vector<T> values) {
    if (values.empty()) {
        throw std::invalid_argument("the median of nothing is not a number");
    }
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// Counts how often each of something is seen.
//
// A class template over the thing being counted, so the same code serves the
// digits 0 to 9 and the pairs of digits the network confuses with each other.
// A map rather than an array because the keys need not be small integers, and
// because a pair of digits has no sensible index.
template <typename Key>
class Tally {
    private:
        std::map<Key, unsigned int> counts;
        unsigned int total = 0;

    public:
        void add(const Key& key) {
            counts[key]++;
            total++;
        }

        unsigned int operator[](const Key& key) const {
            // at() would throw on a key never seen; a count of zero is the
            // honest answer for something that never happened.
            const auto found = counts.find(key);
            return found == counts.end() ? 0 : found->second;
        }

        unsigned int size() const { return static_cast<unsigned int>(counts.size()); }
        unsigned int seen() const { return total; }
        bool empty() const { return counts.empty(); }

        // In order of key, which is what std::map gives for free and is why it
        // is the container here: a report over the digits comes out 0 to 9
        // without anyone having to sort it.
        typename std::map<Key, unsigned int>::const_iterator begin() const { return counts.begin(); }
        typename std::map<Key, unsigned int>::const_iterator end() const { return counts.end(); }

        // The most frequent entries first, for reporting what is confused most.
        std::vector<std::pair<Key, unsigned int>> ranked() const {
            std::vector<std::pair<Key, unsigned int>> entries(counts.begin(), counts.end());
            std::sort(entries.begin(), entries.end(),
                      [](const std::pair<Key, unsigned int>& a, const std::pair<Key, unsigned int>& b) {
                          return a.second > b.second;
                      });
            return entries;
        }
};
