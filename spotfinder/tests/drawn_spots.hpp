/**
 * @file drawn_spots.hpp
 * @brief Spot-labelling fixtures drawn as text, with the labels they must
 * produce.
 *
 * Each drawing is a stack of frames, and each frame a list of rows of equal
 * length. '.' is a weak pixel; any other character is a strong pixel of the
 * spot it names. Spots must be numbered in order of their first pixel,
 * frame by frame in raster order, so naming them in order of first
 * appearance makes the expected labels readable straight off the drawing.
 * Strong pixels are joined to their left, right, upper and lower
 * neighbours and to the same pixel on the next frame; diagonals never join.
 */
#pragma once

#include <cstdint>
#include <map>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

/// A named stack of drawn frames.
struct Drawing {
    const char *name;
    std::vector<std::vector<std::string>> frames;
};

/// Names a drawing in gtest failure messages.
inline void PrintTo(const Drawing &drawing, std::ostream *os) {
    *os << drawing.name;
}

/// A drawing read into a mask and the labels its strong pixels must get.
struct DrawnStack {
    uint32_t width, height, depth;
    std::vector<uint8_t> mask;     // z-major raster order
    std::vector<uint32_t> labels;  // one per strong pixel, in mask order
    uint32_t num_spots;
};

/// Reads a drawing, naming spots by first appearance.
inline DrawnStack read_drawing(const Drawing &drawing) {
    const auto &frames = drawing.frames;
    DrawnStack stack{static_cast<uint32_t>(frames.at(0).at(0).size()),
                     static_cast<uint32_t>(frames.at(0).size()),
                     static_cast<uint32_t>(frames.size()),
                     {},
                     {},
                     0};
    std::map<char, uint32_t> spot_of;
    for (const auto &frame : frames) {
        if (frame.size() != stack.height) {
            throw std::invalid_argument("frames differ in height");
        }
        for (const auto &row : frame) {
            if (row.size() != stack.width) {
                throw std::invalid_argument("rows differ in width");
            }
            for (char c : row) {
                stack.mask.push_back(c != '.');
                if (c == '.') continue;
                auto [it, added] = spot_of.try_emplace(c, stack.num_spots);
                if (added) ++stack.num_spots;
                stack.labels.push_back(it->second);
            }
        }
    }
    return stack;
}

// clang-format off

/// Single-frame drawings: the stills path, and one-frame rotation stacks.
inline const std::vector<Drawing> drawings_2d = {
    // Isolated pixels, each its own spot
    {"Isolated", {{
        "A.B",
        "...",
        "C.D",
    }}},
    // Diagonal neighbours never join
    {"Diagonals", {{
        "A.B.",
        ".C.D",
        "E.F.",
    }}},
    // The end of one row and the start of the next are not neighbours
    {"RowEnds", {{
        "...A",
        "B...",
        "...C",
    }}},
    // Two arms start as separate spots and meet at the bottom; the merged
    // spot keeps the lower number, so B is still spot 1
    {"UMerge", {{
        "A.A.B",
        "A.A.B",
        "AAA..",
    }}},
    // Every pixel strong: one spot with every pixel joined twice
    {"Solid", {{
        "AAAA",
        "AAAA",
        "AAAA",
    }}},
    // Five arms joined only by the last row, the most merges into one spot
    {"Comb", {{
        "A.A.A.A.A",
        "A.A.A.A.A",
        "AAAAAAAAA",
    }}},
    // One spot winding round as a long path, the deepest chain of parents
    {"Spiral", {{
        "AAAAAA",
        "A....A",
        "A.AA.A",
        "A.A..A",
        "A.AAAA",
    }}},
    // About 60% strong, where strong pixels start to link up across the
    // image: A's arms meet at row 2, and C grows from three pieces that
    // join further down. Drawn from a seeded random mask and labelled by
    // flood fill.
    {"Dense", {{
        "...AA.....B.",
        "A.AA.C..CC.D",
        "AAA.CCCC.C..",
        "AA...C..CCCC",
        "A..C.CCCCCCC",
        "A..CCCC.CC.C",
        "AA.CC.......",
        "A..CCCC.EEEE",
    }}},
};

/// Multi-frame drawings: the rotation path.
inline const std::vector<Drawing> drawings_3d = {
    // One spot through three frames beside one that stays on frame 1
    {"Column", {
        {"A..",
         "..."},
        {"A..",
         ".B."},
        {"A..",
         "..."},
    }},
    // Two spots on frame 0 joined by a row on frame 1; the merged spot
    // keeps the lower number, so B is still spot 1
    {"MergeOnNextFrame", {
        {"A.A.B"},
        {"AAA.."},
    }},
    // A pixel strong on frames 0 and 2 but weak on frame 1 is two spots,
    // even though frame 1 has a strong pixel elsewhere
    {"Gap", {
        {"A."},
        {".B"},
        {"C."},
    }},
    // An empty frame between two spots
    {"EmptyFrame", {
        {"A"},
        {"."},
        {"B"},
    }},
};

// clang-format on
