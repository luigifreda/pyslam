/*
 * This file is part of PYSLAM
 *
 * Copyright (C) 2016-present Luigi Freda <luigi dot freda at gmail dot com>
 *
 * PYSLAM is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * PYSLAM is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with PYSLAM. If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include "common/eigen_aliases.h"

#include <opencv2/core.hpp>

#include <utility>
#include <vector>

namespace pyslam {

// How the `num_features` budget is spread over the FAST candidates.
enum class CornerDistribution {
    // Each cell keeps its strongest corners up to a shared per-cell quota; the strongest
    // `num_features` overall are kept. A cell's unused quota is lost.
    Quota,
    // The budget is water-filled over the cells: every cell gets the same per-cell level,
    // a cell with fewer corners keeps them all and its unused share goes to the others.
    WaterFill,
    // ORB-SLAM-style quadtree over all candidates: regions are split (densest first)
    // until there are about `num_features` leaves; the strongest corner of each leaf is
    // kept. Spacing adapts to the local corner density; the grid only tiles detection.
    Quadtree,
};

// Uniform FAST extraction. The image is split into a regular cell grid, FAST runs on
// each cell, and `distribution` picks at most `num_features` corners.
// `cells` empty means every cell. A non-empty list restricts extraction to those
// (column, row) cells and is not resized to fit `num_features`.
// `allowed` uses the same convention as goodFeaturesToTrack: empty allows the
// whole image, and a CV_8UC1 mask keeps only nonzero pixels.
// `pad_cells` runs FAST on each cell padded by 4 px and keeps the corners inside the
// cell, so the candidates equal whole-image FAST. Without it, FAST cannot fire within
// 3 px of an inner cell edge.
// `min_distance` > 0 drops any candidate closer than that (in pixels) to a stronger
// accepted one, across cell edges, before the distribution step (as goodFeaturesToTrack).
// The spacing also holds for the returned points: a corner that sub-pixel refinement moves
// too close to a stronger one keeps its FAST pixel, or is dropped if that is too close too.
// With `cells`, out-of-range entries are skipped and the quota is shared by the rest.
struct CornerGridRequest {
    int num_features = 200;
    int grid_cols = 5;
    int grid_rows = 5;
    int fast_threshold = 10;
    bool nonmax_suppression = true;
    int border = 0;
    bool refine_subpixel = true;
    int subpixel_window = 5;
    CornerDistribution distribution = CornerDistribution::Quota;
    bool pad_cells = false;
    double min_distance = 0.0;
    std::vector<std::pair<int, int>> cells;
};

std::vector<Vec2d> detect_grid_fast(const cv::Mat &gray, const CornerGridRequest &request,
                                    const cv::Mat &allowed = cv::Mat());

} // namespace pyslam
