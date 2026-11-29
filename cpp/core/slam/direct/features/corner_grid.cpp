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

#include "slam/direct/features/corner_grid.h"

#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <tuple>

namespace pyslam {
namespace {

// FAST circle radius (3) plus one pixel for the non-max suppression neighbourhood.
constexpr int kCellPad = 4;

using CellCandidates = std::vector<std::vector<cv::KeyPoint>>;

struct GridShape {
    int cols = 1;
    int rows = 1;
};

GridShape fitted_grid(const CornerGridRequest &request) {
    int cols = std::max(1, request.grid_cols);
    int rows = std::max(1, request.grid_rows);
    // A full-image request with more cells than corners would leave most cells empty.
    // Shrink the grid, keeping its aspect ratio, so each remaining cell can take a corner.
    // Round down so the fitted grid never has more cells than requested corners.
    if (request.cells.empty() && request.num_features < cols * rows) {
        const double ratio = static_cast<double>(cols) / static_cast<double>(rows);
        rows = std::max(1, static_cast<int>(std::floor(std::sqrt(request.num_features / ratio))));
        cols = std::max(1, std::min(request.num_features / rows,
                                    static_cast<int>(std::floor(static_cast<double>(rows) * ratio))));
    }
    return {cols, rows};
}

bool pixel_allowed(const cv::Mat &allowed, int x, int y) {
    return allowed.empty() || allowed.at<uchar>(y, x) != 0;
}

// Same acceptance test for raw FAST pixels and for sub-pixel refined corners.
bool corner_allowed(const cv::Mat &gray, const cv::Mat &allowed, int border, float px, float py) {
    const int x = static_cast<int>(std::lround(px));
    const int y = static_cast<int>(std::lround(py));
    if (x < border || y < border || x >= gray.cols - border || y >= gray.rows - border) {
        return false;
    }
    return pixel_allowed(allowed, x, y);
}

bool stronger(const cv::KeyPoint &a, const cv::KeyPoint &b) { return a.response > b.response; }

// Valid FAST corners of the cell [x0, x1) x [y0, y1), strongest first, in image coordinates.
std::vector<cv::KeyPoint> cell_candidates(const cv::Mat &gray, const CornerGridRequest &request,
                                          const cv::Mat &allowed, int border, int x0, int x1, int y0, int y1) {
    int px0 = x0;
    int px1 = x1;
    int py0 = y0;
    int py1 = y1;
    if (request.pad_cells) {
        // FAST skips pixels within 3 px of its input edge (radius-3 circle), and non-max
        // suppression compares each pixel with its 8 neighbours. Detecting on the cell
        // padded by 4 px, clipped to the image, and keeping only corners whose pixel lies
        // inside the cell gives the same corners as FAST on the whole image.
        px0 = std::max(0, x0 - kCellPad);
        px1 = std::min(gray.cols, x1 + kCellPad);
        py0 = std::max(0, y0 - kCellPad);
        py1 = std::min(gray.rows, y1 + kCellPad);
    }
    // FAST reads a radius-3 circle, so a smaller window cannot host a corner.
    if (x1 <= x0 || y1 <= y0 || px1 - px0 < 7 || py1 - py0 < 7) {
        return {};
    }
    std::vector<cv::KeyPoint> found;
    cv::FAST(gray(cv::Rect(px0, py0, px1 - px0, py1 - py0)), found, request.fast_threshold,
             request.nonmax_suppression);
    std::sort(found.begin(), found.end(), stronger);
    std::vector<cv::KeyPoint> kept;
    kept.reserve(found.size());
    for (const cv::KeyPoint &keypoint : found) {
        // FAST keypoints sit on integer pixels, so these coordinates are exact.
        const float x = keypoint.pt.x + static_cast<float>(px0);
        const float y = keypoint.pt.y + static_cast<float>(py0);
        if (x < static_cast<float>(x0) || x >= static_cast<float>(x1) || y < static_cast<float>(y0) ||
            y >= static_cast<float>(y1)) {
            continue;
        }
        if (!corner_allowed(gray, allowed, border, x, y)) {
            continue;
        }
        cv::KeyPoint placed = keypoint;
        placed.pt.x = x;
        placed.pt.y = y;
        kept.push_back(placed);
    }
    return kept;
}

// Greedy minimum-distance suppression over all cells, strongest first (as GFTT): a
// candidate closer than `min_distance` to a stronger accepted one is dropped, also
// across cell edges. Each cell keeps its strongest-first order.
void enforce_min_distance(CellCandidates &candidates, double min_distance, const cv::Size &size) {
    struct Ref {
        float response;
        size_t cell;
        size_t rank;
    };
    std::vector<Ref> order;
    for (size_t c = 0; c < candidates.size(); ++c) {
        for (size_t r = 0; r < candidates[c].size(); ++r) {
            order.push_back({candidates[c][r].response, c, r});
        }
    }
    std::sort(order.begin(), order.end(), [](const Ref &a, const Ref &b) {
        return std::tie(b.response, a.cell, a.rank) < std::tie(a.response, b.cell, b.rank);
    });
    // Buckets at least min_distance wide, so only the 3x3 neighbouring buckets can conflict.
    const double bucket = std::max(min_distance, 16.0);
    const int bucket_cols = static_cast<int>(std::ceil(size.width / bucket)) + 1;
    const int bucket_rows = static_cast<int>(std::ceil(size.height / bucket)) + 1;
    std::vector<std::vector<cv::Point2f>> accepted(static_cast<size_t>(bucket_cols * bucket_rows));
    std::vector<std::vector<char>> keep(candidates.size());
    for (size_t c = 0; c < candidates.size(); ++c) {
        keep[c].assign(candidates[c].size(), 0);
    }
    const double min_distance2 = min_distance * min_distance;
    for (const Ref &ref : order) {
        const cv::Point2f &pt = candidates[ref.cell][ref.rank].pt;
        const int bx = static_cast<int>(pt.x / bucket);
        const int by = static_cast<int>(pt.y / bucket);
        bool clear = true;
        for (int y = std::max(0, by - 1); clear && y <= std::min(bucket_rows - 1, by + 1); ++y) {
            for (int x = std::max(0, bx - 1); clear && x <= std::min(bucket_cols - 1, bx + 1); ++x) {
                for (const cv::Point2f &other : accepted[static_cast<size_t>(y * bucket_cols + x)]) {
                    const double dx = pt.x - other.x;
                    const double dy = pt.y - other.y;
                    if (dx * dx + dy * dy < min_distance2) {
                        clear = false;
                        break;
                    }
                }
            }
        }
        if (clear) {
            accepted[static_cast<size_t>(by * bucket_cols + bx)].push_back(pt);
            keep[ref.cell][ref.rank] = 1;
        }
    }
    for (size_t c = 0; c < candidates.size(); ++c) {
        std::vector<cv::KeyPoint> kept;
        for (size_t r = 0; r < candidates[c].size(); ++r) {
            if (keep[c][r]) kept.push_back(candidates[c][r]);
        }
        candidates[c] = std::move(kept);
    }
}

// Fixed quota per searched cell. The rounded-up quota can overshoot the budget; the
// strongest-first cap removes the excess. A cell's unused quota is lost.
std::vector<cv::KeyPoint> select_quota(const CellCandidates &candidates, int budget, size_t searched_cells) {
    const int num_cells = std::max<int>(1, static_cast<int>(searched_cells));
    const size_t quota = static_cast<size_t>(std::max(1, (budget + num_cells - 1) / num_cells));
    std::vector<cv::KeyPoint> selected;
    for (const std::vector<cv::KeyPoint> &cell : candidates) {
        const size_t take = std::min(quota, cell.size());
        selected.insert(selected.end(), cell.begin(), cell.begin() + static_cast<std::ptrdiff_t>(take));
    }
    if (selected.size() > static_cast<size_t>(budget)) {
        std::nth_element(selected.begin(), selected.begin() + budget, selected.end(), stronger);
        selected.resize(static_cast<size_t>(budget));
    }
    return selected;
}

// Water-filling of the budget over cells. Find the largest per-cell level q with
// sum_i min(q, n_i) <= budget and take min(q, n_i) corners from every cell, so a cell
// with little texture keeps all its corners and its unused share goes to the cells
// that have more. The slots left over go to the strongest (q+1)-th corners, one per
// cell. The result has exactly min(budget, total candidates) corners.
std::vector<cv::KeyPoint> select_water_fill(const CellCandidates &candidates, int budget) {
    size_t total = 0;
    size_t largest = 0;
    for (const std::vector<cv::KeyPoint> &cell : candidates) {
        total += cell.size();
        largest = std::max(largest, cell.size());
    }
    const size_t cap = static_cast<size_t>(budget);
    const auto taken_at = [&](size_t level) {
        size_t taken = 0;
        for (const std::vector<cv::KeyPoint> &cell : candidates) {
            taken += std::min(level, cell.size());
        }
        return taken;
    };
    size_t level = largest;
    if (total > cap) {
        // taken_at is nondecreasing; binary-search the largest level within budget.
        size_t lo = 0;
        size_t hi = largest;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1) / 2;
            if (taken_at(mid) <= cap) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        level = lo;
    }
    std::vector<cv::KeyPoint> selected;
    selected.reserve(std::min(total, cap));
    std::vector<cv::KeyPoint> next;
    for (const std::vector<cv::KeyPoint> &cell : candidates) {
        const size_t take = std::min(level, cell.size());
        selected.insert(selected.end(), cell.begin(), cell.begin() + static_cast<std::ptrdiff_t>(take));
        if (cell.size() > level) {
            next.push_back(cell[level]);
        }
    }
    // Fewer than next.size() slots remain, since level + 1 would exceed the budget.
    const size_t remaining = std::min(cap - selected.size(), next.size());
    if (remaining > 0) {
        std::stable_sort(next.begin(), next.end(), stronger);
        selected.insert(selected.end(), next.begin(), next.begin() + static_cast<std::ptrdiff_t>(remaining));
    }
    return selected;
}

// ORB-SLAM-style quadtree distribution (DistributeOctTree), deterministic. Root nodes
// tile the image by its aspect ratio. While there are fewer leaves than the budget,
// every leaf holding more than one candidate is split in four; once a full round could
// overshoot, the densest leaves are split first. Each leaf keeps its strongest corner.
std::vector<cv::KeyPoint> select_quadtree(const CellCandidates &candidates, int budget, const cv::Size &size) {
    std::vector<cv::KeyPoint> pool;
    for (const std::vector<cv::KeyPoint> &cell : candidates) {
        pool.insert(pool.end(), cell.begin(), cell.end());
    }
    const size_t cap = static_cast<size_t>(budget);
    if (pool.size() <= cap) {
        return pool;
    }
    struct Node {
        float x0, y0, x1, y1;
        std::vector<int> points;
    };
    const auto splittable = [](const Node &node) {
        // Distinct integer pixels always separate before a node shrinks below 1 px.
        return node.points.size() > 1 && (node.x1 - node.x0 > 1.0f || node.y1 - node.y0 > 1.0f);
    };
    const auto split = [&pool](const Node &node) {
        const float mx = 0.5f * (node.x0 + node.x1);
        const float my = 0.5f * (node.y0 + node.y1);
        Node children[4] = {{node.x0, node.y0, mx, my, {}},
                            {mx, node.y0, node.x1, my, {}},
                            {node.x0, my, mx, node.y1, {}},
                            {mx, my, node.x1, node.y1, {}}};
        for (int index : node.points) {
            const cv::Point2f &pt = pool[static_cast<size_t>(index)].pt;
            children[(pt.x >= mx ? 1 : 0) + (pt.y >= my ? 2 : 0)].points.push_back(index);
        }
        std::vector<Node> nonempty;
        for (Node &child : children) {
            if (!child.points.empty()) nonempty.push_back(std::move(child));
        }
        return nonempty;
    };

    const float width = static_cast<float>(size.width);
    const float height = static_cast<float>(size.height);
    const int num_roots = std::max(1, static_cast<int>(std::lround(width / height)));
    const float root_width = width / static_cast<float>(num_roots);
    std::vector<Node> nodes;
    for (int i = 0; i < num_roots; ++i) {
        nodes.push_back({root_width * static_cast<float>(i), 0.0f, root_width * static_cast<float>(i + 1), height, {}});
    }
    for (size_t i = 0; i < pool.size(); ++i) {
        const int root = std::min(num_roots - 1, static_cast<int>(pool[i].pt.x / root_width));
        nodes[static_cast<size_t>(root)].points.push_back(static_cast<int>(i));
    }
    nodes.erase(std::remove_if(nodes.begin(), nodes.end(), [](const Node &n) { return n.points.empty(); }),
                nodes.end());

    while (nodes.size() < cap) {
        std::vector<size_t> to_split;
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (splittable(nodes[i])) to_split.push_back(i);
        }
        if (to_split.empty()) {
            break;
        }
        // A full round adds at most 3 leaves per split node.
        if (nodes.size() + 3 * to_split.size() > cap) {
            std::stable_sort(to_split.begin(), to_split.end(), [&nodes](size_t a, size_t b) {
                return nodes[a].points.size() > nodes[b].points.size();
            });
        }
        std::vector<std::vector<Node>> children(nodes.size());
        std::vector<char> was_split(nodes.size(), 0);
        size_t count = nodes.size();
        for (size_t index : to_split) {
            if (count >= cap) break;
            children[index] = split(nodes[index]);
            was_split[index] = 1;
            count += children[index].size() - 1;
        }
        std::vector<Node> next;
        next.reserve(count);
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (was_split[i]) {
                for (Node &child : children[i]) next.push_back(std::move(child));
            } else {
                next.push_back(std::move(nodes[i]));
            }
        }
        nodes = std::move(next);
    }

    std::vector<cv::KeyPoint> selected;
    selected.reserve(nodes.size());
    for (const Node &node : nodes) {
        int best = node.points.front();
        for (int index : node.points) {
            if (pool[static_cast<size_t>(index)].response > pool[static_cast<size_t>(best)].response) best = index;
        }
        selected.push_back(pool[static_cast<size_t>(best)]);
    }
    // Splitting densest-first can still overshoot by up to 3 leaves.
    if (selected.size() > cap) {
        std::stable_sort(selected.begin(), selected.end(), stronger);
        selected.resize(cap);
    }
    return selected;
}

// Sub-pixel refinement moves a corner by up to half a window, so two corners spaced on their
// FAST pixels can end up closer than `min_distance`. Strongest first, keep each refined point
// if it is clear of the points already kept, else its FAST pixel if that is clear, else drop
// the corner. `points` is refined in place and stays aligned with `selected`.
void respace_refined(std::vector<cv::KeyPoint> &selected, std::vector<cv::Point2f> &points, double min_distance) {
    std::vector<size_t> order(selected.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&selected](size_t a, size_t b) { return stronger(selected[a], selected[b]); });
    const double min_distance2 = min_distance * min_distance;
    std::vector<cv::Point2f> kept_points;
    std::vector<char> keep(selected.size(), 0);
    const auto clear = [&](const cv::Point2f &p) {
        for (const cv::Point2f &q : kept_points) {
            const double dx = p.x - q.x;
            const double dy = p.y - q.y;
            if (dx * dx + dy * dy < min_distance2) return false;
        }
        return true;
    };
    for (size_t index : order) {
        for (const cv::Point2f &candidate : {points[index], selected[index].pt}) {
            if (clear(candidate)) {
                points[index] = candidate;
                kept_points.push_back(candidate);
                keep[index] = 1;
                break;
            }
        }
    }
    size_t out = 0;
    for (size_t i = 0; i < selected.size(); ++i) {
        if (!keep[i]) continue;
        selected[out] = selected[i];
        points[out] = points[i];
        ++out;
    }
    selected.resize(out);
    points.resize(out);
}

} // namespace

std::vector<Vec2d> detect_grid_fast(const cv::Mat &gray, const CornerGridRequest &request,
                                    const cv::Mat &allowed) {
    if (gray.empty() || gray.type() != CV_8UC1) {
        throw std::invalid_argument("detect_grid_fast: image must be CV_8UC1");
    }
    if (!allowed.empty() && (allowed.size() != gray.size() || allowed.type() != CV_8UC1)) {
        throw std::invalid_argument("detect_grid_fast: allowed mask must be empty or CV_8UC1 of the image size");
    }
    if (request.num_features < 1) {
        return {};
    }

    const GridShape grid = fitted_grid(request);
    const int border = std::max(0, request.border);
    std::vector<std::pair<int, int>> cells = request.cells;
    if (cells.empty()) {
        cells.reserve(static_cast<size_t>(grid.cols * grid.rows));
        for (int row = 0; row < grid.rows; ++row) {
            for (int col = 0; col < grid.cols; ++col) {
                cells.emplace_back(col, row);
            }
        }
    }

    CellCandidates candidates;
    candidates.reserve(cells.size());
    for (const std::pair<int, int> &cell : cells) {
        const int col = cell.first;
        const int row = cell.second;
        if (col < 0 || row < 0 || col >= grid.cols || row >= grid.rows) {
            continue;
        }
        candidates.push_back(cell_candidates(gray, request, allowed, border, col * gray.cols / grid.cols,
                                             (col + 1) * gray.cols / grid.cols, row * gray.rows / grid.rows,
                                             (row + 1) * gray.rows / grid.rows));
    }
    if (request.min_distance > 0.0) {
        enforce_min_distance(candidates, request.min_distance, gray.size());
    }

    std::vector<cv::KeyPoint> selected;
    switch (request.distribution) {
    case CornerDistribution::Quota:
        // Only the cells that were searched share the budget (out-of-range ones were skipped).
        selected = select_quota(candidates, request.num_features, candidates.size());
        break;
    case CornerDistribution::WaterFill:
        selected = select_water_fill(candidates, request.num_features);
        break;
    case CornerDistribution::Quadtree:
        selected = select_quadtree(candidates, request.num_features, gray.size());
        break;
    }

    std::vector<cv::Point2f> points;
    points.reserve(selected.size());
    for (const cv::KeyPoint &keypoint : selected) {
        points.push_back(keypoint.pt);
    }
    if (request.refine_subpixel && !points.empty()) {
        const int window = std::max(3, request.subpixel_window | 1);
        const int half = window / 2;
        std::vector<cv::Point2f> refinable;
        std::vector<int> refinable_index;
        refinable.reserve(points.size());
        for (size_t i = 0; i < points.size(); ++i) {
            const cv::Point2f &point = points[i];
            if (point.x >= half && point.y >= half && point.x < gray.cols - half && point.y < gray.rows - half) {
                refinable.push_back(point);
                refinable_index.push_back(static_cast<int>(i));
            }
        }
        if (!refinable.empty()) {
            // cornerSubPix takes the half-window: Size(2, 2) searches a 5x5 neighborhood.
            cv::cornerSubPix(gray, refinable, cv::Size(half, half), cv::Size(-1, -1),
                             cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 20, 0.001));
            for (size_t i = 0; i < refinable.size(); ++i) {
                // Refinement can move a corner by up to half a window. Keep the
                // validated FAST location if it would leave the border or the mask.
                const cv::Point2f &refined = refinable[i];
                if (std::isfinite(refined.x) && std::isfinite(refined.y) &&
                    corner_allowed(gray, allowed, border, refined.x, refined.y)) {
                    points[refinable_index[i]] = refined;
                }
            }
        }
    }

    if (request.min_distance > 0.0 && request.refine_subpixel) {
        respace_refined(selected, points, request.min_distance);
    }

    std::vector<Vec2d> result;
    result.reserve(points.size());
    for (const cv::Point2f &point : points) {
        result.emplace_back(point.x, point.y);
    }
    return result;
}

} // namespace pyslam
