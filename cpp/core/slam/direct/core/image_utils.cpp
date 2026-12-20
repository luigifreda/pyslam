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

#include "slam/direct/core/image_utils.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace pyslam {

void require_gray(const cv::Mat &img, const char *name) {
    if (img.empty() || img.type() != CV_8UC1) {
        throw std::invalid_argument(std::string(name) + " must be a non-empty CV_8UC1 image");
    }
}

float sample_gray(const cv::Mat &img, float x, float y) {
    if (img.cols < 2 || img.rows < 2) {
        return img.empty() ? 0.0f : static_cast<float>(img.at<uchar>(0, 0));
    }
    x = std::clamp(x, 0.0f, static_cast<float>(img.cols - 2));
    y = std::clamp(y, 0.0f, static_cast<float>(img.rows - 2));
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    const float i00 = static_cast<float>(img.at<uchar>(y0, x0));
    const float i10 = static_cast<float>(img.at<uchar>(y0, x0 + 1));
    const float i01 = static_cast<float>(img.at<uchar>(y0 + 1, x0));
    const float i11 = static_cast<float>(img.at<uchar>(y0 + 1, x0 + 1));
    return (1.0f - fx) * (1.0f - fy) * i00 + fx * (1.0f - fy) * i10 + (1.0f - fx) * fy * i01 +
           fx * fy * i11;
}

float sample_gray_aligner(const cv::Mat &img, float x, float y) {
    if (img.cols < 2 || img.rows < 2) {
        return img.empty() ? 0.0f : static_cast<float>(img.at<uchar>(0, 0));
    }
    if (x < 0.0f) {
        x = 0.0f;
    }
    if (y < 0.0f) {
        y = 0.0f;
    }
    if (x >= static_cast<float>(img.cols - 1)) {
        x = static_cast<float>(img.cols - 2);
    }
    if (y >= static_cast<float>(img.rows - 1)) {
        y = static_cast<float>(img.rows - 2);
    }
    const float xx = x - std::floor(x);
    const float yy = y - std::floor(y);
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(img.cols - 1, x0 + 1);
    const int y1 = std::min(img.rows - 1, y0 + 1);
    const float i00 = static_cast<float>(img.at<uchar>(y0, x0));
    const float i10 = static_cast<float>(img.at<uchar>(y0, x1));
    const float i01 = static_cast<float>(img.at<uchar>(y1, x0));
    const float i11 = static_cast<float>(img.at<uchar>(y1, x1));
    return (1.0f - xx) * (1.0f - yy) * i00 + xx * (1.0f - yy) * i10 + (1.0f - xx) * yy * i01 +
           xx * yy * i11;
}

ImagePyramid build_pyramid(const cv::Mat &image, const DirectSlamParams &params) {
    ImagePyramid pyramid;
    pyramid.levels.reserve(static_cast<size_t>(std::max(0, params.num_pyramid_levels)));
    pyramid.scales.reserve(static_cast<size_t>(std::max(0, params.num_pyramid_levels)));
    for (int level = 0; level < params.num_pyramid_levels; ++level) {
        if (level == 0) {
            pyramid.levels.push_back(image);
            pyramid.scales.push_back(1.0);
            continue;
        }
        const cv::Mat &previous = pyramid.levels.back();
        const cv::Size size(std::max(1, static_cast<int>(std::lround(previous.cols * params.pyramid_scale))),
                            std::max(1, static_cast<int>(std::lround(previous.rows * params.pyramid_scale))));
        cv::Mat resized;
        cv::resize(previous, resized, size, 0.0, 0.0, cv::INTER_LINEAR);
        pyramid.levels.push_back(resized);
        pyramid.scales.push_back(pyramid.scales.back() * params.pyramid_scale);
    }
    return pyramid;
}

namespace {

constexpr int kNumQuantiles = 14;
using GrayHistogram = std::array<int, 256>;

GrayHistogram gray_histogram(const cv::Mat &img) {
    GrayHistogram histogram{};
    for (int row = 0; row < img.rows; ++row) {
        const uchar *pixels = img.ptr<uchar>(row);
        for (int col = 0; col < img.cols; ++col) ++histogram[pixels[col]];
    }
    return histogram;
}

// Gray levels below which 30%, 35%, ... 95% of the pixels lie, interpolated inside each bin.
// The darkest 30% is left out: it is mostly vignetting and black level on wide-angle images.
std::array<double, kNumQuantiles> gray_quantiles(const GrayHistogram &histogram, double total) {
    std::array<double, kNumQuantiles> quantiles{};
    double below = 0.0;
    int level = 0;
    for (int i = 0; i < kNumQuantiles; ++i) {
        const double target = (0.30 + 0.05 * i) * total;
        while (level < 255 && below + histogram[level] < target) below += histogram[level++];
        quantiles[i] = level - 0.5 + (target - below) / std::max(histogram[level], 1);
    }
    return quantiles;
}

double histogram_gain(const GrayHistogram &reference, double total_ref, const GrayHistogram &current,
                      double total_cur) {
    constexpr double kMinGray = 3.0;
    constexpr double kMaxGray = 245.0;
    const auto usable = [](double gray) { return gray > kMinGray && gray < kMaxGray; };
    const auto quantiles_ref = gray_quantiles(reference, total_ref);
    const auto quantiles_cur = gray_quantiles(current, total_cur);
    std::vector<double> ratios;
    for (int i = 0; i < kNumQuantiles; ++i) {
        if (usable(quantiles_ref[i]) && usable(quantiles_cur[i])) ratios.push_back(quantiles_cur[i] / quantiles_ref[i]);
    }
    if (ratios.size() < 3) return 1.0;
    std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
    return ratios[ratios.size() / 2];
}

} // namespace

double brightness_gain(const cv::Mat &reference, const cv::Mat &current) {
    require_gray(reference, "brightness_gain reference");
    require_gray(current, "brightness_gain current");
    return histogram_gain(gray_histogram(reference), static_cast<double>(reference.total()),
                          gray_histogram(current), static_cast<double>(current.total()));
}

bool is_brightness_step(double gain) { return gain >= kMinBrightnessRatio || gain <= 1.0 / kMinBrightnessRatio; }

double brightness_step(const cv::Mat &previous, const cv::Mat &current, const DirectSlamParams &params) {
    if (!params.brightness_compensation || previous.empty() || current.empty()) return 1.0;
    const double gain = brightness_gain(previous, current);
    return is_brightness_step(gain) ? gain : 1.0;
}

cv::Mat match_brightness(const cv::Mat &previous, const cv::Mat &current, const DirectSlamParams &params) {
    return brightness_step(previous, current, params) == 1.0 ? previous : match_histogram(previous, current);
}

cv::Mat match_histogram(const cv::Mat &reference, const cv::Mat &current) {
    require_gray(reference, "match_histogram reference");
    require_gray(current, "match_histogram current");
    const GrayHistogram histogram_ref = gray_histogram(reference);
    const GrayHistogram histogram_cur = gray_histogram(current);
    const double total_ref = static_cast<double>(reference.total());
    const double total_cur = static_cast<double>(current.total());
    // Each gray level goes to the level with the same share of pixels at or below it.
    cv::Mat table(1, 256, CV_8U);
    double share_ref = 0.0;
    double share_cur = histogram_cur[0] / total_cur;
    double share_previous = 0.0;
    int level = 0;
    for (int gray = 0; gray < 256; ++gray) {
        share_ref += histogram_ref[gray] / total_ref;
        while (level < 255 && share_cur < share_ref) {
            share_previous = share_cur;
            share_cur += histogram_cur[++level] / total_cur;
        }
        const double width = share_cur - share_previous;
        const double fraction = width > 0.0 ? std::clamp((share_ref - share_previous) / width, 0.0, 1.0) : 1.0;
        table.at<uchar>(0, gray) = cv::saturate_cast<uchar>(level - 1 + fraction);
    }
    cv::Mat matched;
    cv::LUT(reference, table, matched);
    return matched;
}

} // namespace pyslam
