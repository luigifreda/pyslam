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

#include "camera/camera.h"
#include "common/eigen_aliases.h"

#include <Eigen/Geometry>

namespace pyslam {

// Ray geometry on raw pixels, shared by depth measurement, the monocular initializer and the
// photometric modules. Pure geometry: no image access, no tracking state.

// Depth convention of the tracking geometry. A camera that only sees points in front of it
// (Camera::requires_positive_depth(): pinhole, rational pinhole) uses the camera-frame z.
// Kannala-Brandt and double sphere also see rays past 90 degrees, where z is zero or negative:
// there the depth is the range along the ray. Landmark gates, photometric reference depths,
// inverse-depth seeds and monocular priors all follow this convention. Sensor depth images and
// rectified disparity always store z: see lift_pixel_depth().
double tracking_depth(const Camera &camera, const Vec3d &X);

// Finite point whose tracking depth exceeds min_depth. This is only the depth half of the
// visibility test: a wide-angle model can still reject a ray in project_with_jacobian().
bool has_tracking_depth(const Camera &camera, const Vec3d &X, double min_depth = 0.0);

// Lift a raw pixel at a tracking depth. False when the pixel has no usable ray.
bool lift_reference_point(const Camera &camera, const Vec2d &pixel, double depth, Vec3d &X_ref);

// SVO computeTau(): uncertainty of the tracking depth for a point at that depth on the reference
// ray through pixel_ref, given the current camera, for an angular error px_error_angle.
// Returns a negative value when the geometry is degenerate (no baseline, ray at infinity).
double depth_uncertainty_one_pixel(const Camera &camera, const Eigen::Isometry3d &T_cur_ref,
                                   const Vec2d &pixel_ref, double depth, double px_error_angle);

} // namespace pyslam
