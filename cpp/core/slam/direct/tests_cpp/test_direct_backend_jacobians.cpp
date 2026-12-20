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


// Analytic Jacobians of the local-BA edges against central differences of their errors, through the
// same vertex updates that the optimizer applies. The edges are private to direct_backend.cpp, so this
// file compiles its own copy under another name.
#define optimize_direct_map optimize_direct_map_under_test
#include "../core/direct_backend.cpp"
#undef optimize_direct_map

#include "camera/camera_models.h"

#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

using namespace pyslam;

namespace {

int checked = 0;

// Compares both Jacobian blocks of `edge`, relative to their own size.
template <class Edge> void check_edge(Edge &edge, const std::string &label) {
    auto *point = static_cast<PointVertex *>(edge.vertex(0));
    auto *pose = static_cast<PoseVertex *>(edge.vertex(1));
    // The optimizer normally owns the memory that the edge Jacobians live in.
    g2o::JacobianWorkspace workspace;
    workspace.updateSize(&edge);
    workspace.allocate();
    static_cast<g2o::OptimizableGraph::Edge &>(edge).linearizeOplus(workspace);
    const Eigen::MatrixXd J_point = edge.jacobianOplusXi();
    const Eigen::MatrixXd J_pose = edge.jacobianOplusXj();
    const auto compare = [&](auto *vertex, const Eigen::MatrixXd &analytic, const char *block) {
        constexpr double kStep = 1e-6;
        Eigen::MatrixXd numeric(analytic.rows(), analytic.cols());
        for (int k = 0; k < analytic.cols(); ++k) {
            Eigen::VectorXd delta = Eigen::VectorXd::Zero(analytic.cols());
            Eigen::VectorXd errors[2];
            for (int side = 0; side < 2; ++side) {
                delta[k] = side ? kStep : -kStep;
                vertex->push();
                vertex->oplus(delta.data());
                edge.computeError();
                errors[side] = edge.error();
                vertex->pop();
            }
            numeric.col(k) = (errors[1] - errors[0]) / (2.0 * kStep);
        }
        const double difference = (numeric - analytic).norm() / std::max(numeric.norm(), 1e-3);
        if (!(numeric.norm() > 0.0) || !(difference < 1e-5)) {
            std::cerr << "analytic\n" << analytic << "\nnumeric\n" << numeric << std::endl;
            throw std::runtime_error(label + ": wrong " + block + " Jacobian, relative difference " +
                                     std::to_string(difference));
        }
        ++checked;
    };
    compare(point, J_point, "point");
    compare(pose, J_pose, "pose");
}

CameraPtr undistorted_pinhole() {
    auto camera = std::make_shared<PinholeCamera>();
    camera->type = CameraType::PINHOLE;
    camera->width = 640;
    camera->height = 480;
    camera->fx = 500.0;
    camera->fy = 510.0;
    camera->cx = 320.0;
    camera->cy = 240.0;
    camera->is_distorted = false;
    camera->set_intrinsic_matrices();
    return camera;
}

void run() {
    struct Model { const char *name; CameraPtr camera; bool wide; };
    const Model models[] = {
        {"pinhole", undistorted_pinhole(), false},
        {"radtan8", std::make_shared<PinholeRadtan8Camera>(640, 480, 517.306408, 516.469215, 318.643040, 255.313989,
                                                          0.262383, -0.953104, -0.005358, 0.002628, 1.163314, 0.0, 0.0, 0.0), false},
        {"kannala_brandt4", std::make_shared<KannalaBrandt4Camera>(512, 512, 190.97847715128717, 190.9733070521226,
                                                                   254.93170605935475, 256.8974428996504, 0.0034823894022493434,
                                                                   0.0007150348452162257, -0.0020532361418706202,
                                                                   0.00020293673591811182), true},
        {"double_sphere", std::make_shared<DoubleSphereCamera>(512, 512, 150.0, 150.0, 256.0, 256.0, -0.2, 0.6), true}};
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    const auto random3 = [&](double scale) { return Vec3d(scale * unit(rng), scale * unit(rng), scale * unit(rng)); };
    for (const Model &model : models) {
        int behind = 0;
        for (int i = 0; i < 200; ++i) {
            Eigen::Isometry3d Tcw = Eigen::Isometry3d::Identity();
            Tcw.linear() = Eigen::AngleAxisd(unit(rng) * 2.0, random3(1.0).normalized()).toRotationMatrix();
            Tcw.translation() = random3(3.0);
            Eigen::Isometry3d extrinsic = Eigen::Isometry3d::Identity(); // Left camera, then a rotated right one.
            if (i % 2) {
                extrinsic.linear() = Eigen::AngleAxisd(0.05, random3(1.0).normalized()).toRotationMatrix();
                extrinsic.translation() = Vec3d(-0.1, 0.002, -0.001);
            }
            const double angle = (model.wide ? 1.85 : 0.45) * std::abs(unit(rng)), azimuth = 3.1415 * unit(rng);
            const double range = 1.0 + 8.0 * std::abs(unit(rng));
            const Vec3d Xc = range * Vec3d(std::sin(angle) * std::cos(azimuth), std::sin(angle) * std::sin(azimuth), std::cos(angle));
            behind += Xc.z() < 0.0;
            PointVertex point;
            point.setId(0);
            point.setEstimate(Tcw.inverse() * Xc);
            PoseVertex pose;
            pose.setId(1);
            pose.setEstimate(g2o::SE3Quat(Tcw.linear(), Tcw.translation()));
            const auto attach = [&](auto &edge) { edge.setVertex(0, &point); edge.setVertex(1, &pose); };
            const std::string label = std::string(model.name) + " sample " + std::to_string(i);

            ProjectionEdge projection(*model.camera, extrinsic);
            attach(projection);
            projection.setMeasurement(Vec2d(100.0, 120.0));
            check_edge(projection, label + " projection");
            DepthEdge depth;
            attach(depth);
            depth.setMeasurement(2.0);
            check_edge(depth, label + " depth");
            InverseDepthPriorEdge prior(*model.camera);
            attach(prior);
            prior.setMeasurement(0.3);
            check_edge(prior, label + " inverse depth");
        }
        if ((behind > 5) != model.wide) throw std::runtime_error(std::string(model.name) + ": wrong point coverage");
    }
}

} // namespace

int main() {
    try {
        run();
    } catch (const std::exception &error) {
        std::cerr << "test_direct_backend_jacobians failed: " << error.what() << std::endl;
        return 1;
    }
    std::cout << "test_direct_backend_jacobians passed (" << checked << " Jacobian blocks)" << std::endl;
    return 0;
}
