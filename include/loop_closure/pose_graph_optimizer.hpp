#pragma once

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <ceres/ceres.h>
#include <ceres/version.h>

namespace fast_lio_lc {

struct Pose3d {
  Eigen::Vector3d p = Eigen::Vector3d::Zero();
  Eigen::Quaterniond q = Eigen::Quaterniond::Identity();  // coeffs() memory order: [x, y, z, w]
};

struct PoseGraphEdge {
  int from_id = -1;
  int to_id = -1;
  Eigen::Isometry3d T_from_to = Eigen::Isometry3d::Identity();
  Eigen::Matrix<double, 6, 6> sqrt_info = Eigen::Matrix<double, 6, 6>::Identity();
};

class PoseGraph3dErrorTerm {
 public:
  PoseGraph3dErrorTerm(
      const Eigen::Isometry3d& T_ab_measured,
      const Eigen::Matrix<double, 6, 6>& sqrt_information)
      : p_ab_measured_(T_ab_measured.translation()),
        q_ab_measured_(T_ab_measured.linear()),
        sqrt_information_(sqrt_information) {
    q_ab_measured_.normalize();
  }

  template <typename T>
  bool operator()(
      const T* const p_a_ptr,
      const T* const q_a_ptr,
      const T* const p_b_ptr,
      const T* const q_b_ptr,
      T* residuals_ptr) const {
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> p_a(p_a_ptr);
    Eigen::Map<const Eigen::Quaternion<T>> q_a(q_a_ptr);
    Eigen::Map<const Eigen::Matrix<T, 3, 1>> p_b(p_b_ptr);
    Eigen::Map<const Eigen::Quaternion<T>> q_b(q_b_ptr);

    const Eigen::Quaternion<T> q_a_inv = q_a.conjugate();
    const Eigen::Quaternion<T> q_ab_est = q_a_inv * q_b;
    const Eigen::Matrix<T, 3, 1> p_ab_est = q_a_inv * (p_b - p_a);

    const Eigen::Quaternion<T> delta_q = q_ab_measured_.cast<T>() * q_ab_est.conjugate();

    Eigen::Map<Eigen::Matrix<T, 6, 1>> residuals(residuals_ptr);
    residuals.template block<3, 1>(0, 0) = p_ab_est - p_ab_measured_.cast<T>();
    residuals.template block<3, 1>(3, 0) = T(2.0) * delta_q.vec();
    residuals.applyOnTheLeft(sqrt_information_.template cast<T>());
    return true;
  }

  static ceres::CostFunction* Create(
      const Eigen::Isometry3d& T_ab_measured,
      const Eigen::Matrix<double, 6, 6>& sqrt_information) {
    return new ceres::AutoDiffCostFunction<PoseGraph3dErrorTerm, 6, 3, 4, 3, 4>(
        new PoseGraph3dErrorTerm(T_ab_measured, sqrt_information));
  }

 private:
  Eigen::Vector3d p_ab_measured_;
  Eigen::Quaterniond q_ab_measured_;
  Eigen::Matrix<double, 6, 6> sqrt_information_;
};

// Roll/pitch constraint: the map z axis seen from the node must match the measured up direction.
class GravityErrorTerm {
 public:
  GravityErrorTerm(const Eigen::Vector3d& up_body, double weight) : up_body_(up_body), weight_(weight) {}

  template <typename T>
  bool operator()(const T* const q_ptr, T* residuals_ptr) const {
    Eigen::Map<const Eigen::Quaternion<T>> q(q_ptr);
    Eigen::Map<Eigen::Matrix<T, 3, 1>> residuals(residuals_ptr);
    const Eigen::Matrix<T, 3, 1> up_map(T(0.0), T(0.0), T(1.0));
    residuals = T(weight_) * (q.conjugate() * up_map - up_body_.cast<T>());
    return true;
  }

  static ceres::CostFunction* Create(const Eigen::Vector3d& up_body, double weight) {
    return new ceres::AutoDiffCostFunction<GravityErrorTerm, 3, 4>(new GravityErrorTerm(up_body, weight));
  }

 private:
  Eigen::Vector3d up_body_;
  double weight_;
};

class PoseGraphOptimizer {
 public:
  void clear() {
    gravity_factors_.clear();
    poses_.clear();
    odom_edges_.clear();
    loop_edges_.clear();
  }

  void addNode(int id, const Eigen::Isometry3d& pose) {
    Pose3d p3;
    p3.p = pose.translation();
    p3.q = Eigen::Quaterniond(pose.linear()).normalized();
    poses_[id] = p3;
  }

  // Left-multiply every node by T (global gauge change, e.g. re-leveling).
  // Relative edges are frame-invariant, so the graph stays consistent.
  void transformAll(const Eigen::Isometry3d& T) {
    const Eigen::Quaterniond qT(T.linear());
    for (auto& kv : poses_) {
      kv.second.p = T * kv.second.p;
      kv.second.q = (qT * kv.second.q).normalized();
    }
  }

  bool hasNode(int id) const { return poses_.find(id) != poses_.end(); }

  void addOdomEdge(
      int from_id,
      int to_id,
      const Eigen::Isometry3d& T_from_to,
      double trans_sigma = 0.05,
      double rot_sigma = 0.02) {
    odom_edges_.push_back(makeEdge(from_id, to_id, T_from_to, trans_sigma, rot_sigma));
  }

  void addLoopEdge(
      int from_id,
      int to_id,
      const Eigen::Isometry3d& T_from_to,
      double trans_sigma = 0.15,
      double rot_sigma = 0.05) {
    loop_edges_.push_back(makeEdge(from_id, to_id, T_from_to, trans_sigma, rot_sigma));
  }

  // Loop edge that is almost free along one direction (unit vector in the from frame), e.g. along a tunnel.
  void addLoopEdgeFreeAlong(
      int from_id,
      int to_id,
      const Eigen::Isometry3d& T_from_to,
      const Eigen::Vector3d& axis,
      double axis_sigma,
      double trans_sigma,
      double rot_sigma) {
    PoseGraphEdge e = makeEdge(from_id, to_id, T_from_to, trans_sigma, rot_sigma);
    e.sqrt_info.block<3, 3>(0, 0) +=
        (1.0 / std::max(1e-4, axis_sigma) - 1.0 / std::max(1e-4, trans_sigma)) * axis * axis.transpose();
    loop_edges_.push_back(e);
  }

  // up_body: unit up direction in the node frame. Setting it again replaces the old one.
  void setGravityFactor(int id, const Eigen::Vector3d& up_body, double sigma_rad) {
    gravity_factors_[id] = std::make_pair(up_body.normalized(), 1.0 / std::max(1e-4, sigma_rad));
  }

  size_t numGravityFactors() const { return gravity_factors_.size(); }
  size_t numNodes() const { return poses_.size(); }
  size_t numLoopEdges() const { return loop_edges_.size(); }

  Eigen::Isometry3d getPose(int id) const {
    auto it = poses_.find(id);
    if (it == poses_.end()) {
      return Eigen::Isometry3d::Identity();
    }
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation() = it->second.p;
    T.linear() = it->second.q.normalized().toRotationMatrix();
    return T;
  }

  std::map<int, Eigen::Isometry3d> getAllPoses() const {
    std::map<int, Eigen::Isometry3d> out;
    for (const auto& kv : poses_) {
      Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
      T.translation() = kv.second.p;
      T.linear() = kv.second.q.normalized().toRotationMatrix();
      out[kv.first] = T;
    }
    return out;
  }

  bool optimize(int max_iterations = 50, int num_threads = 2, double cauchy_scale = 2.0) {
    if (poses_.size() < 2) {
      return false;
    }

    if (loop_edges_.empty()) {
      return solveOnce(max_iterations, num_threads, 0.0, 0.0);
    }

    // Stage 1: Global drift closure (never vanishes on 10-30m corridor drift)
    const double stage1_huber = (loop_edges_.size() == 1) ? 0.0 : 3.0;
    const bool ok1 = solveOnce(max_iterations, num_threads, stage1_huber, 0.0);

    // Stage 2: Robust outlier refinement when multiple loop edges exist
    if (loop_edges_.size() >= 2 && cauchy_scale > 0.0) {
      return solveOnce(max_iterations, num_threads, 0.0, cauchy_scale);
    }
    return ok1;
  }

 private:
  bool solveOnce(
      int max_iterations,
      int num_threads,
      double huber_scale,
      double cauchy_scale) {
    ceres::Problem problem;
#if CERES_VERSION_MAJOR > 2 || (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)
    ceres::Manifold* quat_manifold = new ceres::EigenQuaternionManifold;
#else
    ceres::LocalParameterization* quat_param = new ceres::EigenQuaternionParameterization;
#endif

    for (auto& kv : poses_) {
      kv.second.q.normalize();
      problem.AddParameterBlock(kv.second.p.data(), 3);
      problem.AddParameterBlock(kv.second.q.coeffs().data(), 4);
#if CERES_VERSION_MAJOR > 2 || (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 1)
      problem.SetManifold(kv.second.q.coeffs().data(), quat_manifold);
#else
      problem.SetParameterization(kv.second.q.coeffs().data(), quat_param);
#endif
    }

    auto first_it = poses_.begin();
    problem.SetParameterBlockConstant(first_it->second.p.data());
    problem.SetParameterBlockConstant(first_it->second.q.coeffs().data());

    for (const auto& e : odom_edges_) {
      auto it_a = poses_.find(e.from_id);
      auto it_b = poses_.find(e.to_id);
      if (it_a == poses_.end() || it_b == poses_.end()) continue;
      ceres::CostFunction* cost = PoseGraph3dErrorTerm::Create(e.T_from_to, e.sqrt_info);
      problem.AddResidualBlock(
          cost, nullptr,
          it_a->second.p.data(), it_a->second.q.coeffs().data(),
          it_b->second.p.data(), it_b->second.q.coeffs().data());
    }

    for (const auto& e : loop_edges_) {
      auto it_a = poses_.find(e.from_id);
      auto it_b = poses_.find(e.to_id);
      if (it_a == poses_.end() || it_b == poses_.end()) continue;
      ceres::CostFunction* cost = PoseGraph3dErrorTerm::Create(e.T_from_to, e.sqrt_info);
      ceres::LossFunction* loss = nullptr;
      if (cauchy_scale > 0.0) {
        loss = new ceres::CauchyLoss(cauchy_scale);
      } else if (huber_scale > 0.0) {
        loss = new ceres::HuberLoss(huber_scale);
      }
      problem.AddResidualBlock(
          cost, loss,
          it_a->second.p.data(), it_a->second.q.coeffs().data(),
          it_b->second.p.data(), it_b->second.q.coeffs().data());
    }

    for (const auto& g : gravity_factors_) {
      auto it = poses_.find(g.first);
      if (it == poses_.end()) continue;
      problem.AddResidualBlock(
          GravityErrorTerm::Create(g.second.first, g.second.second), nullptr,
          it->second.q.coeffs().data());
    }

    ceres::Solver::Options options;
    options.max_num_iterations = max_iterations;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    options.num_threads = std::max(1, num_threads);

    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    for (auto& kv : poses_) {
      kv.second.q.normalize();
    }
    return summary.IsSolutionUsable();
  }
  static PoseGraphEdge makeEdge(
      int from_id,
      int to_id,
      const Eigen::Isometry3d& T_from_to,
      double trans_sigma,
      double rot_sigma) {
    PoseGraphEdge e;
    e.from_id = from_id;
    e.to_id = to_id;
    e.T_from_to = T_from_to;
    e.sqrt_info.setZero();
    const double inv_t = 1.0 / std::max(1e-4, trans_sigma);
    const double inv_r = 1.0 / std::max(1e-4, rot_sigma);
    e.sqrt_info.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * inv_t;
    e.sqrt_info.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * inv_r;
    return e;
  }

  std::map<int, Pose3d> poses_;
  std::vector<PoseGraphEdge> odom_edges_;
  std::vector<PoseGraphEdge> loop_edges_;
  std::map<int, std::pair<Eigen::Vector3d, double>> gravity_factors_;  // up in node frame, weight
};

}  // namespace fast_lio_lc
