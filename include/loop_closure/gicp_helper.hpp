#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <small_gicp/ann/gaussian_voxelmap.hpp>
#include <small_gicp/factors/gicp_factor.hpp>
#include <small_gicp/factors/robust_kernel.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/registration/reduction_omp.hpp>
#include <small_gicp/registration/registration.hpp>
#include <small_gicp/util/downsampling_omp.hpp>
#include <small_gicp/util/normal_estimation_omp.hpp>

namespace fast_lio_lc {

struct GicpParams {
  double voxel_resolution = 0.5;
  double downsampling_resolution = 0.3;
  double min_range = 0.5;
  double max_range = 50.0;
  double max_correspondence_distance = 1.5;
  double cauchy_scale = 5.0;
  int max_iterations = 10;
  int num_threads = 3;
  int num_neighbors = 10;
  double rotation_eps = 0.1 * M_PI / 180.0;
  double translation_eps = 1e-3;
  double min_trans_eig_thresh = 50.0;
  double max_trans_cond_ratio = 50.0;
  bool estimate_source_cov = true;
};

struct AlignResult {
  Eigen::Isometry3d T_target_source = Eigen::Isometry3d::Identity();
  bool converged = false;
  size_t iterations = 0;
  size_t num_inliers = 0;
  double inlier_ratio = 0.0;
  double rmse = 0.0;
  double min_trans_eig = 0.0;
  double trans_cond_ratio = 1e9;
  bool is_degenerate = true;
  // Translation directions in the source frame (columns), and which of them are too weakly constrained.
  Eigen::Matrix3d trans_dirs = Eigen::Matrix3d::Identity();
  std::array<bool, 3> weak_dir{{true, true, true}};
  Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
  double elapsed_ms = 0.0;
};

inline void fillIsotropicCovariances(small_gicp::PointCloud& cloud, double sigma_sq = 1e-2) {
  Eigen::Matrix4d cov = Eigen::Matrix4d::Identity() * sigma_sq;
  cov(3, 3) = 0.0;
  for (size_t i = 0; i < cloud.size(); ++i) {
    cloud.cov(i) = cov;
  }
}

template <typename PointT>
inline small_gicp::PointCloud::Ptr pclToSmallGicp(
    const pcl::PointCloud<PointT>& cloud,
    double min_range,
    double max_range,
    double downsample_res,
    int num_threads = 3,
    bool compute_cov = true,
    int num_neighbors = 10) {
  auto raw = std::make_shared<small_gicp::PointCloud>();
  raw->points.reserve(cloud.size());
  const double min_sq = min_range * min_range;
  const double max_sq = max_range * max_range;
  for (const auto& pt : cloud.points) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) {
      continue;
    }
    const double d2 = static_cast<double>(pt.x) * pt.x +
                      static_cast<double>(pt.y) * pt.y +
                      static_cast<double>(pt.z) * pt.z;
    if (d2 < min_sq || d2 > max_sq) {
      continue;
    }
    raw->points.emplace_back(pt.x, pt.y, pt.z, 1.0);
  }
  raw->resize(raw->points.size());

  small_gicp::PointCloud::Ptr out = raw;
  if (downsample_res > 1e-4 && !raw->empty()) {
    out = small_gicp::voxelgrid_sampling_omp(*raw, downsample_res, std::max(1, num_threads));
  }

  if (!out->empty()) {
    if (compute_cov) {
      small_gicp::estimate_covariances_omp(*out, num_neighbors, std::max(1, num_threads));
    } else {
      fillIsotropicCovariances(*out);
    }
  }
  return out;
}

inline small_gicp::PointCloud::Ptr mergeCloudsToFrame(
    const std::vector<std::pair<Eigen::Isometry3d, small_gicp::PointCloud::Ptr>>& frames,
    const Eigen::Isometry3d& target_frame_pose,
    double downsample_res,
    int num_threads = 3,
    bool compute_cov = true,
    int num_neighbors = 10) {
  auto merged = std::make_shared<small_gicp::PointCloud>();
  size_t total_pts = 0;
  for (const auto& f : frames) {
    if (f.second) {
      total_pts += f.second->size();
    }
  }
  merged->points.reserve(total_pts);

  const Eigen::Isometry3d T_target_inv = target_frame_pose.inverse();
  for (const auto& f : frames) {
    if (!f.second || f.second->empty()) {
      continue;
    }
    const Eigen::Isometry3d T_rel = T_target_inv * f.first;
    for (size_t i = 0; i < f.second->size(); ++i) {
      merged->points.emplace_back(T_rel * f.second->point(i));
    }
  }
  merged->resize(merged->points.size());

  small_gicp::PointCloud::Ptr out = merged;
  if (downsample_res > 1e-4 && !merged->empty()) {
    out = small_gicp::voxelgrid_sampling_omp(*merged, downsample_res, std::max(1, num_threads));
  }

  if (!out->empty()) {
    if (compute_cov) {
      small_gicp::estimate_covariances_omp(*out, num_neighbors, std::max(1, num_threads));
    } else {
      fillIsotropicCovariances(*out);
    }
  }
  return out;
}

inline small_gicp::GaussianVoxelMap::Ptr buildGaussianVoxelMap(
    const small_gicp::PointCloud& cloud,
    double voxel_resolution,
    int search_offsets = 27) {
  auto voxelmap = std::make_shared<small_gicp::GaussianVoxelMap>(voxel_resolution);
  voxelmap->lru_horizon = std::numeric_limits<size_t>::max();
  voxelmap->lru_clear_cycle = std::numeric_limits<size_t>::max();
  voxelmap->set_search_offsets(search_offsets);
  if (!cloud.empty()) {
    voxelmap->insert(cloud);
  }
  return voxelmap;
}

inline AlignResult alignVGICP(
    const small_gicp::GaussianVoxelMap& target_voxelmap,
    const small_gicp::PointCloud& source_cloud,
    const Eigen::Isometry3d& init_T,
    const GicpParams& params) {
  AlignResult out;
  out.T_target_source = init_T;

  if (target_voxelmap.size() < 10 || source_cloud.size() < 20) {
    return out;
  }

  const auto t0 = std::chrono::steady_clock::now();

  using RobustGICP = small_gicp::RobustFactor<small_gicp::Cauchy, small_gicp::GICPFactor>;
  small_gicp::Registration<RobustGICP, small_gicp::ParallelReductionOMP> reg;
  reg.point_factor.robust_kernel.c = params.cauchy_scale;
  reg.rejector.max_dist_sq = params.max_correspondence_distance * params.max_correspondence_distance;
  reg.criteria.rotation_eps = params.rotation_eps;
  reg.criteria.translation_eps = params.translation_eps;
  reg.reduction.num_threads = std::max(1, params.num_threads);
  reg.optimizer.max_iterations = std::max(1, params.max_iterations);
  reg.optimizer.verbose = false;

  const small_gicp::RegistrationResult res =
      reg.align(target_voxelmap, source_cloud, target_voxelmap, init_T);

  out.T_target_source = res.T_target_source;
  out.T_target_source.linear() =
      Eigen::Quaterniond(out.T_target_source.linear()).normalized().toRotationMatrix();
  out.iterations = res.iterations;
  out.H = res.H;

  // Compute Euclidean inlier ratio & RMSE against target GaussianVoxelMap
  const double max_sq_dist = params.max_correspondence_distance * params.max_correspondence_distance;
  size_t euclid_inliers = 0;
  double sum_sq_dist = 0.0;
  for (size_t i = 0; i < source_cloud.size(); ++i) {
    const Eigen::Vector4d pt_target = out.T_target_source * source_cloud.point(i);
    size_t idx = 0;
    double sq_dist = 0.0;
    if (target_voxelmap.nearest_neighbor_search(pt_target, &idx, &sq_dist) && sq_dist <= max_sq_dist) {
      ++euclid_inliers;
      sum_sq_dist += sq_dist;
    }
  }

  out.num_inliers = euclid_inliers;
  out.inlier_ratio = static_cast<double>(euclid_inliers) / static_cast<double>(source_cloud.size());
  out.rmse = (euclid_inliers > 0)
                 ? std::sqrt(sum_sq_dist / static_cast<double>(euclid_inliers))
                 : 1e9;
  out.converged = res.converged || (euclid_inliers >= 20 && out.iterations > 0);

  // In small_gicp::GICPFactor, cols 0..2 are rotation and cols 3..5 are translation.
  const Eigen::Matrix3d H_trans = 0.5 * (res.H.block<3, 3>(3, 3) + res.H.block<3, 3>(3, 3).transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(H_trans);
  if (es.info() == Eigen::Success) {
    const Eigen::Vector3d evals = es.eigenvalues();
    out.min_trans_eig = evals(0);
    const double max_eig = evals(2);
    out.trans_cond_ratio = (out.min_trans_eig > 1e-6) ? (max_eig / out.min_trans_eig) : 1e9;
    out.is_degenerate = (out.min_trans_eig < params.min_trans_eig_thresh) ||
                        (out.trans_cond_ratio > params.max_trans_cond_ratio);
    out.trans_dirs = es.eigenvectors();
    for (int i = 0; i < 3; ++i) {
      out.weak_dir[i] = evals(i) < params.min_trans_eig_thresh || max_eig > params.max_trans_cond_ratio * evals(i);
    }
  } else {
    out.is_degenerate = true;
  }

  const auto t1 = std::chrono::steady_clock::now();
  out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return out;
}

inline pcl::PointCloud<pcl::PointXYZI>::Ptr smallGicpToPcl(
    const small_gicp::PointCloud& cloud,
    const Eigen::Isometry3d& T = Eigen::Isometry3d::Identity(),
    float intensity = 0.0f) {
  auto out = pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>());
  out->reserve(cloud.size());
  for (size_t i = 0; i < cloud.size(); ++i) {
    const Eigen::Vector4d p = T * cloud.point(i);
    pcl::PointXYZI q;
    q.x = static_cast<float>(p.x());
    q.y = static_cast<float>(p.y());
    q.z = static_cast<float>(p.z());
    q.intensity = intensity;
    out->push_back(q);
  }
  return out;
}

}  // namespace fast_lio_lc
