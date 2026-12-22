#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <small_gicp/points/point_cloud.hpp>

namespace fast_lio_lc {

// Finds how far two tunnel submaps are shifted along the tunnel. Walls, floor and ceiling look the same everywhere,
// so scan matching cannot tell. Only what does not continue along the axis (niches, cabinets) is compared here.
struct AxialAlignParams {
  double voxel = 0.25;             // m
  double half_length = 12.0;       // m along the axis on both sides of the keyframe
  double max_shift = 8.0;          // m
  double wall_fill = 0.3;          // a cross-section cell filled over more than this share of the length is wall
  int min_features = 40;           // voxels, in the overlapping part of each submap
  double min_score = 0.75;         // share of feature voxels with a counterpart
  double min_margin = 0.2;         // score lead over any other shift, rejects repeating structures
};

struct AxialAlignResult {
  bool ok = false;
  double shift = 0.0;   // m, move the source by this along the axis
  double score = 0.0;
  double second = 0.0;  // best score away from the peak
  int target_features = 0;
  int source_features = 0;
};

namespace axial_detail {
using Cell = std::array<int, 3>;

inline std::vector<Cell> voxelize(
    const small_gicp::PointCloud& cloud,
    const Eigen::Isometry3d& T,
    const Eigen::Matrix3d& to_axis,
    const AxialAlignParams& p) {
  std::set<Cell> cells;
  for (size_t i = 0; i < cloud.size(); ++i) {
    const Eigen::Vector3d q = to_axis * (T * Eigen::Vector3d(cloud.point(i).head<3>()));
    if (std::abs(q.x()) >= p.half_length || std::abs(q.y()) > 20.0 || std::abs(q.z()) > 20.0) continue;
    cells.insert({static_cast<int>(std::floor(q.x() / p.voxel)), static_cast<int>(std::floor(q.y() / p.voxel)),
                  static_cast<int>(std::floor(q.z() / p.voxel))});
  }
  return std::vector<Cell>(cells.begin(), cells.end());
}
}  // namespace axial_detail

// T_target_source must already align the walls. axis: unit tunnel direction in the target frame, up: rough up
// direction in the target frame.
inline AxialAlignResult alignAxialFeatures(
    const small_gicp::PointCloud& target,
    const small_gicp::PointCloud& source,
    const Eigen::Isometry3d& T_target_source,
    const Eigen::Vector3d& axis,
    const Eigen::Vector3d& up,
    const AxialAlignParams& p = AxialAlignParams()) {
  using axial_detail::Cell;
  AxialAlignResult out;
  Eigen::Matrix3d to_axis;
  const Eigen::Vector3d side = up.cross(axis).normalized();
  to_axis << axis.transpose(), side.transpose(), axis.cross(side).transpose();
  const std::array<std::vector<Cell>, 2> cells = {
      axial_detail::voxelize(target, Eigen::Isometry3d::Identity(), to_axis, p),
      axial_detail::voxelize(source, T_target_source, to_axis, p)};

  const int half_n = static_cast<int>(std::round(p.half_length / p.voxel));
  std::set<std::pair<int, int>> wall;
  for (const auto& c : cells) {
    std::map<std::pair<int, int>, int> fill;
    for (const auto& v : c) ++fill[{v[1], v[2]}];
    for (const auto& f : fill) {
      if (f.second <= p.wall_fill * 2 * half_n) continue;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) wall.insert({f.first.first + dy, f.first.second + dz});
      }
    }
  }
  std::array<std::vector<Cell>, 2> feat;
  std::array<std::set<Cell>, 2> near;  // features and their neighbours
  for (int k = 0; k < 2; ++k) {
    for (const auto& v : cells[k]) {
      if (wall.count({v[1], v[2]})) continue;
      feat[k].push_back(v);
      for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dz = -1; dz <= 1; ++dz) near[k].insert({v[0] + dx, v[1] + dy, v[2] + dz});
        }
      }
    }
  }
  out.target_features = static_cast<int>(feat[0].size());
  out.source_features = static_cast<int>(feat[1].size());

  const int max_s = static_cast<int>(std::round(p.max_shift / p.voxel));
  std::vector<double> score(2 * max_s + 1, 0.0);
  for (int s = -max_s; s <= max_s; ++s) {
    std::array<int, 2> n = {0, 0};
    int hit = 0;
    for (int k = 0; k < 2; ++k) {
      const int to_other = k == 0 ? -s : s;
      for (const auto& v : feat[k]) {
        const int x = v[0] + to_other;
        if (x < -half_n || x >= half_n) continue;  // outside the other submap
        ++n[k];
        hit += static_cast<int>(near[1 - k].count({x, v[1], v[2]}));
      }
    }
    if (std::min(n[0], n[1]) >= p.min_features) score[s + max_s] = static_cast<double>(hit) / (n[0] + n[1]);
  }
  const int best = static_cast<int>(std::max_element(score.begin(), score.end()) - score.begin());
  // Neighbouring shifts score almost the same: take the middle of the peak.
  double weight = 0.0;
  double sum = 0.0;
  const int peak_half = static_cast<int>(std::ceil(1.5 / p.voxel));
  for (int i = 0; i < static_cast<int>(score.size()); ++i) {
    if (std::abs(i - best) > peak_half) out.second = std::max(out.second, score[i]);
    if (std::abs(i - best) <= 3) {
      const double w = std::max(0.0, score[i] - 0.8 * score[best]);
      weight += w;
      sum += w * (i - max_s);
    }
  }
  out.score = score[best];
  if (weight > 0.0) out.shift = sum / weight * p.voxel;
  out.ok = out.score >= p.min_score && out.score - out.second >= p.min_margin && std::abs(best - max_s) < max_s;
  return out;
}

}  // namespace fast_lio_lc
