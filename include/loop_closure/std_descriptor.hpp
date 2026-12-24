#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/SVD>

#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/util/downsampling_omp.hpp>

namespace fast_lio_lc {

struct StdParams {
  double keypoint_voxel_res = 0.35;
  double neighbor_radius = 1.2;
  int min_neighbors = 8;
  int max_neighbors = 24;
  double min_corner_eig = 0.004;
  double nms_radius = 1.2;
  int max_keypoints = 45;

  double min_side_len = 2.0;
  double max_side_len = 30.0;
  double side_resolution = 0.5;
  double min_triangle_area = 1.5;
  int k_tri_neighbors = 8;
  int max_triangles_per_submap = 300;

  int min_match_votes = 2;
  int max_candidates_to_verify = 12;
  int max_tri_pairs_per_submap = 15;
  double verify_inlier_dist = 0.85;
  double min_normal_cos = 0.35;
  int min_geom_inliers = 5;
  int num_threads = 2;
};

struct StructKeypoint {
  Eigen::Vector3d pos = Eigen::Vector3d::Zero();
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
  double score = 0.0;
};

struct TriangleDesc {
  int submap_id = -1;
  std::array<Eigen::Vector3d, 3> vertices;
  std::array<Eigen::Vector3d, 3> normals;
  Eigen::Vector3d side_lengths = Eigen::Vector3d::Zero();  // L0 <= L1 <= L2
};

struct SubmapRecord {
  int id = -1;
  int keyframe_id = -1;
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  std::vector<StructKeypoint> keypoints;
};

struct StdMatch {
  int submap_id = -1;
  int keyframe_id = -1;
  int vote_count = 0;
  int geom_inliers = 0;
  double mean_error = 1e9;
  Eigen::Isometry3d T_target_source = Eigen::Isometry3d::Identity();
};

class StdDatabase {
 public:
  explicit StdDatabase(const StdParams& params = StdParams()) : params_(params) {}

  void setParams(const StdParams& params) { params_ = params; }
  const StdParams& params() const { return params_; }
  size_t size() const { return submaps_.size(); }

  void clear() {
    submaps_.clear();
    hash_table_.clear();
  }

  void extractKeypointsAndTriangles(
      const small_gicp::PointCloud& cloud,
      std::vector<StructKeypoint>& keypoints,
      std::vector<TriangleDesc>& triangles,
      int submap_id = -1) const {
    keypoints.clear();
    triangles.clear();
    if (cloud.size() < 20) {
      return;
    }

    small_gicp::PointCloud::Ptr ds_cloud;
    if (params_.keypoint_voxel_res > 1e-4) {
      ds_cloud = small_gicp::voxelgrid_sampling_omp(
          cloud, params_.keypoint_voxel_res, std::max(1, params_.num_threads));
    } else {
      ds_cloud = std::make_shared<small_gicp::PointCloud>(cloud);
    }

    if (!ds_cloud || ds_cloud->size() < 15) {
      return;
    }

    small_gicp::KdTree<small_gicp::PointCloud> kdtree(
        ds_cloud, small_gicp::KdTreeBuilderOMP(std::max(1, params_.num_threads)));

    const double max_r2 = params_.neighbor_radius * params_.neighbor_radius;
    const int k = std::min<int>(params_.max_neighbors, static_cast<int>(ds_cloud->size()));

    std::vector<StructKeypoint> candidates;
    candidates.reserve(ds_cloud->size() / 2);

    std::vector<size_t> indices(k);
    std::vector<double> sq_dists(k);

    for (size_t i = 0; i < ds_cloud->size(); ++i) {
      const Eigen::Vector4d& query = ds_cloud->point(i);
      const size_t found = kdtree.knn_search(query, k, indices.data(), sq_dists.data());
      if (static_cast<int>(found) < params_.min_neighbors) {
        continue;
      }

      std::vector<Eigen::Vector3d> nbrs;
      nbrs.reserve(found);
      Eigen::Vector3d mean = Eigen::Vector3d::Zero();
      for (size_t j = 0; j < found; ++j) {
        if (sq_dists[j] <= max_r2) {
          const Eigen::Vector3d p = ds_cloud->point(indices[j]).head<3>();
          nbrs.push_back(p);
          mean += p;
        }
      }
      if (static_cast<int>(nbrs.size()) < params_.min_neighbors) {
        continue;
      }
      mean /= static_cast<double>(nbrs.size());

      Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
      for (const auto& p : nbrs) {
        const Eigen::Vector3d d = p - mean;
        cov.noalias() += d * d.transpose();
      }
      cov /= static_cast<double>(nbrs.size());

      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
      if (es.info() != Eigen::Success) {
        continue;
      }
      const Eigen::Vector3d evals = es.eigenvalues();
      const double l0 = std::max(0.0, evals(0));
      const double l1 = std::max(0.0, evals(1));
      const double l2 = std::max(1e-9, evals(2));

      if (l0 < params_.min_corner_eig) {
        continue;
      }

      StructKeypoint kp;
      kp.pos = query.head<3>();
      Eigen::Vector3d dir = kp.pos - mean;
      if (dir.norm() > 1e-4) {
        kp.normal = dir.normalized();
      } else {
        kp.normal = es.eigenvectors().col(0).normalized();
      }
      // Favor 3D corners/junctions with balanced local spread
      kp.score = l0 * (l1 / l2);
      candidates.push_back(kp);
    }

    // Fallback if scene is very planar: keep top middle-eigenvalue boundary points
    if (candidates.size() < 6) {
      candidates.clear();
      for (size_t i = 0; i < ds_cloud->size(); ++i) {
        const Eigen::Vector4d& query = ds_cloud->point(i);
        const size_t found = kdtree.knn_search(query, k, indices.data(), sq_dists.data());
        if (static_cast<int>(found) < params_.min_neighbors) {
          continue;
        }
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        int cnt = 0;
        for (size_t j = 0; j < found; ++j) {
          if (sq_dists[j] <= max_r2) {
            mean += ds_cloud->point(indices[j]).head<3>();
            ++cnt;
          }
        }
        if (cnt < params_.min_neighbors) {
          continue;
        }
        mean /= static_cast<double>(cnt);
        const Eigen::Vector3d d = query.head<3>() - mean;
        const double offset = d.norm();
        if (offset > 0.15) {
          StructKeypoint kp;
          kp.pos = query.head<3>();
          kp.normal = d / offset;
          kp.score = offset;
          candidates.push_back(kp);
        }
      }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const StructKeypoint& a, const StructKeypoint& b) { return a.score > b.score; });

    // Non-maximum suppression
    const double nms_r2 = params_.nms_radius * params_.nms_radius;
    for (const auto& c : candidates) {
      bool too_close = false;
      for (const auto& kept : keypoints) {
        if ((c.pos - kept.pos).squaredNorm() < nms_r2) {
          too_close = true;
          break;
        }
      }
      if (!too_close) {
        keypoints.push_back(c);
        if (static_cast<int>(keypoints.size()) >= params_.max_keypoints) {
          break;
        }
      }
    }

    if (keypoints.size() < 3) {
      return;
    }

    // Build canonical triangles among nearby keypoints
    const size_t n_kp = keypoints.size();
    std::vector<uint64_t> used_triplets;
    used_triplets.reserve(params_.max_triangles_per_submap * 2);

    struct ScoredTri {
      double area;
      TriangleDesc tri;
    };
    std::vector<ScoredTri> scored_tris;
    scored_tris.reserve(n_kp * 12);

    for (size_t i = 0; i < n_kp; ++i) {
      std::vector<std::pair<double, size_t>> nbrs;
      nbrs.reserve(n_kp);
      for (size_t j = 0; j < n_kp; ++j) {
        if (i == j) continue;
        const double d = (keypoints[j].pos - keypoints[i].pos).norm();
        if (d >= params_.min_side_len && d <= params_.max_side_len) {
          nbrs.emplace_back(d, j);
        }
      }
      if (nbrs.size() < 2) continue;
      std::sort(nbrs.begin(), nbrs.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      const size_t m = std::min<size_t>(nbrs.size(), static_cast<size_t>(params_.k_tri_neighbors));

      for (size_t a_idx = 0; a_idx < m; ++a_idx) {
        for (size_t b_idx = a_idx + 1; b_idx < m; ++b_idx) {
          const size_t j = nbrs[a_idx].second;
          const size_t k_idx = nbrs[b_idx].second;

          std::array<size_t, 3> sorted_idx = {i, j, k_idx};
          std::sort(sorted_idx.begin(), sorted_idx.end());
          const uint64_t triplet_code =
              (static_cast<uint64_t>(sorted_idx[0]) << 32) |
              (static_cast<uint64_t>(sorted_idx[1]) << 16) |
              static_cast<uint64_t>(sorted_idx[2]);
          if (std::find(used_triplets.begin(), used_triplets.end(), triplet_code) != used_triplets.end()) {
            continue;
          }
          used_triplets.push_back(triplet_code);

          const double d_jk = (keypoints[j].pos - keypoints[k_idx].pos).norm();
          if (d_jk < params_.min_side_len || d_jk > params_.max_side_len) {
            continue;
          }

          // Canonicalize vertices by opposite side length: L0 <= L1 <= L2
          const double d0 = (keypoints[sorted_idx[1]].pos - keypoints[sorted_idx[2]].pos).norm();
          const double d1 = (keypoints[sorted_idx[0]].pos - keypoints[sorted_idx[2]].pos).norm();
          const double d2 = (keypoints[sorted_idx[0]].pos - keypoints[sorted_idx[1]].pos).norm();

          std::array<std::pair<double, size_t>, 3> opp = {{
              {d0, sorted_idx[0]},
              {d1, sorted_idx[1]},
              {d2, sorted_idx[2]},
          }};
          std::sort(opp.begin(), opp.end(),
                    [](const auto& x, const auto& y) { return x.first < y.first; });

          const Eigen::Vector3d& p0 = keypoints[opp[0].second].pos;
          const Eigen::Vector3d& p1 = keypoints[opp[1].second].pos;
          const Eigen::Vector3d& p2 = keypoints[opp[2].second].pos;
          const double area = 0.5 * ((p1 - p0).cross(p2 - p0)).norm();
          if (area < params_.min_triangle_area) {
            continue;
          }

          TriangleDesc td;
          td.submap_id = submap_id;
          td.vertices = {p0, p1, p2};
          td.normals = {keypoints[opp[0].second].normal,
                        keypoints[opp[1].second].normal,
                        keypoints[opp[2].second].normal};
          td.side_lengths = Eigen::Vector3d(opp[0].first, opp[1].first, opp[2].first);
          scored_tris.push_back({area, td});
        }
      }
    }

    std::sort(scored_tris.begin(), scored_tris.end(),
              [](const ScoredTri& a, const ScoredTri& b) { return a.area > b.area; });
    if (static_cast<int>(scored_tris.size()) > params_.max_triangles_per_submap) {
      scored_tris.resize(params_.max_triangles_per_submap);
    }
    triangles.reserve(scored_tris.size());
    for (auto& st : scored_tris) {
      triangles.push_back(std::move(st.tri));
    }
  }

  void addSubmap(
      int submap_id,
      int keyframe_id,
      const Eigen::Isometry3d& pose,
      const small_gicp::PointCloud& cloud) {
    SubmapRecord rec;
    rec.id = submap_id;
    rec.keyframe_id = keyframe_id;
    rec.pose = pose;

    std::vector<TriangleDesc> tris;
    extractKeypointsAndTriangles(cloud, rec.keypoints, tris, submap_id);
    submaps_[submap_id] = std::move(rec);

    for (auto& td : tris) {
      const uint64_t key = quantizeTriangle(td.side_lengths);
      hash_table_[key].push_back(std::move(td));
    }
  }

  // allowed_kf, if given, has one entry per keyframe id. Submaps around other keyframes still take their place among
  // the candidates, so that nothing worse moves up, but the expensive comparison is skipped for them.
  std::vector<StdMatch> query(
      const small_gicp::PointCloud& query_cloud,
      int exclude_min_kf_id = std::numeric_limits<int>::max(),
      int top_k = 3,
      const std::vector<char>* allowed_kf = nullptr) const {
    std::vector<StdMatch> results;
    if (submaps_.empty()) {
      return results;
    }

    std::vector<StructKeypoint> q_kps;
    std::vector<TriangleDesc> q_tris;
    extractKeypointsAndTriangles(query_cloud, q_kps, q_tris, -1);
    if (q_tris.empty() || q_kps.size() < 3) {
      return results;
    }

    struct PairRef {
      const TriangleDesc* query_tri;
      const TriangleDesc* db_tri;
    };
    // Look-alike places vote in very large numbers: count them all, but keep only the pairs that are compared below.
    struct Votes {
      int count = 0;
      std::vector<PairRef> pairs;
    };
    int max_id = -1;
    for (const auto& kv : submaps_) max_id = std::max(max_id, kv.first);
    std::vector<char> usable(static_cast<size_t>(max_id + 1), 0);
    for (const auto& kv : submaps_) {
      if (kv.first >= 0 && kv.second.keyframe_id < exclude_min_kf_id) usable[kv.first] = 1;
    }
    std::vector<Votes> votes(usable.size());

    for (const auto& qt : q_tris) {
      const int b0 = static_cast<int>(std::floor(qt.side_lengths(0) / params_.side_resolution));
      const int b1 = static_cast<int>(std::floor(qt.side_lengths(1) / params_.side_resolution));
      const int b2 = static_cast<int>(std::floor(qt.side_lengths(2) / params_.side_resolution));

      for (int d0 = -1; d0 <= 1; ++d0) {
        for (int d1 = -1; d1 <= 1; ++d1) {
          for (int d2 = -1; d2 <= 1; ++d2) {
            if (b0 + d0 < 0 || b1 + d1 < b0 + d0 || b2 + d2 < b1 + d1) continue;
            const uint64_t h = packBins(b0 + d0, b1 + d1, b2 + d2);
            auto it = hash_table_.find(h);
            if (it == hash_table_.end()) continue;
            for (const auto& dt : it->second) {
              if (dt.submap_id < 0 || dt.submap_id > max_id || !usable[dt.submap_id]) continue;
              if ((qt.side_lengths - dt.side_lengths).cwiseAbs().maxCoeff() > params_.side_resolution * 1.1) {
                continue;
              }
              Votes& v = votes[dt.submap_id];
              ++v.count;
              if (static_cast<int>(v.pairs.size()) < params_.max_tri_pairs_per_submap) v.pairs.push_back({&qt, &dt});
            }
          }
        }
      }
    }

    std::vector<std::pair<int, int>> ranked;
    ranked.reserve(votes.size());
    for (size_t id = 0; id < votes.size(); ++id) {
      if (votes[id].count > 0 && votes[id].count >= params_.min_match_votes) {
        ranked.emplace_back(votes[id].count, static_cast<int>(id));
      }
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    if (static_cast<int>(ranked.size()) > params_.max_candidates_to_verify) {
      ranked.resize(params_.max_candidates_to_verify);
    }

    const double inlier_sq = params_.verify_inlier_dist * params_.verify_inlier_dist;

    for (const auto& cand : ranked) {
      const int submap_id = cand.second;
      const auto& submap = submaps_.at(submap_id);
      const int kf_id = submap.keyframe_id;
      if (allowed_kf && (kf_id < 0 || kf_id >= static_cast<int>(allowed_kf->size()) || !(*allowed_kf)[kf_id])) {
        continue;
      }
      const auto& pairs = votes[submap_id].pairs;

      StdMatch best_match;
      best_match.submap_id = submap_id;
      best_match.keyframe_id = submap.keyframe_id;
      best_match.vote_count = cand.first;
      best_match.geom_inliers = -1;

      const int num_check = std::min<int>(static_cast<int>(pairs.size()), params_.max_tri_pairs_per_submap);
      for (int p_idx = 0; p_idx < num_check; ++p_idx) {
        const TriangleDesc& qt = *pairs[p_idx].query_tri;
        const TriangleDesc& dt = *pairs[p_idx].db_tri;

        // Test primary vertex order and ambiguity permutations if sides are nearly equal
        std::vector<std::array<int, 3>> perms = {{0, 1, 2}};
        if (std::abs(dt.side_lengths(0) - dt.side_lengths(1)) < 0.35) {
          perms.push_back({1, 0, 2});
        }
        if (std::abs(dt.side_lengths(1) - dt.side_lengths(2)) < 0.35) {
          perms.push_back({0, 2, 1});
        }

        for (const auto& perm : perms) {
          std::array<Eigen::Vector3d, 3> src = {
              qt.vertices[perm[0]], qt.vertices[perm[1]], qt.vertices[perm[2]]};
          const Eigen::Isometry3d T = solveRigid3Points(src, dt.vertices);

          int inliers = 0;
          double err_sum = 0.0;
          for (const auto& qkp : q_kps) {
            const Eigen::Vector3d p_trans = T * qkp.pos;
            const Eigen::Vector3d n_trans = T.linear() * qkp.normal;
            double best_d2 = inlier_sq;
            bool matched = false;
            for (const auto& dkp : submap.keypoints) {
              const double d2 = (p_trans - dkp.pos).squaredNorm();
              if (d2 < best_d2 && std::abs(n_trans.dot(dkp.normal)) >= params_.min_normal_cos) {
                best_d2 = d2;
                matched = true;
              }
            }
            if (matched) {
              ++inliers;
              err_sum += std::sqrt(best_d2);
            }
          }

          if (inliers > best_match.geom_inliers ||
              (inliers == best_match.geom_inliers && inliers > 0 &&
               (err_sum / inliers) < best_match.mean_error)) {
            best_match.geom_inliers = inliers;
            best_match.mean_error = (inliers > 0) ? (err_sum / inliers) : 1e9;
            best_match.T_target_source = T;
          }
        }
      }

      if (best_match.geom_inliers >= params_.min_geom_inliers) {
        results.push_back(best_match);
      }
    }

    std::sort(results.begin(), results.end(), [](const StdMatch& a, const StdMatch& b) {
      if (a.geom_inliers != b.geom_inliers) return a.geom_inliers > b.geom_inliers;
      return a.mean_error < b.mean_error;
    });
    if (static_cast<int>(results.size()) > top_k) {
      results.resize(top_k);
    }
    return results;
  }

  bool save(const std::string& filepath) const {
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs.is_open()) {
      return false;
    }
    const char magic[8] = {'F', 'L', 'I', 'O', 'S', 'T', 'D', '1'};
    ofs.write(magic, 8);
    ofs.write(reinterpret_cast<const char*>(&params_), sizeof(StdParams));

    const uint64_t num_submaps = submaps_.size();
    ofs.write(reinterpret_cast<const char*>(&num_submaps), sizeof(uint64_t));
    for (const auto& kv : submaps_) {
      const auto& sm = kv.second;
      ofs.write(reinterpret_cast<const char*>(&sm.id), sizeof(int));
      ofs.write(reinterpret_cast<const char*>(&sm.keyframe_id), sizeof(int));
      Eigen::Matrix4d mat = sm.pose.matrix();
      ofs.write(reinterpret_cast<const char*>(mat.data()), sizeof(double) * 16);
      const uint64_t n_kps = sm.keypoints.size();
      ofs.write(reinterpret_cast<const char*>(&n_kps), sizeof(uint64_t));
      for (const auto& kp : sm.keypoints) {
        ofs.write(reinterpret_cast<const char*>(kp.pos.data()), sizeof(double) * 3);
        ofs.write(reinterpret_cast<const char*>(kp.normal.data()), sizeof(double) * 3);
        ofs.write(reinterpret_cast<const char*>(&kp.score), sizeof(double));
      }
    }

    const uint64_t num_buckets = hash_table_.size();
    ofs.write(reinterpret_cast<const char*>(&num_buckets), sizeof(uint64_t));
    for (const auto& kv : hash_table_) {
      ofs.write(reinterpret_cast<const char*>(&kv.first), sizeof(uint64_t));
      const uint64_t n_tris = kv.second.size();
      ofs.write(reinterpret_cast<const char*>(&n_tris), sizeof(uint64_t));
      for (const auto& td : kv.second) {
        ofs.write(reinterpret_cast<const char*>(&td.submap_id), sizeof(int));
        for (int v = 0; v < 3; ++v) {
          ofs.write(reinterpret_cast<const char*>(td.vertices[v].data()), sizeof(double) * 3);
          ofs.write(reinterpret_cast<const char*>(td.normals[v].data()), sizeof(double) * 3);
        }
        ofs.write(reinterpret_cast<const char*>(td.side_lengths.data()), sizeof(double) * 3);
      }
    }
    return ofs.good();
  }

  bool load(const std::string& filepath) {
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs.is_open()) {
      return false;
    }
    char magic[8] = {};
    ifs.read(magic, 8);
    if (std::string(magic, 8) != "FLIOSTD1") {
      return false;
    }
    clear();
    ifs.read(reinterpret_cast<char*>(&params_), sizeof(StdParams));

    uint64_t num_submaps = 0;
    ifs.read(reinterpret_cast<char*>(&num_submaps), sizeof(uint64_t));
    for (uint64_t i = 0; i < num_submaps; ++i) {
      SubmapRecord sm;
      ifs.read(reinterpret_cast<char*>(&sm.id), sizeof(int));
      ifs.read(reinterpret_cast<char*>(&sm.keyframe_id), sizeof(int));
      Eigen::Matrix4d mat;
      ifs.read(reinterpret_cast<char*>(mat.data()), sizeof(double) * 16);
      sm.pose.matrix() = mat;
      uint64_t n_kps = 0;
      ifs.read(reinterpret_cast<char*>(&n_kps), sizeof(uint64_t));
      sm.keypoints.resize(n_kps);
      for (uint64_t j = 0; j < n_kps; ++j) {
        ifs.read(reinterpret_cast<char*>(sm.keypoints[j].pos.data()), sizeof(double) * 3);
        ifs.read(reinterpret_cast<char*>(sm.keypoints[j].normal.data()), sizeof(double) * 3);
        ifs.read(reinterpret_cast<char*>(&sm.keypoints[j].score), sizeof(double));
      }
      submaps_[sm.id] = std::move(sm);
    }

    uint64_t num_buckets = 0;
    ifs.read(reinterpret_cast<char*>(&num_buckets), sizeof(uint64_t));
    for (uint64_t i = 0; i < num_buckets; ++i) {
      uint64_t key = 0;
      uint64_t n_tris = 0;
      ifs.read(reinterpret_cast<char*>(&key), sizeof(uint64_t));
      ifs.read(reinterpret_cast<char*>(&n_tris), sizeof(uint64_t));
      auto& vec = hash_table_[key];
      vec.resize(n_tris);
      for (uint64_t j = 0; j < n_tris; ++j) {
        ifs.read(reinterpret_cast<char*>(&vec[j].submap_id), sizeof(int));
        for (int v = 0; v < 3; ++v) {
          ifs.read(reinterpret_cast<char*>(vec[j].vertices[v].data()), sizeof(double) * 3);
          ifs.read(reinterpret_cast<char*>(vec[j].normals[v].data()), sizeof(double) * 3);
        }
        ifs.read(reinterpret_cast<char*>(vec[j].side_lengths.data()), sizeof(double) * 3);
      }
    }
    return ifs.good();
  }

  const SubmapRecord* getSubmap(int submap_id) const {
    auto it = submaps_.find(submap_id);
    return (it == submaps_.end()) ? nullptr : &it->second;
  }

 private:
  static uint64_t packBins(int b0, int b1, int b2) {
    return (static_cast<uint64_t>(b0 & 0x3FF) << 20) |
           (static_cast<uint64_t>(b1 & 0x3FF) << 10) |
           static_cast<uint64_t>(b2 & 0x3FF);
  }

  uint64_t quantizeTriangle(const Eigen::Vector3d& sides) const {
    const int b0 = std::max(0, static_cast<int>(std::floor(sides(0) / params_.side_resolution)));
    const int b1 = std::max(b0, static_cast<int>(std::floor(sides(1) / params_.side_resolution)));
    const int b2 = std::max(b1, static_cast<int>(std::floor(sides(2) / params_.side_resolution)));
    return packBins(b0, b1, b2);
  }

  static Eigen::Isometry3d solveRigid3Points(
      const std::array<Eigen::Vector3d, 3>& src,
      const std::array<Eigen::Vector3d, 3>& dst) {
    const Eigen::Vector3d src_mean = (src[0] + src[1] + src[2]) / 3.0;
    const Eigen::Vector3d dst_mean = (dst[0] + dst[1] + dst[2]) / 3.0;

    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    for (int i = 0; i < 3; ++i) {
      H.noalias() += (src[i] - src_mean) * (dst[i] - dst_mean).transpose();
    }

    Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d R = svd.matrixV() * svd.matrixU().transpose();
    if (R.determinant() < 0.0) {
      Eigen::Matrix3d V = svd.matrixV();
      V.col(2) *= -1.0;
      R = V * svd.matrixU().transpose();
    }

    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = R;
    T.translation() = dst_mean - R * src_mean;
    return T;
  }

  StdParams params_;
  std::unordered_map<int, SubmapRecord> submaps_;
  std::unordered_map<uint64_t, std::vector<TriangleDesc>> hash_table_;
};

}  // namespace fast_lio_lc
