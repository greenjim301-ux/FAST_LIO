#include <cassert>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include "loop_closure/gicp_helper.hpp"
#include "loop_closure/axial_feature_align.hpp"
#include "loop_closure/pose_graph_optimizer.hpp"
#include "loop_closure/std_descriptor.hpp"
#include "loop_closure/types.hpp"

namespace {

void addPlaneSample(
    pcl::PointCloud<pcl::PointXYZI>& cloud,
    const Eigen::Vector3d& origin,
    const Eigen::Vector3d& u_axis,
    const Eigen::Vector3d& v_axis,
    double u_len,
    double v_len,
    double step) {
  for (double u = 0.0; u <= u_len + 1e-6; u += step) {
    for (double v = 0.0; v <= v_len + 1e-6; v += step) {
      const Eigen::Vector3d p = origin + u * u_axis + v * v_axis;
      pcl::PointXYZI pt;
      pt.x = static_cast<float>(p.x());
      pt.y = static_cast<float>(p.y());
      pt.z = static_cast<float>(p.z());
      pt.intensity = 1.0f;
      cloud.push_back(pt);
    }
  }
}

void addBoxSurface(
    pcl::PointCloud<pcl::PointXYZI>& cloud,
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& size,
    double step) {
  const double hx = size.x() * 0.5;
  const double hy = size.y() * 0.5;
  const double hz = size.z() * 0.5;
  addPlaneSample(cloud, c + Eigen::Vector3d(-hx, -hy, -hz), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ(), size.x(), size.z(), step);
  addPlaneSample(cloud, c + Eigen::Vector3d(-hx, hy, -hz), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ(), size.x(), size.z(), step);
  addPlaneSample(cloud, c + Eigen::Vector3d(-hx, -hy, -hz), Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ(), size.y(), size.z(), step);
  addPlaneSample(cloud, c + Eigen::Vector3d(hx, -hy, -hz), Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ(), size.y(), size.z(), step);
  addPlaneSample(cloud, c + Eigen::Vector3d(-hx, -hy, hz), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY(), size.x(), size.y(), step);
}

pcl::PointCloud<pcl::PointXYZI>::Ptr makeGarageRoomCloud(double seed_shift = 0.0) {
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>());
  // Floor & walls
  addPlaneSample(*cloud, Eigen::Vector3d(-12.0, -10.0, 0.0), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY(), 24.0, 20.0, 0.35);
  addPlaneSample(*cloud, Eigen::Vector3d(-12.0, -10.0, 0.0), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ(), 24.0, 3.5, 0.30);
  addPlaneSample(*cloud, Eigen::Vector3d(-12.0, 10.0, 0.0), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ(), 24.0, 3.5, 0.30);
  addPlaneSample(*cloud, Eigen::Vector3d(-12.0, -10.0, 0.0), Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ(), 20.0, 3.5, 0.30);
  addPlaneSample(*cloud, Eigen::Vector3d(12.0, -10.0, 0.0), Eigen::Vector3d::UnitY(), Eigen::Vector3d::UnitZ(), 20.0, 3.5, 0.30);

  // Asymmetric pillars & obstacles
  addBoxSurface(*cloud, Eigen::Vector3d(-6.0 + seed_shift, -3.5, 1.5), Eigen::Vector3d(1.2, 1.2, 3.0), 0.22);
  addBoxSurface(*cloud, Eigen::Vector3d(-1.0, 4.5 + seed_shift, 1.5), Eigen::Vector3d(1.5, 1.0, 3.0), 0.22);
  addBoxSurface(*cloud, Eigen::Vector3d(5.0, -4.0, 1.0), Eigen::Vector3d(2.0, 1.6, 2.0), 0.22);
  addBoxSurface(*cloud, Eigen::Vector3d(7.5 + seed_shift, 3.0, 1.5), Eigen::Vector3d(1.2, 1.4, 3.0), 0.22);
  addBoxSurface(*cloud, Eigen::Vector3d(0.5, -0.5, 0.8), Eigen::Vector3d(1.8, 1.1, 1.6), 0.22);
  return cloud;
}

pcl::PointCloud<pcl::PointXYZI>::Ptr makeCorridorCloud(double x_min, double x_max) {
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>());
  const double len = x_max - x_min;
  addPlaneSample(*cloud, Eigen::Vector3d(x_min, -2.0, 0.0), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY(), len, 4.0, 0.25);
  addPlaneSample(*cloud, Eigen::Vector3d(x_min, -2.0, 3.0), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitY(), len, 4.0, 0.25);
  addPlaneSample(*cloud, Eigen::Vector3d(x_min, -2.0, 0.0), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ(), len, 3.0, 0.25);
  addPlaneSample(*cloud, Eigen::Vector3d(x_min, 2.0, 0.0), Eigen::Vector3d::UnitX(), Eigen::Vector3d::UnitZ(), len, 3.0, 0.25);
  return cloud;
}

bool test1_vgicp_accuracy_and_speed() {
  std::cout << "[Test 1] 5Hz VGICP accuracy & speed..." << std::endl;
  auto target_pcl = makeGarageRoomCloud(0.0);
  auto target_small = fast_lio_lc::pclToSmallGicp(*target_pcl, 0.2, 100.0, 0.25, 3, true, 10);
  auto target_vmap = fast_lio_lc::buildGaussianVoxelMap(*target_small, 0.6);

  Eigen::Isometry3d T_gt = Eigen::Isometry3d::Identity();
  T_gt.translation() = Eigen::Vector3d(0.4, -0.3, 0.2);
  T_gt.linear() = Eigen::AngleAxisd(8.0 * M_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();

  // Transform target into source frame via T_gt.inverse()
  pcl::PointCloud<pcl::PointXYZI> source_pcl;
  const Eigen::Matrix4f T_inv = T_gt.inverse().matrix().cast<float>();
  for (size_t i = 0; i < target_pcl->size(); i += 2) {
    const auto& p = target_pcl->points[i];
    const Eigen::Vector4f ps = T_inv * Eigen::Vector4f(p.x, p.y, p.z, 1.0f);
    pcl::PointXYZI q;
    q.x = ps.x();
    q.y = ps.y();
    q.z = ps.z();
    q.intensity = 1.0f;
    source_pcl.push_back(q);
  }
  auto source_small = fast_lio_lc::pclToSmallGicp(source_pcl, 0.2, 100.0, 0.35, 3, true, 10);

  fast_lio_lc::GicpParams params;
  params.voxel_resolution = 0.6;
  params.max_correspondence_distance = 1.8;
  params.cauchy_scale = 5.0;
  params.max_iterations = 12;
  params.num_threads = 3;
  params.min_trans_eig_thresh = 40.0;
  params.max_trans_cond_ratio = 50.0;

  const auto res = fast_lio_lc::alignVGICP(*target_vmap, *source_small, Eigen::Isometry3d::Identity(), params);
  const auto err = fast_lio_lc::poseDiffNorm(res.T_target_source, T_gt);

  std::cout << "  source_pts=" << source_small->size()
            << " inlier=" << res.inlier_ratio
            << " rmse=" << res.rmse
            << " minEig=" << res.min_trans_eig
            << " cond=" << res.trans_cond_ratio
            << " err=(" << err.first << " m, " << err.second << " deg)"
            << " time=" << res.elapsed_ms << " ms" << std::endl;

  if (!res.converged || res.is_degenerate || res.inlier_ratio < 0.7 || err.first > 0.03 || err.second > 0.5) {
    std::cerr << "  FAIL Test 1!" << std::endl;
    return false;
  }
  return true;
}

bool test2_corridor_degeneracy() {
  std::cout << "[Test 2] Corridor degeneracy detection..." << std::endl;
  auto target_pcl = makeCorridorCloud(-30.0, 30.0);
  auto target_small = fast_lio_lc::pclToSmallGicp(*target_pcl, 0.2, 100.0, 0.25, 3, true, 10);
  auto target_vmap = fast_lio_lc::buildGaussianVoxelMap(*target_small, 0.5);

  auto source_pcl = makeCorridorCloud(-10.0, 10.0);
  auto source_small = fast_lio_lc::pclToSmallGicp(*source_pcl, 0.2, 100.0, 0.30, 3, true, 10);

  fast_lio_lc::GicpParams params;
  params.voxel_resolution = 0.5;
  params.max_correspondence_distance = 1.5;
  params.max_iterations = 10;
  params.num_threads = 3;
  params.min_trans_eig_thresh = 50.0;
  params.max_trans_cond_ratio = 50.0;

  const auto res = fast_lio_lc::alignVGICP(*target_vmap, *source_small, Eigen::Isometry3d::Identity(), params);
  std::cout << "  minEig=" << res.min_trans_eig
            << " cond=" << res.trans_cond_ratio
            << " is_degenerate=" << res.is_degenerate << std::endl;

  if (!res.is_degenerate) {
    std::cerr << "  FAIL Test 2: expected corridor to be flagged degenerate!" << std::endl;
    return false;
  }
  return true;
}

bool test3_std_descriptor_and_reloc() {
  std::cout << "[Test 3] 3D STD descriptor + save/load + 6-DoF reverse loop..." << std::endl;
  fast_lio_lc::StdParams sp;
  sp.keypoint_voxel_res = 0.25;
  sp.neighbor_radius = 1.1;
  sp.min_corner_eig = 0.003;
  sp.nms_radius = 1.0;
  sp.max_keypoints = 45;
  sp.side_resolution = 0.5;
  sp.min_match_votes = 2;
  sp.min_geom_inliers = 5;
  sp.verify_inlier_dist = 0.85;

  fast_lio_lc::StdDatabase db(sp);

  auto c0 = fast_lio_lc::pclToSmallGicp(*makeGarageRoomCloud(0.0), 0.1, 100.0, 0.25, 2, false);
  auto c1_pcl = makeGarageRoomCloud(0.0);
  // Add distinct corner landmarks for submap 1
  addBoxSurface(*c1_pcl, Eigen::Vector3d(-8.5, 6.5, 1.5), Eigen::Vector3d(1.4, 1.4, 3.0), 0.22);
  addBoxSurface(*c1_pcl, Eigen::Vector3d(8.5, -7.0, 1.2), Eigen::Vector3d(1.6, 1.2, 2.4), 0.22);
  auto c1 = fast_lio_lc::pclToSmallGicp(*c1_pcl, 0.1, 100.0, 0.25, 2, false);

  auto c2_pcl = makeCorridorCloud(-15.0, 15.0);
  addBoxSurface(*c2_pcl, Eigen::Vector3d(0.0, 0.0, 1.0), Eigen::Vector3d(1.0, 1.0, 2.0), 0.25);
  auto c2 = fast_lio_lc::pclToSmallGicp(*c2_pcl, 0.1, 100.0, 0.25, 2, false);

  db.addSubmap(0, 0, Eigen::Isometry3d::Identity(), *c0);
  db.addSubmap(1, 10, Eigen::Isometry3d::Identity(), *c1);
  db.addSubmap(2, 20, Eigen::Isometry3d::Identity(), *c2);

  const std::string db_file = "/tmp/test_std_db_unit.bin";
  if (!db.save(db_file)) {
    std::cerr << "  FAIL Test 3: failed to save STD db!" << std::endl;
    return false;
  }

  fast_lio_lc::StdDatabase db_loaded;
  if (!db_loaded.load(db_file)) {
    std::cerr << "  FAIL Test 3: failed to load STD db!" << std::endl;
    std::remove(db_file.c_str());
    return false;
  }
  std::remove(db_file.c_str());

  // Apply 6-DoF reverse loop transform (180 deg yaw + pitch/roll + translation)
  Eigen::Isometry3d T_target_source_gt = Eigen::Isometry3d::Identity();
  T_target_source_gt.translation() = Eigen::Vector3d(3.0, -2.5, 1.2);
  const Eigen::AngleAxisd r_z(M_PI, Eigen::Vector3d::UnitZ());
  const Eigen::AngleAxisd r_y(8.0 * M_PI / 180.0, Eigen::Vector3d::UnitY());
  const Eigen::AngleAxisd r_x(-6.0 * M_PI / 180.0, Eigen::Vector3d::UnitX());
  T_target_source_gt.linear() = (r_z * r_y * r_x).toRotationMatrix();

  pcl::PointCloud<pcl::PointXYZI> query_pcl;
  const Eigen::Matrix4f T_inv = T_target_source_gt.inverse().matrix().cast<float>();
  for (const auto& p : c1_pcl->points) {
    const Eigen::Vector4f pq = T_inv * Eigen::Vector4f(p.x, p.y, p.z, 1.0f);
    pcl::PointXYZI q;
    q.x = pq.x();
    q.y = pq.y();
    q.z = pq.z();
    q.intensity = 1.0f;
    query_pcl.push_back(q);
  }
  auto query_small = fast_lio_lc::pclToSmallGicp(query_pcl, 0.1, 100.0, 0.25, 2, true, 10);

  const auto matches = db_loaded.query(*query_small, 100, 3);
  if (matches.empty()) {
    std::cerr << "  FAIL Test 3: no STD match found!" << std::endl;
    return false;
  }

  const auto init_err = fast_lio_lc::poseDiffNorm(matches[0].T_target_source, T_target_source_gt);
  std::cout << "  matched_submap=" << matches[0].submap_id
            << " votes=" << matches[0].vote_count
            << " geom_inliers=" << matches[0].geom_inliers
            << " init_err=(" << init_err.first << " m, " << init_err.second << " deg)" << std::endl;

  if (matches[0].submap_id != 1 || init_err.first > 0.8 || init_err.second > 6.0) {
    std::cerr << "  FAIL Test 3: wrong submap or inaccurate 6-DoF initial transform!" << std::endl;
    return false;
  }

  // Verify end-to-end VGICP refinement from STD initial guess
  auto target_cov = fast_lio_lc::pclToSmallGicp(*c1_pcl, 0.1, 100.0, 0.25, 2, true, 10);
  auto target_vmap = fast_lio_lc::buildGaussianVoxelMap(*target_cov, 0.5);
  fast_lio_lc::GicpParams gp;
  gp.max_iterations = 15;
  gp.num_threads = 2;
  gp.min_trans_eig_thresh = 30.0;
  const auto res = fast_lio_lc::alignVGICP(*target_vmap, *query_small, matches[0].T_target_source, gp);
  const auto refined_err = fast_lio_lc::poseDiffNorm(res.T_target_source, T_target_source_gt);
  std::cout << "  refined_err=(" << refined_err.first << " m, " << refined_err.second << " deg)" << std::endl;
  if (refined_err.first > 0.03 || refined_err.second > 0.5) {
    std::cerr << "  FAIL Test 3: VGICP refinement failed!" << std::endl;
    return false;
  }
  return true;
}

bool test4_pgo_and_cauchy_outlier() {
  std::cout << "[Test 4] Ceres 3D PGO + Cauchy outlier rejection..." << std::endl;
  const int N = 50;
  const double radius = 20.0;
  std::vector<Eigen::Isometry3d> gt_poses(N, Eigen::Isometry3d::Identity());
  for (int i = 0; i < N; ++i) {
    const double theta = (2.0 * M_PI * i) / static_cast<double>(N);
    gt_poses[i].translation() = Eigen::Vector3d(radius * std::cos(theta) - radius, radius * std::sin(theta), 0.2 * std::sin(2.0 * theta));
    gt_poses[i].linear() = Eigen::AngleAxisd(theta, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  }

  // Inject smooth drift into odometry edges
  Eigen::Isometry3d drift_step = Eigen::Isometry3d::Identity();
  drift_step.translation() = Eigen::Vector3d(0.04, 0.03, 0.02);
  drift_step.linear() = Eigen::AngleAxisd(0.16 * M_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();

  fast_lio_lc::PoseGraphOptimizer opt;
  std::vector<Eigen::Isometry3d> odom_poses(N, Eigen::Isometry3d::Identity());
  opt.addNode(0, odom_poses[0]);
  for (int i = 1; i < N; ++i) {
    const Eigen::Isometry3d rel_gt = gt_poses[i - 1].inverse() * gt_poses[i];
    const Eigen::Isometry3d rel_drifted = rel_gt * drift_step;
    odom_poses[i] = odom_poses[i - 1] * rel_drifted;
    opt.addNode(i, odom_poses[i]);
    opt.addOdomEdge(i - 1, i, rel_drifted, 0.05, 0.02);
  }

  const auto pre_err = fast_lio_lc::poseDiffNorm(odom_poses[N - 1], gt_poses[N - 1]);

  // Valid loop closure between 0 and N-1
  const Eigen::Isometry3d rel_loop_valid = gt_poses[0].inverse() * gt_poses[N - 1];
  opt.addLoopEdge(0, N - 1, rel_loop_valid, 0.05, 0.02);

  // Gross outlier loop edge (20m wrong) between 10 and 35
  Eigen::Isometry3d rel_outlier = gt_poses[10].inverse() * gt_poses[35];
  rel_outlier.translation() += Eigen::Vector3d(20.0, -15.0, 5.0);
  opt.addLoopEdge(10, 35, rel_outlier, 0.25, 0.10);

  if (!opt.optimize(80, 2, 0.5)) {
    std::cerr << "  FAIL Test 4: Ceres optimization failed!" << std::endl;
    return false;
  }

  const auto post_err = fast_lio_lc::poseDiffNorm(opt.getPose(N - 1), gt_poses[N - 1]);
  std::cout << "  pre_drift=(" << pre_err.first << " m, " << pre_err.second << " deg)"
            << " post_err=(" << post_err.first << " m, " << post_err.second << " deg)" << std::endl;

  if (post_err.first > 0.10 || post_err.second > 1.0) {
    std::cerr << "  FAIL Test 4: loop failed to close cleanly or outlier corrupted graph!" << std::endl;
    return false;
  }
  return true;
}

bool test5_large_drift_corridor_closure() {
  std::cout << "[Test 5] 300-node 20m-drift single-loop closure..." << std::endl;
  const int N = 300;
  const double radius = 35.0;
  std::vector<Eigen::Isometry3d> gt_poses(N, Eigen::Isometry3d::Identity());
  for (int i = 0; i < N; ++i) {
    const double theta = (2.0 * M_PI * i) / static_cast<double>(N);
    gt_poses[i].translation() = Eigen::Vector3d(
        radius * std::cos(theta) - radius, radius * std::sin(theta), 0.1 * std::sin(theta));
    gt_poses[i].linear() = Eigen::AngleAxisd(theta, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  }

  fast_lio_lc::PoseGraphOptimizer opt;
  std::vector<Eigen::Isometry3d> odom_poses(N, Eigen::Isometry3d::Identity());
  opt.addNode(0, odom_poses[0]);
  for (int i = 1; i < N; ++i) {
    const Eigen::Isometry3d rel_gt = gt_poses[i - 1].inverse() * gt_poses[i];
    Eigen::Isometry3d rel_drifted = rel_gt;
    if (i >= 100 && i < 200) {
      rel_drifted.translation().x() += 0.20;
      rel_drifted.translation().z() += 0.01;
    }
    odom_poses[i] = odom_poses[i - 1] * rel_drifted;
    opt.addNode(i, odom_poses[i]);
    opt.addOdomEdge(i - 1, i, rel_drifted, 0.08, 0.03);
  }

  const auto pre_err = fast_lio_lc::poseDiffNorm(odom_poses[N - 1], gt_poses[N - 1]);
  const Eigen::Isometry3d rel_loop_valid = gt_poses[0].inverse() * gt_poses[N - 1];
  opt.addLoopEdge(0, N - 1, rel_loop_valid, 0.08, 0.03);

  if (!opt.optimize(60, 2, 2.0)) {
    std::cerr << "  FAIL Test 5: Ceres optimization failed!" << std::endl;
    return false;
  }

  const auto post_err = fast_lio_lc::poseDiffNorm(opt.getPose(N - 1), gt_poses[N - 1]);
  std::cout << "  pre_drift=(" << pre_err.first << " m, " << pre_err.second << " deg)"
            << " post_err=(" << post_err.first << " m, " << post_err.second << " deg)" << std::endl;

  if (pre_err.first < 15.0 || post_err.first > 0.15 || post_err.second > 0.5) {
    std::cerr << "  FAIL Test 5: large drift loop failed to close!" << std::endl;
    return false;
  }
  return true;
}

bool test6_gravity_straightens_bent_chain() {
  std::cout << "\n[Test 6] Gravity constraints on a slowly bending 400 m chain..." << std::endl;
  const int N = 400;
  const double bend = 1.5 * M_PI / 180.0 / N;  // rad per keyframe
  std::mt19937 rng(7);
  std::normal_distribution<double> noise(0.0, 1.0 * M_PI / 180.0);
  fast_lio_lc::PoseGraphOptimizer opt;
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  opt.addNode(0, pose);
  for (int i = 1; i < N; ++i) {
    Eigen::Isometry3d rel = Eigen::Isometry3d::Identity();
    rel.translation().x() = 1.0;
    rel.linear() = Eigen::AngleAxisd(bend, Eigen::Vector3d::UnitY()).toRotationMatrix();
    pose = pose * rel;
    opt.addNode(i, pose);
    opt.addOdomEdge(i - 1, i, rel, 0.06, 0.02);
    // The true path is flat; the measured up direction carries 1 deg of noise.
    opt.setGravityFactor(i, Eigen::Vector3d(noise(rng), noise(rng), 1.0), 20.0 * 0.02);
  }
  const double before = opt.getPose(N - 1).translation().z();
  if (!opt.optimize(50, 2, 2.0)) return false;
  const Eigen::Isometry3d end = opt.getPose(N - 1);
  const double yaw = std::atan2(end.linear()(1, 0), end.linear()(0, 0)) * 180.0 / M_PI;
  std::cout << "  end height before=" << before << " m, after=" << end.translation().z() << " m, yaw=" << yaw
            << " deg" << std::endl;
  return std::abs(before) > 4.0 && std::abs(end.translation().z()) < 1.0 && std::abs(yaw) < 0.5;
}

// Tunnel 5 m wide and 4 m high; boxes stand out of one wall at the given positions along x.
small_gicp::PointCloud makeTunnel(double x0, double x1, const std::vector<double>& boxes, unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<double> noise(0.0, 0.02);
  std::vector<Eigen::Vector4d> pts;
  auto add = [&](double x, double y, double z) {
    pts.emplace_back(x + noise(rng), y + noise(rng), z + noise(rng), 1.0);
  };
  for (double x = x0; x < x1; x += 0.15) {
    for (double z = 0.0; z <= 4.0; z += 0.15) { add(x, -2.5, z); add(x, 2.5, z); }
    for (double y = -2.5; y <= 2.5; y += 0.15) { add(x, y, 0.0); add(x, y, 4.0); }
  }
  for (const double b : boxes) {
    for (double u = 0.0; u <= 2.0; u += 0.15) {
      for (double z = 0.5; z <= 2.5; z += 0.15) add(b + u, 3.7, z);
      for (double y = 2.6; y <= 3.7; y += 0.15) { add(b + u, y, 0.5); add(b + u, y, 2.5); }
    }
  }
  return small_gicp::PointCloud(pts);
}

bool test7_axial_features() {
  std::cout << "\n[Test 7] Shift along a tunnel from features..." << std::endl;
  const Eigen::Vector3d ax = Eigen::Vector3d::UnitX();
  const Eigen::Vector3d up = Eigen::Vector3d::UnitZ();
  const auto I = Eigen::Isometry3d::Identity();
  const auto niche = fast_lio_lc::alignAxialFeatures(
      makeTunnel(-14, 14, {1.0}, 1), makeTunnel(-14, 14, {-4.2}, 2), I, ax, up);
  const auto plain = fast_lio_lc::alignAxialFeatures(makeTunnel(-14, 14, {}, 3), makeTunnel(-14, 14, {}, 4), I, ax, up);
  const auto repeated = fast_lio_lc::alignAxialFeatures(
      makeTunnel(-14, 14, {-11, -7, -3, 1, 5, 9}, 5), makeTunnel(-14, 14, {-10, -6, -2, 2, 6, 10}, 6), I, ax, up);
  std::cout << "  niche ok=" << niche.ok << " shift=" << niche.shift << " (5.2) score=" << niche.score
            << " second=" << niche.second << " | plain ok=" << plain.ok << " | repeated ok=" << repeated.ok
            << " second=" << repeated.second << std::endl;
  return niche.ok && std::abs(niche.shift - 5.2) < 0.25 && !plain.ok && !repeated.ok;
}

// Out along x and back beside it; the way back bulges to the side by a wrong heading. The loops at both ends are full, the
// ones in between know only the side and are 2 m wrong along the tunnel.
bool test8_edge_free_along_axis() {
  std::cout << "\n[Test 8] Loop edges that are free along the tunnel..." << std::endl;
  const int N = 60;  // keyframes each way, 1 m apart
  auto truth = [&](int i) {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.translation().x() = i <= N ? i : 2 * N - i;
    return T;
  };
  double side[2];
  double along[2];
  for (int walls = 0; walls < 2; ++walls) {
    fast_lio_lc::PoseGraphOptimizer opt;
    Eigen::Isometry3d pose = truth(0);
    opt.addNode(0, pose);
    for (int i = 1; i <= 2 * N; ++i) {
      Eigen::Isometry3d rel = truth(i - 1).inverse() * truth(i);
      const int k = i - N - 10;  // 40 keyframes: turn away, turn back, turn straight again
      const double turn = (k <= 0 || k > 40) ? 0.0 : ((k <= 10 || k > 30) ? 0.003 : -0.003);
      rel.linear() = Eigen::AngleAxisd(turn, Eigen::Vector3d::UnitZ()).toRotationMatrix();
      pose = pose * rel;
      opt.addNode(i, pose);
      opt.addOdomEdge(i - 1, i, rel, 0.15, 0.001);
    }
    opt.addLoopEdge(N - 5, N + 5, truth(N - 5).inverse() * truth(N + 5), 0.1, 0.01);
    opt.addLoopEdge(5, 2 * N - 5, truth(5).inverse() * truth(2 * N - 5), 0.1, 0.01);
    for (int k = 10; walls && k <= N - 10; k += 5) {
      Eigen::Isometry3d T = truth(k).inverse() * truth(2 * N - k);
      T.translation().x() += 2.0;
      opt.addLoopEdgeFreeAlong(k, 2 * N - k, T, Eigen::Vector3d::UnitX(), 5.0, 0.1, 0.01);
    }
    if (!opt.optimize(50, 2, 2.0)) return false;
    side[walls] = along[walls] = 0.0;
    for (int k = 0; k <= N; ++k) {
      const Eigen::Vector3d d = opt.getPose(2 * N - k).translation() - opt.getPose(k).translation();
      side[walls] = std::max(side[walls], std::abs(d.y()));
      along[walls] = std::max(along[walls], std::abs(d.x()));
    }
  }
  std::cout << "  largest gap to the side " << side[0] << " -> " << side[1] << " m, along " << along[0] << " -> "
            << along[1] << " m" << std::endl;
  return side[0] > 0.25 && side[1] < 0.1 && along[1] < 0.3;
}

}  // namespace

int main() {
  bool ok = true;
  ok &= test1_vgicp_accuracy_and_speed();
  ok &= test2_corridor_degeneracy();
  ok &= test3_std_descriptor_and_reloc();
  ok &= test4_pgo_and_cauchy_outlier();
  ok &= test5_large_drift_corridor_closure();
  ok &= test6_gravity_straightens_bent_chain();
  ok &= test7_axial_features();
  ok &= test8_edge_free_along_axis();

  if (ok) {
    std::cout << "ALL 8 TESTS PASSED!" << std::endl;
    return 0;
  }
  std::cerr << "SOME TESTS FAILED!" << std::endl;
  return 1;
}
