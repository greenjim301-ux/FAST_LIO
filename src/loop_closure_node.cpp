#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <deque>
#include <fstream>
#include <iomanip>
#include <memory>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

#include <geometry_msgs/Point.h>
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <ros/ros.h>
#include <geometry_msgs/Vector3Stamped.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_srvs/Trigger.h>
#include <tf/transform_broadcaster.h>
#include <visualization_msgs/Marker.h>
#include <visualization_msgs/MarkerArray.h>

#include "loop_closure/gicp_helper.hpp"
#include "loop_closure/axial_feature_align.hpp"
#include "loop_closure/pose_graph_optimizer.hpp"
#include "loop_closure/std_descriptor.hpp"
#include "loop_closure/types.hpp"

namespace {
std::atomic<bool> g_shutdown_requested(false);

void sigintHandler(int /*sig*/) {
  g_shutdown_requested.store(true);
}

bool ensureDirectory(const std::string& dir) {
  if (dir.empty()) return false;
  std::string path;
  for (size_t i = 0; i < dir.size(); ++i) {
    path += dir[i];
    if (dir[i] == '/' || i + 1 == dir.size()) {
      if (path != "/") {
        mkdir(path.c_str(), 0755);
      }
    }
  }
  struct stat st {};
  return (stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
}
}  // namespace

class LoopClosureNode {
 public:
  explicit LoopClosureNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
      : nh_(nh), pnh_(pnh) {
    loadParameters();

    sub_odom_ = nh_.subscribe(odom_topic_, 200, &LoopClosureNode::odomCallback, this);
    sub_cloud_ = nh_.subscribe(cloud_topic_, 50, &LoopClosureNode::cloudCallback, this);
    if (gravity_align_en_) {
      if (gravity_source_ == "fastlio") {
        sub_grav_ = nh_.subscribe(gravity_topic_, 200, &LoopClosureNode::gravityCallback, this);
        if (gravity_factor_window_ > 0.0) {
          sub_up_ = nh_.subscribe("/fast_lio/measured_up", 2000, &LoopClosureNode::measuredUpCallback, this);
        }
      } else {
        sub_imu_ = nh_.subscribe(imu_topic_, 200, &LoopClosureNode::imuCallback, this);
      }
    }

    pub_corrected_odom_ = nh_.advertise<nav_msgs::Odometry>("/fast_lio/corrected_odom", 50);
    pub_optimized_path_ = nh_.advertise<nav_msgs::Path>("/fast_lio/optimized_path", 10, true);
    pub_global_map_ = nh_.advertise<sensor_msgs::PointCloud2>("/fast_lio/global_map", 2, true);
    pub_loop_markers_ = nh_.advertise<visualization_msgs::MarkerArray>("/fast_lio/loop_markers", 10, true);

    srv_save_map_ = nh_.advertiseService("/fast_lio/save_map", &LoopClosureNode::saveMapService, this);

    std_db_.setParams(std_params_);
    if (save_raw_scans_) {
      ensureDirectory(map_save_dir_ + "/raw_scans");
    }

    worker_thread_ = std::thread(&LoopClosureNode::loopWorker, this);
    map_pub_thread_ = std::thread(&LoopClosureNode::mapPublishWorker, this);

    ROS_INFO("[fastlio_loop_closure] Started. map_save_dir=%s, odom=%s, cloud=%s",
             map_save_dir_.c_str(), odom_topic_.c_str(), cloud_topic_.c_str());
  }

  ~LoopClosureNode() {
    stop();
  }

  void stop() {
    if (stopped_.exchange(true)) {
      return;
    }
    if (worker_thread_.joinable()) {
      worker_thread_.join();
    }
    if (map_pub_thread_.joinable()) {
      map_pub_thread_.join();
    }
    if (save_on_exit_) {
      std::string msg;
      if (saveAllOutputs(msg)) {
        ROS_INFO("[fastlio_loop_closure] Exit save succeeded: %s", msg.c_str());
      } else {
        ROS_WARN("[fastlio_loop_closure] Exit save skipped/failed: %s", msg.c_str());
      }
    }
  }

 private:
  void loadParameters() {
    pnh_.param<std::string>("odom_topic", odom_topic_, "/Odometry");
    pnh_.param<std::string>("cloud_topic", cloud_topic_, "/cloud_registered_body");
    pnh_.param<std::string>("imu_topic", imu_topic_, "/livox/mid360/imu");
    pnh_.param<bool>("gravity_align_en", gravity_align_en_, true);
    // "fastlio": use the ESIKF gravity estimate (/fast_lio/gravity); "imu": raw accel mean.
    pnh_.param<std::string>("gravity_source", gravity_source_, "fastlio");
    pnh_.param<std::string>("gravity_topic", gravity_topic_, "/fast_lio/gravity");
    // ESIKF gravity keeps converging while the robot moves (often 1-2 min), so by
    // default the graph is re-leveled whenever the estimate changes by more than
    // gravity_update_thresh_deg. With mapping/gravity_calib_sigma in FAST-LIO it stops
    // changing once calibrated.
    pnh_.param<double>("gravity_update_thresh_deg", gravity_update_thresh_deg_, 0.02);
    // Roll/pitch constraints from /fast_lio/measured_up, applied in the pose graph optimization (on a loop closure
    // and when saving). They straighten bends longer than about this many keyframes and ignore shorter ones, where
    // scan matching is better than the accelerometer. 0 = off. Needs mapping/gravity_calib_sigma in
    // FAST-LIO. Meant for long tunnels: the accelerometer is only good to 0.2-0.3 deg, so a map that scan matching
    // already keeps straight gets worse.
    pnh_.param<double>("gravity_factor_window", gravity_factor_window_, 0.0);
    if (gravity_source_ != "fastlio" && gravity_source_ != "imu") {
      ROS_WARN("[fastlio_loop_closure] Unknown gravity_source '%s', using 'fastlio'.",
               gravity_source_.c_str());
      gravity_source_ = "fastlio";
    }
    pnh_.param<std::string>("map_frame", map_frame_, "map");
    pnh_.param<std::string>("odom_frame", odom_frame_, "camera_init");
    pnh_.param<std::string>("base_frame", base_frame_, "body");
    pnh_.param<std::string>("map_save_dir", map_save_dir_, "/tmp/fastlio_map");

    pnh_.param<double>("keyframe_dist_thresh", keyframe_dist_thresh_, 0.8);
    pnh_.param<double>("keyframe_angle_thresh_deg", keyframe_angle_thresh_deg_, 15.0);
    pnh_.param<double>("keyframe_voxel_size", keyframe_voxel_size_, 0.25);
    pnh_.param<double>("min_range", gicp_params_.min_range, 0.5);
    pnh_.param<double>("max_range", gicp_params_.max_range, 60.0);
    pnh_.param<bool>("save_raw_scans", save_raw_scans_, true);
    pnh_.param<double>("loop_revisit_max_range", revisit_max_range_, 10.0);
    pnh_.param<double>("loop_revisit_drift_ratio", revisit_drift_ratio_, 0.015);
    pnh_.param<bool>("save_on_exit", save_on_exit_, true);
    pnh_.param<double>("export_voxel_size", export_voxel_size_, 0.15);

    pnh_.param<int>("submap_half_size", submap_half_size_, 4);
    pnh_.param<int>("submap_stride", submap_stride_, 3);
    pnh_.param<double>("submap_voxel_size", submap_voxel_size_, 0.3);

    pnh_.param<double>("loop_detect_rate_hz", loop_detect_rate_hz_, 1.0);
    pnh_.param<double>("loop_search_radius", loop_search_radius_, 15.0);
    pnh_.param<int>("loop_min_id_diff", loop_min_id_diff_, 25);
    pnh_.param<double>("loop_min_time_diff", loop_min_time_diff_, 20.0);
    pnh_.param<int>("loop_cooldown_kfs", loop_cooldown_kfs_, 5);
    pnh_.param<double>("loop_min_inlier_ratio", loop_min_inlier_ratio_, 0.60);
    pnh_.param<double>("loop_max_rmse", loop_max_rmse_, 0.25);

    pnh_.param<double>("vgicp_voxel_resolution", gicp_params_.voxel_resolution, 0.5);
    pnh_.param<double>("vgicp_max_corr_dist", gicp_params_.max_correspondence_distance, 1.5);
    pnh_.param<double>("vgicp_cauchy_scale", gicp_params_.cauchy_scale, 0.5);
    pnh_.param<int>("vgicp_max_iterations", gicp_params_.max_iterations, 15);
    pnh_.param<int>("num_threads", gicp_params_.num_threads, 3);
    pnh_.param<double>("min_trans_eig_thresh", gicp_params_.min_trans_eig_thresh, 50.0);
    pnh_.param<double>("max_trans_cond_ratio", gicp_params_.max_trans_cond_ratio, 50.0);

    pnh_.param<double>("odom_trans_sigma", odom_trans_sigma_, 0.05);
    pnh_.param<double>("odom_rot_sigma", odom_rot_sigma_, 0.02);
    pnh_.param<double>("loop_trans_sigma", loop_trans_sigma_, 0.12);
    pnh_.param<double>("loop_rot_sigma", loop_rot_sigma_, 0.04);
    pnh_.param<double>("pgo_cauchy_scale", pgo_cauchy_scale_, 1.0);
    pnh_.param<int>("pgo_max_iterations", pgo_max_iterations_, 50);

    pnh_.param<double>("std_voxel_res", std_params_.keypoint_voxel_res, 0.35);
    pnh_.param<double>("std_neighbor_radius", std_params_.neighbor_radius, 1.2);
    pnh_.param<double>("std_min_corner_eig", std_params_.min_corner_eig, 0.004);
    pnh_.param<double>("std_nms_radius", std_params_.nms_radius, 1.2);
    pnh_.param<int>("std_max_keypoints", std_params_.max_keypoints, 45);
    pnh_.param<double>("std_side_resolution", std_params_.side_resolution, 0.5);
    pnh_.param<int>("std_min_match_votes", std_params_.min_match_votes, 2);
    pnh_.param<int>("std_min_geom_inliers", std_params_.min_geom_inliers, 5);
    pnh_.param<double>("std_verify_inlier_dist", std_params_.verify_inlier_dist, 0.85);
    pnh_.param<double>("std_max_drift_ratio", std_max_drift_ratio_, 0.18);
    pnh_.param<double>("std_min_search_radius", std_min_search_radius_, 15.0);
    pnh_.param<double>("loop_min_rot_tol_deg", loop_min_rot_tol_deg_, 15.0);
    pnh_.param<double>("loop_rot_drift_deg_per_m", loop_rot_drift_deg_per_m_, 0.25);
    pnh_.param<double>("loop_max_rot_tol_deg", loop_max_rot_tol_deg_, 60.0);
    pnh_.param<bool>("pcm_enable", pcm_enable_, true);
    pnh_.param<int>("pcm_max_kf_gap", pcm_max_kf_gap_, 25);
    pnh_.param<double>("pcm_max_trans_err", pcm_max_trans_err_, 1.2);
    pnh_.param<double>("pcm_max_rot_err_deg", pcm_max_rot_err_deg_, 6.0);
    std_params_.num_threads = std::max(1, gicp_params_.num_threads);

    // Where the walls match but the position along a tunnel is open, get it from niches and other features.
    pnh_.param<bool>("axial_feature_en", axial_feature_en_, false);
    pnh_.param<double>("axial_max_shift", axial_params_.max_shift, 12.0);
    pnh_.param<int>("wall_edge_step", wall_edge_step_, 5);
    pnh_.param<double>("axial_max_correction", axial_max_correction_, 20.0);
    pnh_.param<double>("axial_trans_sigma", axial_trans_sigma_, 0.2);
    pnh_.param<double>("axial_max_cycle_err", axial_max_cycle_err_, 0.75);

    pnh_.param<double>("map_publish_rate_hz", map_publish_rate_hz_, 0.25);
    pnh_.param<double>("grid_resolution", grid_resolution_, 0.1);
    pnh_.param<double>("grid_z_min", grid_z_min_, 0.15);
    pnh_.param<double>("grid_z_max", grid_z_max_, 1.80);
    pnh_.param<double>("grid_floor_min", grid_floor_min_, -0.35);
  }

  void imuCallback(const sensor_msgs::Imu::ConstPtr& msg) {
    if (!gravity_align_en_ || gravity_initialized_.load()) {
      return;
    }
    std::lock_guard<std::mutex> lock(imu_mtx_);
    if (acc_count_ < 100) {
      acc_sum_ += Eigen::Vector3d(
          msg->linear_acceleration.x,
          msg->linear_acceleration.y,
          msg->linear_acceleration.z);
      ++acc_count_;
    }
  }

  void gravityCallback(const geometry_msgs::Vector3Stamped::ConstPtr& msg) {
    if (!gravity_align_en_ || gravity_initialized_.load()) {
      return;
    }
    const Eigen::Vector3d g(msg->vector.x, msg->vector.y, msg->vector.z);
    if (!g.allFinite() || g.norm() < 1e-3) {
      return;
    }
    std::lock_guard<std::mutex> lock(imu_mtx_);
    has_grav_ = true;
    latest_grav_ = g;
  }

  void measuredUpCallback(const geometry_msgs::Vector3Stamped::ConstPtr& msg) {
    const Eigen::Vector3d up(msg->vector.x, msg->vector.y, msg->vector.z);
    if (!up.allFinite()) {
      return;
    }
    std::lock_guard<std::mutex> lock(imu_mtx_);
    measured_up_[msg->header.stamp.toSec()] = up;
  }

  // Give every keyframe its roll/pitch constraint: the accelerometer readings from halfway to the previous keyframe
  // until halfway to the next one, averaged in the odom frame. Accelerations cancel out over consecutive keyframes.
  // Needs graph_mtx_. last_too: also handle the newest keyframe, with the readings so far.
  void updateGravityFactorsLocked(bool last_too) {
    std::lock_guard<std::mutex> lock(imu_mtx_);
    const size_t n = keyframes_.size();
    for (size_t i = next_gravity_factor_kf_; i < n; ++i) {
      const bool is_last = i + 1 == n;
      const double t = keyframes_[i].timestamp;
      const double t_begin = i == 0 ? t - 1.0 : 0.5 * (keyframes_[i - 1].timestamp + t);
      const double t_end = is_last ? t + 1.0 : 0.5 * (t + keyframes_[i + 1].timestamp);
      if (!last_too && (is_last || measured_up_.empty() || odom_rot_.empty() ||
                        measured_up_.rbegin()->first < t_end || odom_rot_.rbegin()->first < t_end)) {
        break;  // readings still missing
      }
      Eigen::Vector3d sum = Eigen::Vector3d::Zero();
      double seconds = 0.0;
      for (auto it = measured_up_.lower_bound(t_begin); it != measured_up_.end() && it->first < t_end; ++it) {
        const auto rot = odom_rot_.lower_bound(it->first - 1e-3);
        if (rot == odom_rot_.end() || rot->first > it->first + 1e-3) continue;
        sum += rot->second * it->second;
        seconds += 0.1;  // one scan
      }
      if (seconds > 0.0 && sum.norm() > 1e-3) {
        // The odometry chain and these constraints balance out over sigma / odom_rot_sigma keyframes.
        const double sigma = gravity_factor_window_ * odom_rot_sigma_ / std::sqrt(std::min(seconds, 3.0));
        optimizer_.setGravityFactor(
            keyframes_[i].id, keyframes_[i].odom_pose.linear().transpose() * sum.normalized(), sigma);
      }
      if (!is_last) {
        next_gravity_factor_kf_ = i + 1;
        measured_up_.erase(measured_up_.begin(), measured_up_.lower_bound(t_end));
        odom_rot_.erase(odom_rot_.begin(), odom_rot_.lower_bound(t_end - 1e-3));
      }
    }
  }

  // Optimize the graph and move the live map -> odom transform along with it. Needs graph_mtx_.
  bool optimizeGraphLocked() {
    if (gravity_factor_window_ > 0.0) updateGravityFactorsLocked(false);
    if (!optimizer_.optimize(pgo_max_iterations_, gicp_params_.num_threads, pgo_cauchy_scale_)) {
      return false;
    }
    for (auto& kf : keyframes_) {
      kf.opt_pose = optimizer_.getPose(kf.id);
    }
    const auto& latest_kf = keyframes_.back();
    // Update under graph_mtx_ so a concurrent re-leveling cannot interleave.
    std::lock_guard<std::mutex> lock_t(tf_mtx_);
    T_map_odom_ = latest_kf.opt_pose * latest_kf.odom_pose.inverse();
    return true;
  }

  // Rotate map frame so that 'up' (expressed in odom frame) maps to +Z.
  // Applies the change as a global gauge rotation of the whole graph.
  void applyLeveling(const Eigen::Vector3d& up_in_odom, const char* tag, bool log_info = true) {
    const Eigen::Vector3d u = up_in_odom.normalized();
    const Eigen::Matrix3d R_new =
        Eigen::Quaterniond::FromTwoVectors(u, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
    delta.linear() = R_new * R_level_applied_.transpose();
    size_t n_kf = 0;
    {
      std::lock_guard<std::mutex> lock_g(graph_mtx_);
      for (auto& kf : keyframes_) {
        kf.opt_pose = delta * kf.opt_pose;
      }
      optimizer_.transformAll(delta);
      n_kf = keyframes_.size();
      std::lock_guard<std::mutex> lock_t(tf_mtx_);
      T_map_odom_ = delta * T_map_odom_;
    }
    R_level_applied_ = R_new;
    const double tilt_deg =
        std::acos(std::max(-1.0, std::min(1.0, u.dot(Eigen::Vector3d::UnitZ())))) * 180.0 / M_PI;
    const double corr_deg = Eigen::AngleAxisd(delta.linear()).angle() * 180.0 / M_PI;
    if (log_info) {
      ROS_INFO("[fastlio_loop_closure] Gravity leveling (%s): tilt=%.3f deg, correction=%.3f deg, %zu keyframes re-leveled.",
               tag, tilt_deg, corr_deg, n_kf);
    } else {
      ROS_DEBUG("[fastlio_loop_closure] Gravity leveling (%s): tilt=%.3f deg, correction=%.3f deg, %zu keyframes re-leveled.",
                tag, tilt_deg, corr_deg, n_kf);
    }
    if (n_kf > 0) {
      publishOptimizedPathAndMarkers();
    }
  }

  void updateGravityLeveling(int kf_id) {
    if (!gravity_align_en_ || gravity_initialized_.load()) {
      return;
    }
    if (gravity_source_ == "imu") {
      if (kf_id != 0) return;
      Eigen::Vector3d acc_mean = Eigen::Vector3d::UnitZ();
      int count = 0;
      {
        std::lock_guard<std::mutex> lock(imu_mtx_);
        count = acc_count_;
        if (count >= 10) {
          acc_mean = acc_sum_ / static_cast<double>(count);
        }
      }
      if (count >= 10 && acc_mean.norm() > 1e-3) {
        applyLeveling(acc_mean, "imu mean");
      }
      gravity_initialized_.store(true);
      sub_imu_.shutdown();
      return;
    }

    // fastlio source: level at the first estimate, then follow the converging
    // ESIKF gravity with global graph rotations.
    Eigen::Vector3d g;
    {
      std::lock_guard<std::mutex> lock(imu_mtx_);
      if (!has_grav_) {
        ROS_WARN_THROTTLE(5.0, "[fastlio_loop_closure] Waiting for gravity on %s ...",
                          gravity_topic_.c_str());
        return;
      }
      g = latest_grav_;
    }
    const Eigen::Vector3d up = (-g).normalized();  // grav points down in camera_init
    const Eigen::Vector3d up_applied = R_level_applied_.transpose() * Eigen::Vector3d::UnitZ();
    const double diff_deg =
        std::acos(std::max(-1.0, std::min(1.0, up.dot(up_applied)))) * 180.0 / M_PI;

    if (!gravity_provisional_) {
      applyLeveling(up, "fastlio initial");
      gravity_provisional_ = true;
      gravity_last_report_deg_ = 0.0;
    } else if (diff_deg >= gravity_update_thresh_deg_) {
      gravity_accum_corr_deg_ += diff_deg;
      // Log at INFO every ~0.1 deg of accumulated correction to avoid spam.
      const bool log_info = gravity_accum_corr_deg_ - gravity_last_report_deg_ >= 0.1;
      if (log_info) gravity_last_report_deg_ = gravity_accum_corr_deg_;
      applyLeveling(up, "fastlio update", log_info);
    }
  }

  void odomCallback(const nav_msgs::Odometry::ConstPtr& msg) {
    const Eigen::Isometry3d T_odom_base = fast_lio_lc::odomToIsometry(*msg);
    if (gravity_factor_window_ > 0.0) {
      std::lock_guard<std::mutex> lock(imu_mtx_);
      odom_rot_[msg->header.stamp.toSec()] = T_odom_base.linear();
    }
    Eigen::Isometry3d T_map_odom_snap;
    {
      std::lock_guard<std::mutex> lock(tf_mtx_);
      T_map_odom_snap = T_map_odom_;
    }

    tf::Transform tf_map_odom = fast_lio_lc::isometryToTF(T_map_odom_snap);
    tf_broadcaster_.sendTransform(
        tf::StampedTransform(tf_map_odom, msg->header.stamp, map_frame_, odom_frame_));

    const Eigen::Isometry3d T_map_base = T_map_odom_snap * T_odom_base;
    nav_msgs::Odometry corr = fast_lio_lc::isometryToOdom(
        T_map_base, msg->header.stamp, map_frame_, base_frame_);
    corr.twist = msg->twist;
    pub_corrected_odom_.publish(corr);

    {
      std::lock_guard<std::mutex> lock(sync_mtx_);
      odom_buf_.push_back(msg);
      while (odom_buf_.size() > 100) {
        odom_buf_.pop_front();
      }
      tryMatchPairsLocked();
    }
  }

  void cloudCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
    std::lock_guard<std::mutex> lock(sync_mtx_);
    cloud_buf_.push_back(msg);
    while (cloud_buf_.size() > 50) {
      cloud_buf_.pop_front();
    }
    tryMatchPairsLocked();
  }

  void tryMatchPairsLocked() {
    while (!cloud_buf_.empty() && !odom_buf_.empty()) {
      const auto& cloud_msg = cloud_buf_.front();
      const double t_c = cloud_msg->header.stamp.toSec();

      nav_msgs::Odometry::ConstPtr best_odom;
      double best_dt = 0.025;
      for (const auto& o : odom_buf_) {
        const double dt = std::abs(o->header.stamp.toSec() - t_c);
        if (dt < best_dt) {
          best_dt = dt;
          best_odom = o;
        }
      }

      if (!best_odom) {
        if (odom_buf_.back()->header.stamp.toSec() > t_c + 0.05) {
          cloud_buf_.pop_front();
          continue;
        }
        break;
      }

      auto cloud_c = cloud_msg;
      cloud_buf_.pop_front();
      processSyncedScan(best_odom, cloud_c);
    }
  }

  void processSyncedScan(
      const nav_msgs::Odometry::ConstPtr& odom_msg,
      const sensor_msgs::PointCloud2::ConstPtr& cloud_msg) {
    const Eigen::Isometry3d T_odom_base = fast_lio_lc::odomToIsometry(*odom_msg);
    const double t = odom_msg->header.stamp.toSec();

    bool create_kf = false;
    int next_id = 0;
    Eigen::Isometry3d prev_odom = Eigen::Isometry3d::Identity();

    {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      if (keyframes_.empty()) {
        create_kf = true;
        next_id = 0;
      } else {
        const auto& last_kf = keyframes_.back();
        const auto diff = fast_lio_lc::poseDiffNorm(last_kf.odom_pose, T_odom_base);
        if (diff.first >= keyframe_dist_thresh_ || diff.second >= keyframe_angle_thresh_deg_) {
          create_kf = true;
          next_id = static_cast<int>(keyframes_.size());
          prev_odom = last_kf.odom_pose;
        }
      }
    }

    if (!create_kf) {
      return;
    }

    pcl::PointCloud<pcl::PointXYZI>::Ptr pcl_cloud(new pcl::PointCloud<pcl::PointXYZI>());
    pcl::fromROSMsg(*cloud_msg, *pcl_cloud);
    if (pcl_cloud->empty()) {
      return;
    }

    auto small_cloud = fast_lio_lc::pclToSmallGicp(
        *pcl_cloud,
        gicp_params_.min_range,
        gicp_params_.max_range,
        keyframe_voxel_size_,
        gicp_params_.num_threads,
        false,
        gicp_params_.num_neighbors);
    if (!small_cloud || small_cloud->size() < 20) {
      return;
    }

    fast_lio_lc::Keyframe kf;
    kf.id = next_id;
    kf.timestamp = t;
    kf.odom_pose = T_odom_base;
    kf.cloud_body = small_cloud;

    if (save_raw_scans_) {
      ensureDirectory(map_save_dir_ + "/raw_scans");
      std::ostringstream oss;
      oss << map_save_dir_ << "/raw_scans/kf_" << std::setw(6) << std::setfill('0') << kf.id << ".pcd";
      kf.raw_pcd_path = oss.str();
      pcl::io::savePCDFileBinary(kf.raw_pcd_path, *pcl_cloud);
    }

    updateGravityLeveling(kf.id);

    Eigen::Isometry3d T_map_odom_snap;
    {
      std::lock_guard<std::mutex> lock(tf_mtx_);
      T_map_odom_snap = T_map_odom_;
    }
    kf.opt_pose = T_map_odom_snap * T_odom_base;

    {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      kf.cum_dist = keyframes_.empty()
                        ? 0.0
                        : (keyframes_.back().cum_dist +
                           (kf.odom_pose.translation() - prev_odom.translation()).norm());
      optimizer_.addNode(kf.id, kf.opt_pose);
      if (kf.id > 0) {
        const Eigen::Isometry3d T_prev_curr = prev_odom.inverse() * kf.odom_pose;
        optimizer_.addOdomEdge(kf.id - 1, kf.id, T_prev_curr, odom_trans_sigma_, odom_rot_sigma_);
      }
      keyframes_.push_back(std::move(kf));
    }
  }

  small_gicp::PointCloud::Ptr buildSubmapLocked(
      int center_id,
      double voxel_res,
      bool compute_cov) const {
    const int n = static_cast<int>(keyframes_.size());
    if (center_id < 0 || center_id >= n) {
      return nullptr;
    }
    int i0 = std::max(0, center_id - submap_half_size_);
    int i1 = std::min(n - 1, center_id + submap_half_size_);
    const int full_span = 2 * submap_half_size_;
    if (i0 == 0) {
      i1 = std::min(n - 1, full_span);
    } else if (i1 == n - 1) {
      i0 = std::max(0, n - 1 - full_span);
    }
    std::vector<std::pair<Eigen::Isometry3d, small_gicp::PointCloud::Ptr>> frames;
    frames.reserve(static_cast<size_t>(i1 - i0 + 1));
    for (int i = i0; i <= i1; ++i) {
      frames.emplace_back(keyframes_[i].opt_pose, keyframes_[i].cloud_body);
    }
    return fast_lio_lc::mergeCloudsToFrame(
        frames,
        keyframes_[center_id].opt_pose,
        voxel_res,
        gicp_params_.num_threads,
        compute_cov,
        gicp_params_.num_neighbors);
  }

  // Walls are matched by T_cand_query, but the position along the tunnel is not observable in it. Replace that part.
  fast_lio_lc::AxialAlignResult alignAlongTunnel(int cand_id, int query_id, const Eigen::Isometry3d& T_init,
                                                 Eigen::Isometry3d& T_cand_query) {
    small_gicp::PointCloud::Ptr target;
    small_gicp::PointCloud::Ptr source;
    Eigen::Vector3d axis;
    Eigen::Vector3d up;
    {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      const int last = static_cast<int>(keyframes_.size()) - 1;
      const auto& a = keyframes_[std::max(0, cand_id - 4)].opt_pose;
      const auto& b = keyframes_[std::min(last, cand_id + 4)].opt_pose;
      axis = b.translation() - a.translation();
      if (axis.norm() < 4.0) {
        return {};  // turning on the spot: no tunnel direction
      }
      const Eigen::Matrix3d R_inv = keyframes_[cand_id].opt_pose.linear().transpose();
      axis = R_inv * axis.normalized();
      up = R_inv * Eigen::Vector3d::UnitZ();
      target = buildSubmapLocked(cand_id, 0.15, false);
      source = buildSubmapLocked(query_id, 0.15, false);
    }
    if (!target || !source) {
      return {};
    }
    // The matching slides freely along the axis: start from the current graph there.
    Eigen::Isometry3d T = T_cand_query;
    T.translation() += axis * axis.dot(T_init.translation() - T.translation());
    const auto r = fast_lio_lc::alignAxialFeatures(*target, *source, T, axis, up, axial_params_);
    ROS_DEBUG("[LoopAxial] %d<->%d %s shift=%.2f score=%.2f second=%.2f features=%d/%d", cand_id, query_id,
              r.ok ? "ok" : "rejected", r.shift, r.score, r.second, r.target_features, r.source_features);
    T.translation() += axis * r.shift;
    T_cand_query = T;
    return r;
  }

  // With metres of drift the nearest old keyframe looks at another stretch of tunnel and the niche is in only one of the
  // two submaps. Compare with the old keyframes before and after it as well, as if the robot were next to those.
  // All that pass must agree on where the robot is.
  bool matchAlongTunnel(int query_id, const Eigen::Isometry3d& query_pose, const small_gicp::PointCloud& source,
                        const Eigen::Isometry3d& T_init, int& cand_id, fast_lio_lc::AlignResult& res) {
    const auto first = alignAlongTunnel(cand_id, query_id, T_init, res.T_target_source);
    if (first.ok) return true;
    // Nothing to compare in the query, or a repeating structure: other keyframes will not help.
    if (first.source_features < axial_params_.min_features || first.score >= axial_params_.min_score) return false;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> ids;
    std::vector<Eigen::Isometry3d> poses;
    {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      for (const int step : {-1, 1}) {
        double last = keyframes_[cand_id].cum_dist;
        for (int i = cand_id + step; i >= 0 && i <= query_id - loop_min_id_diff_; i += step) {
          if (keyframes_[query_id].timestamp - keyframes_[i].timestamp < loop_min_time_diff_) break;
          if (std::abs(keyframes_[i].cum_dist - keyframes_[cand_id].cum_dist) > axial_params_.max_shift) break;
          if (std::abs(last - keyframes_[i].cum_dist) < axial_neighbor_step_) continue;
          last = keyframes_[i].cum_dist;
          ids.push_back(i);
          poses.push_back(keyframes_[i].opt_pose);
        }
      }
    }
    int passed = 0;
    bool ambiguous = false;
    double best_score = 0.0;
    int best_id = -1;
    fast_lio_lc::AlignResult best;
    int places = 0;
    Eigen::Vector3d first_at = Eigen::Vector3d::Zero();
    for (size_t k = 0; k < ids.size() && !ambiguous && !stopped_.load() && !g_shutdown_requested.load(); ++k) {
      small_gicp::PointCloud::Ptr target;
      {
        std::lock_guard<std::mutex> lock(graph_mtx_);
        target = buildSubmapLocked(ids[k], submap_voxel_size_, true);
      }
      if (!target || target->size() < 30) continue;
      const auto vmap = fast_lio_lc::buildGaussianVoxelMap(*target, gicp_params_.voxel_resolution);
      auto r = fast_lio_lc::alignVGICP(*vmap, source, T_init, gicp_params_);
      if (!r.converged || r.inlier_ratio < loop_min_inlier_ratio_ || r.rmse > loop_max_rmse_) continue;
      const auto a = alignAlongTunnel(ids[k], query_id, T_init, r.T_target_source);
      if (a.score < axial_params_.min_score) continue;
      // Not ok but a good score: does not count as a pass, but must not point to another place either.
      const Eigen::Vector3d at = (poses[k] * r.T_target_source).translation();
      if (a.ok && (at - query_pose.translation()).norm() > axial_max_correction_) continue;
      if (places++ == 0) first_at = at;
      else if ((at - first_at).norm() > axial_max_cycle_err_) ambiguous = true;
      if (!a.ok) continue;
      ++passed;
      if (a.score > best_score) {
        best_score = a.score;
        best_id = ids[k];
        best = r;
      }
    }
    ROS_DEBUG("[LoopAxialNear] query %d tried %zu passed=%d ambiguous=%d (%.0f ms)", query_id, ids.size(), passed,
              static_cast<int>(ambiguous),
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    if (passed == 0 || ambiguous) return false;
    cand_id = best_id;
    res = best;
    return true;
  }

  // Between two loops the walls still match, only not along the tunnel. Use what they do say: side, height and heading.
  // Done afterwards, when the loops at both ends have fixed the position along the tunnel, because a bend would turn an
  // error along it into one to the side.
  void addWallEdges(int from_query, int to_query) {
    const auto t0 = std::chrono::steady_clock::now();
    int tried = 0;
    int added = 0;
    double max_side = 0.0;
    for (int q = from_query + wall_edge_step_; q <= to_query - wall_edge_step_ / 2; q += wall_edge_step_) {
      if (stopped_.load() || g_shutdown_requested.load()) return;
      small_gicp::PointCloud::Ptr target;
      small_gicp::PointCloud::Ptr source;
      Eigen::Isometry3d T_init;
      Eigen::Vector3d axis;
      int cand = -1;
      {
        std::lock_guard<std::mutex> lock(graph_mtx_);
        double best = 5.0;
        for (int i = 0; i <= q - loop_min_id_diff_; ++i) {
          if (keyframes_[q].timestamp - keyframes_[i].timestamp < loop_min_time_diff_) break;
          const double d = (keyframes_[i].opt_pose.translation() - keyframes_[q].opt_pose.translation()).norm();
          if (d < best) {
            best = d;
            cand = i;
          }
        }
        if (cand < 0) continue;
        const int last = static_cast<int>(keyframes_.size()) - 1;
        axis = keyframes_[std::min(last, cand + 4)].opt_pose.translation() -
               keyframes_[std::max(0, cand - 4)].opt_pose.translation();
        if (axis.norm() < 4.0) continue;  // turning on the spot
        axis = keyframes_[cand].opt_pose.linear().transpose() * axis.normalized();
        T_init = keyframes_[cand].opt_pose.inverse() * keyframes_[q].opt_pose;
        target = buildSubmapLocked(cand, submap_voxel_size_, true);
        source = buildSubmapLocked(q, submap_voxel_size_, true);
      }
      if (!target || !source || target->size() < 30 || source->size() < 30) continue;
      ++tried;
      const auto vmap = fast_lio_lc::buildGaussianVoxelMap(*target, gicp_params_.voxel_resolution);
      const auto r = fast_lio_lc::alignVGICP(*vmap, *source, T_init, gicp_params_);
      if (!r.converged || r.inlier_ratio < loop_min_inlier_ratio_ || r.rmse > loop_max_rmse_) continue;
      Eigen::Isometry3d T = r.T_target_source;
      T.translation() += axis * axis.dot(T_init.translation() - T.translation());
      const auto corr = fast_lio_lc::poseDiffNorm(T_init, T);
      if (corr.first > 1.5 || corr.second > 5.0) continue;
      max_side = std::max(max_side, corr.first);
      ++added;
      std::lock_guard<std::mutex> lock(graph_mtx_);
      optimizer_.addLoopEdgeFreeAlong(cand, q, T, axis, 5.0, loop_trans_sigma_, loop_rot_sigma_);
    }
    if (added > 0) {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      optimizeGraphLocked();
    }
    ROS_INFO("[LoopWall] keyframes %d-%d: %d of %d wall matches added, largest correction %.2f m (%.0f ms)", from_query,
             to_query, added, tried, max_side,
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }

  static small_gicp::PointCloud everySixthPoint(const small_gicp::PointCloud& cloud) {
    small_gicp::PointCloud out;
    out.resize((cloud.size() + 5) / 6);
    for (size_t i = 0; i < out.size(); ++i) {
      out.point(i) = cloud.point(6 * i);
      out.cov(i) = cloud.cov(6 * i);
    }
    return out;
  }

  // "Back at an old place": start the match on top of an old keyframe instead of at the drifted pose. Drift also makes
  // the nearest keyframe the wrong one, so the ones before and after it along the old path are tried as well.
  // Rejected if two different places pass.
  bool matchRevisit(int query_id, const Eigen::Isometry3d& query_pose, const small_gicp::PointCloud& source,
                    int& cand_id, fast_lio_lc::AlignResult& best) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> ids{cand_id};
    std::vector<Eigen::Isometry3d> poses;
    {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      const double range = std::min(revisit_max_range_, revisit_drift_ratio_ * (keyframes_[query_id].cum_dist -
                                                                               keyframes_[cand_id].cum_dist));
      for (const int step : {-1, 1}) {
        double last = keyframes_[cand_id].cum_dist;
        for (int i = cand_id + step; i >= 0 && i <= query_id - loop_min_id_diff_; i += step) {
          if (keyframes_[query_id].timestamp - keyframes_[i].timestamp < loop_min_time_diff_) break;
          if (std::abs(last - keyframes_[i].cum_dist) < 2.5) continue;
          last = keyframes_[i].cum_dist;
          ids.push_back(i);
          if (std::abs(last - keyframes_[cand_id].cum_dist) >= range) break;
        }
      }
      for (const int i : ids) poses.push_back(keyframes_[i].opt_pose);
    }
    // Coarse: every keyframe with a sixth of the points. Fine: the best two with all points.
    struct Try {
      size_t k;
      std::shared_ptr<small_gicp::GaussianVoxelMap> vmap;
      Eigen::Isometry3d T_init;
      double score;
    };
    const small_gicp::PointCloud coarse_source = everySixthPoint(source);
    std::vector<Try> tries;
    for (size_t k = 0; k < ids.size() && !stopped_.load() && !g_shutdown_requested.load(); ++k) {
      small_gicp::PointCloud::Ptr target;
      {
        std::lock_guard<std::mutex> lock(graph_mtx_);
        target = buildSubmapLocked(ids[k], submap_voxel_size_, true);
      }
      if (!target || target->size() < 30) continue;
      Eigen::Isometry3d T_init = Eigen::Isometry3d::Identity();
      T_init.linear() = (poses[k].inverse() * query_pose).linear();
      const auto vmap = fast_lio_lc::buildGaussianVoxelMap(*target, gicp_params_.voxel_resolution);
      double score = 0.0;
      if (ids.size() > 2) {
        const auto rough = fast_lio_lc::alignVGICP(*vmap, coarse_source, T_init, gicp_params_);
        score = rough.inlier_ratio - rough.rmse;
        // In a tunnel, clearly free to slide: the full match would be rejected as well. Elsewhere the coarse match may
        // just have stopped early.
        if (axial_feature_en_ && rough.trans_cond_ratio > 1.3 * gicp_params_.max_trans_cond_ratio) continue;
      }
      tries.push_back({k, vmap, T_init, score});
    }
    std::stable_sort(tries.begin(), tries.end(), [](const Try& a, const Try& b) { return a.score > b.score; });
    if (tries.size() > 2) tries.resize(2);

    int passed = 0;
    bool ambiguous = false;
    double best_score = -1e9;
    Eigen::Isometry3d passed_pose = Eigen::Isometry3d::Identity();
    for (const auto& t : tries) {
      const size_t k = t.k;
      const auto res = fast_lio_lc::alignVGICP(*t.vmap, source, t.T_init, gicp_params_);
      const bool ok = res.converged && res.inlier_ratio >= loop_min_inlier_ratio_ && res.rmse <= loop_max_rmse_ &&
                      !res.is_degenerate;
      if (ok) {
        const Eigen::Isometry3d pose = poses[k] * res.T_target_source;
        if (passed++ == 0) passed_pose = pose;
        else if ((pose.translation() - passed_pose.translation()).norm() > 0.5) ambiguous = true;
      }
      const double score = (ok ? 10.0 : 0.0) + res.inlier_ratio - res.rmse;
      if (score > best_score) {
        best_score = score;
        best = res;
        cand_id = ids[k];
      }
    }
    ROS_DEBUG("[LoopRevisit] query %d tried %zu full=%zu passed=%d ambiguous=%d (%.0f ms)", query_id, ids.size(),
              tries.size(), passed,
              static_cast<int>(ambiguous),
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return passed > 0 && !ambiguous;
  }

  // How far away a place found by its descriptors may be, given the distance traveled since.
  double stdSearchRadius(double traveled) const {
    return std::max(std_min_search_radius_, std_max_drift_ratio_ * std::max(0.0, traveled));
  }

  void loopWorker() {
    ros::Rate rate(std::max(0.2, loop_detect_rate_hz_));
    int last_seen_kf_count = 0;
    int idle_ticks = 0;
    bool confirm_wait = false;
    bool behind = false;
    std::deque<int> confirm_ids;  // keyframes around a first feature hit
    while (ros::ok() && !stopped_.load() && !g_shutdown_requested.load()) {
      if ((confirm_ids.empty() || confirm_wait) && !behind) rate.sleep();
      behind = false;
      if (stopped_.load() || g_shutdown_requested.load()) break;

      // 1. Add finished centered submaps to STD descriptor database
      while (!stopped_.load()) {
        int target_center_id = -1;
        int kf_id_for_submap = -1;
        Eigen::Isometry3d submap_pose = Eigen::Isometry3d::Identity();
        small_gicp::PointCloud::Ptr submap_cloud;

        {
          std::lock_guard<std::mutex> lock(graph_mtx_);
          const int n = static_cast<int>(keyframes_.size());
          const int ready_limit = n - 1 - submap_half_size_;
          const int candidate_center = (last_std_kf_id_ < 0)
                                           ? submap_half_size_
                                           : (last_std_kf_id_ + submap_stride_);
          if (ready_limit >= candidate_center && candidate_center >= 0) {
            target_center_id = candidate_center;
            kf_id_for_submap = keyframes_[target_center_id].id;
            submap_pose = keyframes_[target_center_id].opt_pose;
            submap_cloud = buildSubmapLocked(target_center_id, submap_voxel_size_, false);
            last_std_kf_id_ = target_center_id;
          }
        }

        if (target_center_id < 0 || !submap_cloud || submap_cloud->empty()) {
          break;
        }
        std_db_.addSubmap(next_submap_id_++, kf_id_for_submap, submap_pose, *submap_cloud);
      }

      // 2. Check loop closure for latest centered query keyframe
      int query_id = -1;
      double query_time = 0.0;
      Eigen::Isometry3d query_pose = Eigen::Isometry3d::Identity();
      small_gicp::PointCloud::Ptr query_submap_raw;
      bool only_axial = false;

      struct Candidate {
        int cand_id;
        Eigen::Isometry3d T_cand_query_init;
        std::string source;
      };
      std::vector<Candidate> candidates;

      {
        std::lock_guard<std::mutex> lock(graph_mtx_);
        const int n = static_cast<int>(keyframes_.size());
        if (n != last_seen_kf_count) {
          last_seen_kf_count = n;
          idle_ticks = 0;
        } else if (n > 0 && (confirm_ids.empty() || confirm_wait)) {
          ++idle_ticks;
        }
        int cand_query = n - 1 - submap_half_size_;
        if (idle_ticks >= 2 && last_query_checked_id_ < n - 1) {
          cand_query = std::min(n - 1, std::max(cand_query, last_query_checked_id_ + 1));
        }
        // A niche shows in few keyframes: after a slow step catch up instead of jumping to the newest one.
        if (axial_feature_en_ && last_query_checked_id_ >= loop_min_id_diff_ && cand_query > last_query_checked_id_ + 3 &&
            cand_query <= last_query_checked_id_ + 40) {
          cand_query = last_query_checked_id_ + 3;
          behind = true;
        }
        // Those after the hit may still have to come.
        const bool confirming = !confirm_ids.empty() && confirm_ids.front() <= std::max(cand_query, last_query_checked_id_);
        confirm_wait = !confirm_ids.empty() && !confirming;
        if (confirming) {
          cand_query = confirm_ids.front();
          confirm_ids.pop_front();
        } else if (cand_query < loop_min_id_diff_ || cand_query <= last_query_checked_id_) {
          continue;
        }
        if (!confirming && last_loop_query_id_ >= 0 && (cand_query - last_loop_query_id_) < loop_cooldown_kfs_) {
          last_query_checked_id_ = cand_query;
          continue;
        }
        last_query_checked_id_ = std::max(last_query_checked_id_, cand_query);
        query_id = cand_query;
        only_axial = confirming;
        query_time = keyframes_[query_id].timestamp;
        query_pose = keyframes_[query_id].opt_pose;
        query_submap_raw = buildSubmapLocked(query_id, submap_voxel_size_, false);

        // Path A: Radius Search in current optimized poses
        int best_radius_id = -1;
        double best_dist = loop_search_radius_;
        for (int i = 0; i <= query_id - loop_min_id_diff_; ++i) {
          if ((query_time - keyframes_[i].timestamp) < loop_min_time_diff_) {
            continue;
          }
          const double d = (keyframes_[i].opt_pose.translation() - query_pose.translation()).norm();
          if (d < best_dist) {
            best_dist = d;
            best_radius_id = i;
          }
        }
        if (best_radius_id >= 0) {
          const Eigen::Isometry3d T_rel =
              keyframes_[best_radius_id].opt_pose.inverse() * query_pose;
          // Farther away than drift can explain: not back at an old place (e.g. still on the way out).
          const double max_drift = 3.0 + revisit_drift_ratio_ * (keyframes_[query_id].cum_dist -
                                                                 keyframes_[best_radius_id].cum_dist);
          // Along a tunnel such a match never passes. In the open the same walls can be seen from farther away.
          if (!axial_feature_en_ || best_dist <= max_drift) {
            candidates.push_back({best_radius_id, T_rel, "RS"});
          }
          if (!only_axial && best_dist <= max_drift) {
            Eigen::Isometry3d T_zero_t = Eigen::Isometry3d::Identity();
            T_zero_t.linear() = T_rel.linear();
            candidates.push_back({best_radius_id, T_zero_t, "RS0"});
          }
        }
      }

      if (query_id < 0 || !query_submap_raw || query_submap_raw->size() < 30) {
        continue;
      }

      // Path B: 3D STD Descriptor Query (outside graph_mtx_)
      std::vector<fast_lio_lc::StdMatch> std_matches;
      if (!only_axial) {
        // Rule out what is farther away than allowed first: comparing descriptors is the expensive part.
        std::vector<char> allowed(static_cast<size_t>(std::max(0, query_id - loop_min_id_diff_ + 1)), 0);
        bool any_allowed = false;
        {
          std::lock_guard<std::mutex> lock(graph_mtx_);
          for (int i = 0; i < static_cast<int>(allowed.size()); ++i) {
            if (query_time - keyframes_[i].timestamp < loop_min_time_diff_) break;
            allowed[i] = (keyframes_[i].opt_pose.translation() - query_pose.translation()).norm() <=
                         stdSearchRadius(keyframes_[query_id].cum_dist - keyframes_[i].cum_dist);
            any_allowed = any_allowed || allowed[i];
          }
        }
        if (any_allowed) {
          // Along a tunnel everything looks alike and hardly any of these passes: the best one is enough.
          std_matches = std_db_.query(*query_submap_raw, query_id - loop_min_id_diff_ + 1, axial_feature_en_ ? 1 : 3,
                                      &allowed);
        }
      }
      {
        std::lock_guard<std::mutex> lock(graph_mtx_);
        for (const auto& m : std_matches) {
          if (m.keyframe_id < 0 || m.keyframe_id > query_id - loop_min_id_diff_) {
            continue;
          }
          if ((query_time - keyframes_[m.keyframe_id].timestamp) < loop_min_time_diff_) {
            continue;
          }
          const double traveled = std::max(
              0.0, keyframes_[query_id].cum_dist - keyframes_[m.keyframe_id].cum_dist);
          const double max_allowed_dist = stdSearchRadius(traveled);
          const double cur_dist =
              (keyframes_[m.keyframe_id].opt_pose.translation() - query_pose.translation()).norm();
          if (cur_dist > max_allowed_dist) {
            ROS_DEBUG("[LoopReject STD-Dist] %d<->%d cur_dist=%.1f > max_allowed=%.1f (traveled=%.1f)",
                      m.keyframe_id, query_id, cur_dist, max_allowed_dist, traveled);
            continue;
          }
          bool duplicate = false;
          for (const auto& existing : candidates) {
            if (std::abs(existing.cand_id - m.keyframe_id) <= submap_half_size_) {
              const auto init_diff =
                  fast_lio_lc::poseDiffNorm(existing.T_cand_query_init, m.T_target_source);
              if (init_diff.first < 2.0 && init_diff.second < 10.0) {
                duplicate = true;
                break;
              }
            }
          }
          if (!duplicate) {
            candidates.push_back({m.keyframe_id, m.T_target_source, "STD"});
          }
        }
      }

      if (candidates.empty()) {
        continue;
      }
      if (candidates.size() > 5) {
        candidates.resize(5);
      }

      // Prepare query submap with covariances once
      auto query_submap_cov = std::make_shared<small_gicp::PointCloud>(*query_submap_raw);
      small_gicp::estimate_covariances_omp(
          *query_submap_cov, gicp_params_.num_neighbors, std::max(1, gicp_params_.num_threads));

      bool loop_accepted = false;
      double accepted_trans_sigma = loop_trans_sigma_;
      fast_lio_lc::LoopConstraint accepted_lc;

      bool any_match = false;
      for (auto& cand : candidates) {
        fast_lio_lc::AlignResult res;
        bool match_ok = false;
        const bool revisit = cand.source == "RS0";
        if (revisit) {
          if (any_match) continue;
          match_ok = matchRevisit(query_id, query_pose, *query_submap_cov, cand.cand_id, res);
        } else {
          small_gicp::PointCloud::Ptr target_submap_cov;
          {
            std::lock_guard<std::mutex> lock(graph_mtx_);
            target_submap_cov = buildSubmapLocked(cand.cand_id, submap_voxel_size_, true);
          }
          if (!target_submap_cov || target_submap_cov->size() < 30) {
            continue;
          }
          auto target_vmap = fast_lio_lc::buildGaussianVoxelMap(
              *target_submap_cov, gicp_params_.voxel_resolution);
          // In a tunnel most places found by descriptors are free to slide and rejected for it: see that with few points.
          if (axial_feature_en_ && cand.source == "STD") {
            const auto rough = fast_lio_lc::alignVGICP(
                *target_vmap, everySixthPoint(*query_submap_cov), cand.T_cand_query_init, gicp_params_);
            if (rough.trans_cond_ratio > 1.3 * gicp_params_.max_trans_cond_ratio) continue;
          }
          res = fast_lio_lc::alignVGICP(
              *target_vmap, *query_submap_cov, cand.T_cand_query_init, gicp_params_);
          match_ok = res.converged && res.inlier_ratio >= loop_min_inlier_ratio_ && res.rmse <= loop_max_rmse_;
        }
        // Almost free to slide: the match may have stopped metres away from the right place, near where it started.
        // Compare with a start on top of the old keyframes, and never trust it alone.
        const bool marginal = !revisit && match_ok && !res.is_degenerate &&
                              res.trans_cond_ratio > 0.5 * gicp_params_.max_trans_cond_ratio;
        if (marginal && cand.source == "RS") {
          int other_id = cand.cand_id;
          fast_lio_lc::AlignResult other;
          if (matchRevisit(query_id, query_pose, *query_submap_cov, other_id, other) &&
              other.inlier_ratio - other.rmse > res.inlier_ratio - res.rmse) {
            cand.cand_id = other_id;
            cand.source = "RS0";
            res = other;
          }
        }
        const bool axial = axial_feature_en_ && match_ok && res.is_degenerate && cand.source == "RS" &&
                           matchAlongTunnel(query_id, query_pose, *query_submap_cov, cand.T_cand_query_init,
                                            cand.cand_id, res);
        const std::string source = axial ? "AXIAL" : cand.source;
        if (!match_ok || (res.is_degenerate && !axial)) {
          ROS_DEBUG("[LoopReject %s] %d<->%d conv=%d inlier=%.2f rmse=%.3f minEig=%.1f cond=%.1f degen=%d",
                    cand.source.c_str(), cand.cand_id, query_id,
                    static_cast<int>(res.converged), res.inlier_ratio, res.rmse,
                    res.min_trans_eig, res.trans_cond_ratio,
                    static_cast<int>(res.is_degenerate));
          continue;
        }

        // Physical drift-bound check (translation & rotation vs traveled distance)
        Eigen::Isometry3d T_cand_opt = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d T_cand_odom = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d T_query_odom = Eigen::Isometry3d::Identity();
        double traveled = 0.0;
        {
          std::lock_guard<std::mutex> lock(graph_mtx_);
          T_cand_opt = keyframes_[cand.cand_id].opt_pose;
          T_cand_odom = keyframes_[cand.cand_id].odom_pose;
          T_query_odom = keyframes_[query_id].odom_pose;
          traveled = std::max(0.0, keyframes_[query_id].cum_dist - keyframes_[cand.cand_id].cum_dist);
        }
        const Eigen::Isometry3d T_rel_cur = T_cand_opt.inverse() * query_pose;
        const auto loop_corr = fast_lio_lc::poseDiffNorm(T_rel_cur, res.T_target_source);
        const double max_allowed_trans =
            std::max(std_min_search_radius_, std_max_drift_ratio_ * traveled);
        const double max_allowed_rot = std::min(
            loop_max_rot_tol_deg_,
            std::max(loop_min_rot_tol_deg_, loop_rot_drift_deg_per_m_ * traveled));

        if (loop_corr.first > max_allowed_trans || loop_corr.second > max_allowed_rot) {
          ROS_DEBUG("[LoopReject DriftBound %s] %d<->%d corr=(%.2fm, %.1fdeg) > max=(%.1fm, %.1fdeg) (traveled=%.1fm)",
                    cand.source.c_str(), cand.cand_id, query_id,
                    loop_corr.first, loop_corr.second, max_allowed_trans, max_allowed_rot, traveled);
          continue;
        }

        any_match = true;

        // 2-Hit Pairwise Consistency (PCM) for STD loops or large corrections
        bool pcm_confirmed = true;
        if (pcm_enable_ &&
            (axial || revisit || marginal || cand.source == "STD" || loop_corr.first >= 2.0 || loop_corr.second >= 5.0)) {
          pcm_confirmed = false;
          for (const auto& p : pending_loops_) {
            if (p.query_id == query_id || p.axial != axial ||
                std::abs(query_id - p.query_id) > pcm_max_kf_gap_ ||
                std::abs(cand.cand_id - p.cand_id) > pcm_max_kf_gap_) {
              continue;
            }
            const Eigen::Isometry3d T_odom_c = p.cand_odom.inverse() * T_cand_odom;
            const Eigen::Isometry3d T_odom_q = p.query_odom.inverse() * T_query_odom;
            const Eigen::Isometry3d T_cycle =
                (p.T_cand_query * T_odom_q).inverse() * (T_odom_c * res.T_target_source);
            const auto cyc_err = fast_lio_lc::poseDiffNorm(T_cycle, Eigen::Isometry3d::Identity());
            if (cyc_err.first <= (axial ? axial_max_cycle_err_ : pcm_max_trans_err_) && cyc_err.second <= pcm_max_rot_err_deg_) {
              pcm_confirmed = true;
              ROS_INFO("[LoopPCM Confirmed %s] %d<->%d matched prior %d<->%d (cyc=%.2fm, %.2fdeg)",
                       source.c_str(), cand.cand_id, query_id,
                       p.cand_id, p.query_id, cyc_err.first, cyc_err.second);
              break;
            }
          }
          if (!pcm_confirmed) {
            PendingLoop pl;
            pl.cand_id = cand.cand_id;
            pl.query_id = query_id;
            pl.axial = axial;
            pl.T_cand_query = res.T_target_source;
            pl.cand_odom = T_cand_odom;
            pl.query_odom = T_query_odom;
            pending_loops_.push_back(pl);
            if (axial && !only_axial) confirm_ids = {query_id - 1, query_id + 1, query_id - 2, query_id + 2};
            while (pending_loops_.size() > 30) {
              pending_loops_.pop_front();
            }
            ROS_INFO("[LoopPending %s] %d<->%d awaiting PCM confirmation (corr=%.2fm, %.1fdeg)",
                     source.c_str(), cand.cand_id, query_id,
                     loop_corr.first, loop_corr.second);
            continue;
          }
          // Prune nearby pending loops once confirmed so we don't trigger stale matches
          for (auto it = pending_loops_.begin(); it != pending_loops_.end();) {
            if (std::abs(query_id - it->query_id) <= pcm_max_kf_gap_ &&
                std::abs(cand.cand_id - it->cand_id) <= pcm_max_kf_gap_) {
              it = pending_loops_.erase(it);
            } else {
              ++it;
            }
          }
        }

        accepted_lc.from_id = cand.cand_id;
        accepted_lc.to_id = query_id;
        accepted_lc.relative_pose = res.T_target_source;
        accepted_lc.inlier_ratio = res.inlier_ratio;
        accepted_lc.rmse = res.rmse;
        accepted_lc.min_trans_eig = res.min_trans_eig;
        accepted_lc.trans_cond_ratio = res.trans_cond_ratio;
        accepted_trans_sigma = axial ? axial_trans_sigma_ : loop_trans_sigma_;
        loop_accepted = true;
        confirm_ids.clear();

        ROS_INFO("[LoopAccepted %s] %d <-> %d | inlier=%.2f rmse=%.3f minEig=%.1f cond=%.1f (%.1f ms)",
                 source.c_str(), cand.cand_id, query_id,
                 res.inlier_ratio, res.rmse, res.min_trans_eig, res.trans_cond_ratio, res.elapsed_ms);
        break;
      }

      if (loop_accepted) {
        const int previous_loop_query = last_loop_query_id_;
        {
          std::lock_guard<std::mutex> lock(graph_mtx_);
          optimizer_.addLoopEdge(
              accepted_lc.from_id, accepted_lc.to_id,
              accepted_lc.relative_pose, accepted_trans_sigma, loop_rot_sigma_);

          if (optimizeGraphLocked()) {
            loops_.push_back(accepted_lc);
            last_loop_query_id_ = query_id;
          }
        }
        if (axial_feature_en_ && wall_edge_step_ > 0) {
          // Before the first loop: from the far end, where the robot turned round and there is no drift yet.
          addWallEdges(std::max(0, previous_loop_query), query_id);
        }
        publishOptimizedPathAndMarkers();
      }
    }
  }

  void mapPublishWorker() {
    ros::Rate rate(std::max(0.05, map_publish_rate_hz_));
    while (ros::ok() && !stopped_.load() && !g_shutdown_requested.load()) {
      rate.sleep();
      if (stopped_.load() || g_shutdown_requested.load()) break;

      publishOptimizedPathAndMarkers();

      if (pub_global_map_.getNumSubscribers() == 0) {
        continue;
      }

      pcl::PointCloud<pcl::PointXYZI>::Ptr global_cloud = buildOptimizedPclMap(export_voxel_size_, false);
      if (global_cloud && !global_cloud->empty()) {
        sensor_msgs::PointCloud2 msg;
        pcl::toROSMsg(*global_cloud, msg);
        msg.header.stamp = ros::Time::now();
        msg.header.frame_id = map_frame_;
        pub_global_map_.publish(msg);
      }
    }
  }

  void publishOptimizedPathAndMarkers() {
    nav_msgs::Path path_msg;
    path_msg.header.stamp = ros::Time::now();
    path_msg.header.frame_id = map_frame_;

    visualization_msgs::MarkerArray marker_arr;
    visualization_msgs::Marker lines;
    lines.header = path_msg.header;
    lines.ns = "loop_closures";
    lines.id = 0;
    lines.type = visualization_msgs::Marker::LINE_LIST;
    lines.action = visualization_msgs::Marker::ADD;
    lines.scale.x = 0.15;
    lines.color.r = 0.1f;
    lines.color.g = 0.9f;
    lines.color.b = 0.2f;
    lines.color.a = 0.9f;
    lines.pose.orientation.w = 1.0;

    {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      path_msg.poses.reserve(keyframes_.size());
      for (const auto& kf : keyframes_) {
        geometry_msgs::PoseStamped ps;
        ps.header.stamp = ros::Time().fromSec(kf.timestamp);
        ps.header.frame_id = map_frame_;
        ps.pose = fast_lio_lc::isometryToPose(kf.opt_pose);
        path_msg.poses.push_back(ps);
      }
      for (const auto& lc : loops_) {
        if (lc.from_id >= 0 && lc.from_id < static_cast<int>(keyframes_.size()) &&
            lc.to_id >= 0 && lc.to_id < static_cast<int>(keyframes_.size())) {
          geometry_msgs::Point p1, p2;
          p1.x = keyframes_[lc.from_id].opt_pose.translation().x();
          p1.y = keyframes_[lc.from_id].opt_pose.translation().y();
          p1.z = keyframes_[lc.from_id].opt_pose.translation().z();
          p2.x = keyframes_[lc.to_id].opt_pose.translation().x();
          p2.y = keyframes_[lc.to_id].opt_pose.translation().y();
          p2.z = keyframes_[lc.to_id].opt_pose.translation().z();
          lines.points.push_back(p1);
          lines.points.push_back(p2);
        }
      }
    }

    if (!path_msg.poses.empty()) {
      pub_optimized_path_.publish(path_msg);
    }
    if (!lines.points.empty()) {
      marker_arr.markers.push_back(lines);
      pub_loop_markers_.publish(marker_arr);
    }
  }

  pcl::PointCloud<pcl::PointXYZI>::Ptr buildOptimizedPclMap(
      double voxel_res,
      bool use_raw_disk_scans) const {
    std::vector<fast_lio_lc::Keyframe> kfs_copy;
    {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      kfs_copy = keyframes_;
    }

    pcl::PointCloud<pcl::PointXYZI>::Ptr merged(new pcl::PointCloud<pcl::PointXYZI>());
    for (const auto& kf : kfs_copy) {
      if (use_raw_disk_scans && !kf.raw_pcd_path.empty()) {
        pcl::PointCloud<pcl::PointXYZI> raw;
        if (pcl::io::loadPCDFile<pcl::PointXYZI>(kf.raw_pcd_path, raw) == 0 && !raw.empty()) {
          const Eigen::Matrix4f T = kf.opt_pose.matrix().cast<float>();
          for (const auto& pt : raw.points) {
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
            const double d2 = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
            if (d2 < gicp_params_.min_range * gicp_params_.min_range ||
                d2 > gicp_params_.max_range * gicp_params_.max_range) continue;
            pcl::PointXYZI q = pt;
            const Eigen::Vector4f p_w = T * Eigen::Vector4f(pt.x, pt.y, pt.z, 1.0f);
            q.x = p_w.x();
            q.y = p_w.y();
            q.z = p_w.z();
            merged->push_back(q);
          }
          continue;
        }
      }

      if (kf.cloud_body) {
        auto cloud_w = fast_lio_lc::smallGicpToPcl(*kf.cloud_body, kf.opt_pose);
        *merged += *cloud_w;
      }
    }

    if (voxel_res > 1e-4 && !merged->empty()) {
      pcl::PointCloud<pcl::PointXYZI>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZI>());
      pcl::VoxelGrid<pcl::PointXYZI> vg;
      vg.setLeafSize(static_cast<float>(voxel_res),
                     static_cast<float>(voxel_res),
                     static_cast<float>(voxel_res));
      vg.setInputCloud(merged);
      vg.filter(*filtered);
      return filtered;
    }
    return merged;
  }

  bool save2DOccupancyGrid(const std::string& dir) const {
    std::vector<fast_lio_lc::Keyframe> kfs_copy;
    {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      kfs_copy = keyframes_;
    }
    if (kfs_copy.empty()) return false;

    double min_x = 1e9, min_y = 1e9, max_x = -1e9, max_y = -1e9;
    struct GridPt {
      double x, y;
      bool occupied;
    };
    std::vector<GridPt> pts;

    for (const auto& kf : kfs_copy) {
      if (!kf.cloud_body) continue;
      const double kf_z = kf.opt_pose.translation().z();
      for (size_t i = 0; i < kf.cloud_body->size(); ++i) {
        const Eigen::Vector4d pw = kf.opt_pose * kf.cloud_body->point(i);
        const double dz = pw.z() - kf_z;
        const bool is_occ = (dz >= grid_z_min_ && dz <= grid_z_max_);
        const bool is_floor = (dz >= grid_floor_min_ && dz < grid_z_min_);
        if (!is_occ && !is_floor) continue;
        pts.push_back({pw.x(), pw.y(), is_occ});
        min_x = std::min(min_x, pw.x());
        min_y = std::min(min_y, pw.y());
        max_x = std::max(max_x, pw.x());
        max_y = std::max(max_y, pw.y());
      }
    }

    if (pts.empty()) return false;

    const double pad = 1.0;
    min_x -= pad;
    min_y -= pad;
    max_x += pad;
    max_y += pad;

    const int width = std::max(1, static_cast<int>(std::ceil((max_x - min_x) / grid_resolution_)));
    const int height = std::max(1, static_cast<int>(std::ceil((max_y - min_y) / grid_resolution_)));
    if (width > 12000 || height > 12000) {
      ROS_WARN("[fastlio_loop_closure] 2D grid too large (%dx%d), skipping PGM export.", width, height);
      return false;
    }

    // -1 = unknown (205), 0 = free (254), 100 = occupied (0)
    std::vector<int8_t> grid(static_cast<size_t>(width) * height, -1);
    for (const auto& p : pts) {
      const int gx = static_cast<int>(std::floor((p.x - min_x) / grid_resolution_));
      const int gy = static_cast<int>(std::floor((p.y - min_y) / grid_resolution_));
      if (gx < 0 || gx >= width || gy < 0 || gy >= height) continue;
      // PGM stores top-to-bottom (row 0 is max_y)
      const int row = height - 1 - gy;
      const size_t idx = static_cast<size_t>(row) * width + gx;
      if (p.occupied) {
        grid[idx] = 100;
      } else if (grid[idx] != 100) {
        grid[idx] = 0;
      }
    }

    std::ofstream pgm(dir + "/map_2d.pgm", std::ios::binary);
    if (!pgm.is_open()) return false;
    pgm << "P5\n" << width << " " << height << "\n255\n";
    for (int8_t cell : grid) {
      const unsigned char val = (cell == 100) ? 0 : (cell == 0 ? 254 : 205);
      pgm.put(static_cast<char>(val));
    }
    pgm.close();

    std::ofstream yaml(dir + "/map_2d.yaml");
    if (!yaml.is_open()) return false;
    yaml << "image: map_2d.pgm\n"
         << "resolution: " << grid_resolution_ << "\n"
         << "origin: [" << min_x << ", " << min_y << ", 0.0]\n"
         << "negate: 0\n"
         << "occupied_thresh: 0.65\n"
         << "free_thresh: 0.196\n";
    return true;
  }

  bool saveAllOutputs(std::string& message) {
    if (!ensureDirectory(map_save_dir_)) {
      message = "Failed to create directory: " + map_save_dir_;
      return false;
    }

    std::vector<fast_lio_lc::Keyframe> kfs_copy;
    {
      std::lock_guard<std::mutex> lock(graph_mtx_);
      if (keyframes_.empty()) {
        message = "No keyframes recorded yet.";
        return false;
      }
      if (gravity_factor_window_ > 0.0) {
        updateGravityFactorsLocked(true);
        if (optimizer_.numGravityFactors() > 0) {
          const Eigen::Vector3d before = keyframes_.back().opt_pose.translation();
          const bool ok = optimizeGraphLocked();
          ROS_INFO("[fastlio_loop_closure] Gravity constraints on %zu of %zu keyframes %s, last keyframe moved %.2f m.",
                   optimizer_.numGravityFactors(), keyframes_.size(), ok ? "applied" : "FAILED",
                   (keyframes_.back().opt_pose.translation() - before).norm());
        } else {
          ROS_WARN("[fastlio_loop_closure] gravity_factor_window is set, but no /fast_lio/measured_up was received.");
        }
      }
      kfs_copy = keyframes_;
    }

    // 1. Save global_map.pcd
    auto global_map = buildOptimizedPclMap(export_voxel_size_, save_raw_scans_);
    if (!global_map || global_map->empty()) {
      message = "Global map is empty.";
      return false;
    }
    const std::string pcd_path = map_save_dir_ + "/global_map.pcd";
    if (pcl::io::savePCDFileBinary(pcd_path, *global_map) != 0) {
      message = "Failed to write " + pcd_path;
      return false;
    }

    // 2. Save keyframes.txt
    {
      std::ofstream ofs(map_save_dir_ + "/keyframes.txt");
      ofs << "# id timestamp tx ty tz qx qy qz qw\n" << std::fixed << std::setprecision(6);
      for (const auto& kf : kfs_copy) {
        const auto p = fast_lio_lc::isometryToPose(kf.opt_pose);
        ofs << kf.id << " " << kf.timestamp << " "
            << p.position.x << " " << p.position.y << " " << p.position.z << " "
            << p.orientation.x << " " << p.orientation.y << " "
            << p.orientation.z << " " << p.orientation.w << "\n";
      }
    }

    // 3. Save STD descriptor database
    const std::string desc_path = map_save_dir_ + "/descriptors.bin";
    std_db_.save(desc_path);

    // 4. Save 2D occupancy grid
    save2DOccupancyGrid(map_save_dir_);

    std::ostringstream oss;
    oss << "Saved " << global_map->size() << " pts, "
        << kfs_copy.size() << " keyframes, "
        << std_db_.size() << " submap descriptors to " << map_save_dir_;
    message = oss.str();
    return true;
  }

  bool saveMapService(std_srvs::Trigger::Request& /*req*/, std_srvs::Trigger::Response& res) {
    std::string msg;
    res.success = saveAllOutputs(msg);
    res.message = msg;
    ROS_INFO("[fastlio_loop_closure] /fast_lio/save_map: %s", msg.c_str());
    return true;
  }

  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  ros::Subscriber sub_odom_;
  ros::Subscriber sub_cloud_;
  ros::Subscriber sub_imu_;
  ros::Subscriber sub_up_;
  ros::Subscriber sub_grav_;
  ros::Publisher pub_corrected_odom_;
  ros::Publisher pub_optimized_path_;
  ros::Publisher pub_global_map_;
  ros::Publisher pub_loop_markers_;
  ros::ServiceServer srv_save_map_;
  tf::TransformBroadcaster tf_broadcaster_;

  // Parameters
  std::string odom_topic_;
  std::string cloud_topic_;
  std::string imu_topic_;
  bool gravity_align_en_ = true;
  std::string map_frame_;
  std::string odom_frame_;
  std::string base_frame_;
  std::string map_save_dir_;

  double keyframe_dist_thresh_ = 0.8;
  double keyframe_angle_thresh_deg_ = 15.0;
  double keyframe_voxel_size_ = 0.25;
  bool save_raw_scans_ = true;
  bool save_on_exit_ = true;
  double revisit_max_range_ = 10.0;     // m along the old path
  double revisit_drift_ratio_ = 0.015;  // expected drift per metre travelled
  double export_voxel_size_ = 0.15;

  int submap_half_size_ = 4;
  int submap_stride_ = 3;
  double submap_voxel_size_ = 0.3;

  double loop_detect_rate_hz_ = 1.0;
  double loop_search_radius_ = 15.0;
  int loop_min_id_diff_ = 25;
  double loop_min_time_diff_ = 20.0;
  int loop_cooldown_kfs_ = 5;
  double loop_min_inlier_ratio_ = 0.60;
  double loop_max_rmse_ = 0.25;
  double std_max_drift_ratio_ = 0.18;
  double std_min_search_radius_ = 15.0;
  double loop_min_rot_tol_deg_ = 15.0;
  double loop_rot_drift_deg_per_m_ = 0.25;
  double loop_max_rot_tol_deg_ = 60.0;
  bool pcm_enable_ = true;
  int pcm_max_kf_gap_ = 25;
  double pcm_max_trans_err_ = 1.2;
  double pcm_max_rot_err_deg_ = 6.0;

  struct PendingLoop {
    bool axial = false;
    int cand_id = -1;
    int query_id = -1;
    Eigen::Isometry3d T_cand_query = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d cand_odom = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d query_odom = Eigen::Isometry3d::Identity();
  };
  std::deque<PendingLoop> pending_loops_;

  double odom_trans_sigma_ = 0.05;
  double odom_rot_sigma_ = 0.02;
  double loop_trans_sigma_ = 0.12;
  double loop_rot_sigma_ = 0.04;
  double pgo_cauchy_scale_ = 1.0;
  int pgo_max_iterations_ = 50;

  double map_publish_rate_hz_ = 0.25;
  double grid_resolution_ = 0.1;
  double grid_z_min_ = 0.15;
  double grid_z_max_ = 1.80;
  double grid_floor_min_ = -0.35;

  fast_lio_lc::GicpParams gicp_params_;
  fast_lio_lc::StdParams std_params_;

  // Sync buffers
  std::mutex sync_mtx_;
  std::deque<nav_msgs::Odometry::ConstPtr> odom_buf_;
  std::deque<sensor_msgs::PointCloud2::ConstPtr> cloud_buf_;

  // TF state
  std::mutex tf_mtx_;
  Eigen::Isometry3d T_map_odom_ = Eigen::Isometry3d::Identity();

  // Gravity alignment state
  std::mutex imu_mtx_;
  Eigen::Vector3d acc_sum_ = Eigen::Vector3d::Zero();
  int acc_count_ = 0;
  std::atomic<bool> gravity_initialized_{false};
  std::string gravity_source_ = "fastlio";
  std::string gravity_topic_ = "/fast_lio/gravity";
  double gravity_update_thresh_deg_ = 0.02;
  double gravity_factor_window_ = 0.0;
  bool axial_feature_en_ = false;
  double axial_trans_sigma_ = 0.2;
  double axial_max_correction_ = 20.0;  // m, with the keyframes before and after the nearest one
  int wall_edge_step_ = 5;  // keyframes, 0: off
  double axial_neighbor_step_ = 4.0;  // m
  double axial_max_cycle_err_ = 0.75;
  fast_lio_lc::AxialAlignParams axial_params_;
  std::map<double, Eigen::Vector3d> measured_up_;   // /fast_lio/measured_up by stamp
  std::map<double, Eigen::Matrix3d> odom_rot_;      // odometry rotation of the same scans
  size_t next_gravity_factor_kf_ = 0;
  double gravity_accum_corr_deg_ = 0.0;
  double gravity_last_report_deg_ = 0.0;
  bool has_grav_ = false;
  Eigen::Vector3d latest_grav_ = Eigen::Vector3d::Zero();
  bool gravity_provisional_ = false;
  Eigen::Matrix3d R_level_applied_ = Eigen::Matrix3d::Identity();

  // Graph & descriptors
  mutable std::mutex graph_mtx_;
  std::vector<fast_lio_lc::Keyframe> keyframes_;
  std::vector<fast_lio_lc::LoopConstraint> loops_;
  fast_lio_lc::PoseGraphOptimizer optimizer_;
  fast_lio_lc::StdDatabase std_db_;

  int last_std_kf_id_ = -1;
  int next_submap_id_ = 0;
  int last_query_checked_id_ = -1;
  int last_loop_query_id_ = -1000;

  std::atomic<bool> stopped_{false};
  std::thread worker_thread_;
  std::thread map_pub_thread_;
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "fastlio_loop_closure");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");

  std::signal(SIGINT, sigintHandler);

  LoopClosureNode node(nh, pnh);
  ros::AsyncSpinner spinner(2);
  spinner.start();

  ros::Rate rate(50);
  while (ros::ok() && !g_shutdown_requested.load()) {
    rate.sleep();
  }
  node.stop();
  ros::shutdown();
  return 0;
}
