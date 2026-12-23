#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

#include <geometry_msgs/PoseWithCovarianceStamped.h>
#include <geometry_msgs/Vector3Stamped.h>
#include <nav_msgs/Odometry.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_srvs/Trigger.h>
#include <tf/transform_broadcaster.h>

#include "loop_closure/gicp_helper.hpp"
#include "loop_closure/std_descriptor.hpp"
#include "loop_closure/types.hpp"

namespace {
std::atomic<bool> g_loc_shutdown(false);

void locSigintHandler(int /*sig*/) {
  g_loc_shutdown.store(true);
}
}  // namespace

class LocalizationNode {
 public:
  explicit LocalizationNode(ros::NodeHandle& nh, ros::NodeHandle& pnh)
      : nh_(nh), pnh_(pnh) {
    loadParameters();

    if (!loadPriorMap()) {
      ROS_FATAL("[fastlio_localization] Failed to load prior map from %s", map_dir_.c_str());
      ros::shutdown();
      return;
    }

    sub_odom_ = nh_.subscribe(odom_topic_, 200, &LocalizationNode::odomCallback, this);
    sub_cloud_ = nh_.subscribe(cloud_topic_, 50, &LocalizationNode::cloudCallback, this);
    sub_init_pose_ = nh_.subscribe("/initialpose", 10, &LocalizationNode::initialPoseCallback, this);
    if (init_gravity_level_) {
      sub_grav_ = nh_.subscribe(gravity_topic_, 20, &LocalizationNode::gravityCallback, this);
    }

    pub_localized_odom_ = nh_.advertise<nav_msgs::Odometry>("/fast_lio/localized_odom", 50);
    pub_prior_map_ = nh_.advertise<sensor_msgs::PointCloud2>("/fast_lio/prior_map", 1, true);
    pub_aligned_scan_ = nh_.advertise<sensor_msgs::PointCloud2>("/fast_lio/aligned_scan", 5);

    srv_relocalize_ = nh_.advertiseService("/fast_lio/relocalize", &LocalizationNode::relocalizeService, this);

    if (prior_map_pcl_ && !prior_map_pcl_->empty()) {
      sensor_msgs::PointCloud2 msg;
      pcl::toROSMsg(*prior_map_pcl_, msg);
      msg.header.stamp = ros::Time::now();
      msg.header.frame_id = map_frame_;
      pub_prior_map_.publish(msg);
    }

    tf_timer_ = nh_.createTimer(ros::Duration(0.05), &LocalizationNode::tfFallbackTimer, this);
    align_thread_ = std::thread(&LocalizationNode::alignWorker, this);

    ROS_INFO("[fastlio_localization] Ready at %.1f Hz. map_dir=%s, vox=%zu, std_submaps=%zu",
             align_rate_hz_, map_dir_.c_str(),
             prior_voxelmap_ ? prior_voxelmap_->size() : 0, std_db_.size());
  }

  ~LocalizationNode() {
    stop();
  }

  void stop() {
    if (stopped_.exchange(true)) {
      return;
    }
    if (align_thread_.joinable()) {
      align_thread_.join();
    }
  }

 private:
  struct SyncedScan {
    double timestamp = 0.0;
    Eigen::Isometry3d T_odom_base = Eigen::Isometry3d::Identity();
    small_gicp::PointCloud::Ptr cloud_body;
  };

  void loadParameters() {
    pnh_.param<std::string>("odom_topic", odom_topic_, "/Odometry");
    pnh_.param<std::string>("cloud_topic", cloud_topic_, "/cloud_registered_body");
    pnh_.param<std::string>("map_frame", map_frame_, "map");
    pnh_.param<std::string>("odom_frame", odom_frame_, "camera_init");
    pnh_.param<std::string>("base_frame", base_frame_, "body");
    pnh_.param<std::string>("map_dir", map_dir_, "/tmp/fastlio_map");

    pnh_.param<double>("align_rate_hz", align_rate_hz_, 5.0);
    pnh_.param<int>("window_frames", window_frames_, 2);
    pnh_.param<int>("reloc_window_frames", reloc_window_frames_, 6);
    pnh_.param<double>("map_voxel_size", map_voxel_size_, 0.25);
    pnh_.param<double>("scan_voxel_size", scan_voxel_size_, 0.35);
    pnh_.param<double>("min_range", gicp_params_.min_range, 0.5);
    pnh_.param<double>("max_align_range", gicp_params_.max_range, 45.0);

    pnh_.param<double>("vgicp_voxel_resolution", gicp_params_.voxel_resolution, 0.5);
    pnh_.param<double>("vgicp_max_corr_dist", gicp_params_.max_correspondence_distance, 1.5);
    pnh_.param<double>("vgicp_cauchy_scale", gicp_params_.cauchy_scale, 0.5);
    pnh_.param<int>("vgicp_max_iterations", gicp_params_.max_iterations, 8);
    pnh_.param<int>("num_threads", gicp_params_.num_threads, 3);
    pnh_.param<bool>("estimate_source_cov", gicp_params_.estimate_source_cov, true);
    pnh_.param<double>("min_trans_eig_thresh", gicp_params_.min_trans_eig_thresh, 30.0);
    pnh_.param<double>("max_trans_cond_ratio", gicp_params_.max_trans_cond_ratio, 60.0);

    pnh_.param<double>("loc_min_inlier_ratio", loc_min_inlier_ratio_, 0.55);
    pnh_.param<double>("loc_max_rmse", loc_max_rmse_, 0.30);
    pnh_.param<double>("max_jump_trans", max_jump_trans_, 1.2);
    pnh_.param<double>("max_jump_rot_deg", max_jump_rot_deg_, 15.0);
    pnh_.param<double>("smooth_alpha", smooth_alpha_, 0.4);
    pnh_.param<double>("degen_dir_gain", degen_dir_gain_, 1.0);

    pnh_.param<bool>("use_init_pose", use_init_pose_, false);
    // Manual initial poses (/initialpose, init_*) usually carry roll=pitch=0, but the
    // body (IMU) frame may be mounted tilted. When enabled, roll/pitch are replaced by
    // the ESIKF gravity estimate; x/y/z and heading are kept from the given pose.
    pnh_.param<bool>("init_gravity_level", init_gravity_level_, true);
    pnh_.param<std::string>("gravity_topic", gravity_topic_, "/fast_lio/gravity");
    double init_x = 0.0, init_y = 0.0, init_z = 0.0;
    double init_roll = 0.0, init_pitch = 0.0, init_yaw = 0.0;
    pnh_.param<double>("init_x", init_x, 0.0);
    pnh_.param<double>("init_y", init_y, 0.0);
    pnh_.param<double>("init_z", init_z, 0.0);
    pnh_.param<double>("init_roll", init_roll, 0.0);
    pnh_.param<double>("init_pitch", init_pitch, 0.0);
    pnh_.param<double>("init_yaw", init_yaw, 0.0);

    const Eigen::AngleAxisd r_x(init_roll, Eigen::Vector3d::UnitX());
    const Eigen::AngleAxisd r_y(init_pitch, Eigen::Vector3d::UnitY());
    const Eigen::AngleAxisd r_z(init_yaw, Eigen::Vector3d::UnitZ());
    pending_init_pose_.linear() = (r_z * r_y * r_x).toRotationMatrix();
    pending_init_pose_.translation() = Eigen::Vector3d(init_x, init_y, init_z);

    pnh_.param<bool>("auto_relocalize", auto_relocalize_, true);
    pnh_.param<int>("reloc_fail_count", reloc_fail_count_, 15);
    pnh_.param<double>("trust_after", trust_after_, 10.0);
    pnh_.param<double>("reloc_interval", reloc_interval_, 0.2);
    pnh_.param<double>("reloc_still_interval", reloc_still_interval_, 2.0);
    pnh_.param<double>("reloc_min_inlier_ratio", reloc_min_inlier_ratio_, 0.55);
    pnh_.param<double>("reloc_max_rmse", reloc_max_rmse_, 0.35);

    if (use_init_pose_) {
      has_pending_init_pose_ = true;
      needs_relocalize_.store(false);
    } else if (auto_relocalize_) {
      needs_relocalize_.store(true);
    } else {
      initialized_.store(true);
      needs_relocalize_.store(false);
    }
  }

  bool loadPriorMap() {
    const std::string pcd_path = map_dir_ + "/global_map.pcd";
    pcl::PointCloud<pcl::PointXYZI>::Ptr raw_map(new pcl::PointCloud<pcl::PointXYZI>());
    if (pcl::io::loadPCDFile<pcl::PointXYZI>(pcd_path, *raw_map) != 0 || raw_map->empty()) {
      ROS_ERROR("[fastlio_localization] Failed to read %s", pcd_path.c_str());
      return false;
    }

    auto small_map = fast_lio_lc::pclToSmallGicp(
        *raw_map,
        0.0,
        1e6,
        map_voxel_size_,
        gicp_params_.num_threads,
        true,
        gicp_params_.num_neighbors);
    if (!small_map || small_map->empty()) {
      return false;
    }

    prior_voxelmap_ = fast_lio_lc::buildGaussianVoxelMap(*small_map, gicp_params_.voxel_resolution);
    prior_map_pcl_ = fast_lio_lc::smallGicpToPcl(*small_map);

    const std::string desc_path = map_dir_ + "/descriptors.bin";
    if (std_db_.load(desc_path)) {
      ROS_INFO("[fastlio_localization] Loaded STD descriptor DB (%zu submaps)", std_db_.size());
    } else {
      ROS_WARN("[fastlio_localization] No descriptors.bin at %s; auto-relocalize will fall back to init pose if needed.",
               desc_path.c_str());
      if (needs_relocalize_.load() && !has_pending_init_pose_) {
        needs_relocalize_.store(false);
        initialized_.store(true);
      }
    }
    return true;
  }

  void odomCallback(const nav_msgs::Odometry::ConstPtr& msg) {
    const Eigen::Isometry3d T_odom_base = fast_lio_lc::odomToIsometry(*msg);
    Eigen::Isometry3d T_map_odom_snap;

    {
      std::lock_guard<std::mutex> lock(state_mtx_);
      latest_odom_ = T_odom_base;
      has_odom_ = true;
      if (has_pending_init_pose_ && (!init_gravity_level_ || has_grav_)) {
        T_map_odom_ = levelInitPoseLocked(pending_init_pose_, T_odom_base) * T_odom_base.inverse();
        has_pending_init_pose_ = false;
        initialized_.store(true);
        force_accept_once_.store(true);
        ROS_INFO("[fastlio_localization] Applied initial pose estimate.");
      }
      T_map_odom_snap = T_map_odom_;
      last_tf_stamp_ = msg->header.stamp;
    }

    tf_broadcaster_.sendTransform(tf::StampedTransform(
        fast_lio_lc::isometryToTF(T_map_odom_snap), msg->header.stamp, map_frame_, odom_frame_));

    const Eigen::Isometry3d T_map_base = T_map_odom_snap * T_odom_base;
    nav_msgs::Odometry loc_odom = fast_lio_lc::isometryToOdom(
        T_map_base, msg->header.stamp, map_frame_, base_frame_);
    loc_odom.twist = msg->twist;
    pub_localized_odom_.publish(loc_odom);

    {
      std::lock_guard<std::mutex> lock(sync_mtx_);
      odom_buf_.push_back(msg);
      while (odom_buf_.size() > 100) {
        odom_buf_.pop_front();
      }
      tryMatchPairsLocked();
    }
  }

  void tfFallbackTimer(const ros::TimerEvent& /*ev*/) {
    Eigen::Isometry3d T_map_odom_snap;
    ros::Time stamp;
    {
      std::lock_guard<std::mutex> lock(state_mtx_);
      if (has_odom_) {
        return;  // odomCallback already broadcasts at sensor rate
      }
      T_map_odom_snap = T_map_odom_;
      stamp = ros::Time::now();
    }
    tf_broadcaster_.sendTransform(tf::StampedTransform(
        fast_lio_lc::isometryToTF(T_map_odom_snap), stamp, map_frame_, odom_frame_));
  }

  void cloudCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
    std::lock_guard<std::mutex> lock(sync_mtx_);
    cloud_buf_.push_back(msg);
    while (cloud_buf_.size() > 30) {
      cloud_buf_.pop_front();
    }
    tryMatchPairsLocked();
  }

  void initialPoseCallback(const geometry_msgs::PoseWithCovarianceStamped::ConstPtr& msg) {
    const Eigen::Isometry3d T_map_base = fast_lio_lc::poseToIsometry(msg->pose.pose);
    std::lock_guard<std::mutex> lock(state_mtx_);
    if (has_odom_ && (!init_gravity_level_ || has_grav_)) {
      T_map_odom_ = levelInitPoseLocked(T_map_base, latest_odom_) * latest_odom_.inverse();
      initialized_.store(true);
      needs_relocalize_.store(false);
      force_accept_once_.store(true);
      consecutive_failures_ = 0;
    } else {
      pending_init_pose_ = T_map_base;
      has_pending_init_pose_ = true;
      needs_relocalize_.store(false);
    }
    ROS_INFO("[fastlio_localization] Received /initialpose (%.2f, %.2f, %.2f)",
             T_map_base.translation().x(), T_map_base.translation().y(), T_map_base.translation().z());
  }

  void gravityCallback(const geometry_msgs::Vector3Stamped::ConstPtr& msg) {
    const Eigen::Vector3d g(msg->vector.x, msg->vector.y, msg->vector.z);
    if (!g.allFinite() || g.norm() < 1e-3) {
      return;
    }
    std::lock_guard<std::mutex> lock(state_mtx_);
    latest_grav_ = g;
    has_grav_ = true;
  }

  // Replace roll/pitch of a user-given map->body pose with the gravity-derived tilt
  // of the current body frame. Keeps translation and heading (yaw of body x-axis).
  // Requires state_mtx_.
  Eigen::Isometry3d levelInitPoseLocked(
      const Eigen::Isometry3d& T_map_base_user,
      const Eigen::Isometry3d& T_odom_base) const {
    if (!init_gravity_level_ || !has_grav_) {
      return T_map_base_user;
    }
    // Up direction in body frame (grav points down in camera_init).
    const Eigen::Vector3d up_b = T_odom_base.linear().transpose() * (-latest_grav_).normalized();
    // body -> level frame, heading still arbitrary.
    const Eigen::Matrix3d R_lvl =
        Eigen::Quaterniond::FromTwoVectors(up_b, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const Eigen::Vector3d x_lvl = R_lvl.col(0);
    const Eigen::Vector3d x_user = T_map_base_user.linear().col(0);
    if (std::hypot(x_lvl.x(), x_lvl.y()) < 0.2 || std::hypot(x_user.x(), x_user.y()) < 0.2) {
      ROS_WARN("[fastlio_localization] Body x-axis near vertical, initial pose not gravity-leveled.");
      return T_map_base_user;
    }
    const double yaw_user = std::atan2(x_user.y(), x_user.x());
    const double yaw_cur = std::atan2(x_lvl.y(), x_lvl.x());
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = Eigen::AngleAxisd(yaw_user - yaw_cur, Eigen::Vector3d::UnitZ()).toRotationMatrix() * R_lvl;
    T.translation() = T_map_base_user.translation();
    const double tilt_deg =
        std::acos(std::max(-1.0, std::min(1.0, up_b.dot(Eigen::Vector3d::UnitZ())))) * 180.0 / M_PI;
    ROS_INFO("[fastlio_localization] Initial pose gravity-leveled: body tilt=%.2f deg, yaw=%.1f deg.",
             tilt_deg, yaw_user * 180.0 / M_PI);
    return T;
  }

  bool relocalizeService(std_srvs::Trigger::Request& /*req*/, std_srvs::Trigger::Response& res) {
    if (std_db_.size() == 0) {
      res.success = false;
      res.message = "No STD descriptor database loaded.";
      return true;
    }
    needs_relocalize_.store(true);
    res.success = true;
    res.message = "Global relocalization triggered.";
    ROS_INFO("[fastlio_localization] Manual global relocalization triggered.");
    return true;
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

      pcl::PointCloud<pcl::PointXYZI>::Ptr pcl_cloud(new pcl::PointCloud<pcl::PointXYZI>());
      pcl::fromROSMsg(*cloud_c, *pcl_cloud);
      if (pcl_cloud->empty()) {
        continue;
      }

      auto small_cloud = fast_lio_lc::pclToSmallGicp(
          *pcl_cloud,
          gicp_params_.min_range,
          gicp_params_.max_range,
          scan_voxel_size_,
          gicp_params_.num_threads,
          false,
          gicp_params_.num_neighbors);
      if (!small_cloud || small_cloud->size() < 20) {
        continue;
      }

      SyncedScan scan;
      scan.timestamp = t_c;
      scan.T_odom_base = fast_lio_lc::odomToIsometry(*best_odom);
      scan.cloud_body = small_cloud;

      synced_scans_.push_back(std::move(scan));
      const size_t max_keep = static_cast<size_t>(std::max(12, reloc_window_frames_ + 4));
      while (synced_scans_.size() > max_keep) {
        synced_scans_.pop_front();
      }
    }
  }

  bool tryAutoRelocalize(const std::vector<SyncedScan>& scans) {
    if (std_db_.size() == 0 || static_cast<int>(scans.size()) < std::min(3, reloc_window_frames_)) {
      return false;
    }

    const int n_use = std::min<int>(static_cast<int>(scans.size()), reloc_window_frames_);
    const SyncedScan& latest = scans.back();
    std::vector<std::pair<Eigen::Isometry3d, small_gicp::PointCloud::Ptr>> frames;
    frames.reserve(static_cast<size_t>(n_use));
    for (int i = static_cast<int>(scans.size()) - n_use; i < static_cast<int>(scans.size()); ++i) {
      frames.emplace_back(scans[i].T_odom_base, scans[i].cloud_body);
    }

    auto reloc_cloud = fast_lio_lc::mergeCloudsToFrame(
        frames,
        latest.T_odom_base,
        scan_voxel_size_,
        gicp_params_.num_threads,
        gicp_params_.estimate_source_cov,
        gicp_params_.num_neighbors);
    if (!reloc_cloud || reloc_cloud->size() < 40) {
      return false;
    }

    const auto matches = std_db_.query(*reloc_cloud, std::numeric_limits<int>::max(), 3);
    if (matches.empty()) {
      ROS_INFO_THROTTLE(2.0, "[fastlio_localization] Auto-relocalize: waiting for STD descriptor match...");
      return false;
    }

    fast_lio_lc::GicpParams reloc_params = gicp_params_;
    reloc_params.max_iterations = 25;
    reloc_params.max_correspondence_distance = std::max(2.0, gicp_params_.max_correspondence_distance);

    fast_lio_lc::AlignResult best_res;
    bool found = false;
    for (const auto& m : matches) {
      const auto* submap = std_db_.getSubmap(m.submap_id);
      if (!submap) continue;
      const Eigen::Isometry3d T_init_map_scan = submap->pose * m.T_target_source;
      const auto res = fast_lio_lc::alignVGICP(
          *prior_voxelmap_, *reloc_cloud, T_init_map_scan, reloc_params);
      if (!res.converged ||
          res.inlier_ratio < reloc_min_inlier_ratio_ ||
          res.rmse > reloc_max_rmse_ ||
          res.is_degenerate) {
        continue;
      }
      if (!found || res.inlier_ratio > best_res.inlier_ratio) {
        best_res = res;
        found = true;
      }
    }

    if (!found) {
      ROS_INFO_THROTTLE(2.0, "[fastlio_localization] Auto-relocalize: candidates failed VGICP verification.");
      return false;
    }

    const Eigen::Isometry3d T_map_odom_new = best_res.T_target_source * latest.T_odom_base.inverse();
    {
      std::lock_guard<std::mutex> lock(state_mtx_);
      T_map_odom_ = T_map_odom_new;
    }
    initialized_.store(true);
    needs_relocalize_.store(false);
    consecutive_failures_ = 0;

    ROS_INFO("[fastlio_localization] Auto-relocalized! inlier=%.2f rmse=%.3f pos=(%.2f, %.2f, %.2f)",
             best_res.inlier_ratio, best_res.rmse,
             best_res.T_target_source.translation().x(),
             best_res.T_target_source.translation().y(),
             best_res.T_target_source.translation().z());
    return true;
  }

  void alignWorker() {
    ros::Rate rate(std::max(0.5, align_rate_hz_));
    double last_processed_stamp = -1.0;
    double last_reloc_time = -1.0;
    Eigen::Isometry3d last_reloc_pose = Eigen::Isometry3d::Identity();

    while (ros::ok() && !stopped_.load() && !g_loc_shutdown.load()) {
      rate.sleep();
      if (stopped_.load() || g_loc_shutdown.load()) break;

      std::vector<SyncedScan> scans_snapshot;
      {
        std::lock_guard<std::mutex> lock(sync_mtx_);
        if (synced_scans_.empty()) continue;
        scans_snapshot.assign(synced_scans_.begin(), synced_scans_.end());
      }

      if (needs_relocalize_.load()) {
        good_since_ = -1.0;
        tracking_trusted_ = false;
        // The same view gives the same candidates: retry at once only at the start, then once the robot
        // has moved (at most every reloc_interval_) or, standing still, every reloc_still_interval_.
        const Eigen::Isometry3d& T_now = scans_snapshot.back().T_odom_base;
        const double now = ros::WallTime::now().toSec();
        if (last_reloc_time >= 0.0) {
          const auto moved = fast_lio_lc::poseDiffNorm(last_reloc_pose, T_now);
          const bool same_view = moved.first < 0.5 && moved.second < 10.0;
          if (now - last_reloc_time < (same_view ? reloc_still_interval_ : reloc_interval_)) {
            continue;
          }
        }
        if (static_cast<int>(scans_snapshot.size()) >= reloc_window_frames_) {
          last_reloc_time = now;
          last_reloc_pose = T_now;
        }
        tryAutoRelocalize(scans_snapshot);
        continue;
      }
      last_reloc_time = -1.0;

      if (!initialized_.load()) {
        continue;
      }

      const SyncedScan& latest = scans_snapshot.back();
      if (latest.timestamp <= last_processed_stamp + 1e-6) {
        continue;
      }
      last_processed_stamp = latest.timestamp;

      const int n_win = std::min<int>(static_cast<int>(scans_snapshot.size()), std::max(1, window_frames_));
      std::vector<std::pair<Eigen::Isometry3d, small_gicp::PointCloud::Ptr>> frames;
      frames.reserve(static_cast<size_t>(n_win));
      for (int i = static_cast<int>(scans_snapshot.size()) - n_win; i < static_cast<int>(scans_snapshot.size()); ++i) {
        frames.emplace_back(scans_snapshot[i].T_odom_base, scans_snapshot[i].cloud_body);
      }

      auto window_cloud = fast_lio_lc::mergeCloudsToFrame(
          frames,
          latest.T_odom_base,
          scan_voxel_size_,
          gicp_params_.num_threads,
          gicp_params_.estimate_source_cov,
          gicp_params_.num_neighbors);
      if (!window_cloud || window_cloud->size() < 30) {
        continue;
      }

      Eigen::Isometry3d T_map_odom_snap;
      {
        std::lock_guard<std::mutex> lock(state_mtx_);
        T_map_odom_snap = T_map_odom_;
      }

      const Eigen::Isometry3d T_init_map_scan = T_map_odom_snap * latest.T_odom_base;
      auto res = fast_lio_lc::alignVGICP(
          *prior_voxelmap_, *window_cloud, T_init_map_scan, gicp_params_);

      const bool force_once = force_accept_once_.exchange(false);
      if (force_once) {  // a new initial pose has to earn trust again
        good_since_ = -1.0;
        tracking_trusted_ = false;
      }
      if (res.is_degenerate && !force_once) {
        // Along a tunnel or corridor a good match says less about the position on that axis. That is not
        // being lost; degen_dir_gain < 1 relies more on the odometry along it.
        const Eigen::Matrix3d dirs = res.T_target_source.linear() * res.trans_dirs;
        const Eigen::Vector3d d = res.T_target_source.translation() - T_init_map_scan.translation();
        Eigen::Vector3d kept = Eigen::Vector3d::Zero();
        for (int i = 0; i < 3; ++i) {
          kept += (res.weak_dir[i] ? degen_dir_gain_ : 1.0) * dirs.col(i).dot(d) * dirs.col(i);
        }
        res.T_target_source.translation() = T_init_map_scan.translation() + kept;
      }
      const auto jump = fast_lio_lc::poseDiffNorm(T_init_map_scan, res.T_target_source);
      const bool jump_ok = force_once || (jump.first <= max_jump_trans_ && jump.second <= max_jump_rot_deg_);

      // Thinly mapped surroundings push the RMSE a little over its limit while the pose is still right.
      // Only trusted after tracking well for a while: just after a wrong relocalization the match looks
      // the same (many inliers, tiny correction) and the RMSE limit is what exposes it.
      const bool thin_map_ok = tracking_trusted_ && res.rmse <= 1.3 * loc_max_rmse_ &&
                               res.inlier_ratio >= 0.9 && jump.first <= 0.2 && jump.second <= 2.0;

      if (!res.converged ||
          res.inlier_ratio < loc_min_inlier_ratio_ ||
          (res.rmse > loc_max_rmse_ && !thin_map_ok) ||
          !jump_ok) {
        ++consecutive_failures_;
        good_since_ = -1.0;
        ROS_WARN_THROTTLE(
            1.0,
            "[fastlio_localization] Align skipped (fail=%d): inlier=%.2f rmse=%.3f degen=%d jump=(%.2fm, %.1fdeg) (%.1f ms)",
            consecutive_failures_, res.inlier_ratio, res.rmse, static_cast<int>(res.is_degenerate),
            jump.first, jump.second, res.elapsed_ms);

        if (auto_relocalize_ && std_db_.size() > 0 && consecutive_failures_ >= reloc_fail_count_) {
          ROS_WARN("[fastlio_localization] Localization lost (%d consecutive fails), triggering relocalization.",
                   consecutive_failures_);
          needs_relocalize_.store(true);
        }
        continue;
      }

      consecutive_failures_ = 0;
      if (good_since_ < 0.0) {
        good_since_ = latest.timestamp;
      }
      if (latest.timestamp - good_since_ >= trust_after_) {
        tracking_trusted_ = true;
      }

      // Exact timestamp alignment: use latest.T_odom_base from t0, NOT current odom
      const Eigen::Isometry3d T_map_odom_meas = res.T_target_source * latest.T_odom_base.inverse();
      const double alpha = force_once ? 1.0 : smooth_alpha_;

      Eigen::Isometry3d T_map_odom_updated;
      {
        std::lock_guard<std::mutex> lock(state_mtx_);
        T_map_odom_ = fast_lio_lc::poseLerpSlerp(T_map_odom_, T_map_odom_meas, alpha);
        T_map_odom_updated = T_map_odom_;
      }

      ROS_DEBUG_THROTTLE(
          1.0,
          "[fastlio_localization] Align OK: inlier=%.2f rmse=%.3f minEig=%.1f cond=%.1f time=%.1f ms",
          res.inlier_ratio, res.rmse, res.min_trans_eig, res.trans_cond_ratio, res.elapsed_ms);

      if (pub_aligned_scan_.getNumSubscribers() > 0) {
        const Eigen::Isometry3d T_map_scan = T_map_odom_updated * latest.T_odom_base;
        auto aligned_pcl = fast_lio_lc::smallGicpToPcl(*window_cloud, T_map_scan);
        sensor_msgs::PointCloud2 msg;
        pcl::toROSMsg(*aligned_pcl, msg);
        msg.header.stamp = ros::Time().fromSec(latest.timestamp);
        msg.header.frame_id = map_frame_;
        pub_aligned_scan_.publish(msg);
      }
    }
  }

  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  ros::Subscriber sub_odom_;
  ros::Subscriber sub_cloud_;
  ros::Subscriber sub_init_pose_;
  ros::Subscriber sub_grav_;
  ros::Publisher pub_localized_odom_;
  ros::Publisher pub_prior_map_;
  ros::Publisher pub_aligned_scan_;
  ros::ServiceServer srv_relocalize_;
  ros::Timer tf_timer_;
  tf::TransformBroadcaster tf_broadcaster_;

  // Parameters
  std::string odom_topic_;
  std::string cloud_topic_;
  std::string map_frame_;
  std::string odom_frame_;
  std::string base_frame_;
  std::string map_dir_;

  double align_rate_hz_ = 5.0;
  int window_frames_ = 2;
  int reloc_window_frames_ = 6;
  double map_voxel_size_ = 0.25;
  double scan_voxel_size_ = 0.35;

  double loc_min_inlier_ratio_ = 0.55;
  double loc_max_rmse_ = 0.30;
  double max_jump_trans_ = 1.2;
  double max_jump_rot_deg_ = 15.0;
  double smooth_alpha_ = 0.4;
  double degen_dir_gain_ = 1.0;  // share of the correction kept along weakly constrained directions (0..1)

  bool use_init_pose_ = false;
  bool init_gravity_level_ = true;
  std::string gravity_topic_ = "/fast_lio/gravity";
  bool auto_relocalize_ = true;
  int reloc_fail_count_ = 15;
  double trust_after_ = 10.0;          // s of good tracking before a slightly high RMSE is tolerated
  double reloc_interval_ = 0.2;        // s between attempts while moving
  double reloc_still_interval_ = 2.0;  // s between attempts while standing still
  double reloc_min_inlier_ratio_ = 0.55;
  double reloc_max_rmse_ = 0.35;

  fast_lio_lc::GicpParams gicp_params_;
  fast_lio_lc::StdDatabase std_db_;

  small_gicp::GaussianVoxelMap::Ptr prior_voxelmap_;
  pcl::PointCloud<pcl::PointXYZI>::Ptr prior_map_pcl_;

  // Sync
  std::mutex sync_mtx_;
  std::deque<nav_msgs::Odometry::ConstPtr> odom_buf_;
  std::deque<sensor_msgs::PointCloud2::ConstPtr> cloud_buf_;
  std::deque<SyncedScan> synced_scans_;

  // State
  std::mutex state_mtx_;
  Eigen::Isometry3d T_map_odom_ = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d latest_odom_ = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d pending_init_pose_ = Eigen::Isometry3d::Identity();
  bool has_odom_ = false;
  bool has_pending_init_pose_ = false;
  bool has_grav_ = false;
  Eigen::Vector3d latest_grav_ = Eigen::Vector3d::Zero();
  ros::Time last_tf_stamp_;

  std::atomic<bool> initialized_{false};
  std::atomic<bool> needs_relocalize_{true};
  std::atomic<bool> force_accept_once_{false};
  int consecutive_failures_ = 0;
  double good_since_ = -1.0;       // stamp of the first match of the current run of good ones
  bool tracking_trusted_ = false;  // tracked well for trust_after_ since the last (re)localization

  std::atomic<bool> stopped_{false};
  std::thread align_thread_;
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "fastlio_localization");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");

  std::signal(SIGINT, locSigintHandler);

  LocalizationNode node(nh, pnh);
  ros::AsyncSpinner spinner(2);
  spinner.start();

  ros::Rate rate(50);
  while (ros::ok() && !g_loc_shutdown.load()) {
    rate.sleep();
  }
  node.stop();
  ros::shutdown();
  return 0;
}
