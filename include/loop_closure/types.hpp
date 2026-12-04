#pragma once

#include <cmath>
#include <string>
#include <utility>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <geometry_msgs/Pose.h>
#include <nav_msgs/Odometry.h>
#include <tf/transform_datatypes.h>

#include <small_gicp/points/point_cloud.hpp>

namespace fast_lio_lc {

inline Eigen::Isometry3d poseToIsometry(const geometry_msgs::Pose& p) {
  Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
  T.translation() = Eigen::Vector3d(p.position.x, p.position.y, p.position.z);
  Eigen::Quaterniond q(p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z);
  if (q.norm() > 1e-9) {
    q.normalize();
  } else {
    q = Eigen::Quaterniond::Identity();
  }
  T.linear() = q.toRotationMatrix();
  return T;
}

inline geometry_msgs::Pose isometryToPose(const Eigen::Isometry3d& T) {
  geometry_msgs::Pose p;
  p.position.x = T.translation().x();
  p.position.y = T.translation().y();
  p.position.z = T.translation().z();
  Eigen::Quaterniond q(T.linear());
  q.normalize();
  p.orientation.x = q.x();
  p.orientation.y = q.y();
  p.orientation.z = q.z();
  p.orientation.w = q.w();
  return p;
}

inline Eigen::Isometry3d odomToIsometry(const nav_msgs::Odometry& msg) {
  return poseToIsometry(msg.pose.pose);
}

inline nav_msgs::Odometry isometryToOdom(
    const Eigen::Isometry3d& T,
    const ros::Time& stamp,
    const std::string& frame_id,
    const std::string& child_frame_id) {
  nav_msgs::Odometry msg;
  msg.header.stamp = stamp;
  msg.header.frame_id = frame_id;
  msg.child_frame_id = child_frame_id;
  msg.pose.pose = isometryToPose(T);
  return msg;
}

inline tf::Transform isometryToTF(const Eigen::Isometry3d& T) {
  tf::Transform tr;
  tr.setOrigin(tf::Vector3(T.translation().x(), T.translation().y(), T.translation().z()));
  Eigen::Quaterniond q(T.linear());
  q.normalize();
  tr.setRotation(tf::Quaternion(q.x(), q.y(), q.z(), q.w()));
  return tr;
}

inline Eigen::Isometry3d poseLerpSlerp(
    const Eigen::Isometry3d& a,
    const Eigen::Isometry3d& b,
    double alpha) {
  const double t = std::max(0.0, std::min(1.0, alpha));
  Eigen::Isometry3d out = Eigen::Isometry3d::Identity();
  out.translation() = (1.0 - t) * a.translation() + t * b.translation();
  Eigen::Quaterniond qa(a.linear());
  Eigen::Quaterniond qb(b.linear());
  qa.normalize();
  qb.normalize();
  out.linear() = qa.slerp(t, qb).toRotationMatrix();
  return out;
}

inline std::pair<double, double> poseDiffNorm(
    const Eigen::Isometry3d& a,
    const Eigen::Isometry3d& b) {
  const Eigen::Isometry3d dT = a.inverse() * b;
  const double trans_m = dT.translation().norm();
  const Eigen::AngleAxisd aa(dT.linear());
  const double rot_deg = std::abs(aa.angle()) * 180.0 / M_PI;
  return {trans_m, rot_deg};
}

struct Keyframe {
  int id = -1;
  double timestamp = 0.0;
  double cum_dist = 0.0;
  Eigen::Isometry3d odom_pose = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d opt_pose = Eigen::Isometry3d::Identity();
  small_gicp::PointCloud::Ptr cloud_body;
  std::string raw_pcd_path;
};

struct LoopConstraint {
  int from_id = -1;
  int to_id = -1;
  Eigen::Isometry3d relative_pose = Eigen::Isometry3d::Identity();
  double inlier_ratio = 0.0;
  double rmse = 0.0;
  double min_trans_eig = 0.0;
  double trans_cond_ratio = 0.0;
};

}  // namespace fast_lio_lc
