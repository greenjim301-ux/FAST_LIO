# M20 Pro Long-Tunnel Mapping Validation (Mid-360 + `/dog/imu` + `/odom`)

Date: 2026-12-13  
Dataset: `calib_flat_20261212_174552.bag` (837 s, ~930 m round-trip in a ~465 m geometrically degenerate tunnel with gentle S-bend and arch profile).

## 1. Sensor Calibration (`/dog/imu` replacing `/livox/imu`)

- **Gyro bias stability**: `/dog/imu` static gyro bias `[-0.00120, +0.00021, +0.00036] rad/s` drifted `< 2e-5 rad/s` over 14 min (~40× cleaner than Mid-360 built-in IMU).
- **Time offset**: `/dog/imu` lags `/livox/imu` by **10.0 ms** (`time_offset_lidar_to_imu: 0.010`).
- **LiDAR-to-IMU extrinsic (`T_{I_dog <- L}`)**:
  - RPY = `(+0.637°, +30.085°, -0.318°)`, gravity residual `<= 0.085°` across static/walking regimes.
  - `extrinsic_T = [0.301, 0.005, 0.201]` m.
- **Base-to-IMU extrinsic (`T_{I_dog <- Body}`)**:
  - Inverse of `deep_odom` calibration (`imu_to_body_rpy = [+0.0080, -0.0258, 0.0]`, `p_I_in_B = [+0.0632, -0.0268, -0.0435]` m).

## 2. Root Causes & Code Fixes

1. **Degenerate-tunnel wheel velocity update (`src/laserMapping.cpp`)**:
   - Body-frame velocity measurement `h(x) = R^T v` with anisotropic noise (`vel_sigma_xy=0.05 m/s`, `vel_sigma_z=0.25 m/s`), masked Kalman gain (strictly zero on `rot/extrinsics/bg/ba/grav`), and Joseph-form covariance update.
   - Pre-ICP (`pos+vel`) + post-ICP (`vel`-only) update, plus `grav` anchoring and `|ba| <= 0.15 m/s^2`, `|bg - bg_init| <= 0.005 rad/s` clamping.
2. **Eliminating `-28~-31 m` vertical banana bend (`src/laserMapping.cpp`)**:
   - Applying gravity attitude observation *before* ICP caused high-weight LiDAR ICP to fight it and drive `bg_y` to `±0.17 rad/s`.
   - Switching to a gentle **post-ICP** roll/pitch complementary alignment (`align_attitude_to_gravity`, `gravity_align_alpha=0.04`, strictly orthogonal to gravity so yaw is untouched) + `b_gyr_cov=1e-8` eliminated the vertical bend (`Z: -31.3 m -> [-0.09, +2.32] m`) and kept outbound/return overlap within `<= 0.28 m` laterally across all 464 m.
3. **Large-drift tunnel portal loop closure (`src/loop_closure_node.cpp`, `config/loop_closure_tunnel.yaml`)**:
   - Fixed RS/STD deduplication so a drift-shifted RS candidate no longer discards STD's global 6-DoF match when initial poses differ (`>= 2.0 m` or `>= 10 deg`).
   - Added zero-translation RS candidate (`RS0`, `(R_rel, t=0)`) when `best_dist >= 2.0 m`, protected by 3D Hessian degeneracy gating and 2-Hit PCM.
   - Kept full `2*submap_half_size + 1` window at trajectory boundaries (`kf=0` / end) so portal submaps capture both inside and outside tunnel geometry.
   - Set `odom_rot_sigma=0.001`, `odom_trans_sigma=0.15` so PGO absorbs longitudinal scale drift without bowing the corridor into double walls.

## 3. 4× Replay Progression Summary

| Run | IMU | End-Start `(dX, dY, dZ)` (m) | `Z` Range (m) | Outbound vs Return `dY / dZ` | Loops |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `odom_fusion=false` | `/livox/imu` | Diverged (36 km) | — | — | 0 |
| Original `odom_fusion` | `/livox/imu` | `(-332.8, -12.3, -10.6)` | `[-112.1, +1.0]` | Diverged at turnaround | 0 |
| `v3` (fixed odom + grav anchor) | `/livox/imu` | `(-24.12, -0.63, +0.44)` | `[-31.31, +0.73]` | `0.09~0.55 / <=0.09` | 0 |
| `dogimu` (no gravity align) | `/dog/imu` | `(-30.52, -0.15, +0.54)` | `[-28.76, +0.81]` | S-bend `1.2 m` | 0 |
| `dogimu_grav2` (post-ICP grav + lock `bg`) | `/dog/imu` | `(+18.12, -0.17, -0.51)` | `[-0.51, +1.96]` | `<=0.23 / <=0.04` | 0 |
| **`dogimu_closed` (+ `RS0` + PGO weights)** | **`/dog/imu`** | **`(-0.253, -0.068, -0.004)`** | **`[-0.09, +2.32]`** | **`<=0.28 / <=0.23`** | **4** (`1<->886` PCM `0.01 m / 0.02°`, `inlier=0.99`, `rmse=0.298 m`) |
