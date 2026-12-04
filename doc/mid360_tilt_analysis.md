# M3DGR 数据集 Livox Mid-360 安装倾角分析与水平对齐方案

## 一、 核心结论

通过三个独立信息源交叉验证，确认 **M3DGR 数据集采集平台上的 Livox Mid-360 激光雷达存在约 `27° ~ 29°` 的前倾（向下俯仰）安装角**，并非水平安装：

| 验证来源 | 俯仰角 (Pitch) | 横滚角 (Roll) | 说明 |
| :--- | :---: | :---: | :--- |
| `Corridor02_mid360.bag` 静止期内置 IMU 重力向量 | **`-28.03°`** | `-0.81°` | 前 3s（601 帧）平均加速度 `[-0.468744, -0.014092, +0.880523] g` |
| `Dynamic01_mid360.bag` 静止期内置 IMU 重力向量 | **`26.18°`**（总倾角） | — | 前 80 帧 IMU 平均重力与 `+Z` 夹角 |
| M3DGR 官方 `calibration.md` 链式外参计算 | **`-29.62°`** | — | 由 `camera_imu -> mid360` 与 `wheel -> camera_imu` 串联得到 `R_mid360_wheel` |
| `GTCorridor02.txt` / `laserMapping.cpp` `R_imu_base` | **`-27.25°`** | — | 由 `R_imu_base` 第 3 列 `[-0.457869, 0.000421, 0.889019]` 计算 |

---

## 二、 详细验证证据

### 1. 数据集内置 IMU 静止重力观测

对 `/home/lisi/Downloads/data-set/Corridor02_mid360.bag` 前 3 秒 `/livox/mid360/imu` 话题（601 条消息）取线性加速度均值：

```text
mean_acc = [-0.46874444, -0.01409236, 0.88052328] g   (norm = 0.9976)
unit_g   = [-0.46986377, -0.01412601, 0.88262591]
atan2(ax, az) = -28.03 deg,   roll = -0.81 deg
```

静止状态下加速度计测量的是重力反作用力 `+g`（即真实世界“竖直向上”方向）。`-0.47` 的 X 分量说明 Mid-360 坐标系相对地面向前下方俯仰了约 `28°`（从而使竖直向上的重力向量在雷达自身 `-X` 和 `+Z` 轴上产生投影）。

另外在 `Dynamic01_mid360.bag` 上实测前 80 帧静止 IMU 重力与 `UnitZ` 夹角为 `26.18°`（约 `2°` 差异可能来自地面轻微坡度或车体姿态微小变化）。

### 2. M3DGR 官方标定文档外参推算

根据 M3DGR 仓库 `calibration.md`（约定 `p_target = R * p_source + T`）：

1. **`camera_imu -> mid360`**（第 1.5 节）：
   ```text
   R = [ 0.0981574,  0.514299,  0.851975;
        -0.995106,   0.0409386, 0.0899349;
         0.0113748, -0.856633,  0.515801 ]
   T = [ 0.046263, -0.00420981, -0.460019 ]
   ```
2. **`wheel -> camera_imu`**（第 1.8 节 `body_T_wheel`）：
   ```text
   R = [ 0.04287356, -0.99907000,  0.00458263;
         0.02354888, -0.00357503, -0.99971629;
         0.99880294,  0.04296932,  0.02337371 ]
   T = [ 1.00002780,  0.04775696,  0.20902388 ]
   ```
3. **串联得到 `R_mid360_wheel = R_mid360_camera_imu * R_camera_imu_wheel`**：
   ```text
   R_mid360_wheel =
   [[ 0.867275, -0.063296, -0.493789],
    [ 0.048128,  0.997899, -0.043385],
    [ 0.495498,  0.013862,  0.868498]]
   t_mid360_wheel = [ 0.324962, -0.980349, -0.344920 ]
   ```
   其中底盘竖直轴 `Z_wheel` 在 Mid-360 坐标系下的投影为 `[-0.493789, -0.043385, 0.868498]`，对应俯仰角 `atan2(-0.493789, 0.868498) = -29.62°`。

4. **`mid360 -> mid360_imu`**（第 1.6 节）：旋转为单位阵 `Identity`，平移 `[-0.011, -0.02329, 0.04412]`，因此内置 IMU 与 Mid-360 雷达光心具有完全一致的前倾角。

### 3. `GTCorridor02.txt` 与前端外参核对

[src/laserMapping.cpp](file:///home/lisi/Documents/work/FAST_LIO/src/laserMapping.cpp#L399-L403) 中使用的 `R_imu_base`（来自 `/home/lisi/Downloads/data-set/GTCorridor02.txt`）：

```text
R_imu_base =
[[ 0.88885751, -0.01697245, -0.45786927],
 [ 0.01930804,  0.99981349,  0.00042112],
 [ 0.45777672, -0.00921487,  0.88901944]]
t_imu_base = [ 0.18465674, -0.00167589, -0.08814141 ]
```

其第 3 列 `[-0.45786927, 0.00042112, 0.88901944]` 对应倾角 `atan2(-0.45786927, 0.88901944) = -27.25°`，与 IMU 重力测量值 `-28.03°` 一致。

---

## 三、 对建图、2D 栅格图及里程计融合的影响

1. **原始 `camera_init` 坐标系高度剧烈“爬坡”**
   FAST-LIO2 默认将 `camera_init` 对齐到第 1 帧 IMU 自身坐标系（而非严格重力水平系）。当机器人沿平直走廊水平前进 `60 m` 时，由于初始坐标系前倾约 `28°`，轨迹在 `camera_init` 下会沿 `Z` 轴产生约 `60 * sin(28°) ≈ 28.2 m` 的虚假抬升。
   * 在 `Corridor02_mid360.bag` 实测中，原始前端 `/Odometry` 的 `Z` 轴范围为 **`[-1.914, +28.482] m`**，正是此倾角导致。

2. **2D 导航栅格图（`map_2d.pgm`）切面歪斜**
   若直接在倾斜的 `camera_init` 系下按固定 `Z` 高度区间投影点云生成 2D 占据栅格地图，切出的将是与地面成 `28°` 夹角的斜平面，导致远端墙体和地面被切出或漏掉。

3. **轮式里程计 `/odom` 速度融合必须使用外参旋转**
   `/odom` 的线速度在水平底盘系（`base`）下主要沿 `X_base`；若不经过 `R_imu_base`（约 `27.25°~28°`）旋转而直接注入 IMU 系，速度方向会相对雷达光束方向偏差近 `28°`，直接破坏长走廊退化段的纵向速度约束。

---

## 四、 本仓库已落地的自动水平对齐方案

为了既适配 M3DGR 等倾斜安装平台，又无需为不同实车平台手动硬编码外参旋转，我们在闭环后端节点 [src/loop_closure_node.cpp](file:///home/lisi/Documents/work/FAST_LIO/src/loop_closure_node.cpp) 中加入了 **IMU 自动重力水平对齐**（参数 `gravity_align_en`，在 [loop_closure_indoor.yaml](file:///home/lisi/Documents/work/FAST_LIO/config/loop_closure_indoor.yaml) 与 [loop_closure_outdoor.yaml](file:///home/lisi/Documents/work/FAST_LIO/config/loop_closure_outdoor.yaml) 中默认开启）：

1. 在创建第 `0` 个关键帧前，缓存开机阶段前最多 100 帧 `/livox/mid360/imu` 加速度均值 `u_g`。
2. 通过 `Eigen::Quaterniond::FromTwoVectors(u_g, Eigen::Vector3d::UnitZ())` 计算将重力反作用方向旋正到世界 `+Z` 轴的旋转矩阵 `R_level`。
3. 将 `T_map_odom_` 初始化为 `R_level`（由于位姿图固定第 `0` 号节点，整个 `map` 坐标系、`global_map.pcd`、`descriptors.bin` 与 `map_2d.pgm` 均自动保持严格水平）。

### 实测对比（`Corridor02_mid360.bag` 1.0× 原速）

| 状态 | `Z` 轴范围 | 起终点 3D 闭环间距 | 2D 栅格图质量 |
| :--- | :---: | :---: | :--- |
| 对齐前（原始前端 `/Odometry`） | `[-1.914, +28.482] m` | `5.907 m`（1.0×）/ `7.945 m`（无回环基线） | 倾斜切面 |
| **开启 `gravity_align_en` + 闭环 PGO** | **`[-0.433, +0.103] m`** | **`0.231 m`**（`dxy=0.231m, dz=0.001m`） | `1354×860` (`0.08m/px`) 墙体门洞清晰水平 |

---

## 五、 实车部署注意事项

* **开机静止采样**：确保建图启动时机器人保持静止约 `0.5 ~ 1.0 s`（采集到至少 10 帧有效 IMU 数据，实测通常采样 78~91 帧），以便准确估计初始重力方向。
* **不同雷达安装角度通用性**：无论是 `0°` 水平安装还是如 M3DGR 的 `~28°` 倾斜安装，只要开启 `gravity_align_en: true` 都会自动将 `map` 系对齐至水平；定位节点 `fastlio_localization` 会通过全局重定位/VGICP 配准自动学习出 `map -> camera_init` 之间的倾斜旋转，无需重复配置倾角参数。
* **若使用 `/odom` 融合**：[src/laserMapping.cpp](file:///home/lisi/Documents/work/FAST_LIO/src/laserMapping.cpp#L399-L403) 中的 `R_imu_base` 与 `t_imu_base` 当前硬编码为 M3DGR 平台参数；迁移到自家实车底盘时，需将此处外参替换为实车底盘中心到 Mid-360 IMU 的实际外参（或在实车关闭 `odom_fusion_en`）。
