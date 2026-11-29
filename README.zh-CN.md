# ROBOCON 2027 足式机器人仿真器

[English](README.md) · **简体中文**

ROBOCON 2027 场地的物理级数字孪生：学习型运动策略驱动的四足机器人、两条关节驱动的真空吸盘机械臂、
用于箱体感知的深度相机，以及 GLIM 激光-惯性 3D 定位。物理在 MuJoCo 中计算，画面由浏览器里的
MuJoCo WASM + Three.js 渲染。

![仪表盘](docs/media/dashboard.png)

Python 进程以 50 Hz 负责物理、策略推理、感知与规划；浏览器每个控制步只接收约 0.5 kB 的位姿包，
并用同一份编译模型做正向运动学，因此 3D 画面与仿真严格同步，且不需要传输视频流。

---

## 一览

| 项目 | 参数 |
| --- | --- |
| 控制频率 | 50 Hz（物理 500 Hz，implicit-fast 积分器） |
| 运动策略 | S-Dog SuperMimic 盲速度策略，ONNX，47 维观测 × 5 帧历史 |
| 机械臂 | 2 × 4 自由度（偏航 / 肩 / 肘 / 腕），位置执行器，真空吸盘 |
| 感知 | D435i 风格深度相机，160 × 90 射线，87° × 58°，10 Hz，量程 3 m |
| 定位 | GLIM CPU（GICP 里程计、子图、位姿图回环），16 线 / 10 Hz 激光 + 500 Hz IMU |
| 物资 | 8 个 200 mm / 0.3 kg 箱体，最多同时携带 2 个，支持叠放 |
| 场地 | 21 m × 6 m 任务赛场地 + 障碍赛场地 |
| 运行环境 | 纯 CPU——不需要 CUDA、NVIDIA 驱动或 ROS |

## 功能演示

### 任务赛——自主物资搬运

8 个箱体散布在存放区。决策树选择类别、规划无碰撞取箱路径、对准机身、把吸盘下放到箱顶，
再搬运到对应归位区；同类别两箱可以叠放。整场按规则书计分。

![存放区](docs/media/storage.png)

### 双吸盘机械臂——真实关节、真实接触

每条臂都是固定在 `base_link` 上的四关节链，腕关节保持 `wrist = -(yaw + shoulder + elbow)`，
使吸盘面始终朝下。吸附时激活 MuJoCo 刚性 `weld`，其相对位姿在吸盘接触箱体的瞬间实测得到，
因此箱体在**位置和姿态**上都跟随吸盘，同时保留与机身、腿部、其他箱体、围墙和地面的全部碰撞。

![双吸盘搬运](docs/media/arm-carry.gif)

### 深度相机——控制链路不读真值

机身前部的 D435i 风格相机投射 160 × 90 条射线，用命中点拟合箱顶中心，颜色等效于实例分割。
任务层用 `PerceptionWorld.position()` 完成站位、接近和叠放，而不是 `data.xpos`。
同一帧数据会以 RGB-D / 深度面板加检测框的形式送到仪表盘。

![深度相机](docs/media/depth.png)

### GLIM 激光-惯性 3D 定位

16 线、10 Hz 的旋转激光模型与 500 Hz IMU 通过二进制 IPC 送入独立的原生 GLIM 进程。
导航只使用 GLIM 位姿；保护逻辑拒绝越界位姿和超出机器人单周期位移的跳变，
位姿过期时停车而不是盲目前进。

### 实时仪表盘

决策树、物资清单与得分、GLIM 健康度、激光地图、深度相机、速度指令与任务日志全部实时刷新。
旧的二维测距-惯性估计只保留为诊断量。

![任务过程](docs/media/mission.gif)

### 两个独立前端

任务赛与障碍赛是**两个独立的仿真器**：各自的场景、策略、页面和端口，不共享世界、不共享状态。

| | 任务赛 | 障碍赛 |
| --- | --- | --- |
| 入口 | `python -m sim.app`（`./run_sim.sh`） | `python -m sim.obstacle_app`（`./run_obstacle.sh`） |
| 页面 | <http://127.0.0.1:8731/> | <http://127.0.0.1:8732/> |
| 场景 | 场地 + 机器人 + 双吸盘臂 + 8 箱 | 场地 + 机器人（无臂、无箱） |
| 策略 | 平地检查点 | 粗糙地形检查点 |
| 控制 | 决策树、取放状态机 | 参考轨迹跟踪 |

障碍赛跟踪**人工给定的参考轨迹**（`sim/routes/*.json`），用激光 + 深度点云构建 2.5D 高程图，
并据此在跨不过去的台阶前减速或停车。分层与共用/区分模块见
[`sim/docs/obstacle.md`](sim/docs/obstacle.md)。

![障碍赛](docs/media/obstacle.png)

任务赛页面仍保留手动驾驶（WASD + QE）用于自由探索。

## 快速开始

```bash
git clone git@github.com:Lain-Ego0/ROBOCON-Legged-Map.git
cd ROBOCON-Legged-Map

# 只跑仿真（不构建 GLIM），最快看到场地
./scripts/setup_env.sh --python-only
./run_sim.sh --port 8731 --no-open
```

浏览器打开 <http://127.0.0.1:8731/>。在界面的场地态势里编辑并确认物资布置，然后点“启动自主任务”。

完整 3D 定位链需要同时构建 CPU 版 GLIM——自主任务实际运行在这个模式下：

```bash
./scripts/setup_env.sh          # 创建环境、构建 GLIM 并做自检
./run_sim.sh --port 8731 --no-open
```

障碍赛是第二个独立仿真器与页面：

```bash
./run_obstacle.sh --port 8732 --no-open   # http://127.0.0.1:8732/
```

它使用 `sim/assets/sdog_supermimic_rough.onnx`（粗糙地形检查点）和
`sim/routes/obstacle_default.json`（参考轨迹，可用
`./scripts/with_project_env.sh python scripts/make_route.py` 重新生成）。

## 环境安装

### 依赖要求

- Linux x86-64（开发环境为 Ubuntu 24.04），`glibc >= 2.28`
- `PATH` 中可用的 [Miniforge / Miniconda](https://conda-forge.org/download/)
- `git`、`cmake`、C++17 编译器、`ldd`
- 支持 WebGL2 的浏览器
- 不需要 GPU，也不需要 CUDA Toolkit

### 一键安装

`scripts/setup_env.sh` 会在 `build/robocon-env` 创建**唯一**的 Conda 环境
（Python 3.12、CPU 版 PyTorch、MuJoCo 3.17、构建工具链），然后把 CPU 版 GLIM 链构建到 `build/`：

```bash
./scripts/setup_env.sh                # 完整：Python + CPU GLIM + 校验
./scripts/setup_env.sh --python-only  # 只装 Python，跳过 GLIM
```

脚本可重复执行，已有环境会被复用。

### 完整安装会构建什么

| 路径（均被 git 忽略） | 内容 |
| --- | --- |
| `build/robocon-env/` | 所有命令共用的唯一 Conda 环境 |
| `build/glim-upstream/` | 固定提交的 GLIM 源码（`1a197c9`） |
| `build/glim-conda-source/` | 应用了本仓库 API 补丁的 GLIM 源码 |
| `build/glim-conda-deps/` | CPU 版 `gtsam_points` 安装 |
| `build/glim-conda-runtime/` | `mujoco_glim_bridge` 可执行文件与动态库 |

环境版本固定在 [`slam3d/native-environment.yml`](slam3d/native-environment.yml)；
构建细节与排错见 [`sim/docs/reproduction.md`](sim/docs/reproduction.md) 和
[`slam3d/README.md`](slam3d/README.md)。

### 安装校验

```bash
./scripts/with_project_env.sh python scripts/check_sim.py   # 场景 + 机械臂 + 抓取检查
./slam3d/validate_glim.sh                                   # GLIM 运行库依赖检查
```

`check_sim.py` 会编译场景、驱动两条臂完成真实取箱，并断言吸盘贴顶、连杆不刮箱、
刚性吸附行为和收臂高度。

### 浏览器资源

`sim/web/vendor/`（Three.js + MuJoCo WASM）不在仓库中。正常工作区已经带有这些文件；
全新 clone 后运行：

```bash
./scripts/vendor_web_assets.sh
```

脚本会拉取与 Python MuJoCo wheel 完全匹配的 npm 版本。

### 无浏览器运行

```bash
./scripts/with_project_env.sh python -m sim.app --port 8731 --no-open
```

所有入口都必须经过 `scripts/with_project_env.sh`（`run_sim.sh` 已经帮你做了）。
它会剥离继承来的 virtualenv、激活 `build/robocon-env` 并校验 `sys.prefix`，
避免误用残留的 `.venv` 解释器。

## 命令脚本

| 命令 | 作用 |
| --- | --- |
| `./run_sim.sh [--port 8731] [--no-open]` | 启动任务赛仿真与 Web 界面 |
| `./run_obstacle.sh [--port 8732] [--no-open]` | 启动障碍赛仿真与 Web 界面 |
| `./scripts/setup_env.sh [--python-only]` | 创建 Conda 环境，可选构建 CPU GLIM |
| `./scripts/with_project_env.sh <cmd>` | 在项目环境内执行任意命令 |
| `./scripts/with_project_env.sh python scripts/check_sim.py` | 场景 / 机械臂 / 抓取验收检查 |
| `./scripts/with_project_env.sh python scripts/record_mission.py --out build/recordings/mission.mp4` | 离屏渲染 1080p 任务录像 |
| `./scripts/vendor_web_assets.sh` | 拉取 Three.js 与 MuJoCo WASM 到 `sim/web/vendor/` |
| `./scripts/cleanup_envs.sh [--apply]` | 列出（或删除）遗留环境与构建目录 |
| `./slam3d/build_glim.sh` | 单独重建 CPU 版 GLIM 桥接程序 |
| `./slam3d/validate_glim.sh` | 校验 GLIM 二进制依赖的动态库 |
| `./scripts/with_project_env.sh python scripts/make_route.py` | 由检查点展开障碍赛参考轨迹 |
| `./scripts/with_project_env.sh python slam3d/replay_mujoco.py` | 用录制的扫描回放 GLIM |

仿真常用参数：`--port`、`--host`、`--width`、`--height`、`--no-open`、`--no-autostart`。

## 目录结构

| 路径 | 职责 |
| --- | --- |
| [`sim/app.py`](sim/app.py) | 任务赛主循环、遥测、GLIM 位姿接入 |
| [`sim/obstacle_app.py`](sim/obstacle_app.py) | 障碍赛主循环（轨迹跟踪、高程图） |
| [`sim/web_server.py`](sim/web_server.py) | 两个前端共用的 HTTP 层 |
| [`sim/state.py`](sim/state.py) | 前端共享状态（位姿包、遥测、标志位） |
| [`sim/route.py`](sim/route.py) | 参考轨迹与纯跟踪器 |
| [`sim/terrain.py`](sim/terrain.py) | 高程图、深度点云、地形查询 |
| [`sim/scene.py`](sim/scene.py) | 由场地 + 机器人 + 机械臂 + 物资合成 `scene.xml` |
| [`sim/robot.py`](sim/robot.py) | SuperMimic ONNX 策略、观测组装、PD 驱动 |
| [`sim/arms.py`](sim/arms.py) | 机械臂逆解、关节限速、吸盘位姿、覆盖检查 |
| [`sim/cargo.py`](sim/cargo.py) | 箱体刚体、`weld` 吸附、释放与叠放状态 |
| [`sim/mission.py`](sim/mission.py) | 决策树、取箱/投放/返回状态机、计分 |
| [`sim/planning.py`](sim/planning.py) | 占据栅格、A*、带卡死检测的纯跟踪 |
| [`sim/perception.py`](sim/perception.py) | 射线深度相机、箱体检测与关联 |
| [`sim/localization.py`](sim/localization.py) | 3D 激光/IMU 传感器模型、GLIM 前端胶水、2D 诊断定位 |
| [`sim/glim_bridge.py`](sim/glim_bridge.py) | 与原生 GLIM 进程之间的有界 IPC 桥 |
| [`sim/minimap.py`](sim/minimap.py) | 战术场地地图渲染 |
| [`sim/config.py`](sim/config.py) | 几何、端口、计分与传感器常量 |
| [`sim/web/`](sim/web) | 任务赛仪表盘（`index.html`）、障碍赛仪表盘（`obstacle.html`）与共用的 WASM + Three.js 查看器 |
| [`sim/routes/`](sim/routes) | 人工给定的参考轨迹 |
| [`slam3d/`](slam3d) | GLIM 构建、补丁、配置与校验 |
| [`scripts/`](scripts) | 环境安装、检查、录像、资源拉取脚本 |

## 工作原理

1. **传感器步。** 控制循环每 20 ms 推进 10 个 2 ms 物理步，期间采集 500 Hz IMU 与 10 Hz 旋转激光扫描。
2. **定位。** 扫描与 IMU 通过有界队列送入 GLIM 进程；返回的 6 自由度位姿重锚到场地坐标系，
   并按位姿年龄做有界推算补偿。
3. **决策。** 任务树选定箱体，用 A* 对所有箱体（含墙体）规划路径，然后执行
   接近 → 末端贴近 → 对准 → 伸臂 → 举升。
4. **操作。** 机械臂按世界坐标吸盘位姿解算逆解；只有当吸盘外缘完整落在 200 mm 箱顶内才允许吸附，
   随后由刚性 `weld` 携带。
5. **渲染。** 50 Hz 发布 `qpos`；浏览器执行 `mj_kinematics`，用 PBR 材质与阴影绘制整场。

## HTTP 接口

仪表盘只是一层薄客户端，接口都很小，便于脚本驱动：

| 接口 | 方法 | 用途 |
| --- | --- | --- |
| `/api/config` | GET | 场地布局、模式、类别、相机预设 |
| `/api/state` | GET | 完整遥测（位姿、GLIM、物资、机械臂、得分、日志） |
| `/api/pose` | GET | 供 WASM 查看器使用的二进制位姿包 |
| `/api/mission` | POST | `start` / `pause` / `resume` / `reset` / `relocalize` |
| `/api/storage-layout` | POST | 开赛前确认 8 个存放位置 |
| `/api/mode` | POST | `logistics` / `obstacle` / `manual`（任务赛页面） |
| `/api/obstacle` | POST | `start` / `pause` / `resume` / `reset` / `relocalize`（障碍赛页面） |
| `/api/camera` | POST | `chase` / `top` / `wide` / `orbit`（含轨道增量） |
| `/api/keys` | POST | 手动驾驶按键 |
| `/scene.mjb`、`/map.png`、`/api/perception.jpg` | GET | 编译模型、战术地图、深度面板 |

## 配置

大部分常量都在 [`sim/config.py`](sim/config.py)：场地与存放布局、归位区、机械臂尺寸与站位、
抓取容差、激光档位（`ROBOCON_LIDAR_PROFILE` = `realtime` / `balanced` / `high_fidelity`）、
相机预设、速度包络、任务时长与分值。

## 常见问题

| 现象 | 排查方向 |
| --- | --- |
| 页面卡在“加载 MuJoCo WASM” | 检查 `sim/web/vendor/`、`/scene.mjb` 与浏览器控制台；运行 `./scripts/vendor_web_assets.sh` |
| 定位一直停在“初始化” | 查看 `glim_status.error`、`/tmp/robocon-glim-bridge.log`，运行 `./slam3d/validate_glim.sh` |
| 自主模式速度指令为零 | 看位姿年龄 / `glim_valid`；位姿过期时停车是安全设计 |
| 丢帧数持续上升 | CPU 负载或激光射线预算；不要靠加大队列掩盖 |
| 端口被占用 | `ss -ltnp` 查看，或换一个 `--port` |

## 许可

本仓库的仿真代码供 ROBOCON 2027 参赛队使用。第三方组件遵循各自许可：
MuJoCo（Apache-2.0）、Three.js（MIT）、GLIM（MIT）、gtsam_points（MIT）。
箱体标识图仅用于本仿真，裁切自 ROBOCON 2027 规则书。
