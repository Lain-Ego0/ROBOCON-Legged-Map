# 环境搭建与运行复现

本文记录从克隆仓库到运行仿真的环境准备方法。Python、CPU PyTorch、MuJoCo、GLIM 构建工具和 C++ 依赖统一安装到 `build/robocon-env/` 中的单一 Conda 环境。仿真和 GLIM 通过子进程标准输入输出传递传感器数据和位姿，不需要 ROS。

## 1. 目录与依赖

克隆项目后进入仓库根目录，安装 Miniforge 或 Miniconda，再运行一键配置脚本。脚本会创建位于 `build/robocon-env/` 的固定 Conda 环境，并将 GLIM 源码、构建缓存和安装文件保存在仓库构建目录中：

```bash
./scripts/setup_env.sh
```

环境清单固定 Python 3.12、CPU-only PyTorch 和 MuJoCo。完整模式会自动获取固定版本源码，构建 CPU 版 GLIM 里程计与点云匹配模块，并运行动态库检查和传感器回放。只需要运行仿真而暂不构建 GLIM 时运行：

```bash
./scripts/setup_env.sh --python-only
```

配置完成后启动仿真：

```bash
./run_sim.sh --port 8731 --no-open
```

`run_sim.sh` 会自动激活仓库中的 Conda 环境。GLIM 启动前会检查桥接程序的动态依赖，缺少库时会在页面状态和 `/tmp/robocon-glim-bridge.log` 中列出未解析项，避免仿真持续排队丢弃扫描。高级用法可通过 `ROBOCON_ENV_PREFIX`、`GTSAM_POINTS_INSTALL_PREFIX` 和 `GLIM_BUILD_DIR` 覆盖默认构建路径。

项目只使用 `build/robocon-env` 一个 Python 环境。`scripts/with_project_env.sh` 会先剥离继承的 `VIRTUAL_ENV`/`VIRTUAL_ENV_PROMPT`，把项目前缀放到 `PATH` 最前，再核对 `sys.prefix`；即使 shell 里同时残留 `.venv`、`ROBOCON_GLIM_NATIVE_ACTIVE=1` 或另一个 Conda 前缀，也只会用 `build/robocon-env` 的解释器执行命令。旧版本的 CUDA GLIM、`glim-cpu-runtime*`、`glim-*-stable` 和根目录 `.venv` 属于遗留构建，可用以下命令清理：

```bash
./scripts/cleanup_envs.sh          # 只列出将删除的目录
./scripts/cleanup_envs.sh --apply  # 实际删除
```

清理后保留的唯一 CPU 链路是 `build/glim-upstream`、`build/glim-conda-source`、`build/glim-conda-deps`、`build/glim-conda-runtime` 以及 `build/gtsam-points-cpu-source` / `build/gtsam-points-conda-build`。`slam3d/validate_glim.sh` 会拒绝任何仍依赖 `libcuda` / `libcudart` / `gtsam_points_cuda` 的运行库。

策略模型和 GLIM 均运行在 CPU 上，不要求 NVIDIA GPU 或 CUDA Toolkit。环境定义位于 `slam3d/native-environment.yml`。策略推理固定使用 PyTorch CPU wheel，MuJoCo 使用与传感器接口匹配的 3.17.0 wheel。整个运行流程不安装或调用 CUDA。

C++ 构建依赖也由 `slam3d/native-environment.yml` 固定，当前支持 Linux x86-64。构建工具链以 glibc 2.28 为目标，覆盖 glibc 2.28 及以上的常见 Linux 发行版。`gtsam_points` 使用上游 v1.2.2，GLIM 使用固定提交 `1a197c999e4865f5cab7c9cd25474128413ebbca`。首次运行配置脚本会自动获取源码、构建 CPU 版本并执行动态库验收及传感器回放。构建缓存、依赖和运行库都保存在仓库的 `build/` 目录中。GLIM CPU 后端使用 GICP 做帧间匹配、直通子图生成和 GICP 位姿图回环优化。整个运行链使用 CPU 版本 PyTorch 和 CPU-only `gtsam_points`，无需 NVIDIA 驱动或 CUDA Toolkit。

若要手动获取 GLIM 源码，可检出项目固定提交：

```bash
git clone https://github.com/koide3/glim.git build/glim-upstream
git -C build/glim-upstream checkout --detach 1a197c999e4865f5cab7c9cd25474128413ebbca
```

构建脚本会复制源码到忽略的 `build/glim-conda-source/`，再应用本仓库的 API 兼容补丁，不会修改 GLIM 源码目录。

可通过以下变量选择源码、补丁工作副本和构建输出目录：

```bash
GLIM_SOURCE=build/glim-upstream \
GLIM_PATCHED_SOURCE_DIR=build/glim-conda-source \
GTSAM_POINTS_INSTALL_PREFIX=build/glim-conda-deps \
GLIM_BUILD_DIR=build/glim-conda-runtime \
GTSAM_POINTS_DIR=build/glim-conda-deps/lib/cmake/gtsam_points \
./scripts/with_project_env.sh ./slam3d/build_glim.sh
```

仿真应用默认从 `build/glim-conda-runtime/` 加载桥接程序和动态库，也可通过 `ROBOCON_GLIM_BUILD_DIR` 指定其他构建目录。配置脚本会将 `gtsam_points` 安装到 `build/glim-conda-deps/`，并将 GLIM 输出到上述目录。

## 2. 构建 GLIM

手动构建时通过仓库脚本激活统一 Conda 环境：

```bash
./scripts/with_project_env.sh ./scripts/build_gtsam_points_cpu.sh
GTSAM_POINTS_DIR=build/glim-conda-deps/lib/cmake/gtsam_points \
  ./scripts/with_project_env.sh ./slam3d/build_glim.sh
```

成功后应至少生成以下文件：

```text
build/glim-conda-runtime/mujoco_glim_bridge
build/glim-conda-runtime/libglim.so
build/glim-conda-runtime/libodometry_estimation_cpu.so
build/glim-conda-runtime/libsub_mapping_passthrough.so
build/glim-conda-runtime/libglobal_mapping_pose_graph.so
```

构建失败时先检查：

```bash
cmake --version
test -f build/glim-upstream/CMakeLists.txt
```

构建脚本要求 GLIM 源码能匹配仓库中的兼容补丁。若提示补丁上下文不匹配，确认下载的 GLIM 版本，不要直接在外部源码目录手工覆盖文件。

## 3. 检查 CPU 模块与动态库

```bash
./slam3d/validate_glim.sh
```

脚本检查 GLIM 核心库、CPU 里程计、直通子图和全局位姿图模块能否加载。看到以下提示表示动态库检查通过：

```text
GLIM CPU odometry, passthrough submapping, and pose-graph modules loaded successfully
```

标准启动脚本会自动激活同一 Conda 环境并检查动态库。若手动指定了不同的构建目录，请在对应环境中运行验证脚本。

## 4. 启动仿真

```bash
ROBOCON_GLIM_BUILD_DIR=build/glim-conda-runtime ./run_sim.sh --port 8731 --no-open
```

浏览器打开 <http://127.0.0.1:8731/>。如端口被占用，换用空闲端口。启动日志出现 `simulator ready` 表示 HTTP 服务已启动，但不代表 GLIM 已经给出定位结果。应用会在任务启动前持续采集传感器数据并初始化估计器。

服务端不再创建 EGL 上下文或发送 MJPEG 图像流。3D 画面由 `sim/web/viewer.js` 在浏览器中完成：

1. 从 `/static/vendor/mujoco/mujoco.wasm` 加载 MuJoCo WASM。
2. 从 `/scene.mjb` 加载服务端编译的完整场景（约 32 MB，gzip 后约 12 MB）。
3. 以约 60 Hz 轮询 `/api/pose`。该接口是约 0.5 kB 的二进制包：仿真时间、83 维 `qpos`（含 8 个机械臂关节）以及空 mocap 数组。
4. 在 WASM 中调用 `mj_kinematics`，把 `geom_xpos/xmat` 写进 Three.js 网格，完成 PBR 渲染、阴影和相机控制。

如果 `sim/web/vendor/` 缺失，运行 `./scripts/vendor_web_assets.sh`。默认获取 Three.js 0.187.0 和与 Python 环境匹配的 MuJoCo WASM 3.17.0；两边的 MJB 版本必须一致。

打开 `/api/state` 查看运行数据。重点检查：

- `loc.glim_status.ready`：GLIM 子进程正在运行。
- `loc.glim_valid`：最新估计存在且年龄不超过 0.75 个仿真秒。
- `loc.glim_latency_ms`：当前位姿年龄，越大表示估计越滞后。
- `loc.glim_status.processed_scans`：已处理扫描数，应持续增加。
- `loc.glim_status.dropped_scans`：输入队列溢出丢弃数，稳定运行时应保持不增长。
- `loc.glim_status.restarts`：原生 GLIM 自动重启次数；重启后会重新锚定位姿。
- `loc.control_source`：自主模式下是 `glim` 或 `stopped`；手动模式为 `manual`。
- `error`：仿真错误。浏览器渲染错误见 `window.RoboconViewer.error` 和页面右下角状态。

任务赛须先在小地图编辑并确认物资布置，再启动任务。验收自主导航时，等 `glim_valid` 为真后再开始；如果位姿超时，机器人停车是预期的安全行为。可以用 `/api/mission` 的 `reset` 动作验证任务和 GLIM 重启：

```bash
python - <<'PY'
import json
from urllib.request import Request, urlopen

url = "http://127.0.0.1:8731/api/mission"
request = Request(
    url,
    data=json.dumps({"action": "reset"}).encode(),
    headers={"Content-Type": "application/json"},
)
print(urlopen(request).read().decode())
PY
```

结束服务应在启动它的终端按 `Ctrl+C`。应用收到退出信号后会关闭它自己启动的 GLIM 子进程。可检查进程是否退出：

```bash
ps -eo pid,ppid,cmd | grep -E 'sim\.app|mujoco_glim_bridge' | grep -v grep
```

不要对来源不明的仿真进程直接发送终止信号；先根据 PID、父进程、启动时间和监听端口确认它属于哪个会话。

## 5. 传感器回放

回放使用 MuJoCo Python 环境生成传感器数据，并将数据送入原生 GLIM：

```bash
ROBOCON_GLIM_BUILD_DIR=build/glim-conda-runtime ./scripts/with_project_env.sh python slam3d/replay_mujoco.py --duration 24
```

当前仿真传感器参数按 Mid-360 的在线时序设置：3D LiDAR 为 10 Hz，IMU
在 MuJoCo 物理步上以 500 Hz 采样。默认 `balanced` 模式每帧使用 20,000
条几何射线，当前场地约返回 8,000 个有效点；`high_fidelity` 模式使用
70,400 条射线，适合测量高密度传感器压力。射线使用批量投射和确定性的
低重复方位序列，因此不会再使用旧的约 3.33 Hz、300 方位采样配置。参数
集中在 `sim/config.py` 的 `LIDAR3D_*` 常量中。

选择传感器负载模式：

```bash
ROBOCON_LIDAR_PROFILE=realtime ./run_sim.sh
ROBOCON_LIDAR_PROFILE=balanced ./run_sim.sh
ROBOCON_LIDAR_PROFILE=high_fidelity ./run_sim.sh
```

该脚本会比实时速度更快地推进仿真，适合检查点云/IMU 数据格式、GLIM 输出和估计误差，不是实时吞吐验收。若加速回放报告丢帧，不应据此直接判断实时应用同样会丢帧；实时运行应观察 `/api/state` 中处理数、丢帧数和位姿年龄。

## 6. 完整流程验收

1. 启动服务并等待 `glim_valid=true`。
2. 在任务赛中确认物资布置并启动自主任务。机器人停在箱体前方约 0.42 m、侧偏 0.28 m 的取货位，由左/右四关节机械臂把吸盘移到箱顶，吸住后举升到机身侧前方（世界高度约 0.50 m）；取/放前会在对准阶段把站位误差收敛到 3 cm 内，避免紧凑臂在工作空间边缘伸直。归位时机械臂把箱体下放到对应颜色方格，第二箱叠放在第一箱上。
3. 检查机器人能够取箱、携带、到达归位区并释放物资；同类第二件物资应叠放。
4. 任务结束时确认 8 件物资均处于 `home` 或 `stack`，任务状态为完成，机器人返回启动区。
5. 确认 GLIM 处理数持续增加、丢帧数稳定、机器人没有跌倒。
6. 执行 reset，确认机器人、两条机械臂和 8 个物资箱立即复位，任务回到未开始状态，浏览器清空旧插值帧（`reset_id` 自增），且新 GLIM 位姿时间戳属于重置后的仿真时间。

## 定位一致性保护

`sim/app.py::_glim_guard()` 只拒绝越界和单帧跳变 >0.9 m 的 GLIM 位姿。二维测距-惯性定位器已降级为诊断量，不再否决 3D 位姿，也不再作为 GLIM 重启后的重锚点：它的 2D 平面扫描跳过 `block_*`，场地里只剩两排长直墙，沿墙平移不可观、子图由自身漂移位姿拼成、环路闭合实测 0 次，因此能以 220 内点 / 5.7 cm RMSE 自报 TRACKING 却偏离真值 1.45 m / 43°。用它去否决厘米级精确的 GLIM 只会产生“GLIM/2D 不一致”的假告警。`/api/state.loc.glim_localizer_delta` 仍保留该差值，供诊断；小地图轨迹线改画 `loc.glim_trajectory`。

归位区/取箱区的碰撞不是规划半径本身造成的：实测腿摆外缘离底盘中心 0.42–0.44 m（规划用 0.30 m），但在 0.40 m 中心距下直行、绕弧、原地转向都不碰箱。真正的来源是失败链：取箱失败后机械臂停在 `pick` 位，机器人带着伸出的吸盘开走并扫过箱区；0.3 kg 箱子被碰后位移 0.2–0.6 m，再挡在腿间、破坏下一轮感知关联。现在取箱失败立即 `retract`、投放失败把已吸箱抬回 carry 位，并把目标箱本身也纳入规划净空；`/api/state.stats.robot_cargo_contact_events` 统计的是去重后的“机身/足端—箱体”事件（机械臂正常取放接触不计），不是碰撞次数。

## 深度相机与箱体定位

`sim/perception.py` 在机身 `(0.06, 0, 0.26)` 处模拟一台前视深度相机：160×90 条射线、深度视场 87°×58°、俯视 25°、10 Hz、量程 3.0 m。射线命中 `block_*` 几何后，取箱顶附近的点拟合 0.2 m 方形箱顶中心；颜色与 `CATEGORY_RGBA` 最近邻分类，等效于实例/颜色分割。`PerceptionWorld` 以确认货位为先验，按类别和最近距离关联到具体箱体，任务层只使用 `PerceptionWorld.position()` 做站位、箱顶目标和叠放基点。携带箱位置由吸盘 site 的机械臂正运动学给出；`data.xpos` 仅用于物理、计分和遥测。

吸附前还会检查吸盘外缘是否完整落在箱顶面内（杯心 x/y 容差 `0.058 m`，高度差 ≤12 mm）；覆盖不足先视觉微调一次，仍不足则拒绝吸附，避免吸盘压箱沿搬运。

浏览器右侧的“D435i 深度相机”卡片通过 `/api/perception.jpg` 每 250 ms 刷新同一帧数据：左半是 RGB-D/语义视图，右半是 0.3–3.0 m 伪彩深度图，并叠加检测框和类别；任务控制与这张图使用同一个 `PerceptionWorld`，不是两套独立结果。这是纯 CPU 射线模型，不需要 EGL/CUDA。它仍使用仿真的几何颜色/实例信息；箱子完全被遮挡时依赖已确认货位的先验。迁到实机时，把 `DepthBoxDetector.scan()` 换成 RGB-D 深度图 + 颜色/二维码/实例分割，保留 `PerceptionWorld` 的类别 + 箱心 + 新鲜度接口，并标定相机外参。整场回放中的底盘位姿是注入真值，不代表 GLIM 定位链路。

## 最近一次验证

2026-11-29，紧凑机械臂 + 深度相机版本（上臂 0.25 m、前臂 0.24 m、吸杆 0.10 m；吸盘贴顶 6 mm 内才吸附；携带箱与吸盘刚性绑定；收臂高度高于双层箱顶）做 headless 整场回放：严格覆盖 + 归位区增距版默认布局处理 8 件物资（4 件完整归位、4 件同类叠放），机械臂与自由箱体只在吸附瞬间由吸盘波纹管接触，连杆全程无刮蹭；被吸住的箱子保留机器人、机械臂连杆、地面、围墙和其他箱体的真实碰撞（仅吸盘头与箱顶的吸附界面由 weld 等效）；释放后的归位箱同样与机器人/机械臂真实碰撞；路径规划对近归位区非目标箱按“箱半宽 + 机器人半径 + 8 cm”留净空，目标支撑箱用 0.26 m 半径。**箱体位姿来自 160×90、87°×58°、10 Hz 的 D435i 风格深度相机世界模型，控制层不再读取 `data.xpos[block]`**；回放中底盘位姿是注入的真值位姿（等价于完美定位），不代表 GLIM 定位链路。由于物理落位和叠放存在几厘米偏差，D435i 低位安装、严格吸盘覆盖，并把归位区非目标箱障碍半径增到 0.48 m、投放站位增到 0.44/0.30 m 后，默认布局回放得分为 1800/1900，用时约 146.8 s，4 件完整归位 + 4 件叠放，无不可达目标、无卡死；此前覆盖检查刚加入、尚未增大归位区净空时为 1350/1900（两个仪器箱被拒绝），加入覆盖检查前约 1450/1900，早先违规高位相机原型 1750/1900，仅用于对比；取/放前的站位误差收敛到 3 cm 内，落箱后等收臂完成再起步，避免机械臂追着已开走的机身伸直到工作空间边缘。同一套决策/规划层还在无感知基准回放上跑了 8 货位全排列和两排散布布局（全排列 1750/1900、约 141 s，散布 1800/1900、约 155 s）；低位 D435i 在默认布局复现了 1400/1900 和 1450/1900 两轮（覆盖检查前），8 货位全排列布局为 1650/1900、约 141.8 s；严格覆盖 + 归位区增距版默认布局为 1800/1900、约 146.8 s。取箱会尝试左右臂、前方和侧向站位，无法从取箱点到达归位区的封闭布局会安全返回，而不是把剩余时间耗在重试上。此前物理吸盘长臂版本在实际 CPU GLIM 链路上曾完成 8/8、1750/1900、173.6 s。

浏览器端在同一版本上完成截图验证：MuJoCo WASM 加载 `scene.mjb`、`mj_kinematics` 更新机器人/箱体/吸盘机械臂、纸箱贴图、方向光阴影和跟随相机均正常；双箱同时吸附时箱体中心离地约 0.50 m。以软件渲染（SwiftShader）测试约 10 FPS，该数字不代表硬件 WebGL 性能。

定位误差排查：旧页面把“当前真值”与“最新 GLIM 位姿”直接相减。实测位姿年龄中位数约 158 ms；机器人以约 0.4 m/s 行进时，仅这一项就贡献约 0.06 m；转向时还会产生 5–7° 的视在偏航差，GLIM 过期或重启时进一步放大。现在 `/api/state` 同时提供时差对齐误差（`glim_error`）和旧口径（`glim_error_live`），控制端还会用机体速度/偏航角速度对不超过 0.30 s 的位姿年龄做前向补偿。稳定跟踪时对齐位置误差约 0.02–0.06 m，偏航差约 0.1–0.3°；旧口径的偏航差在转向时仍可看到约 6°，但它主要反映时间差，不是坐标变换或 GLIM 漂移。

原生 GLIM 在空场扫描后可能触发内部空点云断言并退出；桥接层现在会自动重启 GLIM（`glim_status.restarts`），并把新位姿锚定到最后一个被接受的 3D 位姿（不再锚到会漂移的二维定位器），重启期间自主控制按安全策略短暂停车。已验证手动 `kill -9` 后子进程会重建且位姿恢复。

## 2026-11-29 刚性吸附与 3D 定位收敛

- 吸附改为**刚性 `weld`**（相对平移 + 相对旋转在吸附瞬间一次算定），箱体随吸盘末端一起平移和转动；上一版每个物理子步改写 `weld` 旋转、把箱体世界朝向冻结，效果是“只跟位置不跟角度”，已移除。
- 刚体吸附 + 无腕部偏航轴的直接后果：箱体落位朝向 = 落位时肩→杯方位角 − 抓取时方位角。正前方取箱（0.42/0.28 m）与正前方投放（0.44/0.30 m）方位几乎相同，落位偏航 ≤5°；侧向取箱（0.46 m 侧站）会让箱体偏转约 70°，叠放会滑落，因此侧向站位的代价从 0.35 提到 2.20，只在正前方被挡住时使用。
- 默认布局 headless 回放（底盘位姿注入真值、D435i 深度相机、当前决策/规划层）：1800/1900，168.4 s，4 件完整归位 + 4 件同类叠放，机身/足端与箱体接触 0 次，8 次落位偏航分别为 −3.0/−3.6/−4.9/+1.1/−0.2/−3.0/+0.9/−1.9°。
- 取箱失败立即收臂；投放失败把已吸箱抬回 carry 位；目标箱也纳入 A* 净空（箱半宽 + 机器人半径 + 4 cm）。
- 定位：`_glim_guard()` 只看越界和单帧跳变，二维定位器的差值只作诊断；小地图轨迹改画 GLIM 轨迹。

## 常见问题

| 现象 | 检查方向 |
| --- | --- |
| 页面一直显示“加载 MuJoCo WASM” | 检查 `/static/vendor/mujoco/mujoco.wasm`、`/scene.mjb` 和浏览器控制台；缺少 vendor 时运行 `./scripts/vendor_web_assets.sh`。 |
| 页面能打开但定位状态一直是初始化 | 查看 `glim_status.error`、系统临时目录中的 GLIM 桥接日志和动态库路径。 |
| 自主模式命令为零 | 查看 `glim_valid` 和位姿年龄；过期停车是安全守卫动作。若处理数不增加，再检查 GLIM 子进程及日志。 |
| 丢帧数持续增加 | 降低其他 CPU 负载，检查扫描处理速度；不要增大队列来掩盖长期吞吐不足。 |
| reset 后短暂停车 | GLIM 进程重启并重新初始化期间没有可用位姿，等待新的有效估计即可。 |
| 启动时报端口占用 | 用 `ss -ltnp` 查明监听进程，再更换端口或正常关闭所属仿真。 |

## 其他检查

```bash
python -m compileall -q sim slam3d
node --check sim/web/app.js
git diff --check
```
