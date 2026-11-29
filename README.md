# ROBOCON 足式机器人仿真

![仿真界面](sim/docs/dashboard.png)

这是一个 ROBOCON 2027 场地仿真器。物理与策略推理运行在 Python/MuJoCo 中，画面由浏览器里的 **MuJoCo WASM + Three.js** 渲染：服务端只发送 `qpos` 位姿包（含两条机械臂的关节角，每帧约 0.5 kB），浏览器用同一份编译后的 MJB 做前向运动学并完成 PBR 渲染。项目加载 S-Dog SuperMimic 平地盲速度跟踪策略（`sim/assets/sdog_supermimic_flat.onnx`，47 维观测 × 5 帧历史），提供任务赛物资搬运、障碍赛检查点航线和手动驾驶三种模式。自主导航使用 GLIM 3D LiDAR/IMU 后端；物资搬运、路径规划和规则计分由 Python 仿真程序处理。

## 启动

需要 Linux 和浏览器（WebGL2），不再需要 EGL 或服务端图形设备。首次配置唯一的 Conda 环境（Python、CPU PyTorch、MuJoCo 与 C++ 构建依赖）：

```bash
./scripts/setup_env.sh --python-only
```

GLIM、策略推理和点云处理均使用 CPU，不需要 NVIDIA 驱动或 CUDA Toolkit。需要 3D 定位时，运行 `./scripts/setup_env.sh` 自动准备统一的 Conda 环境、获取固定版本源码、构建并验证 GLIM CPU 后端。启动仿真：

```bash
./run_sim.sh --no-open
```

浏览器访问 <http://127.0.0.1:8731/>。若端口已占用，可以添加 `--port 8740`。首次检出后若缺少 `sim/web/vendor/`，运行 `./scripts/vendor_web_assets.sh` 从 npm 获取与 Python MuJoCo 3.17.0 匹配的 WASM 绑定及 Three.js；本仓库工作区已包含这些文件。完整环境准备、构建与验收步骤见[复现说明](sim/docs/reproduction.md)。仿真服务退出时会一并关闭它启动的 GLIM 子进程；结束服务可在启动终端按 `Ctrl+C`。

## 操作

- 任务赛：先在小地图编辑物资位置，确认布置后启动任务。机器人停在箱体前方，由左/右四关节机械臂伸出、吸盘吸取箱顶、举升到机身侧上方高位；运抵归位区后吸盘下放、落位，再对同类别第二箱叠放，最后返回启动区。
- 障碍赛：沿场地检查点运行演示航线，不等同于裁判规则的足端越障判定。
- 手动驾驶：`W/S` 前后、`A/D` 横移、`Q/E` 转向，`Shift` 加速，`Space` 停车。
- 3D 视角：左键拖拽旋转，滚轮缩放；跟随、全景、俯视和轨道四种预设。视角完全在浏览器中计算，不占用服务端 GPU。
- 定位：遥测显示 GLIM 状态、位姿年龄和误差。位置/偏航误差按 GLIM 位姿的时间戳对齐真值计算；控制器还会用速度对位姿年龄做有界补偿（≤0.30 s）。自主模式只使用新鲜的 GLIM 位姿；初始化期间或位姿超过 0.75 个仿真秒未更新时停车。手动模式仍可驾驶。
- 重置：`/api/mission reset` 会复位机器人、两条机械臂、8 个箱体、任务计时和库存；位姿包带自增 `reset_id`，浏览器收到新 id 会清空插值队列并立即跳到复位状态，不会残留上一场的位置。

## 系统组成

`sim/app.py` 运行 MuJoCo 主循环和 HTTP 服务；`sim/robot.py` 执行策略推理；`sim/arms.py` 解算左右两套四关节机械臂的关节角并驱动位置执行器；`sim/cargo.py` 管理物资吸附、携带、释放和叠放；`sim/mission.py` 管理任务状态机与计分；`sim/planning.py` 提供占据栅格、A* 和路径跟踪。

### 控制与推理时钟

物理与控制使用固定时钟推进：每 2 ms 一个物理步、10 个物理步构成一个控制步，因此控制步与策略推理严格为 50 Hz 仿真时间，与浏览器渲染帧率无关（浏览器只按位姿包插值显示）。`sim/app.py` 的 `control_hz` 与 `control_overruns` 会写入遥测，可直接在页面或 `/api/state` 查看实际控制节拍。

默认 Lidar 档位改为 `realtime`（每帧 4000 条射线），使整机仿真在本机保持 50 Hz 实时；`ROBOCON_LIDAR_PROFILE=balanced`（8000）或 `high_fidelity`（70400）可按需提高点云密度并接受降速，也可用 `ROBOCON_LIDAR_RAYS_PER_SCAN` 直接指定。

### 渲染与场景

`sim/web/viewer.js` 在浏览器中加载 `@mujoco/mujoco` 的 WASM 绑定和 `/scene.mjb`（服务端由 `sim/assets/scene.xml` 编译），收到 `/api/pose` 的二进制位姿后调用 `mj_kinematics`，再用 Three.js 按 `geom_xpos/xmat` 更新所有动态几何。静态场地几何合并为一次 draw call，机器人/物资/机械臂保持独立网格；材质使用 PBR、方向光阴影、环境反射和程序化纸箱/地面贴图。原 EGL + MJPEG 渲染线程已移除，因此服务端不需要 EGL、GPU 或 X11。

### 物资与机械臂

赛规（V2.0 §3.2）规定物资箱为 200 mm 立方体、瓦楞纸箱、重量不超过 0.3 kg。仿真按上限 0.3 kg 建模，并设置碰撞掩码，使箱体与机器人、场地、围墙和彼此发生碰撞：机器人或手动驾驶不能直接穿过箱体。吸附状态下才临时关闭箱体碰撞，避免接触求解器与机械臂争抢。

物资箱六面使用规则书图 3 的原始标识贴：`sim/web/assets/labels/` 中的四张图直接从 PDF（300 dpi）裁切，白色底、黑色“食品/工具/仪器/药品”文字和对应彩色图标；Three.js 用六个独立面分别贴图，避免 BoxGeometry 侧面把文字旋转 90°。

机械臂是真正的机器人部件：每条臂的根座固定在 `base_link` 上，链为“偏航 + 肩俯仰 + 肘俯仰 + 腕俯仰”四个单轴 hinge 关节；每个关节都有独立的 MuJoCo `position` 执行器，按关节目标角驱动。腕关节保持 `q_yaw + q_shoulder + q_elbow + q_wrist = 0`，使末端吸盘始终朝下。末端是带 0.18 m 长吸杆的真空吸盘，不是夹爪；吸盘接触箱顶后激活 MuJoCo `weld` 约束，约束的相对位姿由接触瞬间的实际位姿计算，不会把箱子瞬移到某个固定点。释放时只关闭约束并恢复箱体碰撞，箱体按当前位姿和重力自然落位，不再瞬移到归位区中心。携带时箱体中心约在机身坐标系 `z=0.30 m`（世界高度约 0.55 m），左右各一箱。

取/放先到箱顶上方 0.16 m 的悬停点，再垂直下降；机械臂连杆、关节壳、吸盘都有碰撞体（bit 8，与自由箱体 bit 4 互撞），碰撞体会阻止连杆穿过箱体。`scripts/check_sim.py` 对取箱、携带、叠放和收臂路径做胶囊—AABB 间距检查，当前最小间距约 5 cm。

仿真中的外感受力（吸盘）没有建模为接触力，而是在吸盘到达箱顶后建立刚性跟随，并在释放时恢复箱体的完整碰撞。足式策略仍只观测 12 个腿部关节；机械臂质量、惯量和关节驱动器都存在于模型和动力学中，不能被当成纯粹的可视化装饰。

`sim/localization.py` 中的 `LidarScanner3D` 由场景几何射线生成 Mid-360 形状的 16 线点云，扫描频率为 10 Hz，并采集 500 Hz IMU。默认 `balanced` 模式每帧使用 20,000 条射线，当前场地约返回 8,000 个有效点；`high_fidelity` 模式使用 70,400 条射线，适合测量高密度传感器压力。方位采用确定性的低重复序列，模拟非重复扫描。`sim/glim_bridge.py` 将传感器数据送入独立原生进程；`slam3d/native/glim_bridge.cpp` 调用 GLIM 的 CPU 里程计、GICP、直通子图和全局位姿图模块。地面真值只用于误差遥测，不传入估计器。定位延迟过高时自主控制会停车，不会用地面真值或旧二维定位器代替导航位姿。

### SLAM 误差口径

页面旧版把“最新 GLIM 位姿”直接和“当前真值”比较，位姿年龄 100–200 ms 时，机器人以 0.4–0.6 m/s 行进就会凭空产生 0.04–0.12 m 的差值；转向时还会产生数度的偏航差，GLIM 重启或过期时会更大。现在：

- `glim_error` / `glim_yaw_error` 用 GLIM 时间戳插值真值后计算（时差对齐）；
- `glim_error_live` / `glim_yaw_error_live` 保留旧的“当前真值”口径，便于对照；
- `glim_age_ms` 显示位姿年龄；
- 自主控制用位姿年龄（封顶 0.30 s）× 机体速度/偏航角速度做前向补偿。

因此稳定跟踪时应看到厘米级对齐误差和约 1–3° 的偏航差；若误差持续增大，应检查 GLIM 是否重启、`restarts` 是否增加，而不是把它当成控制坐标变换错误。

## 常用检查

```bash
python -m compileall -q sim slam3d
node --check sim/web/app.js
node --check sim/web/viewer.js
git diff --check
```

任务赛全程录制（服务端 EGL 离屏渲染，1080p；渲染在独立进程中运行，不占用控制线程的时钟）：

```bash
MUJOCO_GL=egl ./scripts/with_project_env.sh python scripts/record_mission.py \
  --out build/recordings/mission_1080p.mp4 --fps 25
```

GLIM CPU 动态库检查、MuJoCo 传感器回放和完整运行记录见[复现说明](sim/docs/reproduction.md)。回放脚本会加速仿真，不应用它单独判断实时吞吐能力。

## 当前边界

- 障碍赛是检查点路线演示，尚未实现规则书中的裁判级越障检测。
- 机械臂关节、质量和执行器都在动力学中；吸盘用 `weld` 等效力而不是真实气压/密封模型，释放后由接触和重力自然落位，因此落位点会有几厘米的物理偏差（实测整场 1750/1900，其中一件为部分归位）。
- 归位区内的箱体只与地面和其他箱体碰撞，不再与机械臂碰撞，避免后续叠放时把已经计分的下箱推走；自由/存放区的箱体与机械臂有完整碰撞。
- MJB 约 32 MB（gzip 后约 12 MB），首次页面加载需要编译/传输；WASM 前向运动学不承担物理求解，物理仍在 Python 进程。
- GLIM 的吞吐取决于 CPU 型号、负载和其他进程。应在目标机器的实际并发条件下检查位姿年龄与丢帧数；位姿失效时系统会停车。原生 GLIM 若异常退出，桥接层会自动重启子进程，并把新位姿重新锚定到二维定位器；重启期间的短暂停车属于安全行为。
- 任务得分取决于场景、策略和运行状态。历史单次测试成绩不代表每次运行结果。
- 为避免增加策略训练分布之外的持续扰动，任务结束后机械臂会停在抬头/收拢姿态；机械臂运动仍会对机身产生真实反作用。

## 文件位置

- 场景与策略：`sim/assets/`
- 仿真和控制：`sim/`
- 浏览器渲染：`sim/web/viewer.js`（`sim/web/vendor/` 由脚本生成）
- 3D SLAM 构建与配置：`slam3d/`
- 从环境准备到运行验证的步骤：`sim/docs/reproduction.md`
