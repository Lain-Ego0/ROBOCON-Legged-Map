# 障碍赛前端设计与实现

障碍赛是一个**独立的仿真前端**：独立页面、独立端口、独立 MuJoCo 世界，与任务赛
（物流搬运）互不影响。两者只共享底层能力，不共享运行状态。

```
run_sim.sh        → python -m sim.app          → http://127.0.0.1:8731/  任务赛
run_obstacle.sh   → python -m sim.obstacle_app → http://127.0.0.1:8732/  障碍赛
```

## 1. 分层

| 层 | 模块 | 任务赛 | 障碍赛 |
| --- | --- | --- | --- |
| 传输层 | [`sim/web_server.py`](../sim/web_server.py) | ✅ 共用 | ✅ 共用 |
| 共享状态 | [`sim/state.py`](../sim/state.py) | ✅ | ✅ |
| 场景编译 | [`sim/scene.py`](../sim/scene.py) `build("mission"\|"obstacle")` | 场地 + 机器人 + 双臂 + 8 箱 + 抓取约束 | 场地 + 机器人（无臂/无箱/无 weld） |
| 策略驱动 | [`sim/robot.py`](../sim/robot.py) | flat 检查点 | rough 检查点（同一 47×5 观测） |
| 定位 | [`sim/localization.py`](../sim/localization.py)、[`sim/glim_bridge.py`](../sim/glim_bridge.py) | GLIM 3D + 2D 诊断 | GLIM 3D |
| 规划 / 跟踪 | [`sim/planning.py`](../sim/planning.py)、[`sim/route.py`](../sim/route.py) | A* + 纯跟踪（到取箱/归位点） | **参考轨迹** + 纯跟踪（人工给定折线） |
| 地形 | [`sim/terrain.py`](../sim/terrain.py) | 不用 | 高程图 + 深度点云 + 地形限速 |
| 任务逻辑 | [`sim/mission.py`](../sim/mission.py) / `sim/obstacle_app.py` | 决策树、取放状态机、计分 | 轨迹进度、地形守卫、日志 |
| 页面 | `sim/web/index.html`+`app.js` | 任务面板 | `sim/web/obstacle.html`+`obstacle.js` |
| 3D 渲染 | `sim/web/viewer.js`（WASM + Three.js） | ✅ 共用 | ✅ 共用 |

**共用**：HTTP、位姿包、GLIM、策略驱动、MuJoCo 场景编译、3D 渲染、相机控制。
**区分**：场景内容、策略权重、控制目标（取箱 vs 跟线）、感知用途（箱体检测 vs 高程图）、页面与端口。

## 2. 障碍赛数据流

```
MuJoCo 物理 500 Hz
  ├─ 12 关节 ─────────────► rough 策略 50 Hz ─► 力矩
  ├─ IMU 500 Hz ─┐
  ├─ 16 线激光 12 000 射线/圈 10 Hz ─┴─► GLIM ─► 位姿（锚定到场地）
  │                                        │
  │                                        ▼
  │                        参考轨迹跟踪 RouteTracker ─► (vx, vy, ωz)
  │                                        ▲
  └─ 激光点 + 深度点 ─► ElevationMap ─► 地形守卫（抬升/落差/未知）─┘
```

1. **定位**：GLIM 输出的 6 自由度位姿按首帧锚定到场地坐标，按位姿年龄做 ≤0.3 s 外推；
   越界或单帧跳变 >0.9 m 立即停车。
2. **参考轨迹**：`sim/routes/*.json` 的人工折线（x, y, speed）。`RouteTracker` 做弧长参数化
   的纯跟踪：单调递增的进度 `s`、横向偏差、前视点；输出速度/横向修正/角速度，不读真值。
3. **高程图**：0.06 m 世界栅格，`max` 融合激光与深度点（机器人自身点被剔除）；
   每格记录命中次数，未观测格与"高度 0"区分开。
4. **地形守卫**：沿"当前位姿 → 前视点"采样高程剖面，抬升 >0.18 m 降到 0.5 倍速，
   >0.30 m 停车；落差 >0.30 m 降速；观测率 <25% 也适度降速。限速系数直接乘到跟踪速度上。
5. **页面**：右侧高程图（世界坐标热力图 + 轨迹 + 机器人 + 前视点）、GLIM 健康度、日志；
   左侧轨迹进度/横向偏差/地形守卫数值；中间 3D 视野共用 WASM 渲染。

## 3. 路线文件

`sim/routes/obstacle_default.json` 由 `scripts/make_route.py` 从规则书检查点用 A* 展开生成
（27.7 m、258 点），也可以直接手改：

```json
{ "name": "obstacle-default", "cruise": 0.5,
  "points": [[0.0, 0.0, 0.5], [0.0, 1.1, 0.5], [1.2, 1.1, 0.45]] }
```

第三个数字是该点的速度；省略则用 `cruise`。

## 4. 策略兼容性

| | rough 基线（当前） | 高程图教师（后续） |
| --- | --- | --- |
| 文件 | `sim/assets/sdog_supermimic_rough.onnx` | 需从训练目录导出 |
| 观测 | 47 × 5 帧 = 235 | 45 × 10 帧 + 162 点高程扫描 |
| 扫描范围 | — | 1.7 × 0.8 m、0.1 m 分辨率、前向偏置 0.6 m、高偏置 0.25 m |
| 驱动 | kp 25 / kd 0.5 / 动作尺度 0.25·0.5·0.5 | 相同 |
| 状态 | 可用，通过性一般 | 训练中，尚未导出 ONNX |

接入高程图策略只需新增一个观测组装器：把 `ElevationMap` 在"机器人朝向坐标系"里重采样成
18×9 的扫描（1.7 × 0.8 m、0.1 m、前偏 0.6 m），与本体的 45 维 × 10 帧拼接；控制层、页面、
轨迹跟踪都不需要改。

## 5. 已知限制

- `rough` 是**盲策略**：高程图目前只影响"走哪里、走多快"，不改变步态/落脚点。
  真正的越障能力要等高程图策略接入。
- 激光自碰撞点已从 3D 射线中剔除（`bodyexclude=base_link`）；若换成实机雷达，需要等效的
  自车点过滤。
- 障碍赛区域的竖直特征少，GLIM 在该区域的鲁棒性依赖较密的激光（12 000 射线/圈）；
  射线条数过低时预处理会把点云降到 ~100 点，里程计随之发散。
