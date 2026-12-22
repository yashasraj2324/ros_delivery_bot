# `ros_delivery_bot` — ROS 2 Jazzy Workspace (`rover_ws`)

7-package **ROS 2 Jazzy** workspace for the **4WD Autonomous Indoor Delivery Robot** running on an Android smartphone (**Termux `proot-distro` Ubuntu 24.04 ARM64**), paired with:
- **Firmware:** [`delivery-bot-frimware`](https://github.com/yashasraj2324/delivery-bot-frimware) (STM32 Nucleo-F446RE micro-ROS + ESP32 UART↔UDP4 `:8888` bridge + ESP32-CAM)
- **TinyML:** [`tinyml_delvery_bot`](https://github.com/yashasraj2324/tinyml_delvery_bot) (12-ch / 8-class health & `encoder_fault` classifier + HC-SR04 ghost-echo filter)
- **Backend:** `Indoor_delivery_bot` (`WS /ws/robot` strict v1 protocol)

## Packages (`src/`)
| Package | Type | Responsibility |
| :--- | :---: | :--- |
| `rover_interfaces` | `ament_cmake` | Custom `.msg` (`ArucoPose`, `ArucoPoseArray`, `RobotHealth`, `RouteGraphState`) & `.srv` (`RecordDestination`, `StartDelivery`, `MergeMap`, `SetMode`) |
| `rover_vision` | `ament_python` | `aruco_detector_node` (`127.0.0.1:8080/video` + `ESP32-CAM` `DICT_4X4_50` `solvePnP`) & `marker_sheet_generator` (printable PNG/PDF + `10.0 cm` scale bar + QR) |
| `rover_localization` | `ament_python` | `ekf_localization_node` — 4-layer fault-tolerant EKF (4-wheel pairing + `8`-cycle fallback, MPU6050 ZUPT, TinyML `ekf_v_scale`, ArUco pose reset) |
| `rover_mapping` | `ament_python` | `mapping_recorder_node` — Mode 1 dynamic multi-route merging via shared ArUco anchors (zero hardcoded corridor geometry) & `W_edge` measurement |
| `rover_navigation` | `ament_python` | `planner_nav_node` — Mode 2 A\* over merged graph, doorway-gated centering, Tier 1 local bypass → Tier 2 A\* reroute, `WAITING_CLEAR` retry, polyline ETA |
| `rover_gateway_bridge` | `ament_python` | `ws_gateway_bridge_node` — Strict `/ws/robot` v1 WebSocket client (`hello`, `heartbeat`, `telemetry`, `command_ack`/`command_result`) |
| `rover_bringup` | `ament_python` | `rover_base.launch.py`, `mode1_record.launch.py`, `mode2_delivery.launch.py`, `params/rover_params.yaml` |

## Build on Termux Ubuntu 24.04 (ROS 2 Jazzy)
```bash
source /opt/ros/jazzy/setup.bash
cd ~/rover_ws
colcon build --symlink-install
source ~/rover_ws/install/local_setup.bash
```

## Direct Launch Commands (No Wrapper Shell Scripts)
```bash
# 1. Start micro-ROS agent for ESP32 bridge
ros2 run micro_ros_agent micro_ros_agent udp4 --port 8888

# 2. Mode 1: Record arbitrary routes, name destinations & auto-generate ArUco sheets
ros2 launch rover_bringup mode1_record.launch.py map_name:=office_corridor

# 3. Mode 2: Autonomous scheduled delivery with 2-tier avoidance & /ws/robot telemetry
export ROVER_ROBOT_ID="rover-01"
export ROVER_API_KEY="<provisioned-key>"
ros2 launch rover_bringup mode2_delivery.launch.py map_name:=office_corridor
```

## Headless Unit & Protocol Tests (Runs on PC or Phone)
```bash
pytest -v tests/test_rover_ws.py
```
