# command_agent

High-level runtime layout:

- `stl/`: live STL monitor, ROS2 adapter, persistence layer, rules, and visualization assets
- `opiec/`: extracted oPIEC runtime, CLI, bridge helpers, bundled Prob-EC assets, and applications
- `main.py`: top-level shim that launches the STL ROS node via `stl.main.main()`

## ROS quick start

Run the commands below from the repository root after sourcing your ROS2 environment:

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
cd /path/to/command_agent
```

### 1. Start the STL monitor node

`ros_monitor.py` is launched through the package entrypoint so its package-relative imports work correctly:

```bash
python3 main.py --ros-args -p threshold_m:=100.0 -p window_sec:=5.0 -p sample_rate_hz:=10.0 -p persist_to_postgres:=false -p bridge_to_opiec:=false
```

Equivalent module form:

```bash
python3 -m stl.main --ros-args \
  -p threshold_m:=100.0 \
  -p window_sec:=5.0 \
  -p sample_rate_hz:=10.0 \
  -p persist_to_postgres:=false \
  -p bridge_to_opiec:=false
```

Example with persistence and oPIEC bridging enabled:

```bash
python3 main.py --ros-args -p threshold_m:=100.0 -p window_sec:=5.0 -p sample_rate_hz:=10.0 -p persist_to_postgres:=true -p postgres_dsn:="postgresql://stl_user:stl_password_123@localhost:5432/stl_monitor" -p bridge_to_opiec:=true -p opiec_threshold:=0.5 -p opiec_batch_size:=1 -p opiec_working_memory_size:=2 -p opiec_rule_signal:=instant

```

### 2. Start the end-to-end pose publisher

The publisher emits `PoseStamped` messages on `/origin/pose`, `/Drone_1/pose`, and `/Drone_2/pose` for the monitor to consume:

```bash
python3 -m stl.e2e_pose_publisher \
  --sample-rate-hz 10 \
  --threshold-m 100 \
  --distance-margin-m 20 \
  --segment 0:2 \
  --segment 15:6 \
  --segment 30:3 \
  --segment 15:6 \
  --segment 0:2
```

If you want the scenario to loop:

```bash
python3 -m stl.e2e_pose_publisher --sample-rate-hz 10  --threshold-m 100 --distance-margin-m 20 --repeat
```

Useful publisher arguments:

- `--sample-rate-hz`: pose publish frequency
- `--threshold-m`: base lateral distance used to place the drones around the origin
- `--distance-margin-m`: extra lateral spacing beyond `threshold_m`
- `--segment HEIGHT:DURATION`: explicit height profile, repeated in order
- `--drone1-offset X,Y` / `--drone2-offset X,Y`: override the default lateral offsets
- `--drone2-height-offset-m`: offset drone 2 vertically relative to drone 1

Useful monitor ROS parameters:

- `threshold_m`
- `window_sec`
- `sample_rate_hz`
- `persist_to_postgres`
- `postgres_dsn`
- `postgres_batch_size`
- `postgres_flush_interval_sec`
- `bridge_to_opiec`
- `opiec_threshold`
- `opiec_batch_size`
- `opiec_working_memory_size`
- `opiec_rule_signal`
- `opiec_probability_scale`
- `opiec_probability_midpoint`
- `opiec_probability_epsilon`
- `opiec_verbose`
- `opiec_output_root`
- `opiec_package_name`
