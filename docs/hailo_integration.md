# SPDX-License-Identifier: Apache-2.0

# Hailo AI Accelerator Integration

## Overview

The Hailo-8 and Hailo-8L are dedicated AI inference accelerators designed for edge
deployment. They provide high-throughput neural network inference at low power
consumption, making them ideal for real-time perception on mobile robot platforms.

By offloading inference from the main CPU/GPU, the Hailo accelerator frees compute
resources for navigation, planning, and other workloads.

## Supported Hardware

| Accelerator | Performance | Power    | Form Factor       |
|-------------|-------------|----------|-------------------|
| Hailo-8     | 26 TOPS     | ~2.5 W  | M.2 Key B+M, mPCIe |
| Hailo-8L    | 13 TOPS     | ~1.5 W  | M.2 Key B+M, mPCIe |

Both modules connect over PCIe and are compatible with standard carrier boards
including Raspberry Pi 5 (via M.2 HAT) and NVIDIA Jetson carriers.

## Prerequisites

- Ubuntu 22.04 or later (x86_64 or aarch64)
- HailoRT — 4.x or 5.x
- Python ≥ 3.10
- HailoRT Python bindings — pip *distribution* name changed across majors,
  but the *importable module* name didn't:
  - HailoRT 4.x → `pip install hailo_platform` → `import hailo_platform`
  - HailoRT 5.x → wheel ships as `hailort-*.whl` (distribution name) but
    still installs a top-level `hailo_platform` package → `import hailo_platform`
  - The threewe SDK tries `hailo_platform` first, falls back to `hailort`.
- PCIe slot with the Hailo module physically installed; matching kernel
  driver loaded on the host so `/dev/hailo0` (H8 / H8L) or `/dev/h1x-0`
  (H10 / H15) appears.

## Recommended: install via the threewe sim container

For laptop development, install nothing on the host beyond the kernel
driver — the rest lives in the simulation container:

```bash
# 1. Make sure the host Hailo PCIe driver is loaded (one of):
sudo modprobe hailo_pci          # H8 / H8L
sudo modprobe hailo10_pci        # H10 / H15 — name varies by package
ls /dev/hailo0 /dev/h1x-0        # at least one should exist

# 2. Build + start the sim with Hailo passthrough.
#    Pick the override that matches your hardware family — docker compose
#    hard-fails if a declared /dev node doesn't exist on the host:
#      H10 / H15 → docker-compose.sim.hailo-h10.yml  (uses /dev/h1x-0)
#      H8  / H8L → docker-compose.sim.hailo-h8.yml   (uses /dev/hailo0)
docker compose -f docker-compose.sim.yml \
               -f docker-compose.sim.hailo-h10.yml \
               --profile gui up -d --build

# 3. Verify inside the container
docker exec -it threewe-sim hailortcli fw-control identify
```

The image's HailoRT version, device family, and architecture are
parameterized via build args. Defaults today: `HAILO_DEVICE=H10`,
`HAILO_VERSION=5.3.0`, `HAILO_ARCH=x86_64`. Override at build time, e.g.:

```bash
docker build \
    --build-arg HAILO_DEVICE=H8 \
    --build-arg HAILO_VERSION=4.23.0 \
    --build-arg HAILO_ARCH=x86_64 \
    -f docker/Dockerfile.sim -t threewe-sim .
```

Validated combinations today: **H10 × x86_64 × 5.3.0**. Wired but
unvalidated: H8 × x86_64, H10 × arm64, H8 × arm64. The install logic
lives in `docker/install-hailort.sh` — it auto-picks the matching `.deb`
and Python wheel from the artifact bundle published to
`dev-public.hailo.ai`.

## Manual installation (Ubuntu, host install)

Use this only if you cannot use the container path above. Substitute the
device / arch / Hailo version you need.

```bash
# 1. Pull the artifact bundle
curl -sSL https://dev-public.hailo.ai/scripts/common/artifacts_downloader.sh \
    -o /tmp/dl.sh && chmod +x /tmp/dl.sh
/tmp/dl.sh -d H10 -p hailort -v 5.3.0 -a x86_64 -o /tmp/hailo

# 2. Install the PCIe driver .deb (kernel module — host only)
sudo apt install -y /tmp/hailo/hailort-pcie-driver_5.3.0_all.deb

# 3. Install the user-space runtime .deb
sudo apt install -y /tmp/hailo/hailort_5.3.0_amd64.deb

# 4. Install Python bindings matching your Python version (cp310/cp311/cp312/cp313)
pip install /tmp/hailo/hailort-5.3.0-cp312-cp312-linux_x86_64.whl

# 5. Verify
hailortcli fw-control identify
```

## Model Compilation (ONNX to HEF)

Hailo models run in the proprietary HEF (Hailo Executable Format). Use the Dataflow
Compiler (DFC) to convert standard models:

```bash
# Install the Dataflow Compiler (requires Hailo Developer Zone access)
pip install hailo_dataflow_compiler

# Parse ONNX model
hailo parser onnx yolov8n.onnx

# Optimize and compile to HEF
hailo optimize yolov8n.har
hailo compiler yolov8n.har --hw-arch hailo8
# Output: yolov8n.hef
```

The resulting `.hef` file is what you pass to the ROS2 node via the `model_path` parameter.

## Sharing one NPU across multiple processes (ROS nodes, etc.)

Whether you need an extra service daemon to share the device across
processes depends on the Hailo silicon. This is verified from
`libhailort.so` itself; both sources agree.

| Device family | Multi-process mechanism | What you need to start |
|---|---|---|
| **Hailo-10H** | Native — the kernel driver + libhailort arbitrate access | Nothing. Each process opens `VDevice()` and they coexist on `/dev/h1x-0`. |
| **Hailo-8 / Hailo-8L / Hailo-15** | `hailort_service` userspace daemon | Start the daemon, then each client sets `multi_process_service=True` and shares a `group_id` |

For Hailo-10H inside the threewe sim container — including running the
ROS perception node and a Jupyter notebook against the same NPU at the
same time — there is nothing to install or launch. Just open VDevice
from each process.

For Hailo-8 inside the container (future support, not validated in this
PR), the install path is:
1. The 4.x `hailort_*.deb` ships `/usr/local/bin/hailort_service`, the
   `/etc/default/hailort_service` env config, and a systemd unit.
2. systemd is unavailable in the container — instead, launch the binary
   directly from `docker/sim_entrypoint.sh` before exec'ing the user
   command (background it; trap on shutdown).
3. Clients in the same group must pass `multi_process_service=True` and
   the same `group_id` when creating VDevice.

## ROS2 Node Usage

### Launch

```bash
ros2 launch robot_perception perception.launch.py \
  model_path:=/opt/models/yolov8n.hef \
  confidence_threshold:=0.6 \
  device_id:=0
```

### Parameters

| Parameter              | Type   | Default               | Description                          |
|------------------------|--------|-----------------------|--------------------------------------|
| `model_path`           | string | `""`                  | Path to compiled HEF model           |
| `confidence_threshold` | float  | `0.5`                 | Minimum detection confidence         |
| `device_id`            | int    | `0`                   | Hailo device index                   |
| `input_topic`          | string | `/camera/image_raw`   | Camera image subscription topic      |
| `output_topic`         | string | `/perception/detections` | Detection results publish topic   |

### Topics

| Topic                       | Type                           | Direction |
|-----------------------------|--------------------------------|-----------|
| `/camera/image_raw`         | `sensor_msgs/msg/Image`        | Subscribe |
| `/perception/detections`    | `vision_msgs/msg/Detection2DArray` | Publish |

## Example: YOLOv8n Object Detection Pipeline

1. Compile `yolov8n.onnx` to `yolov8n.hef` using the DFC workflow above
2. Place the HEF at `/opt/models/yolov8n.hef`
3. Launch camera and perception nodes:

```bash
ros2 launch robot_perception perception.launch.py model_path:=/opt/models/yolov8n.hef
```

4. Visualize detections in RViz2 or consume from downstream planning nodes

## Performance Expectations

| Model     | Accelerator | Latency (ms) | FPS   | Power  |
|-----------|-------------|--------------|-------|--------|
| YOLOv8n   | Hailo-8     | ~8           | ~120  | ~2.5 W |
| YOLOv8n   | Hailo-8L    | ~15          | ~65   | ~1.5 W |
| YOLOv8s   | Hailo-8     | ~14          | ~70   | ~2.8 W |

Actual performance depends on input resolution, batch size, and system thermal conditions.

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `hailortcli` reports "No devices found" | Check PCIe connection; run `lspci \| grep Hailo`; reload driver with `sudo modprobe hailo_pci` |
| `ModuleNotFoundError: No module named 'hailo_platform'` | The HailoRT wheel didn't install (or installed for the wrong Python version). Verify with `pip show hailort` — if installed, the wheel may not match your Python ABI; reinstall the wheel with the matching `cpXY` tag |
| Model fails to load | Verify HEF was compiled for the correct hardware arch (`hailo8` vs `hailo8l`) |
| Low FPS despite accelerator present | Check thermal throttling; ensure PCIe link is Gen3 x1 or better |
| Node runs in passthrough mode | `hailo_platform` is not installed or the module is not detected |
| Permission denied on device | Add user to `hailo` group: `sudo usermod -aG hailo $USER` and re-login |
