#!/usr/bin/env python3
"""Hardware telemetry profiler for Jetson Thor (CUDA 13.2).

Samples real CPU%, GPU%, Unified RAM delta (MB), VDD_GPU (W), and total board VIN (W)
via `tegrastats` and `nvidia-smi` across EmbodiedRT, NVIDIA TensorRT 10.16.2, and PyTorch 2.11.
"""

import glob
import os
import re
import subprocess
import threading
import time


def sample_telemetry(stop_evt: threading.Event, samples: list):
    ts = subprocess.Popen(
        ["tegrastats", "--interval", "150"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        while not stop_evt.is_set():
            line = ts.stdout.readline()
            if not line:
                break
            m_ram = re.search(r"RAM (\d+)/(\d+)MB", line)
            m_cpu = re.search(r"CPU \[([^\]]+)\]", line)
            m_gpu_w = re.search(r"VDD_GPU (\d+)mW", line)
            m_soc_w = re.search(r"VDD_CPU_SOC_MSS (\d+)mW", line)
            m_vin = re.search(r"VIN (\d+)mW", line)
            if m_ram and m_cpu and m_gpu_w and m_vin:
                cores = [int(x) for x in re.findall(r"(\d+)%@", m_cpu.group(1))]
                cpu_avg = sum(cores) / max(len(cores), 1)
                cpu_peak = max(cores) if cores else 0
                try:
                    gu = subprocess.check_output(
                        ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                        text=True,
                        timeout=1,
                    ).strip()
                    gpu_pct = float(gu)
                except Exception:
                    gpu_pct = 0.0
                samples.append(
                    {
                        "ram_mb": int(m_ram.group(1)),
                        "cpu_avg": cpu_avg,
                        "cpu_peak": cpu_peak,
                        "gpu_pct": gpu_pct,
                        "gpu_w": int(m_gpu_w.group(1)) / 1000.0,
                        "soc_w": int(m_soc_w.group(1)) / 1000.0 if m_soc_w else 0.0,
                        "vin_w": int(m_vin.group(1)) / 1000.0,
                    }
                )
    finally:
        ts.terminate()
        ts.wait()


def measure(label: str, cmd: list[str], env: dict | None = None):
    idle = []
    ev0 = threading.Event()
    t0 = threading.Thread(target=sample_telemetry, args=(ev0, idle))
    t0.start()
    time.sleep(0.5)
    ev0.set()
    t0.join()
    idle_ram = min(s["ram_mb"] for s in idle) if idle else 0

    samples = []
    ev = threading.Event()
    t = threading.Thread(target=sample_telemetry, args=(ev, samples))
    t.start()
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    p = subprocess.Popen(cmd, env=full_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    _out, _ = p.communicate()
    ev.set()
    t.join()

    active = [s for s in samples if s["gpu_w"] > 5.0]
    use = active[len(active) // 4 :] if len(active) >= 4 else (samples[2:] if len(samples) > 3 else samples)
    if not use:
        print(f"{label:<46} | NO SAMPLES (rc={p.returncode})")
        return

    peak_ram = max(s["ram_mb"] for s in samples)
    ram_delta = max(0, peak_ram - idle_ram)
    cpu_avg = sum(s["cpu_avg"] for s in use) / len(use)
    cpu_peak = max(s["cpu_peak"] for s in use)
    gpu_pct = sum(s["gpu_pct"] for s in use) / len(use)
    gpu_w = sum(s["gpu_w"] for s in use) / len(use)
    soc_w = sum(s["soc_w"] for s in use) / len(use)
    vin_w = sum(s["vin_w"] for s in use) / len(use)
    print(
        f"{label:<46} | CPU={cpu_avg:4.1f}% (1-core {cpu_peak:3d}%) | GPU={gpu_pct:5.1f}% | "
        f"RAM=+{ram_delta:4d} MB | VDD_GPU={gpu_w:5.1f}W | SoC={soc_w:4.1f}W | VIN={vin_w:5.1f}W (n={len(use)})"
    )


def main():
    bins = sorted(
        glob.glob("/home/robotic/EmbodiedRT/target/release/build/ert-paradigms/*/out/ert_paradigms-*")
        + glob.glob("/home/robotic/EmbodiedRT/target/release/deps/ert_paradigms-*"),
        key=os.path.getmtime,
    )
    ert_bin = [b for b in bins if os.access(b, os.X_OK) and not b.endswith(".d")][-1]
    trtexec = "/usr/src/tensorrt/bin/trtexec" if os.path.exists("/usr/src/tensorrt/bin/trtexec") else "/usr/bin/trtexec"
    pt_py = os.path.expanduser("~/.venvs/pytorch-cu132/bin/python")

    print("=== Jetson Thor Hardware Telemetry (tegrastats + nvidia-smi) ===")
    measure(
        "EmbodiedRT SmolVLA 16L (FP8-Mixed)",
        [ert_bin, "cuda_smolvla_real_weights_16layer_ode", "--nocapture"],
        {"ERT_USE_FP8": "1", "SMOLVLA_SAFETENSORS": "/home/robotic/models/smolvla_base/model.safetensors"},
    )
    measure(
        "TensorRT 10.16.2 SmolVLA 16L (FP16)",
        [trtexec, "--loadEngine=/tmp/trt_smolvla_16l.engine", "--useCudaGraph", "--duration=3", "--warmUp=500"],
    )
    measure(
        "EmbodiedRT GR00T N1.7 32L (FP8-E4M3)",
        [ert_bin, "cuda_groot_n17_real_32layer_dit_ode", "--nocapture"],
        {"ERT_USE_FP8": "1", "GROOT_N17_DIR": "/home/robotic/Isaac-GR00T/checkpoints/GR00T-N1.7-3B"},
    )
    measure(
        "EmbodiedRT GR00T N1.7 32L (BF16)",
        [ert_bin, "cuda_groot_n17_real_32layer_dit_ode", "--nocapture"],
        {"GROOT_N17_DIR": "/home/robotic/Isaac-GR00T/checkpoints/GR00T-N1.7-3B"},
    )
    measure(
        "TensorRT 10.16.2 GR00T N1.7 32L (FP16)",
        [trtexec, "--loadEngine=/tmp/trt_groot_32l.engine", "--useCudaGraph", "--duration=3", "--warmUp=500"],
    )
    measure(
        "EmbodiedRT pi0.5 18L (BF16)",
        [ert_bin, "cuda_pi05_real_18layer_expert_ode", "--nocapture"],
        {"PI05_SAFETENSORS": "/home/robotic/models/pi05_base/pi05_expert_real.safetensors"},
    )
    measure(
        "TensorRT 10.16.2 pi0.5 18L (FP16)",
        [trtexec, "--loadEngine=/tmp/trt_pi05_18l.engine", "--useCudaGraph", "--duration=3", "--warmUp=500"],
    )
    if os.path.exists(pt_py) and os.path.exists("/tmp/parity_pi05.py"):
        measure(
            "PyTorch 2.11 pi0.5 18L (BF16 Eager)",
            [pt_py, "/tmp/parity_pi05.py"],
        )
    measure(
        "EmbodiedRT Cosmos-Policy 28L (FP8-Mixed)",
        [ert_bin, "cuda_cosmos_policy_real_28layer_dit_ode", "--nocapture"],
        {"ERT_USE_FP8": "1", "COSMOS_SAFETENSORS": "/home/robotic/models/cosmos_policy/cosmos_policy_real.safetensors"},
    )
    measure(
        "EmbodiedRT Motubrain2.0-Nano 26L (MXFP8)",
        [ert_bin, "cuda_motubrain2_nano_real_26layer_action_ode", "--nocapture"],
        {"ERT_USE_MXFP8": "1", "MOTUS2_NANO_SAFETENSORS": "/home/robotic/models/motubrain2_nano/model.safetensors"},
    )


if __name__ == "__main__":
    main()
