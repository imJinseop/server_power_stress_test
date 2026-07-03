"""Stress all CPUs and GPUs while logging server input power to CSV."""

import csv
import os
import platform
import re
import shutil
import subprocess
import time
from datetime import datetime


DURATION_SECONDS = 60.0
SAMPLE_INTERVAL_SECONDS = 0.1
STARTUP_SECONDS = 10.0  # Time allowed for CUDA allocation and initialization

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD_DIR = os.path.join(HERE, ".stress_build")
CPU_SOURCE = os.path.join(HERE, "cpu_power_stress.c")
GPU_SOURCE = os.path.join(HERE, "gpu_power_stress.cu")
CPU_BINARY = os.path.join(BUILD_DIR, "cpu_power_stress")
GPU_BINARY = os.path.join(BUILD_DIR, "gpu_power_stress")


def authenticate_sudo():
    """Authenticate sudo before starting the measurement."""
    if subprocess.run(["sudo", "-v"]).returncode != 0:
        raise RuntimeError("sudo authentication failed")


def find_nvcc():
    """Find nvcc in PATH or a common CUDA installation directory."""
    candidates = [
        shutil.which("nvcc"),
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-13.0/bin/nvcc",
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    raise RuntimeError("CUDA nvcc was not found")


def build_if_needed(source, binary, command):
    """Compile only when the binary is missing or the source has changed."""
    if os.path.exists(binary) and os.path.getmtime(binary) >= os.path.getmtime(source):
        return
    print(f"[BUILD] {os.path.basename(binary)}")
    subprocess.run(command, check=True)


def build_stress_programs():
    """Build the native CPU and CUDA GPU stress programs."""
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc was not found")

    os.makedirs(BUILD_DIR, exist_ok=True)
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        cpu_flags = ["-mavx512f", "-mfma"]
    elif machine in ("aarch64", "arm64"):
        # Advanced SIMD and FP64 FMA are part of the AArch64 baseline ISA.
        cpu_flags = []
    else:
        raise RuntimeError(f"unsupported CPU architecture: {machine}")

    build_if_needed(
        CPU_SOURCE,
        CPU_BINARY,
        [gcc, "-O3", *cpu_flags, "-fopenmp", CPU_SOURCE, "-o", CPU_BINARY],
    )
    build_if_needed(
        GPU_SOURCE,
        GPU_BINARY,
        [find_nvcc(), "-O3", "-std=c++17", GPU_SOURCE, "-lcublas", "-o", GPU_BINARY],
    )


def read_dcmi_power():
    """Read current power and the sampling-period maximum reported by the BMC."""
    result = subprocess.run(
        ["sudo", "ipmitool", "dcmi", "power", "reading"],
        capture_output=True,
        text=True,
        check=True,
    )
    instant_match = re.search(
        r"Instantaneous power reading:\s+(\d+)\s+Watts", result.stdout
    )
    maximum_match = re.search(
        r"Maximum during sampling period:\s+(\d+)\s+Watts", result.stdout
    )
    if not instant_match or not maximum_match:
        raise RuntimeError("could not parse DCMI power reading")
    return int(instant_match.group(1)), int(maximum_match.group(1))


def log_power(duration, interval):
    """Sample power for the requested duration, save CSV, and print statistics."""
    samples = []
    start = time.monotonic()
    next_sample = start

    print(f"[LOGGER] Recording DCMI power for {duration:.1f} seconds")
    while True:
        elapsed = time.monotonic() - start
        if elapsed >= duration:
            break

        try:
            watts, dcmi_maximum = read_dcmi_power()
            samples.append((elapsed, watts, dcmi_maximum))
            print(
                f"[LOGGER] {elapsed:8.3f} s, {watts:4d} W "
                f"(DCMI reported max: {dcmi_maximum} W)"
            )
        except (RuntimeError, subprocess.CalledProcessError) as error:
            print(f"[LOGGER] {elapsed:8.3f} s, read failed: {error}")

        # Keep a steady interval while accounting for ipmitool execution time.
        next_sample += interval
        time.sleep(max(0.0, next_sample - time.monotonic()))

    if not samples:
        raise RuntimeError("no valid power samples were collected")

    powers = [watts for _, watts, _ in samples]
    dcmi_maximums = [maximum for _, _, maximum in samples]
    measured_maximum = max(powers)
    dcmi_reported_maximum = max(dcmi_maximums)
    conservative_maximum = max(measured_maximum, dcmi_reported_maximum)
    filename = os.path.join(
        HERE, f"dcmi_power_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    with open(filename, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "time_since_start_sec",
                "instantaneous_power_watts",
                "dcmi_maximum_during_sampling_period_watts",
            ]
        )
        writer.writerows(samples)

    print("\n===== Power Statistics =====")
    print(f"Samples : {len(powers)}")
    print(f"Min     : {min(powers)} W")
    print(f"Measured CSV max       : {measured_maximum} W")
    print(f"DCMI reported max      : {dcmi_reported_maximum} W")
    print(f"Conservative final max : {conservative_maximum} W")
    print(f"Average : {sum(powers) / len(powers):.2f} W")
    print(f"CSV     : {filename}")


def run_stress_test():
    """Start CPU and GPU workers together and log power during the run."""
    start_at = time.time() + STARTUP_SECONDS
    arguments = [str(start_at), str(DURATION_SECONDS)]

    cpu_process = subprocess.Popen([CPU_BINARY, *arguments])
    gpu_process = subprocess.Popen([GPU_BINARY, *arguments])

    try:
        # Both workers initialize internally and then wait until start_at.
        while time.time() < start_at:
            if cpu_process.poll() is not None or gpu_process.poll() is not None:
                raise RuntimeError("a stress worker exited during initialization")
            time.sleep(0.05)

        log_power(DURATION_SECONDS, SAMPLE_INTERVAL_SECONDS)
        cpu_return_code = cpu_process.wait()
        gpu_return_code = gpu_process.wait()
    finally:
        # Do not leave workers running after an error or Ctrl+C.
        for process in (cpu_process, gpu_process):
            if process.poll() is None:
                process.terminate()
                process.wait()

    if cpu_return_code != 0 or gpu_return_code != 0:
        raise RuntimeError(
            f"stress worker failed: CPU={cpu_return_code}, GPU={gpu_return_code}"
        )


def main():
    try:
        authenticate_sudo()
        build_stress_programs()
        print("=== Maximum CPU/GPU Power Stress ===")
        machine = platform.machine().lower()
        cpu_method = "AVX-512 FMA" if machine in ("x86_64", "amd64") else "ARM NEON FMA"
        print(f"[CPU] All online CPUs: {cpu_method}")
        print("[GPU] All CUDA GPUs: FP16 BMM [8, 8192, 8192]")
        run_stress_test()
        print("=== All tasks finished ===")
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"[ERROR] {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
