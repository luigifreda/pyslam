"""Small, dependency-free CPU/GPU idle check shared by the paper figure jobs."""

import json
import os
from pathlib import Path
import subprocess
import time


LIMITS = {
    "load_1m": 2.0,
    "load_5m": 4.0,
    "cpu_busy_percent": 15.0,
    "cpu_pressure_avg10": 5.0,
    "gpu_free_mib": 9216,
}


def cpu_ticks():
    fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:9]
    values = [int(x) for x in fields]
    return sum(values), values[3] + values[4]


def observe(interval=1.0):
    total0, idle0 = cpu_ticks()
    time.sleep(interval)
    total1, idle1 = cpu_ticks()
    busy = 100.0 * (1.0 - (idle1 - idle0) / max(1, total1 - total0))
    pressure = Path("/proc/pressure/cpu").read_text().splitlines()[0].split()
    pressure = float(dict(x.split("=", 1) for x in pressure[1:])["avg10"])
    result = dict(
        observed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        load_averages=list(os.getloadavg()),
        available_cpus=len(os.sched_getaffinity(0)),
        cpu_busy_percent=round(busy, 2),
        cpu_pressure_avg10=pressure,
    )
    try:
        data = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.free,memory.total",
             "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT, timeout=10,
        )
        gpus = [[float(x.strip()) for x in line.split(",")] for line in data.splitlines() if line.strip()]
        # The reconstruction wrapper uses cuda:0. Never infer that a missing reading means idle.
        gpu = next(row for row in gpus if row[0] == 0)
        result["gpu"] = dict(index=0, utilization_percent=gpu[1], free_mib=gpu[2], total_mib=gpu[3])
        active = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT, timeout=10,
        )
        result["gpu_compute_pids"] = [int(x.strip()) for x in active.splitlines() if x.strip()]
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as error:
        result["gpu_error"] = str(error)
    result["reasons"] = reasons(result)
    result["idle"] = not result["reasons"]
    return result


def reasons(sample):
    failed = []
    for key, value in (("load_1m", sample["load_averages"][0]),
                       ("load_5m", sample["load_averages"][1]),
                       ("cpu_busy_percent", sample["cpu_busy_percent"]),
                       ("cpu_pressure_avg10", sample["cpu_pressure_avg10"])):
        if value > LIMITS[key]:
            failed.append(f"{key}={value:.2f} exceeds {LIMITS[key]}")
    if "gpu_error" in sample:
        failed.append("GPU load unavailable")
    elif "gpu" not in sample:
        failed.append("GPU load unavailable")
    else:
        # GPU utilization is recorded but not gated: it includes the desktop (Xorg, compositor),
        # which keeps it well above zero during an interactive session. Other compute work
        # shows up as a compute process or as used memory.
        if sample["gpu"]["free_mib"] < LIMITS["gpu_free_mib"]:
            failed.append("GPU has less than 9 GiB free")
        if sample.get("gpu_compute_pids"):
            failed.append("another GPU compute process is present")
    return failed


if __name__ == "__main__":
    sample = observe()
    print(json.dumps(sample, indent=2))
    raise SystemExit(0 if sample["idle"] else 75)
