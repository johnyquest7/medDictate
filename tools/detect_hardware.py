#!/usr/bin/env python3
"""Detect system hardware and pick the optimal lossless MedDictate stack.

Pure standard library (runs before any pip packages are installed).
Used by both the Windows (install.ps1) and macOS (install.command / .pkg) installers.

Usage:
    python tools/detect_hardware.py               # print JSON hardware & tuning profile
    python tools/detect_hardware.py --summary     # print human-readable summary
    python tools/detect_hardware.py --write-config [--force-cpu] [--reconfigure]
"""
import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = APP_DIR / "config.json"


def _run(cmd, timeout=5):
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout, text=True)
        return out.strip()
    except Exception:  # noqa: BLE001
        return ""


def _parse_ver(text):
    nums = re.findall(r"\d+", text or "")
    if not nums:
        return [0, 0]
    if len(nums) == 1:
        return [int(nums[0]), 0]
    return [int(nums[0]), int(nums[1])]


def _detect_macos():
    arch = platform.machine().lower()
    rosetta = _run(["sysctl", "-n", "sysctl.proc_translated"]) == "1"
    has_arm64 = arch in ("arm64", "aarch64") or _run(["sysctl", "-n", "hw.optional.arm64"]) == "1" or rosetta
    ver_str = _run(["sw_vers", "-productVersion"]) or platform.mac_ver()[0]
    ver = _parse_ver(ver_str)
    cpu_brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "Apple Mac"
    phys = _run(["sysctl", "-n", "hw.physicalcpu"])
    logi = _run(["sysctl", "-n", "hw.logicalcpu"])
    mem_bytes = _run(["sysctl", "-n", "hw.memsize"])
    ram_gb = round(int(mem_bytes) / (1024 ** 3), 1) if mem_bytes.isdigit() else 0.0
    return {
        "os": "macos",
        "arch": "arm64" if has_arm64 else "x86_64",
        "is_rosetta": rosetta,
        "is_apple_silicon": has_arm64,
        "macos_version": ver,
        "macos_version_str": ver_str,
        "cpu_brand": cpu_brand,
        "physical_cores": int(phys) if phys.isdigit() else (os.cpu_count() or 4),
        "logical_cores": int(logi) if logi.isdigit() else (os.cpu_count() or 4),
        "ram_gb": ram_gb,
    }


def _detect_windows():
    arch = platform.machine().lower()
    norm_arch = "arm64" if arch in ("arm64", "aarch64") else "x86_64"
    cpu_brand = platform.processor() or "Windows CPU"
    ps_cpu = _run([
        "powershell", "-NoProfile", "-Command",
        "(Get-CimInstance Win32_Processor | Select-Object -First 1 Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress)"
    ])
    phys = 0
    logi = os.cpu_count() or 4
    if ps_cpu:
        try:
            d = json.loads(ps_cpu)
            if d.get("Name"):
                cpu_brand = str(d["Name"]).strip()
            if d.get("NumberOfCores"):
                phys = int(d["NumberOfCores"])
            if d.get("NumberOfLogicalProcessors"):
                logi = int(d["NumberOfLogicalProcessors"])
        except Exception:  # noqa: BLE001
            pass
    if not phys:
        phys = max(1, logi // 2) if logi >= 4 else logi

    ram_gb = 0.0
    try:
        class _MemStat(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = _MemStat()
        st.dwLength = ctypes.sizeof(_MemStat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            ram_gb = round(st.ullTotalPhys / (1024 ** 3), 1)
    except Exception:  # noqa: BLE001
        pass

    return {
        "os": "windows",
        "arch": norm_arch,
        "is_rosetta": False,
        "is_apple_silicon": False,
        "macos_version": [0, 0],
        "macos_version_str": "",
        "cpu_brand": cpu_brand,
        "physical_cores": phys,
        "logical_cores": logi,
        "ram_gb": ram_gb,
    }


def _detect_linux():
    arch = platform.machine().lower()
    norm_arch = "arm64" if arch in ("arm64", "aarch64") else "x86_64"
    cpu_brand = platform.processor() or "Linux CPU"
    phys = os.cpu_count() or 4
    logi = phys
    ram_gb = 0.0
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="ignore")
        m = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        if m:
            cpu_brand = m.group(1).strip()
        cores = set(re.findall(r"physical id\s*:\s*(\d+).*?core id\s*:\s*(\d+)", cpuinfo, re.S))
        if cores:
            phys = len(cores)
    except Exception:  # noqa: BLE001
        pass
    try:
        meminfo = Path("/proc/meminfo").read_text(errors="ignore")
        m = re.search(r"^MemTotal:\s*(\d+)\s*kB", meminfo, re.MULTILINE)
        if m:
            ram_gb = round(int(m.group(1)) / (1024 * 1024), 1)
    except Exception:  # noqa: BLE001
        pass
    return {
        "os": "linux",
        "arch": norm_arch,
        "is_rosetta": False,
        "is_apple_silicon": False,
        "macos_version": [0, 0],
        "macos_version_str": "",
        "cpu_brand": cpu_brand,
        "physical_cores": phys,
        "logical_cores": logi,
        "ram_gb": ram_gb,
    }


def _detect_nvidia_gpu():
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi and sys.platform == "win32":
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if cand.is_file():
            nvsmi = str(cand)
    if not nvsmi:
        return None
    out = _run([
        nvsmi,
        "--query-gpu=name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return None
    # Pick GPU with highest compute capability / VRAM if multi-GPU
    best = None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        name, vram_s, drv, cc_s = parts[0], parts[1], parts[2], parts[3]
        try:
            vram_mb = int(float(vram_s))
        except ValueError:
            vram_mb = 0
        cc = _parse_ver(cc_s)
        cand = {
            "vendor": "nvidia",
            "name": name,
            "vram_mb": vram_mb,
            "driver": drv,
            "driver_ver": _parse_ver(drv),
            "compute_cap": cc,
        }
        if best is None or (cand["compute_cap"], cand["vram_mb"]) > (best["compute_cap"], best["vram_mb"]):
            best = cand
    return best


def recommend_profile(hw, gpu, force_cpu=False):
    """Choose the fastest lossless hardware backend & tuning profile."""
    os_name = hw["os"]
    phys = hw.get("physical_cores", 4)

    # 1. macOS Apple Silicon -> Native MLX BF16 (macOS >= 13.5) or MPS fallback
    if os_name == "macos" and hw.get("is_apple_silicon") and not force_cpu:
        ver = hw.get("macos_version", [0, 0])
        ver_str = hw.get("macos_version_str") or f"{ver[0]}.{ver[1]}"
        if tuple(ver) >= (13, 5):
            return {
                "backend": "mlx",
                "torch_index": "default",
                "install_mlx": True,
                "install_onnx": False,
                "export_onnx": False,
                "config": {
                    "device": "auto",
                    "precision": "bf16",
                    "beam_width": 32,
                    "stream_while_recording": True,
                },
                "reason": (
                    f"{hw['cpu_brand']} (macOS {ver_str}) -> Native Apple Silicon MLX BF16 "
                    "+ FastCTCDecoder (beam 32) + live chunk streaming"
                ),
            }
        return {
            "backend": "mps",
            "torch_index": "default",
            "install_mlx": False,
            "install_onnx": False,
            "export_onnx": False,
            "config": {
                "device": "auto",
                "precision": "fp32",
                "beam_width": 16,
                "stream_while_recording": True,
            },
            "reason": (
                f"{hw['cpu_brand']} (macOS {ver_str} < 13.5) -> Apple GPU MPS FP32 "
                "(upgrade to macOS 13.5+ for native MLX) + live chunk streaming"
            ),
        }

    # 2. NVIDIA GPU (Windows / Linux)
    if gpu and gpu.get("vendor") == "nvidia" and not force_cpu:
        cc = tuple(gpu.get("compute_cap", [0, 0]))
        vram = gpu.get("vram_mb", 0)
        drv = tuple(gpu.get("driver_ver", [0, 0]))
        if cc >= (7, 5) and vram >= 2048:
            # Ampere+ (RTX 30xx/40xx/50xx, CC >= 8.0) supports native BF16; Turing (RTX 20xx, CC 7.5) uses FP32
            prec = "bf16" if cc >= (8, 0) else "fp32"
            # CUDA 12.8 wheel works best on driver >= 570; driver 525-569 uses CUDA 12.4 wheel
            if drv[0] > 0 and drv < (525, 0):
                # Very old driver: fall through to ONNX CPU with a clear explanation
                pass
            else:
                torch_idx = "cu124" if (drv[0] > 0 and drv < (570, 0)) else "cu128"
                vram_gb = round(vram / 1024, 1)
                return {
                    "backend": "cuda",
                    "torch_index": torch_idx,
                    "install_mlx": False,
                    "install_onnx": False,
                    "export_onnx": False,
                    "config": {
                        "device": "auto",
                        "precision": prec,
                        "beam_width": 32,
                        "stream_while_recording": True,
                    },
                    "reason": (
                        f"{gpu['name']} ({vram_gb} GB, CC {cc[0]}.{cc[1]}, driver {gpu['driver']}) -> "
                        f"CUDA ({torch_idx}) {prec.upper()} + FastCTCDecoder (beam 32) + live chunk streaming"
                    ),
                }

    # 3. CPU-only (Windows laptop, Intel Mac, Linux CPU, or --force-cpu) -> Lossless ONNX FP32
    beam = 16 if phys >= 8 else 8
    note = ""
    if force_cpu:
        note = " [CPU forced]"
    elif gpu and gpu.get("vendor") == "nvidia":
        note = f" [NVIDIA {gpu['name']} driver/CC unsupported for CUDA]"
    return {
        "backend": "onnx-cpu",
        "torch_index": "cpu" if os_name != "macos" else "default",
        "install_mlx": False,
        "install_onnx": True,
        "export_onnx": True,
        "config": {
            "device": "cpu" if force_cpu else "auto",
            "precision": "fp32",
            "use_onnx_cpu": True,
            "beam_width": beam,
            "stream_while_recording": True,
        },
        "reason": (
            f"{hw['cpu_brand']} ({phys} physical cores){note} -> "
            f"Lossless ONNX Runtime FP32 CPU + FastCTCDecoder (beam {beam}) + live chunk streaming"
        ),
    }


def detect(force_cpu=False):
    if sys.platform == "darwin":
        hw = _detect_macos()
        gpu = {"vendor": "apple", "name": hw["cpu_brand"]} if hw["is_apple_silicon"] else None
    elif sys.platform == "win32":
        hw = _detect_windows()
        gpu = _detect_nvidia_gpu()
    else:
        hw = _detect_linux()
        gpu = _detect_nvidia_gpu()

    rec = recommend_profile(hw, gpu, force_cpu=force_cpu)
    return {"hardware": hw, "gpu": gpu, "recommended": rec}


def write_config(profile, reconfigure=False, config_path=CONFIG_PATH):
    """Write hardware-tuned defaults to config.json while preserving user settings."""
    # Load DEFAULT_CONFIG if meddictate is importable, else keep minimal base
    base = {}
    try:
        if str(APP_DIR) not in sys.path:
            sys.path.insert(0, str(APP_DIR))
        from meddictate import DEFAULT_CONFIG
        base = dict(DEFAULT_CONFIG)
    except Exception:  # noqa: BLE001
        pass

    existing = {}
    if config_path.is_file():
        try:
            existing = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            existing = {}

    tuned = profile["recommended"]["config"]
    merged = dict(base)
    if reconfigure:
        # Preserve personal settings (hotkeys, sounds, UI, etc.) and refresh hardware keys
        merged.update(existing)
        merged.update(tuned)
    else:
        # Fresh keys get tuned defaults; existing user overrides are kept
        merged.update(tuned)
        merged.update(existing)

    config_path.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return merged


def main():
    p = argparse.ArgumentParser(description="Detect system hardware and optimal MedDictate settings.")
    p.add_argument("--force-cpu", action="store_true", help="Force CPU + ONNX Runtime FP32 profile")
    p.add_argument("--summary", action="store_true", help="Print a human-readable summary")
    p.add_argument("--write-config", action="store_true", help="Write optimal defaults to config.json")
    p.add_argument("--reconfigure", action="store_true", help="Overwrite hardware keys in existing config.json")
    args = p.parse_args()

    profile = detect(force_cpu=args.force_cpu)
    if args.write_config:
        write_config(profile, reconfigure=args.reconfigure)

    if args.summary:
        hw = profile["hardware"]
        rec = profile["recommended"]
        print(f"System : {hw['os']} ({hw['arch']}), {hw['cpu_brand']}, "
              f"{hw['physical_cores']} cores, {hw['ram_gb']} GB RAM")
        if hw.get("is_rosetta"):
            print("Notice : Running under Rosetta 2 on Apple Silicon (installer will switch to native arm64)")
        print(f"Profile: {rec['backend']}  |  {rec['reason']}")
    else:
        print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
