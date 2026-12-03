"""The runtime observer: observed execution profiles and placements (SPEC-009 Unit 002).

This is the **only** production source of `ExecutionProfile`s. Every value is read from the
runtime that executes the numerics, never from configuration. An applicable value that cannot be
observed, or that is observed ambiguously, is recorded as `unknown`. That makes the profile
incomplete, and v2 writers refuse it (fail closed).

Observation never changes runtime state: no TF32 flag, determinism setting, RNG or thread count
is modified. The numerics are reported with status `observed` and policy `unenforced`; enforcing
them belongs to SPEC-009 Unit 003. torch is imported only when it is one of the frameworks.

Sources:
- CPU: ISA (`platform.machine`); SIMD features (numpy's baseline and dispatch, torch's CPU
  capability); CPU model (`sysctl` on macOS, `/proc/cpuinfo` on Linux); BLAS backends (numpy
  build configuration, torch `BLAS_INFO`); the configured thread settings (torch thread pools
  and the BLAS/OpenMP thread variables). These are configuration, not measured BLAS
  parallelism.
- MPS: Apple chip (`sysctl machdep.cpu.brand_string`); complete macOS version and build
  (`sysctl kern.osproductversion`, `kern.osversion`).
- CUDA: exact GPU model and compute capability of the *selected* device; `torch.version.cuda`;
  the cuDNN version reported by the loaded library; the cuBLAS version of the library this
  process actually loaded (`cublasGetProperty`, Linux); the NVIDIA driver from
  `/proc/driver/nvidia/version` and `nvidia-smi`, which must agree.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import os
import platform
import re
import socket
import subprocess
from pathlib import Path
from typing import Any

from domain.errors import NumericalPolicyError
from domain.execution import (
    EXECUTION_PROFILE_SCHEMA,
    EXECUTION_PROFILE_SCHEMA_V2,
    NUMERICS_UNENFORCED,
    UNKNOWN,
    ExecutionPlacement,
    ExecutionProfile,
    NumericsAttestation,
    NumericsProfile,
    NumericsStatus,
    ProfileSource,
)
from domain.foundation import DeviceKind, parse_device

THREAD_VARIABLES = (
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return UNKNOWN


def _run(*argv: str) -> str | None:
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip()
    return text if out.returncode == 0 and text else None


def _sysctl(name: str) -> str:
    return _run("sysctl", "-n", name) or UNKNOWN


def _cpu_model() -> str:
    if platform.system() == "Darwin":
        return _sysctl("machdep.cpu.brand_string")
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition(":")
            if key.strip() in ("model name", "Model") and value.strip():
                return value.strip()
    except OSError:
        pass
    return UNKNOWN


def _numpy_config() -> dict[str, Any]:
    import numpy as np

    try:
        cfg = np.show_config(mode="dicts")
    except Exception:  # an older or unusual build: every derived value becomes unknown
        return {}
    return dict(cfg) if isinstance(cfg, dict) else {}


def _isa_features(torch: Any | None) -> tuple[tuple[str, str], ...]:
    simd = _numpy_config().get("SIMD Extensions", {})
    baseline, found = simd.get("baseline"), simd.get("found")
    out = [
        ("numpy.simd_baseline", ",".join(sorted(baseline)) if baseline else UNKNOWN),
        ("numpy.simd_dispatch", ",".join(sorted(found)) if found is not None else UNKNOWN),
    ]
    if torch is not None:
        try:
            out.append(("torch.cpu_capability", str(torch.backends.cpu.get_cpu_capability())))
        except Exception:
            out.append(("torch.cpu_capability", UNKNOWN))
    return tuple(sorted((k, v or "none") for k, v in out))


def _blas(torch: Any | None) -> tuple[tuple[str, str], ...]:
    blas = _numpy_config().get("Build Dependencies", {}).get("blas", {})
    out = [("numpy", str(blas.get("name") or UNKNOWN))]
    if torch is not None:
        found = re.search(r"BLAS_INFO=([^,\s]+)", torch.__config__.show())
        out.append(("torch", found.group(1) if found else UNKNOWN))
    return tuple(sorted(out))


def _threads(torch: Any | None) -> tuple[tuple[str, str], ...]:
    out = [(f"env.{v}", os.environ.get(v, "unset")) for v in THREAD_VARIABLES]
    if torch is not None:
        out.append(("torch.num_threads", str(torch.get_num_threads())))
        out.append(("torch.num_interop_threads", str(torch.get_num_interop_threads())))
    return tuple(sorted(out))


def _flag(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value) if value is not None and str(value) else UNKNOWN


def _numerics(torch: Any | None, cuda: bool) -> NumericsProfile:
    settings: list[tuple[str, str]] = []
    if torch is not None:
        b = torch.backends
        reads: list[tuple[str, Any]] = [
            ("deterministic_algorithms", torch.are_deterministic_algorithms_enabled),
            ("float32_matmul_precision", torch.get_float32_matmul_precision),
            ("fp32_precision_global", lambda: b.fp32_precision),
        ]
        if cuda:
            reads += [
                (
                    "cublas_workspace_config",
                    lambda: os.environ.get("CUBLAS_WORKSPACE_CONFIG", "unset"),
                ),
                ("cudnn_benchmark", lambda: b.cudnn.benchmark),
                ("cudnn_conv_fp32_precision", lambda: b.cudnn.conv.fp32_precision),
                ("cudnn_deterministic", lambda: b.cudnn.deterministic),
                ("cudnn_rnn_fp32_precision", lambda: b.cudnn.rnn.fp32_precision),
                ("matmul_fp32_precision", lambda: b.cuda.matmul.fp32_precision),
            ]
        for key, read in reads:
            try:
                settings.append((key, _flag(read())))
            except Exception:
                settings.append((key, UNKNOWN))
    return NumericsProfile(NUMERICS_UNENFORCED, NumericsStatus.OBSERVED, tuple(sorted(settings)))


def _driver(uuid: str | None) -> str:
    """The NVIDIA driver from every available source; ambiguity or absence gives `unknown`."""
    seen: set[str] = set()
    try:
        text = Path("/proc/driver/nvidia/version").read_text(encoding="utf-8")
        found = re.search(r"Kernel Module(?: for [^\s]+)?\s+([0-9][0-9.]+)", text)
        if found:
            seen.add(found.group(1))
    except OSError:
        pass
    smi = _run("nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader")
    if smi:
        rows = [tuple(c.strip() for c in line.split(",")) for line in smi.splitlines()]
        mine = [r[1] for r in rows if len(r) == 2 and (uuid is None or r[0] == uuid)]
        seen.update(mine or [r[1] for r in rows if len(r) == 2])
    return seen.pop() if len(seen) == 1 else UNKNOWN


def _cublas(torch: Any, device: Any) -> str:
    """The cuBLAS this process loaded (Linux): a single library answering cublasGetProperty."""
    try:
        a = torch.ones((2, 2), device=device)
        (a @ a).sum().item()  # loads cuBLAS; changes no setting
        maps = Path("/proc/self/maps").read_text(encoding="utf-8")
    except Exception:
        return UNKNOWN
    paths = {m for m in re.findall(r"(/\S*libcublas\.so[.\d]*)", maps)}
    if len(paths) != 1:
        return UNKNOWN
    try:
        lib = ctypes.CDLL(paths.pop())
        parts = []
        for prop in (0, 1, 2):  # MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL
            value = ctypes.c_int()
            if lib.cublasGetProperty(prop, ctypes.byref(value)) != 0:
                return UNKNOWN
            parts.append(str(value.value))
        return ".".join(parts)
    except (OSError, AttributeError):
        return UNKNOWN


class RuntimeProfileObserver:
    """Observes the device a run will use. See the module docstring for every source."""

    def observe(
        self,
        device: str,
        frameworks: tuple[str, ...],
        attestation: NumericsAttestation | None = None,
    ) -> tuple[ExecutionProfile, ExecutionPlacement]:
        """Observed numerics (`execution-profile/1`), or, with a current attestation from the
        active numerical context, its enforced numerics (`execution-profile/2`)."""
        kind, index = parse_device(device)
        if attestation is not None:
            from plugins.models.numerics import is_current

            if attestation.device != device or not is_current(attestation):
                raise NumericalPolicyError(
                    "the numerical attestation is stale, inactive or for another device"
                )
        names = sorted({"numpy", *frameworks})
        torch: Any | None = None
        if "torch" in names:
            try:
                import torch as _torch

                torch = _torch
            except ModuleNotFoundError:
                torch = None
        versions = tuple((n, _version(n)) for n in names)
        cpu, mps, cuda = kind is DeviceKind.CPU, kind is DeviceKind.MPS, kind is DeviceKind.CUDA
        model, capability = _cpu_model(), None
        cuda_runtime = cudnn = cublas = driver = None
        uuid = pci = None
        if mps:
            model = _sysctl("machdep.cpu.brand_string")
        if cuda:
            model, capability = UNKNOWN, UNKNOWN
            cuda_runtime = cudnn = cublas = UNKNOWN
            if torch is not None and torch.cuda.is_available():
                i = index if index is not None else torch.cuda.current_device()
                props = torch.cuda.get_device_properties(i)
                model = str(props.name).strip() or UNKNOWN
                capability = f"{props.major}.{props.minor}"
                cuda_runtime = str(torch.version.cuda or UNKNOWN)
                v = torch.backends.cudnn.version()
                cudnn = str(v) if v else UNKNOWN
                cublas = _cublas(torch, torch.device("cuda", i))
                uuid = str(getattr(props, "uuid", "")) or None
                bus = [
                    getattr(props, a, None)
                    for a in ("pci_domain_id", "pci_bus_id", "pci_device_id")
                ]
                ids = [b for b in bus if isinstance(b, int)]
                pci = "{:04x}:{:02x}:{:02x}".format(*ids) if len(ids) == 3 else None
            driver = _driver(uuid)
        os_version = None
        if mps:
            product, build = _sysctl("kern.osproductversion"), _sysctl("kern.osversion")
            os_version = UNKNOWN if UNKNOWN in (product, build) else f"{product} ({build})"
        profile = ExecutionProfile(
            source=ProfileSource.RUNTIME,
            device_kind=kind.value,
            isa=platform.machine() or UNKNOWN,
            isa_features=_isa_features(torch),
            os_family=platform.system().lower() or UNKNOWN,
            os_version=os_version,
            accelerator_model=model,
            compute_capability=capability,
            frameworks=versions,
            blas=_blas(torch) if cpu else (),
            thread_config=_threads(torch) if cpu else (),
            cuda_runtime=cuda_runtime,
            cudnn=cudnn,
            cublas=cublas,
            nvidia_driver=driver,
            numerics=_numerics(torch, cuda) if attestation is None else attestation.numerics,
            schema_version=EXECUTION_PROFILE_SCHEMA
            if attestation is None
            else EXECUTION_PROFILE_SCHEMA_V2,
        )
        placement = ExecutionPlacement(
            device=device,
            physical_uuid=uuid,
            pci_bus_id=pci,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            hostname=socket.gethostname(),
            worker_id=os.environ.get("PATHOLOGY_AI_WORKER_ID"),
            pid=os.getpid(),
            nvidia_driver=driver,
        )
        return profile, placement
