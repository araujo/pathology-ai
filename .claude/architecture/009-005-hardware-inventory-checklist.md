# SPEC-009 Unit 005 — Hardware Inventory Checklist (AGDX)

**Status:** Finalized in Unit 005-A (2026-12-04) for architecture review. **Not executed:** no AGDX access was used; nothing here has run on the target.
**Spec:** `.claude/specs/009-005-linux-multi-gpu-validation.md` §3 (facts F1–F15). **Runbook:** `.claude/architecture/009-agdx-deployment-runbook.md`.

**Rules**
- **Tier 1 is read-only.** It creates no file outside the operator's chosen output file and changes no setting. It never starts a CUDA context. It may run once the host owner allows read-only access.
- **Tier 2 creates a CUDA context.** It is part of the authorized validation session, not of planning.
- **Do not assume a topology.** The output decides how many GPUs, which models and how many hosts there are. If the GPUs live on several hosts, run the checklist on **each** host and treat each as an independent installation (multi-node is unsupported).
- **Redact before anything reaches the repository** (spec §10): hostnames, usernames, home paths, IPs and GPU UUIDs.

## Tier 1 — read-only (no GPU context)

**Unit 005-B operator script:** `.claude/architecture/009-005-B-tier1-inventory.sh` is the operator version of this tier. **Version 2 (2026-12-06)** includes the approved read-only addendum: every ancestor of the source and run-root candidates up to `/`, effective write access, ACLs, writable aliases and alternative access paths, mount options, deployment prerequisites, and a `--review` helper for the mandatory manual review of the sanitized file. Its sanitizer salts GPU UUIDs and replaces hosts, users, IPs and home paths, but is not sufficient without that manual review. The listing below is the original reference; where they differ, the script is authoritative.

Run as the validation user. Save the output to one file outside the repository, for example `~/agdx-inventory-$(date -u +%Y%m%dT%H%M%SZ).txt`, and redact it before sharing.

```bash
#!/usr/bin/env bash
# SPEC-009 Unit 005 Tier 1 inventory: read-only, no CUDA context. Missing tools print "absent".
set -u
section() { printf '\n===== %s =====\n' "$1"; }
try() { "$@" 2>&1 || echo "(exit $? or absent: $1)"; }

section "F1 OS, kernel, pidfd, boot id"
try cat /etc/os-release
try uname -srvmo
try cat /proc/sys/kernel/random/boot_id
python3 -c 'import os,sys; print("python", sys.version.split()[0], "pidfd_open:", hasattr(os, "pidfd_open"))' 2>&1
try cat /proc/sys/kernel/pid_max

section "F2 CPU, memory, NUMA"
try lscpu
try nproc
try free -g
try numactl --hardware

section "F3/F4 GPUs (nvidia-smi does not create a CUDA context)"
try nvidia-smi -L
try nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,compute_cap,memory.total,memory.used,driver_version,persistence_mode,compute_mode,mig.mode.current,ecc.mode.current,power.limit,clocks.max.sm --format=csv
try nvidia-smi -q -d COMPUTE,ECC
try cat /proc/driver/nvidia/version

section "F5 CUDA toolkit (informational; the torch wheel's CUDA is checked in Tier 2)"
try nvcc --version
ls -d /usr/local/cuda* 2>/dev/null || echo "no /usr/local/cuda*"
try nvidia-smi | head -5   # banner shows the driver's maximum supported CUDA version

section "F7 topology and interconnect"
try nvidia-smi topo -m
try nvidia-smi nvlink --status

section "F8/F9 storage and filesystems"
try df -hT
try lsblk -o NAME,SIZE,TYPE,FSTYPE,ROTA,MOUNTPOINT,MODEL
try findmnt -t nfs,nfs4,cifs,smb3,lustre,gpfs,beegfs,fuse,fuse.sshfs,ceph
mount | grep -Ei ' type (nfs|nfs4|cifs|smb3|lustre|gpfs|beegfs|ceph|fuse)' || echo "no network/FUSE mounts listed"

section "F10 existing GPU workloads"
try nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
ps -eo user,pid,etime,comm --sort=-etime | grep -Ei 'python|torch|cuda' | head -40 || true

section "F11 scheduler and containers"
for t in sbatch squeue sinfo srun qsub kubectl docker podman apptainer singularity enroot nvidia-container-cli; do
  printf '%-22s %s\n' "$t" "$(command -v "$t" || echo absent)"
done
try sinfo -N -l
try systemctl is-active slurmd docker containerd

section "F12/F13/F14 users, groups, namespaces"
try id
try getent group pathology-gpu
for d in /srv/pathology-ai /srv/pathology-ai/device-locks; do
  [ -e "$d" ] && stat -c '%n %A %U:%G %F' "$d" || echo "$d: absent"
done
[ -d /srv/pathology-ai/device-locks ] && stat -f -c '%n fs-type=%T' /srv/pathology-ai/device-locks
[ -d /srv/pathology-ai/device-locks ] && ls -la /srv/pathology-ai/device-locks | head -40
echo "PATHOLOGY_AI_DEVICE_LOCK_DIR=${PATHOLOGY_AI_DEVICE_LOCK_DIR-<unset>}"
echo "PATHOLOGY_AI_DEVICE_LOCK_MODE=${PATHOLOGY_AI_DEVICE_LOCK_MODE-<unset>}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>}"

section "F15 limits and time"
ulimit -n
try timedatectl show -p NTPSynchronized -p Timezone
```

**Notes**
- `findmnt -t … fuse` matches FUSE mounts; `infrastructure/filesystems.py` refuses network filesystem types and unknown types for run roots, stores and namespaces.
- `/srv/pathology-ai/device-locks` and the group `pathology-gpu` are the names proposed in the runbook. If the operator chooses other names, substitute them.
- `nvidia-smi --query-compute-apps` shows only processes the user may see. Ask the host owner for workloads of other users if the output looks empty while GPU memory is used.

## Tier 2 — inside the authorized session (creates a CUDA context)

**Tier 2 requires explicit execution authorization.** The script refuses to start unless `PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION` names an entry that resolves, inside its validity window, in the **committed** registry and whose campaign permits `runtime-inventory` (TASK-009-005-A §7). Run it from the installed project environment (runbook §2), as the validation user, on free GPUs only. It changes no setting outside its own process and writes nothing except its stdout.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0   # before CUDA starts (P1)
uv run python - <<'PY'
import json, os, platform, sys
from pathlib import Path
from infrastructure.authorizations import campaign_binding
name = os.environ.get("PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION")
if not name:
    sys.exit("Tier 2 refused: no hardware-validation authorization named")
c = campaign_binding(Path("."), name)    # raises if unknown, malformed or outside its window
if c is None or "runtime-inventory" not in c.operations:
    sys.exit("Tier 2 refused: the campaign does not permit runtime-inventory")
import torch                               # only now may a CUDA context be created
from plugins.models.runtime_profile import RuntimeProfileObserver
from plugins.models.numerics import NumericalContext
out = {"python": platform.python_version(), "torch": torch.__version__,
       "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
       "cuda_available": torch.cuda.is_available(), "device_count": torch.cuda.device_count(),
       "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "devices": []}
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    prof, where = RuntimeProfileObserver().observe(f"cuda:{i}", ("torch",))
    with NumericalContext(f"cuda:{i}") as ctx:        # strict-fp32@1 applied and read back
        settings = dict(ctx.attestation().numerics.settings)
    out["devices"].append({"index": i, "name": p.name, "capability": f"{p.major}.{p.minor}",
        "total_memory": p.total_memory, "uuid": where.physical_uuid,
        "profile_digest": prof.digest, "complete": prof.complete, "missing": list(prof.missing),
        "cublas": prof.cublas, "cuda_runtime": prof.cuda_runtime, "cudnn": prof.cudnn,
        "driver": prof.nvidia_driver, "strict_settings": settings})
print(json.dumps(out, indent=1, default=str))
PY
# Runtime device assignment, one fresh process per GPU (DEVICE_ASSIGNMENT_MISMATCH otherwise):
nvidia-smi --query-gpu=uuid,name --format=csv,noheader | while IFS=, read -r uuid name; do
  name="${name# }"
  CUDA_VISIBLE_DEVICES="$uuid" uv run python -m tests.hardware_scenarios assignment \
    "{\"uuid\": \"$uuid\", \"model\": \"$name\"}"
done
```

Tier 2 establishes: PyTorch CUDA availability; CUDA runtime, cuDNN and cuBLAS as seen by the locked wheel; compute capabilities; the effective execution profile per GPU (the `exact@2` fields); the strict numerical settings read back inside a real context; and the runtime device assignment. Record UUIDs only as salted hashes (`tests.hardware_support.redact` with `PATHOLOGY_AI_HW_REDACTION_SALT`).

## Facts to record (copy into the Unit 005 report, redacted)

| # | Fact | Value | Source |
|---|---|---|---|
| F1 | Distribution / kernel / pidfd / boot-id stable | | Tier 1 |
| F2 | CPU arch / cores / NUMA / RAM | | Tier 1 |
| F3 | GPUs: count; per GPU model, compute capability, memory, MIG, compute mode, ECC; UUID → placeholder | | Tier 1 |
| F4 | Driver | | Tier 1 |
| F5 | torch CUDA / cuDNN / cuBLAS (observer) | | Tier 2 |
| F6 | Locked torch wheel compatible with the driver | yes / no | Tier 1 + 2 |
| F7 | Topology / NVLink | | Tier 1 |
| F8 | Validation directory, its filesystem type (ext4/xfs), free space | | Tier 1 |
| F9 | Network mounts present (must be excluded) | | Tier 1 |
| F10 | GPUs free for the session | | Tier 1 + host owner |
| F11 | Scheduler / container runtime; how GPUs are granted | | Tier 1 + host owner |
| F12 | Two test accounts in one group | | Operator |
| F13 | Shared device-lock namespace: path, `2770`, setgid, group, local fs | | Tier 1 |
| F14 | Storage pools (`st_dev`) of run roots; one namespace for all ledgers on each pool | | Tier 1 + operator |
| F15 | `ulimit -n`, `pid_max`, NTP | | Tier 1 |

## Explicitly unsupported (stop and report if found)

- GPUs spread over several hosts, if the plan expects them to coordinate: multi-node.
- Run roots, stores, checkpoints or the lock namespace on network or FUSE filesystems.
- MIG-partitioned GPUs (`mig.mode.current = Enabled`) or vGPU, until assessed (Q-V12).
- Validation users whose processes run in different PID namespaces (separate containers) while sharing one lock namespace.
- A locked torch wheel whose CUDA build the driver does not support. Do not change the driver; report it.
