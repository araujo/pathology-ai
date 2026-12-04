#!/usr/bin/env bash
# SPEC-009 Unit 005-B — Tier 1 hardware inventory for one AGDX host. READ-ONLY.
#
# - Creates no CUDA compute context: only nvidia-smi queries (NVML), never torch, never a CUDA app.
# - Changes nothing: no installs, no writes except the two output files in $OUT_DIR (your home).
# - Assumes nothing about topology: if GPUs are spread over several hosts, run it on EACH host.
#
# Usage (as the validation user, on the host):
#   bash 009-005-B-tier1-inventory.sh            # writes ~/pai-tier1-<UTC>.raw.txt
# Review the raw file, then: PAI_SALT='<private salt>' bash 009-005-B-tier1-inventory.sh --sanitize <raw>
# and send ONLY the resulting .sanitized.txt file.
set -u
# ------------------------------------------------------------------ sanitize (run after reviewing RAW)
# Replaces hostnames, user names, home paths and IP addresses with placeholders, and GPU UUIDs with
# salted short hashes (the same scheme as tests/hardware_support.redact). Keep the salt private;
# the mapping never leaves the host.
#   PAI_SALT='<private salt>' bash 009-005-B-tier1-inventory.sh --sanitize ~/pai-tier1-<UTC>.raw.txt
sanitize() {
  local raw="$1" out="${1%.raw.txt}.sanitized.txt"
  : "${PAI_SALT:?set PAI_SALT to a private salt}"
  python3 - "$raw" "$out" <<'PY'
import hashlib, os, re, socket, sys, pwd
raw, out = sys.argv[1], sys.argv[2]
text = open(raw).read()
salt = os.environ["PAI_SALT"]
text = re.sub(r"GPU-[0-9a-fA-F-]{36}",
              lambda m: "h:" + hashlib.sha256((salt + m.group(0)).encode()).hexdigest()[:8], text)
text = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "<ip>", text)
host = socket.gethostname()
for name in sorted({host, host.split(".")[0]}, key=len, reverse=True):
    text = text.replace(name, "host-A")
users = sorted({p.pw_name for p in pwd.getpwall() if p.pw_uid >= 1000 and p.pw_name in text}, key=len, reverse=True)
for i, u in enumerate(users, 1):
    text = re.sub(rf"\b{re.escape(u)}\b", f"user-{i}", text)
text = text.replace(os.path.expanduser("~"), "<home>")
open(out, "w").write(text)
print("sanitized inventory:", out, "- review it, then send only this file")
PY
}
if [ "${1:-}" = "--sanitize" ]; then sanitize "${2:?raw file}"; exit $?; fi

# ------------------------------------------------------------------ inventory
OUT_DIR="${OUT_DIR:-$HOME}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RAW="$OUT_DIR/pai-tier1-$STAMP.raw.txt"
umask 077
s() { printf '\n===== %s =====\n' "$1"; }
r() { "$@" 2>&1 || echo "(unavailable: $1)"; }
{
s "META";               echo "tier1-version 1  utc $STAMP"
s "OS AND KERNEL";      r cat /etc/os-release; r uname -srmo; r cat /proc/sys/kernel/pid_max
                        python3 -c 'import os,sys;print("python",sys.version.split()[0],"pidfd_open",hasattr(os,"pidfd_open"))' 2>&1
s "CPU";                r lscpu; r nproc
s "MEMORY";             r free -g
s "NUMA";               r numactl --hardware
s "GPUS (nvidia-smi, no CUDA context)"
                        r nvidia-smi -L
                        r nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,compute_cap,memory.total,memory.used,driver_version,mig.mode.current,compute_mode,persistence_mode,ecc.mode.current --format=csv
                        r cat /proc/driver/nvidia/version
                        nvidia-smi 2>/dev/null | head -4   # banner: driver's maximum supported CUDA
s "GPU TOPOLOGY";       r nvidia-smi topo -m; r nvidia-smi nvlink --status
s "GPU WORKLOADS";      r nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
s "LOCAL STORAGE";      r df -hT -x tmpfs -x devtmpfs; r lsblk -o NAME,SIZE,TYPE,FSTYPE,ROTA,MOUNTPOINT
s "NETWORK / FUSE MOUNTS"
                        r findmnt -t nfs,nfs4,cifs,smb3,lustre,gpfs,beegfs,ceph,fuse,fuse.sshfs
s "SCHEDULER AND CONTAINERS"
                        for t in sbatch squeue sinfo srun qsub kubectl docker podman apptainer singularity enroot nvidia-container-cli; do
                          printf '%-22s %s\n' "$t" "$(command -v "$t" || echo absent)"; done
                        r sinfo -s
s "USERS, GROUPS, PERMISSIONS"
                        r id; r getent group pathology-gpu; r getent passwd pai-data
                        for d in /srv/pathology-ai /srv/pathology-ai/device-locks /srv/pathology-ai/sources /srv/pathology-ai/runs; do
                          [ -e "$d" ] && stat -c '%n %a %U:%G fs=%T' "$d" || echo "$d absent"; done
                        [ -d /srv/pathology-ai/sources ] && r getfacl -R -p /srv/pathology-ai/sources
                        echo "sudo -n (no password, list only):"; sudo -n -l 2>&1 | head -20
s "LIMITS AND TIME";    ulimit -n; r timedatectl show -p NTPSynchronized
} > "$RAW" 2>&1
echo "raw inventory: $RAW (do not send this file)"

