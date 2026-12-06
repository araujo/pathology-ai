#!/usr/bin/env bash
# SPEC-009 Unit 005-B — Tier 1 hardware inventory for one AGDX host. READ-ONLY.
#
# - Creates no CUDA compute context: only nvidia-smi queries (NVML), never torch, never a CUDA app.
# - Changes nothing: no installs, no writes except the output files in $OUT_DIR (your home).
# - Assumes nothing about topology: if GPUs are spread over several hosts, run it on EACH host.
# - Version 2 (2026-12-06) adds the read-only addendum approved in TASK-009-005-B review
#   (report §3.3): ancestors of the source and run-root candidates, effective write access, ACLs,
#   writable aliases, mount options, deployment prerequisites, and a manual-review helper.
#
# Usage (as the intended validation user, on the host):
#   bash 009-005-B-tier1-inventory.sh            # writes ~/pai-tier1-<UTC>.raw.txt
# Optional, space-separated candidate paths (defaults shown):
#   PAI_SOURCE_CANDIDATES="/srv/pathology-ai/sources"   WSI source locations to assess
#   PAI_RUN_CANDIDATES="$HOME"                         run-root / --basetemp locations to assess
# Review the raw file, then: PAI_SALT='<private salt>' bash 009-005-B-tier1-inventory.sh --sanitize <raw>
# then complete the manual review it prints, and send ONLY the resulting .sanitized.txt file.
set -u
# ------------------------------------------------------------------ sanitize (run after reviewing RAW)
# Replaces hostnames, user names, home paths and IP addresses with placeholders, and GPU UUIDs with
# salted short hashes (the same scheme as tests/hardware_support.redact). Keep the salt private;
# the mapping never leaves the host. Use ONE salt for all hosts and keep it for the campaign.
#   PAI_SALT='<private salt>' bash 009-005-B-tier1-inventory.sh --sanitize ~/pai-tier1-<UTC>.raw.txt
# The automatic redaction is NOT sufficient on its own (report §3.2): directory-service (LDAP/SSSD)
# accounts, system accounts, other hostnames (NFS servers, Slurm nodes), domains and group names
# can survive. The helper below lists candidates; the operator replaces every hit by hand.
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
print("sanitized inventory:", out)
PY
  manual_review "$out"
}
# Read-only: prints identifiers that may have survived redaction. Changes nothing.
manual_review() {
  local f="$1" me fq dom
  me="$(id -un)"; fq="$(hostname -f 2>/dev/null || hostname)"; dom="${fq#*.}"
  echo
  echo "MANUAL REVIEW REQUIRED before sending $f — replace every hit below by a placeholder"
  echo "(user-N, host-B, nfs-server-1, <domain>, <group>), or delete the line. If in doubt, send less."
  printf '%s\n' "$me" "$(hostname -s 2>/dev/null)" "$fq" "$dom" | sort -u | while IFS= read -r w; do
    [ -n "$w" ] && grep -n -F -- "$w" "$f" | sed "s|^|  [identifier '$w'] |" | head -20
  done
  grep -n -E '[A-Za-z0-9.-]+:/[^ ]*' "$f" | sed 's|^|  [remote mount source] |' | head -20
  grep -n -E '^(uid|groups)=|groups=' "$f" | sed 's|^|  [group names] |' | head -5
  grep -n -E 'NodeName|PARTITION|[a-z]+[0-9]+\[' "$f" | sed 's|^|  [scheduler nodes] |' | head -10
  grep -n -E '/home/[A-Za-z0-9._-]+|/data/[A-Za-z0-9._-]+' "$f" | sed 's|^|  [user path] |' | head -20
  echo "Never send the RAW file or the salt."
}
if [ "${1:-}" = "--sanitize" ]; then sanitize "${2:?raw file}"; exit $?; fi
if [ "${1:-}" = "--review" ]; then manual_review "${2:?sanitized file}"; exit 0; fi

# ------------------------------------------------------------------ inventory
OUT_DIR="${OUT_DIR:-$HOME}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RAW="$OUT_DIR/pai-tier1-$STAMP.raw.txt"
SOURCES="${PAI_SOURCE_CANDIDATES:-/srv/pathology-ai/sources}"
RUNS="${PAI_RUN_CANDIDATES:-$HOME}"
umask 077
s() { printf '\n===== %s =====\n' "$1"; }
r() { "$@" 2>&1 || echo "(unavailable: $1)"; }
# Every ancestor of a path, from the path itself up to /.
ancestors() { local p="$1"; while :; do echo "$p"; [ "$p" = / ] && break; p="$(dirname "$p")"; done; }
# Owner, group, mode, link count, filesystem, device, effective access of the CALLING user (access(2)).
describe() {
  local p="$1"
  if [ -e "$p" ]; then
    printf '%s  %s  readable=%s writable=%s\n' "$(stat -c '%n mode=%a owner=%U:%G links=%h fs=%T dev=%d' "$p")" \
      "$(findmnt -no FSTYPE,OPTIONS -T "$p" 2>/dev/null | tr -s ' ' ' ')" \
      "$([ -r "$p" ] && echo yes || echo no)" "$([ -w "$p" ] && echo YES || echo no)"
  else echo "$p absent"; fi
}
{
s "META";               echo "tier1-version 2  utc $STAMP"
s "OS AND KERNEL";      r cat /etc/os-release; r uname -srmo; r cat /proc/sys/kernel/pid_max
                        python3 -c 'import os,sys;print("python",sys.version.split()[0],"pidfd_open",hasattr(os,"pidfd_open"))' 2>&1
                        [ -r /proc/sys/kernel/random/boot_id ] && echo "boot_id readable"
s "CPU";                r lscpu; r nproc
s "MEMORY";             r free -g
s "NUMA";               r numactl --hardware
s "GPUS (nvidia-smi, no CUDA context)"
                        r nvidia-smi -L
                        r nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,compute_cap,memory.total,memory.used,driver_version,mig.mode.current,compute_mode,persistence_mode,ecc.mode.current --format=csv
                        r cat /proc/driver/nvidia/version
                        nvidia-smi 2>/dev/null | head -4   # banner: driver's MAXIMUM supported CUDA (not runtime compatibility)
s "GPU TOPOLOGY";       r nvidia-smi topo -m; r nvidia-smi nvlink --status
s "GPU WORKLOADS";      r nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
s "LOCAL STORAGE";      r df -hT -x tmpfs -x devtmpfs; r lsblk -o NAME,SIZE,TYPE,FSTYPE,ROTA,MOUNTPOINT
                        echo "local mounts with options:"
                        r findmnt -rno TARGET,FSTYPE,OPTIONS -t ext4,xfs,tmpfs,overlay,btrfs,zfs,virtiofs
                        echo "/tmp (pytest default basetemp):"; r findmnt -no FSTYPE,OPTIONS -T /tmp; r df -hT /tmp
s "NETWORK / FUSE MOUNTS"
                        r findmnt -t nfs,nfs4,cifs,smb3,lustre,gpfs,beegfs,ceph,fuse,fuse.sshfs
                        echo "every FUSE subtype:"; findmnt -rno TARGET,FSTYPE | awk '$2 ~ /^fuse/' || true
                        echo "all mounts (for alias and bind-mount review):"; r findmnt -rno TARGET,SOURCE,FSTYPE,OPTIONS
s "SCHEDULER AND CONTAINERS"
                        for t in sbatch squeue sinfo srun qsub kubectl docker podman apptainer singularity enroot nvidia-container-cli; do
                          printf '%-22s %s\n' "$t" "$(command -v "$t" || echo absent)"; done
                        r sinfo -s
                        systemctl is-active slurmd slurmctld docker containerd 2>&1 || true   # one line per unit
s "USERS, GROUPS, PERMISSIONS"
                        r id; r getent group pathology-gpu; r getent passwd pai-data
                        echo "root-equivalent group memberships of this user:"
                        id -nG | tr ' ' '\n' | grep -E '^(docker|podman|lxd|libvirt|disk|sudo|wheel|adm|root)$' || echo "none"
                        for d in /srv/pathology-ai /srv/pathology-ai/device-locks /srv/pathology-ai/sources /srv/pathology-ai/runs; do
                          [ -e "$d" ] && stat -c '%n %a %U:%G fs=%T' "$d" || echo "$d absent"; done
                        echo "sudo -n (no password, list only):"; sudo -n -l 2>&1 | head -20
s "PROTECTED SOURCE CANDIDATES (ancestors, effective access, ACLs, aliases)"
                        r sysctl fs.protected_hardlinks fs.protected_symlinks
                        for src in $SOURCES; do
                          echo "--- candidate $src"
                          echo "ancestors (owner, mode, fs, effective access of this user):"
                          ancestors "$src" | while IFS= read -r a; do describe "$a"; done
                          echo "ACLs on ancestors:"
                          ancestors "$src" | while IFS= read -r a; do [ -e "$a" ] && getfacl -p "$a" 2>&1 | grep -v '^$'; done
                          if [ -d "$src" ]; then
                            echo "ACLs of the content (owner, group, named and default entries):"; r getfacl -R -p "$src"
                            echo "entries writable by this user (access(2)):"
                            find "$src" -maxdepth 3 -writable -printf 'WRITABLE-BY-ME %p\n' 2>/dev/null | head -50 || true
                            echo "entries with group or other write bits:"
                            find "$src" -maxdepth 3 -perm /022 -printf 'GROUP-OR-OTHER-WRITE %m %u:%g %p\n' 2>/dev/null | head -50 || true
                            echo "entries not owned by the expected data owner:"
                            getent passwd pai-data >/dev/null && find "$src" -maxdepth 3 ! -user pai-data -printf 'OWNER %u:%g %p\n' 2>/dev/null | head -50 || true
                            echo "hard-linked files (alias candidates):"
                            find "$src" -maxdepth 3 -type f -links +1 -printf 'HARDLINKED links=%n %p\n' 2>/dev/null | head -50 || true
                            echo "other mounts of the same device (bind mounts / alternative paths):"
                            dev="$(findmnt -no SOURCE -T "$src" 2>/dev/null)"
                            [ -n "$dev" ] && findmnt -rno TARGET,SOURCE,OPTIONS -S "$dev" 2>&1
                          fi
                        done
                        echo "--- exports of local data (network write paths):"
                        [ -r /etc/exports ] && grep -v '^\s*#' /etc/exports | grep -v '^\s*$' || echo "/etc/exports absent or unreadable"
                        [ -r /etc/samba/smb.conf ] && grep -n -E '^\s*(\[|path|force user|force group|read only|writ(e|able))' /etc/samba/smb.conf || echo "smb.conf absent or unreadable"
                        echo "--- file capabilities that bypass permissions (cap_dac_*, cap_fowner):"
                        getcap -r /usr/bin /usr/sbin /usr/local/bin 2>/dev/null | grep -E 'cap_(dac_override|dac_read_search|fowner|sys_admin)' || echo "none found (or getcap absent)"
s "RUN-ROOT CANDIDATES (ext4/xfs required for run roots and pytest --basetemp)"
                        for d in $RUNS; do echo "--- $d"; describe "$d"; r df -hT "$d"; done
s "DEPLOYMENT PREREQUISITES"
                        r getconf GNU_LIBC_VERSION; ldd --version 2>&1 | head -1
                        for t in git uv python3.12 python3 getfacl curl; do printf '%-10s %s\n' "$t" "$(command -v "$t" || echo absent)"; done
                        df -hT "$HOME" 2>&1
s "LIMITS AND TIME";    ulimit -n; r timedatectl show -p NTPSynchronized
s "MEMORY HUGEPAGES";   r cat /sys/kernel/mm/transparent_hugepage/enabled
} > "$RAW" 2>&1
echo "raw inventory: $RAW (do not send this file)"
