# SPEC-009 Unit 005-B — AGDX Inventory and Deployment Readiness

**Task:** TASK-009-005-B (2026-12-04); review decisions applied 2026-12-06 (§0)
**Status:** **WAITING FOR OPERATOR INVENTORY.** Repository consolidation is complete. No sanitized Tier 1 inventory has been supplied, so every hardware fact below is **UNVERIFIED**. No hardware information has been inferred or fabricated.
**Spec:** `.claude/specs/009-005-linux-multi-gpu-validation.md` (decisions in §11.0b)
**Runbook / checklist / script:** `.claude/architecture/009-agdx-deployment-runbook.md`, `.claude/architecture/009-005-hardware-inventory-checklist.md`, `.claude/architecture/009-005-B-tier1-inventory.sh`

| Item | State |
|---|---|
| Unit 005-A | APPROVED; `d5f6f75`; **published** to `origin/main` |
| G9-ORCHESTRATION | APPROVED WITH CONDITIONS |
| Unit 005-B Tier 1 inventory | AUTHORIZED; **not yet executed by the operator** |
| Unit 005-B deployment / Tier 2 runtime inventory | NOT AUTHORIZED |
| Unit 005-C hardware certification | NOT AUTHORIZED |
| Engineering authorization (campaign) | **Inactive**; the committed registry is still empty |
| G9-GPU-VALIDATION | **PENDING** |
| C2 / Phase D | C2 paused; Phase D unstarted |

---

## 0. Inventory review decisions (2026-12-06)

Repository consolidation: **APPROVED**. Unit 005-B: **WAITING FOR OPERATOR INVENTORY**. G9-GPU-VALIDATION: **PENDING**.

| # | Decision | Applied in |
|---|---|---|
| 1 | Commits `d5f6f75`, `3b85857`, `b25ce00` accepted | §2 |
| 2 | Published history preserved: existing Co-Authored-By trailers are not removed by rewriting; future commits carry none | §2 |
| 3 | The read-only addendum of §3.3 is approved | Integrated into the Tier 1 script, version 2 (§3.3) |
| 4 | Inventory assessment extended: ancestors including `/srv` and `/`, effective write access, ACLs and group permissions, writable aliases and alternative source paths, manual review of sanitized evidence | Script v2; runbook §1; §3.2, §6 |
| 5 | ext4 or XFS required for initial certification run roots and pytest `--basetemp`, as an **operational restriction**; the filesystem guard is not claimed to enforce an allowlist | Runbook §4, §7; F-B1, F-B2 |
| 6 | Compatible GPU subsets approved for progressive scaling; selected, excluded and idle GPUs reported | Runbook §7.1; F-B4, **F-B7** |
| 7 | Campaign limits recalculated after the inventory, against the selected test matrix | Runbook §1; §8.5 |
| 8 | Preventive enforcement distinguished from retrospective detection; no hard campaign-wide enforcement claimed | Runbook §7; §8.3 |
| 9 | Orchestration benchmarks (fixture encoder) separated from real UNI and MIL performance | Runbook §7.2; F-B3 |
| 10 | PyTorch/CUDA/driver/compute-capability compatibility verified in the later authorized Tier 2; no dependency change before hardware identification | Runbook §2; §5.2 |

## 1. Architecture decisions recorded

Recorded in spec 009-005 (status line, §2, §4, §7, §8, §10, §11.0b, §12, §13.1, §15), in the SPEC-009 gate ledger (status, Unit 005 section, §12 "Unit 005-B decisions", G9-GPU-VALIDATION row) and in the runbook (§0, §11). No earlier decision was reopened.

| # | Decision | Where it now bites |
|---|---|---|
| Q-V5 | Preserve the proposed H1 bounds (rel. L2 median ≤ 1e-5, max ≤ 1e-4, cosine ≥ 0.99999). An exceeded bound is a validation finding and blocks approval of the affected compatibility profile until resolved | B05; G9 acceptance (§12) |
| Q-V6 | Report cross-GPU numerical equivalence. Cross-device continuation stays prohibited without a separate ADR | B08, B14; §4 |
| Q-V8 | Salted hashes and placeholders in committed evidence. Raw inventory and the private salt are never committed | §10; this report §4 |
| Q-V9 | Driver-difference refusal accepted on unit-test evidence. The absence of real cross-driver validation is documented | §12 acceptance; this report §7 |
| Q-V12 | MIG, vGPU and container-based execution are outside Unit 005 certification | §2; feasibility rules in §7 |
| Q-V14 | Performance is measured without arbitrary thresholds; anomalies are investigated | B12, B13–B17 |
| Q-V15 | Fresh process per job is kept; reusable workers are deferred to a separate proposal backed by measurements | §8 |
| Q-V16 | WSI sources only on supported local filesystems; remote sources revisited in SPEC-010 | §2, §13; this report §6 |
| Q-V17 | Power-loss durability remains a documented limitation | §12 acceptance |

**Precision correction (not a decision change).** The 005-A text said "campaign limits are enforced". Spec §15 now says exactly which part is preventive and which is retrospective, and that no hard campaign-wide limit exists (details in §8.3).

## 2. Git publication result

| Check | Result |
|---|---|
| HEAD before publication | `d5f6f75` (as approved); no other local commits |
| Working tree | Clean (`git status --porcelain` empty) |
| Remote | `origin/main` = `151304a`, an ancestor of HEAD (0 behind, 1 ahead). **Not diverged** |
| Restricted content in `d5f6f75` (50 files, text only) | No binary, model, checkpoint, embedding (`.npy`/`.npz`), WSI (`.svs`/`.czi`/…), SQLite or pickle file. No token, key or credential pattern (the only `token` hits are SQL `start_token` columns in tests). GPU UUIDs are synthetic test constants (`GPU-00000000-…`, `GPU-11111111-…`). No IP addresses, `/home/<user>` or `/Users/<user>` paths. No raw host inventory |
| Decision documentation | Committed separately as `3b85857` "SPEC-009: record Unit 005-B architecture decisions" (3 documentation files) |
| Push | `git push origin main`: **`151304a..3b85857`, fast-forward**. No force. Afterwards `origin/main` = HEAD = `3b85857` |
| This report | Committed as `b25ce00`; accepted 2026-12-06 (decision 1) and published with the 2026-12-06 documentation update by a normal fast-forward push |
| Trailers | `3b85857` carries a Co-Authored-By trailer; it stays, because published history is not rewritten (decision 2). Commits from `b25ce00` on carry none |

## 3. Tier 1 inventory: procedure for the operator

Script version 2 (approved addendum integrated, §3.3). Run on **every** AGDX host, as the intended validation account:

```bash
PAI_SOURCE_CANDIDATES="/srv/pathology-ai/sources <other WSI locations>" \
PAI_RUN_CANDIDATES="<local dirs proposed for run roots and --basetemp>" \
  bash 009-005-B-tier1-inventory.sh                  # writes ~/pai-tier1-<UTC>.raw.txt (mode 0600)
# review the RAW file on the host; never send it
PAI_SALT='<private salt>' bash 009-005-B-tier1-inventory.sh --sanitize ~/pai-tier1-<UTC>.raw.txt
# edit the .sanitized.txt by hand until this lists nothing identifying (§3.2), then send ONLY that file
bash 009-005-B-tier1-inventory.sh --review ~/pai-tier1-<UTC>.sanitized.txt
```

Use **one salt for all hosts**, so that hashes stay stable and distinct across hosts. Keep the salt with the operator, and reuse it later as `PATHOLOGY_AI_HW_REDACTION_SALT`, because the campaign's `uuid_hashes` must match the harness's `redact()` output. The script creates no CUDA context (NVML queries only), installs nothing, uses no privilege, and writes only the raw and sanitized files.

### 3.1 Coverage of the script against TASK §5/§6

| Assessment item | Covered by the approved script | Gap |
|---|---|---|
| Hosts, GPU count, models, memory, UUIDs, MIG, compute/persistence/ECC mode | `nvidia-smi -L`, `--query-gpu` | — |
| Topology, interconnect | `topo -m`, `nvlink --status` | — |
| Driver | `--query-gpu driver_version`, `/proc/driver/nvidia/version`, banner | Banner CUDA = driver maximum only (§5.2) |
| CPU, NUMA, RAM | `lscpu`, `nproc`, `numactl`, `free -g` | `numactl` may be absent; `lscpu` still gives NUMA nodes |
| Local storage, filesystem types | `df -hT`, `lsblk` | **Mount options** (e.g. `ro`, `nobarrier`, `noatime`) and `/tmp` type not shown explicitly |
| Network / FUSE mounts | `findmnt -t nfs,…,fuse,fuse.sshfs` | Only the listed types. Other FUSE subtypes (`fuse.*`), `virtiofs`, `overlay`, `wekafs` etc. are not listed |
| Scheduler, containers | binary probes, `sinfo -s` | Service state (`slurmd`, `dockerd`) not shown |
| Existing GPU workloads | `--query-compute-apps` | One snapshot; processes may be hidden across PID namespaces |
| Accounts and groups | `id` (running user), `getent group pathology-gpu`, `getent passwd pai-data` | The second validation account is not enumerated (deliberately; the operator states it) |
| Shared GPU lock namespace | `stat` of `/srv/pathology-ai/device-locks` | — (likely "absent" today; that is expected) |
| Shared storage admission namespace | Same directory as the lock namespace (runbook §3) | `st_dev` of the candidate run-root filesystem not recorded (F14) |
| Protected source namespace | `stat` of `/srv/pathology-ai{,/sources,/runs}`; `getfacl -R -p` of sources | Ancestors `/srv` and `/` not checked; no effective-write test; no alias scan (§6) |
| pidfd | `uname -r`, system `python3` `hasattr(os, "pidfd_open")` | The system Python is not the project's 3.12. The kernel version (≥ 5.3) is the relevant fact |
| `ulimit -n`, `pid_max`, NTP | yes | `boot_id` (in the checklist) not in the script. Not needed for Tier 1 |
| Deployment prerequisites | — | `glibc` version (wheels need ≥ 2.28), `uv`/`git`/`python3.12` presence, free space of `$HOME` and candidate dirs, outbound HTTPS reachability are not recorded |

**Version 2 of the script (§3.3) closes every gap in this table**, except the second validation account, which the operator still states, and the services' configuration beyond `is-active`.

### 3.2 Sanitizer limits (operator must check by hand)

The sanitizer is adequate only together with a manual review. Known limits:
1. **Directory-service accounts may not be redacted.** User names come from `pwd.getpwall()`, which on hosts using SSSD/LDAP with enumeration disabled (a common default) returns local accounts only. The validation user's name would then survive in `id`, `sudo -l` and paths outside `$HOME`.
2. **System accounts are skipped** (`uid < 1000`), e.g. `pai-data`, `slurm`, service accounts.
3. **Other hostnames are not redacted.** Only the local hostname is replaced. NFS server names (`server:/export` in `findmnt`), Slurm node and partition names, and the institutional domain survive. IP addresses are replaced.
4. **Group names** in `id` are kept. They may reveal project or institutional names.

**Operator rule:** before sending, search the sanitized file for the real user name(s), hostnames, domain, NFS servers and node names, and replace any hit with a placeholder (`user-N`, `host-B`, `nfs-server-1`, `<domain>`). If in doubt, send less. Never send the raw file or the salt. Script v2's `--review` lists the candidates, but it only helps. **The operator's manual review is mandatory** (decision 4).

### 3.3 Read-only addendum: APPROVED and integrated (script version 2, 2026-12-06)

The addendum below was approved (decision 3) and is now part of `.claude/architecture/009-005-B-tier1-inventory.sh` (`tier1-version 2`), extended per decision 4:
- **Source candidates** (`PAI_SOURCE_CANDIDATES`, default `/srv/pathology-ai/sources`). Every ancestor up to `/` (owner, group, mode, link count, filesystem, device, mount options, the calling user's effective read/write access by `access(2)`); ACLs on every ancestor and on the content; entries writable by the caller; entries with group/other write bits; entries not owned by `pai-data`; hard-linked files; other mounts of the same device; NFS exports and Samba shares; file capabilities that bypass permissions.
- **Run-root candidates** (`PAI_RUN_CANDIDATES`, default `$HOME`). The same description plus free space, so that the ext4/XFS restriction can be checked for run roots and `--basetemp`.
- Root-equivalent groups of the caller, `/tmp` filesystem, every FUSE subtype and the full mount table, scheduler and container services, glibc and tool availability.
- **`--review <sanitized file>`.** Lists surviving identifiers (the caller's name, short and full hostname, domain, `host:/path` mount sources, group names, scheduler node names, `/home/…` and `/data/…` paths). The sanitizer calls it automatically. The operator edits until nothing identifying remains. Tested locally on a synthetic file: it flagged a uid < 1000 user name the automatic redaction missed, an NFS server name and another user's home path.

Still read-only: no CUDA context, no privilege (`sudo -n -l` lists only), no writes outside the output file. `bash -n` passes. The inventory body uses GNU `stat`/`find`/`findmnt` and therefore runs only on the Linux target; it has not been executed anywhere.

The original proposal, for traceability:

```bash
{ echo "===== ADDENDUM"; getconf GNU_LIBC_VERSION; ldd --version 2>&1 | head -1
  for t in git uv python3.12 getfacl; do printf '%-10s %s\n' "$t" "$(command -v "$t" || echo absent)"; done
  findmnt -rno TARGET,FSTYPE,OPTIONS -t ext4,xfs,tmpfs,overlay,btrfs,zfs,virtiofs
  findmnt -rno TARGET,FSTYPE | awk '$2 ~ /^fuse/'          # every FUSE subtype
  findmnt -no FSTYPE,OPTIONS -T /tmp; df -hT "$HOME" /tmp
  for d in / /srv /srv/pathology-ai /srv/pathology-ai/sources; do
    [ -e "$d" ] && stat -c '%n %a %U:%G links=%h fs=%T dev=%d' "$d"; done
  [ -d /srv/pathology-ai/sources ] && find /srv/pathology-ai/sources -maxdepth 2 \
      \( -writable -printf 'WRITABLE-BY-ME %p\n' \) -o \( -type f -links +1 -printf 'HARDLINKED %p\n' \)
  id -nG | tr ' ' '\n' | grep -E '^(docker|podman|lxd|libvirt|disk|sudo|wheel|adm)$' || echo "no privileged groups"
  systemctl is-active slurmd slurmctld docker containerd 2>&1
  sysctl fs.protected_hardlinks fs.protected_symlinks 2>&1
  cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null; cat /proc/sys/kernel/random/boot_id >/dev/null && echo boot_id-readable
} >> "$RAW" 2>&1
```

## 4. Sanitized Tier 1 inventory

**Not received.** No file from any AGDX host has been supplied. Nothing under `.claude/reports/evidence/009-005-B/` has been created, because there is nothing sanitized to store. No other document was used as a substitute for inventory evidence.

When received, the sanitized file is stored as `.claude/reports/evidence/009-005-B/tier1-host-<A|B|…>.sanitized.txt` after a second redaction check (`tests/hardware_support.assert_redacted`-style patterns: `GPU-` UUIDs, IPs, home paths).

## 5. Infrastructure compatibility assessment

### 5.1 Host facts: all UNVERIFIED (awaiting inventory)

| # | Item | Status | Supported when | Unsupported when |
|---|---|---|---|---|
| 1 | Number of physical hosts | UNVERIFIED | Each host is assessed and installed independently | Any plan that coordinates across hosts (multi-node) |
| 2 | GPU count per host | UNVERIFIED | ≥ 1 whole GPU free for the session | 0 free whole GPUs |
| 3 | GPU models and memory | UNVERIFIED | Compute capability ≥ 7.5 (see §5.2); memory ≥ ~8 GB per UNI worker (estimate; H8 measures) | CC < 7.5 with the locked cu13 wheel |
| 4 | Equivalent GPU groups | UNVERIFIED | Groups of identical `name` + compute capability + driver form B03/B08/B14/V05/V07 pairs and stage subsets | — |
| 5 | Topology / interconnect | UNVERIFIED | Informational only (no peer-to-peer traffic) | — |
| 6 | Driver | UNVERIFIED | Supports the CUDA 13.0 runtime of the locked wheel (§5.2), one driver version for all GPUs used | Older branch; the driver must not be changed (Q-V9) |
| 7 | CPU architecture, NUMA | UNVERIFIED | x86_64 or aarch64 (both have locked `manylinux_2_28` wheels) | Other architectures |
| 8 | RAM | UNVERIFIED | ≈ 4 GB per concurrent UNI worker + supervisor + page cache (estimate) | Below the stage size × 4 GB: stage capped |
| 9 | Local storage, filesystem types | UNVERIFIED | ext4 or xfs for run roots, stores, checkpoints, ledgers, namespaces and pytest `--basetemp`; free space per §8.4 | NFS/CIFS/Lustre/GPFS/BeeGFS/FUSE; see finding F-B1 |
| 10 | Network and FUSE mounts | UNVERIFIED | Present but excluded from every path used | Used for any run root, namespace or WSI source (Q-V16) |
| 11 | Scheduler | UNVERIFIED | None, or one allocation granting whole GPUs to the validation user(s) for the session | Jobs that would move GPUs under the session; MIG/vGPU slices (Q-V12) |
| 12 | Existing GPU workloads | UNVERIFIED | GPUs with no compute apps during the session | GPUs shared with other tenants' work: excluded, not "validated" |
| 13 | OS accounts and groups | UNVERIFIED | 2 unprivileged validation accounts + one group + a separate data-owner account | Validation accounts in `docker`/`sudo`/`disk` groups (defeats §6) |
| 14 | Shared GPU lock namespace | UNVERIFIED (expected absent) | `2770`, setgid, operator-owned, group `pathology-gpu`, on ext4/xfs | Provisioned by a validation user, or on network/tmpfs storage |
| 15 | Shared storage admission namespace | UNVERIFIED | The same directory as item 14, used by every ledger on that pool (`st_dev`) | Per-user private namespaces on a shared pool |
| 16 | Protected WSI source namespace | UNVERIFIED (expected absent) | §6 | §6 |
| 17 | Linux pidfd | UNVERIFIED | Kernel ≥ 5.3 (and glibc/Python exposing `os.pidfd_open`; Python 3.12 does on Linux) | Older kernel: start-token fallback only; V13 records the method |
| 18 | Deployment prerequisites | UNVERIFIED | glibc ≥ 2.28; `git`; ability to install `uv` and Python 3.12 in the user's home; outbound HTTPS for wheels (PyPI) and, for UNI, Hugging Face | No outbound access: an offline wheel mirror would be a separate proposal |

### 5.2 Software-side requirements known from the repository (not host facts)

From `uv.lock` (`requires-python >= 3.12`, `.python-version` 3.12):

| Component | Locked version (Linux) |
|---|---|
| torch | 2.14.1, PyPI `manylinux_2_28` wheels for x86_64 and aarch64 |
| CUDA runtime | `nvidia-cuda-runtime` 13.0.96 (`cuda-toolkit` 13.0.3.0), i.e. a **CUDA 13.0 build** |
| cuDNN | `nvidia-cudnn-cu13` 9.24.0.43 |
| cuBLAS | `nvidia-cublas` 13.1.1.3 |
| NCCL, cuSPARSELt, NVSHMEM | cu13 builds (installed; not used: no DDP) |

Consequences, to be **confirmed in Tier 2**, never inferred from Tier 1:
- **Driver.** A CUDA 13.0 runtime needs an R580-or-newer driver branch (NVIDIA's CUDA 13.0 release notes; check the exact minimum against the notes at deployment). The `nvidia-smi` banner "CUDA Version" is only the driver's maximum supported version. It shows neither that the wheel loads, nor that kernels exist for the GPU's architecture, nor that cuDNN initializes.
- **Architecture.** CUDA 13 dropped Maxwell, Pascal and Volta (CC < 7.5) targets. A V100-class GPU (CC 7.0) is therefore expected to be **unsupported** by the locked wheel. Tier 2 must confirm with `torch.cuda.get_arch_list()` against each GPU's `compute_cap`.
- **Tier 2 decides F5/F6:** `torch.version.cuda`, `torch.backends.cudnn.version()`, `torch.cuda.is_available()`, the arch list, device properties. Tier 2 is **not authorized** yet.
- **No change outside the lockfile.** If the locked wheel does not run on AGDX, the fallback (a different torch/CUDA build) is a separate architecture decision. It would change the execution-profile fields, so it is not an operator fix.

### 5.3 Findings from the repository review (no code changed)

| # | Finding | Effect | Proposed handling |
|---|---|---|---|
| F-B1 (decision 5: operational restriction) | `infrastructure/filesystems.py` refuses a **denylist** of network types and unknown (undetectable) types. `tmpfs`, `overlay`, `btrfs`, `zfs`, `virtiofs` and FUSE subtypes not on the list (e.g. `fuse.juicefs`, generic `fuse`) are **accepted**. The spec's "ext4/xfs only" is therefore a deployment rule, not a code guarantee | A misplaced run root or namespace on such a filesystem would not fail closed | **Decided:** ext4/XFS is an operational restriction for the initial certification (runbook §4). The operator verifies every path with `findmnt -T` before the session; the guard is not claimed to enforce an allowlist |
| F-B2 | pytest `tmp_path` defaults to `/tmp`, often `tmpfs`. Most hardware tests and V14 put their run roots under `tmp_path`. The runbook does not set `--basetemp` | V14 would certify tmpfs, not ext4/xfs (S-1) | **Done:** every runbook pytest command has its own `--basetemp="$BT/<suite>"`, with `TMPDIR` also on ext4/XFS and checked by `findmnt` (runbook §7) |
| F-B3 | Stage tests B13–B17 use the strict **fixture** v2 encoder, not UNI. Spec §8 describes "real UNI" stage workloads | Stage throughput and scaling describe orchestration with a small encoder; UNI throughput comes only from B12 (1 GPU) | **Decided (decision 9):** reported as orchestration benchmarks, separate from real UNI and MIL performance (runbook §7.2) |
| F-B4 | Stage jobs are pinned to the model of the first picked GPU (`accelerator_model = gpus[0].name`), while B15–B17 pick `models="any"` | On a heterogeneous host, a 4/8/16 stage could idle the GPUs of other models and under-report scaling | Report idle GPUs (runbook §7.1). **Correction (2026-12-06):** the earlier advice to restrict `CUDA_VISIBLE_DEVICES` does not work, because the harness ignores it for selection (F-B7) |
| F-B7 | `tests/hardware_support.gate` → `pick()` selects from **all** host GPUs in `nvidia-smi` index order: `any` rows take the lowest *N* indexes, `identical` rows the lowest *N* of the largest same-model group, `different` the first GPU of the first two models (`visible_gpus()` does not apply `CUDA_VISIBLE_DEVICES`). It ignores the campaign's permitted UUIDs and whether a GPU is busy. A picked GPU outside the campaign makes the test **FAIL `[AUTHORIZATION]`**; a busy one is used anyway | Approved subsets (decision 6) are honoured only when they are the lowest-index GPUs of the host. Otherwise tests fail as misconfigured, or land on other tenants' GPUs | **Needs a reviewed test-harness change before 005-C** (select from GPUs permitted by the campaign, optionally intersected with `CUDA_VISIBLE_DEVICES`; skip as BLOCKED BY HARDWARE when not enough). Not implemented: outside this documentation task. Until then, schedule only stages whose approved subset is the lowest indexes |
| F-B5 | The production authorization check (`bootstrap.authorization_resolver`) verifies only that the id is in the registry and inside its validity window. Code revision, devices and limits are enforced only by the test harness | Manual `pathology-ai-orchestrate` runs (runbook §7, optional) bypass campaign limits | Keep the manual commands out of the campaign, or charge them by hand. See §8.3 |
| F-B6 | Fault injection in B17 (`oom-after-commit`, `capacity-after-commit`, `sigbus-after-commit`) is **simulated inside the test worker** | Safe on a shared host (no real disk filling or GPU exhaustion). Validates classification and recovery, not real exhaustion behaviour | State it in the 005-C report |

## 6. Protected source namespace (`PATHOLOGY_AI_PROTECTED_SOURCES=required`)

**Current state on AGDX: UNVERIFIED** (expected absent). Nothing was changed. The requirements and how each will be assessed:

| Requirement | Enforced by code? | How assessed | Operator responsibility |
|---|---|---|---|
| File owned by an account other than the worker's | Yes (`source_binding.protection_problems`) | `getfacl -p` header / `stat` | Files installed as `pai-data` |
| **Every ancestor** directory owned by another account | Yes (resolved path, every ancestor) | Script v2: every ancestor up to `/`, including `/srv` (owner, group, mode, ACL) | `/srv`, `/srv/pathology-ai` root-owned, no group/other write |
| No group/other write bit on file or ancestors | Yes. On Linux an ACL's group bits are the mask, so no named ACL entry can grant write | `stat`, `getfacl -R` | `2755` dirs, `0444` files; no `default:` ACL granting `w` |
| Worker has no write access (`access(W_OK)`), worker not root | Yes | Script v2: `[ -w ]` on every ancestor and `find -writable` on the content, as the intended validation user | Validation accounts never root, never owner |
| Group membership | Partly (code checks ownership and bits, not which groups exist) | `id`; `getent group` | Researchers in `pathology-gpu` (read) only. **Not** in `docker`, `podman`, `lxd`, `libvirt`, `disk`, `sudo`/`wheel`: each is root-equivalent and defeats protection. The `pai-data` account is non-login and not shared with researchers |
| Writable aliases / alternative paths | **No** (the code checks the path it is given) | Script v2: other mounts of the same device, full mount table, hard-linked files, `fs.protected_hardlinks`, `/etc/exports`, Samba shares, permission-bypassing file capabilities, caller's root-equivalent groups | No writable export of the same data over NFS/SMB with identity mapping to `pai-data` (`all_squash`/`anonuid`, Samba `force user`). No copy of the sources in a researcher-writable tree used as input. No capabilities (`getcap`) granting `CAP_DAC_OVERRIDE` to researcher-run binaries |
| Local filesystem | Indirectly (binding refuses what it cannot verify) | `stat -f`/`findmnt -T` | Sources on ext4/xfs (Q-V16) |
| Source immutability during execution | **Detection**, not prevention, for the owner and root | — | §13.1: in-place writes by the owning operator or root are **detected** (`ctime`) before each commit and before finalization, not prevented. **A stable file descriptor alone does not guarantee immutable content.** Prevention covers non-owners only, and only while the permissions above hold. The operator does not modify, replace or `touch` sources while campaigns run |

Residuals stay as documented (§13.1): pre-existing shared writable mappings, same-tick coarse timestamps, privileged actors. L01–L07 are **preserved unchanged for Unit 005-C**; L07 needs the protected root provisioned with at least one file (`PATHOLOGY_AI_HW_PROTECTED_SOURCE_ROOT`).

## 7. Hardware validation feasibility matrix (39 tests)

**Common prerequisites for every B/V test:** Unit 005-B deployment authorization (not given); Unit 005-C authorization for certification runs (not given); the active campaign entry committed at the approved revision; `PATHOLOGY_AI_HW_EVIDENCE_DIR` and the redaction salt; `CUBLAS_WORKSPACE_CONFIG=:4096:8`; the locked environment working (Tier 2). **Common blocker now:** no inventory. Feasibility is therefore given as the rule that the inventory will decide.

Fixtures: ST synthetic tiles · SS synthetic slide · SF synthetic slide file · SC synthetic cohort · FC torch fixture checkpoint (generated) · UNI operator-provided checkpoint. Declared maxima: patches / GPU-seconds / MiB / slides (`tests/hardware_support.CATALOG`).

| ID | GPUs (models) | OS / permissions | Fixtures | Declared max | Extra prerequisites | Feasible on AGDX when | Remaining blockers |
|---|---|---|---|---|---|---|---|
| B01 | 1 (any) | validation user | ST, FC | 256 / 600 / 64 / 8 | — | ≥ 1 free whole GPU, CC ≥ 7.5, R580+ | inventory; Tier 2 |
| B02 | 1 | user | — | 0 / 300 / 1 / 8 | — | same | same |
| B03 | 2 (identical) | user | — | 0 / 600 / 1 / 8 | identical pair visible | ≥ 2 identical free GPUs | same |
| B04 | 2 (different) | user | — | 0 / 600 / 1 / 8 | — | ≥ 2 models on **one** host; else BLOCKED BY HARDWARE (Q-V4) | heterogeneity unknown |
| B05 | 1 | user | ST, UNI | 1024 / 3600 / 64 / 8 | operator's gated UNI access; checkpoint `0640` | as B01 + UNI | UNI download not authorized |
| B06 | 1 | user | SS, UNI | 1024 / 3600 / 64 / 8 | UNI | as B05 | as B05 |
| B07 | 1 | user | SC | 0 / 1800 / 64 / 8 | — | as B01 | inventory |
| B08 | 2 (identical) | user | ST, SC, FC (+UNI part optional) | 2048 / 3600 / 64 / 8 | UNI for the UNI part | ≥ 2 identical; UNI part only with checkpoint | as B03 (+B05) |
| B09 | 1 (2 for the unrelated-device part) | user | — | 0 / 900 / 1 / 8 | — | 1 GPU; full only with 2 | inventory |
| B10 | 1 | user | — | 0 / 900 / 1 / 8 | — | as B01 | inventory |
| B11 | 1 | user | SS, UNI | 1024 / 3600 / 64 / 8 | UNI; SIGKILL of own worker only | as B05 | as B05 |
| B12 | 1 | user | ST, UNI | 4096 / 3600 / 64 / 8 | UNI; GPU otherwise idle | as B05 | as B05 |
| B13 | 1 | user | SF, SC, FC | 4096 / 3600 / 512 / 16 | ext4/xfs `--basetemp` (F-B2) | as B01 | inventory |
| B14 | 2 (identical) | user | SF, FC | 8192 / 3600 / 1024 / 24 | — | ≥ 2 identical | inventory |
| B15 | 4 (any; see F-B4) | user | SF, SC, FC | 16384 / 7200 / 2048 / 40 | identical group advised | ≥ 4 free (identical) | inventory; slide cap (§8) |
| B16 | 8 (any) | user | SF, FC | 32768 / 14400 / 4096 / 72 | as B15; supervisor kill | ≥ 8 free | inventory; slide cap |
| B17 | 16 (any) | user | SF, FC | 65536 / 28800 / 8192 / 136 | as B15 | ≥ 16 free on **one** host; else BLOCKED BY HARDWARE | inventory; **slide cap almost certainly refuses it** (§8.2) |
| V01 | 1 | user | — | 0 / 600 / 1 / 16 | — | as B01 | inventory |
| V02 | 1 | user | — | 0 / 600 / 1 / 8 | — | as B01 | inventory |
| V03 | 1 | user | ST | 0 / 600 / 1 / 8 | — | as B01 | inventory |
| V04 | 1 (A/B part: 2 different) | user | SS, FC | 256 / 1200 / 64 / 8 | — | CPU/CUDA part on any GPU; A/B part only if heterogeneous (Q-V4) | inventory |
| V05 | 2 (identical) | user | SF, SC, FC | 4096 / 3600 / 512 / 24 | — | ≥ 2 identical | inventory |
| V06 | 1 | user | SF, FC | 2048 / 1800 / 256 / 16 | — | as B01 | inventory |
| V07 | 2 (identical) | user | SF, FC | 2048 / 1800 / 256 / 24 | — | ≥ 2 identical | inventory |
| V08 | 2 (any) | user | SF, FC | 4096 / 3600 / 512 / 24 | supervisor kill | ≥ 2 free | inventory |
| V09 | 1, Linux | **2 OS accounts**, group, `sudo -n -u user-2` rule for the project interpreter | SF, FC | 2048 / 1800 / 256 / 16 | shared namespace `2770` + `PATHOLOGY_AI_HW_SHARED_ROOT` | both accounts provisioned by the operator | provisioning (sudo) not authorized |
| V10 | 1, Linux | as V09 | SF, FC | 2048 / 1800 / 256 / 16 | both users `private` mode | as V09 | as V09 |
| V11 | 1, Linux | as V09 | SF, FC | 2048 / 1800 / 256 / 16 | one filesystem shared by both ledgers | as V09 | as V09 |
| V12 | 2 (any) | user | SF, FC | 4096 / 3600 / 512 / 24 | all GPUs busy + host load | ≥ 2 free | inventory |
| V13 | 1, Linux | user | SF, FC | 1024 / 1200 / 128 / 16 | kernel ≥ 5.3 for pidfd | as B01 (records method if no pidfd) | inventory |
| V14 | 0, Linux | user | — | 0 / 0 / 5120 / 8 | ext4/xfs run root **and `--basetemp`** (F-B2); ~25 min of CPU on the reference host, more on a loaded shared CPU | any Linux host with the environment | deployment |
| V15 | 0, Linux | user | SF | 0 / 0 / 64 / 8 | ext4/xfs | as V14 | deployment |
| L01 | 0, Linux | user | generated bytes | not in campaign | `/proc/self/fd` | any Linux host | deployment; 005-C auth |
| L02 | 0, Linux | user | generated | — | — | as L01 | as L01 |
| L03 | 0, Linux | user | generated | — | — | as L01 | as L01 |
| L04 | 0, Linux | user | generated | — | — | as L01 | as L01 |
| L05 | 0, Linux | user | generated CZI (+ F-SVS-01 if set) | — | `pathology-ai[czi]` extra (pylibCZIrw); OpenSlide | as L01; SVS part only with tier C | as L01 (+ tier C transfer) |
| L06 | 0, Linux | user | generated | — | — | as L01 | as L01 |
| L07 | 0, Linux | validation user (not owner, not root) | ≥ 1 file in the protected root | — | `/srv/pathology-ai/sources` provisioned by the operator (`pai-data`, `2755`/`0444`) | protected root exists per §6 | provisioning (sudo) not authorized |

**GPU selection constraint (F-B7).** Every multi-GPU row picks by index from all host GPUs: B15–B17, V08, V12 (`any`) the lowest indexes; B03, B08, B14, V05, V07 (`identical`) the lowest indexes of the largest same-model group; B04 (`different`) one GPU of each of the first two models. It is schedulable as intended only if those GPUs are the approved subset, or after a reviewed harness change.

**Explicitly unvalidated regardless of the host:** real cross-driver refusal (Q-V9, unit tests only); power-loss durability (Q-V17); MIG/vGPU/containers (Q-V12); network-hosted WSI sources (Q-V16); multi-node.

**Progressive stages (1/2/4/8/16).** A stage runs only on that many **free, whole, identical** GPUs **on one host**. Stages above the largest such group stay BLOCKED BY HARDWARE and are reported as unvalidated, never as passed. GPUs on different hosts never combine into a stage. Until the inventory arrives, every stage is UNVERIFIED.

## 8. Resource reconciliation (declarations vs campaign caps)

### 8.1 Declared maxima per host size (computed from `CATALOG`)

Only tests whose GPU requirement fits are admitted; the others are blocked before the budget check, so they consume nothing.

| Free GPUs on the host | Tests admitted | GPU-hours declared | Slides declared | Patches declared | Storage declared |
|---|---|---|---|---|---|
| 1 | 21 | 9.42 | 224 | 20,992 | 7.1 GiB |
| 2 (homog. / heterog.) | 28 / 29 | 15.08 / 15.25 | 360 / 368 | 45,568 | 9.9 GiB |
| 4 | 29 / 30 | 17.08 / 17.25 | 400 / 408 | 61,952 | 11.9 GiB |
| 8 | 30 / 31 | 21.08 / 21.25 | 472 / 480 | 94,720 | 15.9 GiB |
| 16 | 31 / 32 | 29.08 / 29.25 | 608 / 616 | 160,256 | 23.9 GiB |
| **Proposed caps** (inactive YAML) | — | **20** | **160** | **200,000** | **25 GiB** |

L01–L07 are outside the catalog and the campaign ledger (no GPU, no authorization).

### 8.2 What this means

- **Slides: the cap is inconsistent with the declarations on every host size.** Admission is `charged so far + declared ≤ cap`. At 16 GPUs, B17 declares 136 slides, so it is admitted only if ≤ 24 slides were charged before it. The stages alone actually produce 4 + 8 + 16 + 32 = 60 extraction stores before B17, so B17 will be refused with `[BUDGET]` (a FAILED, not a BLOCKED, outcome) in any order that runs another stage first.
- **GPU-hours:** the declarations are timeouts, not expected use. Hosts with ≤ 4 GPUs fit under 20 GPU-hours even at worst case. At 8 and 16 GPUs the worst case exceeds the cap; whether that bites depends on real usage. B17 needs ≤ 12 GPU-hours charged before it.
- **Expected real use** (estimate, to be measured): the H-series are bounded by 1,024 tiles per run (UNI strict on A100/H100-class: roughly 3–15 ms per patch) plus a CPU reference, i.e. minutes per test. The stages use the fixture encoder (F-B3), so their wall time is dominated by worker start-up and the fault plan, far below the 0.5 h per GPU-slot of the spec §8 estimate. A realistic full 16-GPU campaign is likely **well under 10 GPU-hours**, but this is unmeasured.
- **Storage:** the 25 GiB cap is described as covering environment, checkpoint, stores, ledgers and stress temp, but the ledger charges **only test work directories**. The cap and the charge measure different things.

**Options for the reviewer** (superseded by decision 7, §8.5; kept for traceability):
(a) Set the caps at approval from the inventory row in §8.1: slides ≥ the declared sum for the host size; GPU-hours ≥ the declared sum (≈ 30 for 16 GPUs); storage relabelled as "test outputs" — **recommended**.
(b) Keep the caps and accept that B16/B17 may be budget-refused. They would then be reported as FAILED [BUDGET], not as validated.
(c) Lower per-test declarations (a test change; needs its own review).

### 8.3 Preventive enforcement vs retrospective detection

| Mechanism | Kind | Limit it bounds | Gaps |
|---|---|---|---|
| Admission: charged + declared ≤ campaign cap, before each test | **Preventive** (per test) | All four resources, assuming each test stays within its declaration | Relies on declarations; a test above its declaration is caught only afterwards |
| Wall-clock kill from the test's GPU-second allowance (`bounded()`; scenario subprocesses, stage drives) | **Preventive** | GPU time (wall × GPUs held) | Only work routed through `scenario()`/`drive_measured()`; GPU-seconds are allocation time, not utilisation |
| Post-test accounting of stores, rows, `.npy` arrays, allocated bytes | **Retrospective detection** | Slides, patches, storage | Written data is not stopped while being written; the test fails afterwards |
| `budget.json` ledger | Bookkeeping | Campaign totals | Per evidence directory; unlocked read-modify-write (no concurrent pytest invocations); deleting or switching the directory resets it |
| Production CLI `--authorization` | Validity window only | None of the limits | Manual orchestration is uncharged (F-B5) |

**Conclusion:** there is **no hard campaign-wide resource limit**. There is per-test admission plus a GPU-time kill, and retrospective detection for data volume. Campaign totals hold only under operator discipline: one evidence directory, sequential pytest invocations, no manual orchestration in the campaign.

### 8.4 Updated resource estimates (replace spec §8 after review)

| Resource | Estimate | Basis |
|---|---|---|
| GPU time | Worst case = §8.1 row for the host; expected much lower (likely < 10 GPU-h on 16 GPUs) | Declarations; F-B3 |
| Wall clock | Install ≈ ½ day; V14 + 005-A harness + L-series ≈ 1–2 h (≈ 25 min CPU on the reference host); H/V-series ≈ ½ day; stages ≈ 2–4 h; multi-user ≈ 1–2 h. **≈ 1.5–2 working days**, plus the inventory review | 005-A evidence (default 590 s, stress + hard-kill 862 s on M4 Pro) |
| Host RAM | ≈ 4 GB per concurrent UNI worker (B05–B12 run 1–2 workers); stages use the small fixture encoder; reserve ≥ 64 GB only for 16 concurrent UNI workers (not in the current catalog) | Spec §8; F-B3 |
| Local disk (free, on ext4/xfs) | Environment + `uv` cache ≈ 10–15 GB; UNI 1.2 GB; test outputs ≤ 24 GiB (16-GPU worst case); admission reserve 10 GiB or 5 %. **Plan ≥ 50 GB free** on the run-root filesystem | §8.1; runbook §4 |
| Network | PyPI wheels (torch cu13 + NVIDIA libs ≈ 3–5 GB) and UNI 1.2 GB, at install time only | `uv.lock` |
| People | Operator (sudo) for accounts, group, namespaces, protected sources; 2 validation users; reviewer | Runbook |

### 8.5 Recalculation after the inventory (decision 7)

The caps in the inactive proposal are **not** edited now. After the inventory review, and before the campaign entry is filled:
1. Fix the **selected test matrix**: the tests admissible on the chosen host and approved GPU subset (§7 rules, F-B7 constraint), minus those the reviewer excludes. Tests that will stay BLOCKED are excluded from the sums.
2. Sum their declared maxima (`tests/hardware_support.CATALOG`: GPU-seconds, slides, patches, storage). §8.1 gives the sums for the standard host sizes. The selected-matrix sums are recomputed exactly with the same script.
3. Set each campaign cap to at least that sum, so that admission never refuses a selected test because of the order it runs in. Express `max_storage_gib` as **test outputs charged to the ledger**. Plan the environment, checkpoint, `--basetemp` and admission reserve separately as required free disk (§8.4).
4. Record declared vs expected use. After the campaign, compare charged usage with the declarations. Usage near a declaration, or an unexpected resource pattern, is investigated (Q-V14).
5. The caps remain bookkeeping limits with preventive admission and retrospective detection (§8.3), not hard campaign-wide enforcement.

## 9. Deployment proposal (conditional; nothing executed, engineering authorization stays inactive)

Every bracketed value is filled **from the reviewed inventory**. No server modification is authorized by this task.

| Item | Proposal |
|---|---|
| Selected host | `host-<X>`: the single host with the **largest group of free, whole (non-MIG), identical GPUs** with CC ≥ 7.5 and an R580+ driver, local ext4/xfs with ≥ 50 GB free, kernel ≥ 5.3. Tie-break: a second GPU model present (B04/V04 A/B part); no scheduler contention. Other hosts are independent installations, assessed later if needed |
| Approved GPU subset | One compatible subset per stage (decision 6): the identical group, by **salted UUID hash** (`campaign.devices.uuid_hashes`), excluding any GPU with compute apps or MIG/vGPU. `max_gpus` = size of that group (not 16 by default). Selected, excluded and idle GPUs are reported per stage (runbook §7.1). Until F-B7 is resolved, only subsets that are the host's lowest-index GPUs can be scheduled |
| Python and dependencies | User-level `uv` and Python 3.12 in the validation user's home; `git checkout <approved commit>`; `uv sync --frozen` (the lockfile is authoritative; `git status` must stay clean); extras `czi` for L05. No system packages, no sudo |
| PyTorch / CUDA | Locked torch 2.14.1 (CUDA 13.0, cuDNN 9.24, cuBLAS 13.1). The authorized Tier 2 confirms runtime load, driver, `get_arch_list()` vs each GPU's compute capability, and cuDNN **before** any test (runbook §2). No dependency version changes before hardware identification (decision 10). On mismatch: stop and report (no driver or wheel change) |
| Local directories | All on ext4/XFS (operational restriction, decision 5; verified with `findmnt -T`): repo `/<local-ext4-or-xfs>/<user-N>/pathology-ai`; run roots `…/pai-runs`; pytest `--basetemp=…/pai-runs/pytest-tmp/<suite>` and `TMPDIR=…/pai-runs/tmp` (F-B2); UNI `…/pai-runs/checkpoints/uni/` (`0640`); evidence `…/pai-runs/evidence` |
| Shared lock namespaces | `/srv/pathology-ai/device-locks` (root:`pathology-gpu`, `2770`) serving GPU allocation **and** storage admission for every participating ledger; `/srv/pathology-ai/runs` (`2770`) for V09–V11 |
| Protected sources | `/srv/pathology-ai/sources` (`pai-data`:`pathology-gpu`, `2755`/`0444`; ancestors root-owned, not group/other-writable; no write ACLs; no writable alias) per §6 |
| Permissions | Operator: sudo, provisions the above once. Validation users `user-1`, `user-2`: unprivileged, members of `pathology-gpu` only, never in `docker`/`sudo`/`disk`. `user-1` gets one sudoers rule: run the project interpreter as `user-2` (V09–V11) |
| OS accounts | `user-1`, `user-2` (validation), `pai-data` (non-login data owner), the operator |
| Required disk | ≥ 50 GB free on the run-root filesystem (§8.4) |
| Campaign configuration | Fill `projects/spec009/proposed/hwval-agdx-campaign.proposed.yaml` at approval: id `hwval-<YYYYMMDD>-agdx`, `code_revision` = the approved full commit id, ≤ 14-day window, `models` = exact `nvidia-smi` names of the subset, `uuid_hashes` (same salt), `max_gpus` = subset size, limits per §8.2 option chosen. **Stays inactive** until approved and committed to the registry |
| Fixtures | Tier A/B synthetic: generated by tests, nothing to transfer. Tier C (F-SVS-01, F-CZI-01): only with the separate transfer authorization; placed in the protected root and verified by SHA-256 |
| Checkpoint | UNI `mass100k.b55a5ec` downloaded by the operator under their own gated access, SHA-256 verified, never copied or committed. Without it B05, B06, B11, B12 and B08's UNI part are BLOCKED BY DEPLOYMENT PREREQUISITES |
| Expected duration | ≈ 1.5–2 working days after approval (§8.4) |
| Order | Tier 2 → V14/V15 + L01–L07 (CPU) → B02, V01–V03 → B01, B05–B12 → pairwise → V09–V11 → stages 1→N. Stop on any `FINDING-*` |
| Safe shutdown | Runbook §9: cancel queued work, cooperative cancel of active jobs, `status` shows nothing running, `nvidia-smi` shows no worker of the user; never delete locks or ledgers; `reconcile` after any emergency stop |
| Rollback | All artifacts live under the validation users' run roots, plus the operator-created `/srv/pathology-ai` tree, group and accounts. Rollback = the operator deletes those under a recorded instruction after the reviewer closes the gate; the venv and `uv` cache are removed from the users' homes. No system-wide state, driver or package is changed, so there is nothing else to restore |

## 10. Remaining blockers and operator actions

**Blocking the inventory assessment**
1. **Operator:** run script **version 2** on each AGDX host as the intended validation account, with `PAI_SOURCE_CANDIDATES` (every location where WSI sources would live) and `PAI_RUN_CANDIDATES` (local directories proposed for run roots and `--basetemp`). Sanitize with one private salt, complete the manual review (`--review`, §3.2), and send only the `.sanitized.txt` files, each labelled `host-A`, `host-B`, …
2. **Operator (statement, not command):** how GPUs are granted (direct login, Slurm, containers); whether the session can hold the chosen GPUs exclusively; which second account would be used for V09–V11; whether outbound HTTPS to PyPI and Hugging Face is allowed.
3. ~~Reviewer: addendum approval~~: **approved and integrated** (decision 3).

**Blocking deployment (after the inventory)**
4. Reviewer: authorize 005-B deployment and Tier 2.
5. Reviewer: approve the recalculated caps (§8.5) and the filled campaign entry.
6. ~~Runbook amendments for F-B2 and stage subsets~~: **done** (runbook §4, §7, §7.1, §7.2).
6a. **Reviewer: authorize a test-harness change for F-B7** (subset-aware GPU selection) before any stage whose approved subset is not the host's lowest-index GPUs. Not implemented here.
7. Operator (sudo, after authorization): group, accounts, namespaces, protected source root, sudoers rule.
8. Operator: UNI gated access (for the UNI tests); the tier C transfer authorization if wanted.
9. Reviewer: authorize Unit 005-C for certification runs, including L01–L07.

**Open for the reviewer (no decision taken here):** F-B5 (manual orchestration outside the campaign; runbook now states it is uncharged), F-B7 (harness GPU selection). F-B1 and F-B3 are handled by decisions 5 and 9 (operational restriction; separate benchmark categories). A code-level filesystem allowlist and a UNI-based stage remain possible future proposals, not requirements.

## 11. Restrictions honoured

No access to AGDX and no credential discovery; no Tier 2; no CUDA context; no provisioning, sudo, permission change or installation on any server; engineering authorization inactive (registry empty); no NVIDIA workload; no WSI or checkpoint download; no real-cohort or SurGen work; SPEC-008, the C2-bound files, the default identity version, SPEC-010 and SPEC-011 untouched; no force-push. **C2 remains paused. Phase D remains unstarted. G9-GPU-VALIDATION remains PENDING.**

**STOP.** Waiting for the operator's sanitized Tier 1 inventory, then for architecture review.
