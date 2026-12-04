"""One admission authority per storage pool (SPEC-009 Unit 004, review O-C5).

Storage reservations are kept in each ledger. Two ledgers admitting jobs into the same filesystem
would each see only their own reservations and could overcommit it together. The supported
deployment is therefore **one admission authority per storage pool**, and it is enforced, not
merely documented. A pool is a filesystem (`st_dev`); its coordination files live in the
host-wide device-lock namespace:

```text
storage-<fs>.admission.lock  exclusive: held by the admitting supervisor for its lifetime
storage-<fs>.writers.lock    shared: held by every worker writing into the pool (handed off)
storage-<fs>.owner.json      the ledger id of the current authority (replaced atomically
                             while the admission lock is held)
```

A supervisor admits into a pool only while it holds the admission lock **and** either the pool
is owned by its own ledger (a restart, whose live workers are its own) or no worker of any ledger
is still writing (the writers lock is free). A pool owned by another ledger with live writers is
refused (`storage-pool-owned-elsewhere`; the job stays queued). Reservations stay logical
admission controls; nothing is deleted to reclaim space.
"""

from __future__ import annotations

import json
from pathlib import Path

from domain.errors import DomainError
from infrastructure.durable import replace_atomically
from infrastructure.locking import ExclusiveFileLock, SharedFileLock


class StoragePoolBusyError(DomainError):
    code = "STORAGE_POOL_BUSY"


class StoragePools:
    def __init__(self, namespace: Path, ledger_id: str, file_mode: int = 0o644) -> None:
        self._ns = Path(namespace)
        self._ledger = ledger_id
        self._mode = file_mode
        self._held: dict[str, ExclusiveFileLock] = {}

    def _path(self, filesystem: str, suffix: str) -> Path:
        return self._ns / f"storage-{filesystem}.{suffix}"

    def owner(self, filesystem: str) -> str | None:
        try:
            doc = json.loads(self._path(filesystem, "owner.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return doc.get("ledger_id") if isinstance(doc, dict) else None

    def _writers_free(self, filesystem: str) -> bool:
        probe = ExclusiveFileLock(
            self._path(filesystem, "writers.lock"),
            what=f"storage pool {filesystem} writers",
            busy=StoragePoolBusyError,
            file_mode=self._mode,
        )
        try:
            probe.acquire()
        except StoragePoolBusyError:
            return False
        probe.release()
        return True

    def acquire(self, filesystem: str) -> bool:
        """True if this supervisor is (now) the pool's admission authority."""
        if filesystem in self._held:
            return True
        admission = ExclusiveFileLock(
            self._path(filesystem, "admission.lock"),
            what=f"storage pool {filesystem}",
            busy=StoragePoolBusyError,
            file_mode=self._mode,
        )
        try:
            admission.acquire()
        except StoragePoolBusyError:
            return False  # another live supervisor admits into this pool
        owner = self.owner(filesystem)
        if owner not in (None, self._ledger) and not self._writers_free(filesystem):
            admission.release()  # another ledger's workers still write here
            return False
        if owner != self._ledger:
            replace_atomically(
                self._path(filesystem, "owner.json"),
                (json.dumps({"ledger_id": self._ledger}) + "\n").encode(),
            )
        self._held[filesystem] = admission
        return True

    def writer(self, filesystem: str) -> SharedFileLock:
        """A shared writers lock, acquired, for handing to one worker."""
        lock = SharedFileLock(
            self._path(filesystem, "writers.lock"),
            what=f"storage pool {filesystem} writers",
            file_mode=self._mode,
        )
        lock.acquire()
        return lock

    def release_all(self) -> None:
        for lock in self._held.values():
            lock.release()
        self._held.clear()
