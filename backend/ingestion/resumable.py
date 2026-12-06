"""Bounded upload checkpoints for one workspace. Mutate under its existing mutation lock."""
from __future__ import annotations

import errno
import shutil
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from fastapi import HTTPException
from pydantic import BaseModel, Field, UUID4

from backend.utils.uploads import (
    MAX_BATCH_FILES, StagedFile, max_upload_batch_bytes,
    new_job_staging_dir, remove_staging,
)

UPLOAD_TTL = 30 * 60
RECEIPT_TTL = 24 * 60 * 60
MAX_PENDING = 4
MAX_HISTORY = 256


class UploadFileSpec(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    size: int = Field(gt=0, strict=True)
    type: str = Field(default="", max_length=255)
    slides: bool = False


class UploadManifest(BaseModel):
    id: UUID4
    files: list[UploadFileSpec] = Field(min_length=1, max_length=MAX_BATCH_FILES)
    generation: UUID4 | None = None


class StagingReservation:
    """Coordinate remaining writes from all workspaces sharing a filesystem."""

    _lock = Lock()
    _held: dict[int, int] = {}

    def __init__(self, root: Path, size: int):
        self.device = root.stat().st_dev
        self.remaining = size
        with self._lock:
            total = self._held.get(self.device, 0) + size
            if total > shutil.disk_usage(root).free:
                raise HTTPException(413, "Insufficient staging space for these documents.")
            self._held[self.device] = total

    def release(self, count: int | None = None) -> None:
        with self._lock:
            released = self.remaining if count is None else count
            if released:
                self.remaining -= released
                self._held[self.device] -= released
                if self._held[self.device] == 0:
                    del self._held[self.device]


@dataclass
class UploadBatch:
    id: str
    owner: str | None
    manifest: list[UploadFileSpec]
    directory: Path
    files: list[StagedFile]
    offsets: list[int]
    reservation: StagingReservation
    touched: float
    admitted: bool = False

    def status(self, generation: str) -> dict:
        return {"id": self.id, "generation": generation, "offsets": self.offsets.copy(),
                "job_id": self.directory.name if self.admitted else None}

    def file_size(self, index: int) -> int:
        if not 0 <= index < len(self.manifest):
            raise HTTPException(404, "Unknown upload file.")
        return self.manifest[index].size

    def validate_part(self, index: int, offset: int, length: int) -> None:
        size = self.file_size(index)
        if self.admitted or self.offsets[index] != offset:
            raise HTTPException(409, "Read the current upload offset before resuming.")
        if offset + length > size:
            raise HTTPException(400, "The part exceeds the declared document length.")

    def append(self, index: int, offset: int, data: bytearray) -> int:
        self.validate_part(index, offset, len(data))
        path = self.files[index].path
        with path.open("r+b", buffering=0) as dest:
            if dest.seek(0, 2) != offset:
                raise HTTPException(409, "Staged file length differs from its checkpoint.")
            try:
                if dest.write(data) != len(data):
                    raise OSError("Incomplete staged upload write.")
            except OSError as exc:
                dest.truncate(offset)
                if exc.errno in {errno.ENOSPC, errno.EDQUOT}:
                    raise HTTPException(507, "Staging storage is full.") from exc
                raise
        self.offsets[index] += len(data)
        self.reservation.release(len(data))
        return self.offsets[index]


class UploadSessions:
    def __init__(self):
        self.generation = str(uuid.uuid4())
        self.batches: dict[str, UploadBatch] = {}
        # Keep enough information to reject cancelled or previously submitted IDs.
        self.expired: OrderedDict[str, tuple[str | None, bool]] = OrderedDict()

    @property
    def reserved_bytes(self) -> int:
        return sum(batch.reservation.remaining for batch in self.batches.values())

    def _discard(self, batch: UploadBatch, *, allow_restart: bool = False) -> None:
        if not batch.admitted:
            remove_staging(batch.directory, batch.directory.parent)
        batch.reservation.release()
        del self.batches[batch.id]
        self.expired[batch.id] = (batch.owner, allow_restart)
        if len(self.expired) > MAX_HISTORY:
            self.expired.popitem(last=False)

    def reset(self) -> None:
        for key, (owner, _) in list(self.expired.items()):
            self.expired[key] = (owner, False)
        for batch in list(self.batches.values()):
            self._discard(batch)
        self.generation = str(uuid.uuid4())

    def expire(self) -> None:
        now = time.monotonic()
        for batch in list(self.batches.values()):
            if now - batch.touched >= (RECEIPT_TTL if batch.admitted else UPLOAD_TTL):
                self._discard(batch, allow_restart=not batch.admitted)

    def get(self, key: str, owner: str | None) -> UploadBatch:
        self.expire()
        batch = self.batches.get(key)
        if batch is None or batch.owner != owner:
            if key in self.expired and self.expired[key][0] == owner:
                raise HTTPException(410, "Upload session expired.")
            raise HTTPException(404, "Unknown upload session.")
        if not batch.admitted:
            batch.touched = time.monotonic()
        return batch

    def create(self, manifest: UploadManifest, owner: str | None, root: Path,
               stage_files: Callable[[Path], list[StagedFile]], check_budget: Callable[[int], None] | None) -> dict:
        self.expire()
        key = str(manifest.id)
        if manifest.generation is not None and str(manifest.generation) != self.generation:
            raise HTTPException(410, "The workspace was cleared, replaced or restarted.")
        if key in self.batches:
            batch = self.get(key, owner)
            if manifest.files != batch.manifest:
                raise HTTPException(409, "This upload ID already has a different manifest.")
            return batch.status(self.generation)
        if key in self.expired:
            prior_owner, may_restart = self.expired[key]
            if prior_owner != owner:
                raise HTTPException(404, "Unknown upload session.")
            if not may_restart:
                raise HTTPException(410, "This upload is closed.")
        if sum(not batch.admitted for batch in self.batches.values()) >= MAX_PENDING:
            raise HTTPException(429, "Finish or cancel a pending upload first.", headers={"Retry-After": "5"})
        # Keep admitted receipts for at least the job history window even under load.
        if len(self.batches) >= MAX_HISTORY:
            raise HTTPException(429, "Upload history is full. Retry later.", headers={"Retry-After": "60"})
        total = sum(file.size for file in manifest.files)
        if check_budget is not None:
            check_budget(total)
        else:
            held = sum(file.size for batch in self.batches.values() if not batch.admitted for file in batch.manifest)
            if total + held > max_upload_batch_bytes():
                raise HTTPException(413, "Pending documents exceed the staging limit. Finish or cancel another upload.")
        root.mkdir(parents=True, exist_ok=True)
        reservation = StagingReservation(root, total)
        directory = None
        try:
            directory = new_job_staging_dir(root, str(uuid.uuid4()))
            files = stage_files(directory)
            for item in files:
                item.path.touch(exist_ok=False)
        except BaseException:
            if directory is not None:
                remove_staging(directory, root)
            reservation.release()
            raise
        batch = UploadBatch(key, owner, manifest.files, directory, files, [0] * len(files), reservation, time.monotonic())
        self.batches[key] = batch
        self.expired.pop(key, None)
        return batch.status(self.generation)

    def cancel(self, key: str, owner: str | None) -> None:
        batch = self.get(key, owner)
        if batch.admitted:
            raise HTTPException(409, "The upload has already been submitted for ingestion.")
        self._discard(batch)
