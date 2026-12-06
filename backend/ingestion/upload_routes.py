"""HTTP transport for workspace-owned resumable batches."""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from threading import BoundedSemaphore

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import UUID4

from backend.ingestion.resumable import UploadBatch, UploadManifest, UploadSessions
from backend.utils.hosted import BODY_TOTAL_SECONDS
from backend.utils.state import locked, run_locked
from backend.utils.uploads import RESUMABLE_CHUNK_BYTES


def require_tus(request: Request) -> None:
    if request.headers.get("Tus-Resumable") != "1.0.0":
        raise HTTPException(412, "Expected Tus-Resumable: 1.0.0.", headers={"Tus-Version": "1.0.0"})


def part_headers(request: Request) -> tuple[int, int]:
    require_tus(request)
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/offset+octet-stream":
        raise HTTPException(415, "Expected application/offset+octet-stream.")
    raw_length = request.headers.get("content-length")
    if raw_length is None:
        raise HTTPException(411, "Content-Length required for upload parts.")
    raw_offset = request.headers.get("upload-offset", "")
    if not all(0 < len(value) <= 19 and value.isascii() and value.isdecimal() for value in (raw_length, raw_offset)):
        raise HTTPException(400, "Invalid upload length or offset.")
    length = int(raw_length)
    if length > RESUMABLE_CHUNK_BYTES:
        raise HTTPException(413, "Upload part exceeds the request limit.")
    if length == 0:
        raise HTTPException(400, "An upload part must contain at least one byte.")
    return int(raw_offset), length


async def read_part(request: Request, length: int) -> bytearray:
    data = bytearray()
    try:
        async with asyncio.timeout(BODY_TOTAL_SECONDS):
            async for part in request.stream():
                if len(data) + len(part) > length:
                    raise HTTPException(400, "Upload part exceeds its declared length.")
                data.extend(part)
    except TimeoutError:
        raise HTTPException(408, "Upload part timed out.") from None
    if len(data) != length:
        raise HTTPException(400, "Incomplete upload part.")
    return data


def upload_router(
    context: Callable[[], tuple[UploadSessions, str | None]],
    create: Callable[[UploadManifest], dict],
    admit: Callable[[UploadBatch, asyncio.AbstractEventLoop], str],
) -> APIRouter:
    router = APIRouter(prefix="/api/ingest/uploads")
    readers = BoundedSemaphore(4)

    def lookup(batch_id: UUID4) -> UploadBatch:
        sessions, owner = context()
        return sessions.get(str(batch_id), owner)

    @router.post("", status_code=201)
    @locked
    def create_upload(manifest: UploadManifest):
        return create(manifest)

    @router.get("/{batch_id}")
    @locked
    def upload_status(batch_id: UUID4, response: Response):
        sessions, owner = context()
        response.headers["Cache-Control"] = "no-store"
        try:
            batch = sessions.get(str(batch_id), owner)
        except HTTPException as exc:
            exc.headers = {"Upload-Generation": sessions.generation, "Cache-Control": "no-store"}
            raise
        return batch.status(sessions.generation)

    @router.head("/{batch_id}/files/{index}")
    @locked
    def file_offset(batch_id: UUID4, index: int, request: Request):
        require_tus(request)
        batch = lookup(batch_id)
        size = batch.file_size(index)
        return Response(headers={"Tus-Resumable": "1.0.0", "Upload-Length": str(size),
                                 "Upload-Offset": str(batch.offsets[index]), "Cache-Control": "no-store"})

    @router.patch("/{batch_id}/files/{index}", status_code=204)
    async def upload_part(batch_id: UUID4, index: int, request: Request):
        offset, length = part_headers(request)

        def begin():
            batch = lookup(batch_id)
            batch.validate_part(index, offset, length)
            return batch

        batch = await asyncio.to_thread(run_locked, begin)
        if not readers.acquire(blocking=False):
            raise HTTPException(429, "Upload parts are busy. Retry shortly.", headers={"Retry-After": "2"})
        try:
            data = await read_part(request, length)

            def write():
                if lookup(batch_id) is not batch:
                    raise HTTPException(410, "This upload has been replaced.")
                return batch.append(index, offset, data)

            accepted = await asyncio.to_thread(run_locked, write)
        finally:
            readers.release()
        return Response(status_code=204, headers={"Upload-Offset": str(accepted), "Tus-Resumable": "1.0.0"})

    @router.post("/{batch_id}/complete", status_code=202)
    async def complete_upload(batch_id: UUID4):
        loop = asyncio.get_running_loop()

        def submit():
            batch = lookup(batch_id)
            if any(file.size != offset for file, offset in zip(batch.manifest, batch.offsets, strict=True)):
                raise HTTPException(409, "Some upload bytes are still missing.")
            status = admit(batch, loop)
            return {"job_id": batch.directory.name, "status": status}

        return await asyncio.to_thread(run_locked, submit)

    @router.delete("/{batch_id}", status_code=204)
    @locked
    def cancel_upload(batch_id: UUID4):
        sessions, owner = context()
        sessions.cancel(str(batch_id), owner)
        return Response(status_code=204)

    return router
