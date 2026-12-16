"""
Upload controller: single responsibility of handling /api/upload and health check.
Delegates image processing to the service layer; no business logic here.
"""

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from controller.upload_limits import (
    MAX_FILE_BYTES,
    UploadTooLarge,
    check_file_count,
    check_file_size,
    check_total_size,
)
from service.image_service import process_image

router = APIRouter()


@router.get("/")
async def root():
    """Health check."""
    return {"status": "ok", "message": "Image Upload API is running"}


@router.post("/api/upload")
async def upload_images(files: list[UploadFile] = File(...)):
    """
    Accept multiple images (multipart/form-data), delegate to service for processing,
    return a JSON list with filename, base64 image, and roundness per image.

    Requests over the limits in controller.upload_limits (file count,
    per-file size, total size) are rejected with HTTP 413 before any
    image processing runs. Each file is read with a cap of
    MAX_FILE_BYTES + 1 so an oversized upload is never fully loaded
    into memory just to be rejected.
    """
    try:
        check_file_count(len(files))
        payloads = []
        total = 0
        for file in files:
            filename = file.filename or "unnamed"
            data = await file.read(MAX_FILE_BYTES + 1)
            check_file_size(filename, len(data))
            total += len(data)
            check_total_size(total)
            payloads.append((filename, data))
    except UploadTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc

    results = []
    for filename, data in payloads:
        print(f"[Upload] Processing: {filename}")
        result = await run_in_threadpool(process_image, data, filename)
        results.append(result)
    return results
