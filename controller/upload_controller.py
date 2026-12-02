"""
Upload controller: single responsibility of handling /api/upload and health check.
Delegates image processing to the service layer; no business logic here.
"""

from fastapi import APIRouter, File, UploadFile
from starlette.concurrency import run_in_threadpool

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
    """
    results = []
    for file in files:
        filename = file.filename or "unnamed"
        print(f"[Upload] Processing: {filename}")
        data = await file.read()
        result = await run_in_threadpool(process_image, data, filename)
        results.append(result)
    return results
