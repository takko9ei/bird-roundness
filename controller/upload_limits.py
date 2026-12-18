"""Upload size/count limits for /api/upload.

Pure logic with no web-framework imports so the limits can be unit-tested
without the heavy image-processing dependencies. The controller turns
UploadTooLarge into an HTTP 413 response.
"""

MAX_FILES = 20
MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MiB per image
MAX_TOTAL_BYTES = 100 * 1024 * 1024  # 100 MiB across one request


class UploadTooLarge(ValueError):
    """Raised when an upload exceeds a configured limit."""


def check_file_count(count: int) -> None:
    if count > MAX_FILES:
        raise UploadTooLarge(f"一次最多上传 {MAX_FILES} 张图片，收到 {count} 张。")


def check_file_size(filename: str, size: int) -> None:
    if size > MAX_FILE_BYTES:
        raise UploadTooLarge(
            f"图片 {filename} 超过单张上限 {MAX_FILE_BYTES // (1024 * 1024)} MiB。"
        )


def check_total_size(total: int) -> None:
    if total > MAX_TOTAL_BYTES:
        raise UploadTooLarge(
            f"本次上传总大小超过上限 {MAX_TOTAL_BYTES // (1024 * 1024)} MiB。"
        )
