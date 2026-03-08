"""Controller layer: HTTP request/response handling."""

from controller.upload_controller import router as upload_router

__all__ = ["upload_router"]
