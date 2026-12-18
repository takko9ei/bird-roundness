"""Controller layer: HTTP request/response handling.

upload_router is imported lazily so lightweight submodules such as
controller.upload_limits can be used (and unit-tested) without pulling in
FastAPI and the image-processing stack.
"""

__all__ = ["upload_router"]


def __getattr__(name: str):
    if name == "upload_router":
        from controller.upload_controller import router

        return router
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
