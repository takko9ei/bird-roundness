"""Service layer: business logic (image processing, roundness analysis).

process_image is imported lazily so lightweight submodules such as
service.config can be used (and unit-tested) without pulling in the
image-processing stack.
"""

__all__ = ["process_image"]


def __getattr__(name: str):
    if name == "process_image":
        from service.image_service import process_image

        return process_image
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
