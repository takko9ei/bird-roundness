"""
Application entry point. Creates FastAPI app, configures CORS, and mounts routes.
No business logic or image processing here; see controller and service layers.
"""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from controller import upload_router
from service.config import parse_cors_origins

app = FastAPI(
    title="Image Upload API",
    description="Backend service for bird detection and roundness analysis",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=parse_cors_origins(os.environ.get("BIRD_CORS_ORIGINS")),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(upload_router)
