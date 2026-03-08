"""
Application entry point. Creates FastAPI app, configures CORS, and mounts routes.
No business logic or image processing here; see controller and service layers.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from controller import upload_router

app = FastAPI(
    title="Image Upload API",
    description="Backend service for bird detection and roundness analysis",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router)
