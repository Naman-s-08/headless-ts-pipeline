"""
Main FastAPI application entry point.

Sets up lifespan events (load model, connect DB), middleware (request ID),
exception handlers, and includes the API router.
"""

import logging
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request

import app.api as api_module
from app.config import get_settings
from app.db import AuditRepository
from app.exceptions import AppError, app_error_handler
from app.logging_config import request_id_var, setup_logging
from app.model import ToxicityModel


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and connect database on startup, clean up on shutdown."""
    setup_logging(get_settings().log_level)
    print("LIFESPAN: starting model load")

    # Load the toxicity model once
    m = ToxicityModel()
    m.load()
    print(f"LIFESPAN: model loaded, m is None: {m is None}")

    # Connect to the database
    r = AuditRepository()
    await r.connect()
    await r.ensure_indexes()

    # Share with api.py
    api_module.model = m
    api_module.repo = r

    if r._connected:
        logging.getLogger(__name__).info("startup complete - MongoDB connected")
    else:
        logging.getLogger(__name__).warning("startup complete - MongoDB NOT connected (offline mode)")
    yield

    # Shutdown
    await r.close()


app = FastAPI(title="Headless Trust & Safety Pipeline", version="0.1.0", lifespan=lifespan)
app.add_exception_handler(AppError, app_error_handler)
app.include_router(api_module.router)


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Add a unique request ID to every request for tracing."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = request_id
    token = request_id_var.set(request_id)
    try:
        response = await call_next(request)
    finally:
        request_id_var.reset(token)
    response.headers["X-Request-ID"] = request_id
    return response
