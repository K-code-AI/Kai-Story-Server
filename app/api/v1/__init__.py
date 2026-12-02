"""API v1 router aggregation."""

from fastapi import APIRouter

from app.api.v1 import ai, auth, events, runtime, stories, system, users


api_router = APIRouter(prefix="/api/v1")
api_router.include_router(system.router)
api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(events.router)
api_router.include_router(stories.router)
api_router.include_router(ai.router)
api_router.include_router(runtime.router)
