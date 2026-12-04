"""API v1 router aggregation."""

from fastapi import APIRouter

from app.api.v1 import (
    ai,
    auth,
    cards,
    characters,
    discover,
    events,
    images,
    images_assets,
    library,
    media,
    memories,
    migration,
    runtime,
    scenes,
    state,
    setup_comfyui,
    stories,
    system,
    users,
    worlds,
)


api_router = APIRouter(prefix="/api/v1")
api_router.include_router(system.router)
# Wizard step 5: the same three doors as the Setup page, open forever after.
api_router.include_router(setup_comfyui.router)
api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(events.router)
api_router.include_router(stories.router)
# The shelf other accounts browse. Separate from /stories on purpose: a reader
# has no claim on a story here, only on the card.
api_router.include_router(discover.router)
api_router.include_router(scenes.router)
api_router.include_router(state.router)
api_router.include_router(memories.router)
api_router.include_router(worlds.router)
# Before characters: /characters/import must not be read as an id.
api_router.include_router(cards.router)
api_router.include_router(characters.router)
# A folder of cards and books at once — see the module docstring for why this is
# not bolted onto either single-file importer.
api_router.include_router(migration.router)
api_router.include_router(ai.router)
api_router.include_router(runtime.router)
# Any logged-in player: portraits and covers belong to the stories they read.
api_router.include_router(media.router)
# Players draw, admins decide which engine draws — see the module docstring.
api_router.include_router(images.router)
# Checkpoints / LoRAs / VAEs: the engine's folders, reconciled with the library.
api_router.include_router(images_assets.router)
# Admin-only: the model catalogue describes this machine's filesystem.
api_router.include_router(library.router)
