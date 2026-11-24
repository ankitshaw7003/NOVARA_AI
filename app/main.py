
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.core.config import settings
from app.services.memory_service import initialize_memory
from app.services.ai_service import novara_ai


@asynccontextmanager
async def lifespan(app: FastAPI):

    initialize_memory()

    print("NOVARA_AI initialized.")
    print("Conversation memory initialized.")

    try:
        yield

    finally:
        print("NOVARA_AI shutting down.")

        novara_ai.shutdown_memory_executor(wait=True)

        print("NOVARA background memory executor stopped.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="NOVARA Personal AI Assistant",
    lifespan=lifespan,
)

app.include_router(router)


@app.get("/")
def root():

    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "online",
        "message": "Welcome to NOVARA_AI.",
    }

