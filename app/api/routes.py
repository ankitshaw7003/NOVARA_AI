
import json

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.services.ai_service import novara_ai


router = APIRouter(
    prefix="/api",
    tags=["NOVARA AI"],
)


class ChatRequest(BaseModel):

    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
    )

    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=64,
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError(
                "Message cannot be empty."
            )

        return value

    @field_validator("session_id")
    @classmethod
    def validate_session(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError(
                "Session ID cannot be empty."
            )

        return value


class ChatResponse(BaseModel):

    assistant: str
    provider: str
    response: str
    session_id: str


@router.get("/health")
def health_check():

    return {
        "status": "online",
        "assistant": "NOVARA_AI",
        "message": "NOVARA systems initialized.",
    }


@router.post(
    "/chat",
    response_model=ChatResponse,
)
def chat(request: ChatRequest):

    try:

        return novara_ai.chat(
            request.message,
            request.session_id,
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:

        raise HTTPException(
            status_code=503,
            detail=(
                "AI service unavailable. "
                "Check the configured AI provider."
            ),
        ) from error


@router.post("/chat/stream")
def chat_stream(request: ChatRequest):

    def generate_events():

        try:

            for chunk in novara_ai.stream_chat(
                request.message,
                request.session_id,
            ):

                event = {
                    "type": "chunk",
                    "content": chunk,
                }

                yield (
                    "data: "
                    + json.dumps(event, ensure_ascii=False)
                    + "\n\n"
                )

            yield (
                "data: "
                + json.dumps({
                    "type": "done",
                    "session_id": request.session_id,
                })
                + "\n\n"
            )

        except Exception:

            yield (
                "data: "
                + json.dumps({
                    "type": "error",
                    "message": (
                        "NOVARA encountered an error "
                        "while generating the response."
                    ),
                })
                + "\n\n"
            )

    return StreamingResponse(
        generate_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

