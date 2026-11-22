
from fastapi import APIRouter, HTTPException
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

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError(
                "Message cannot be empty."
            )

        return value


class ChatResponse(BaseModel):

    assistant: str
    provider: str
    response: str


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

        return novara_ai.chat(request.message)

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

