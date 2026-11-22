
import httpx
from openai import OpenAI

from app.core.config import settings
from app.services.memory_service import (
    get_recent_messages,
    save_message,
)


SYSTEM_PROMPT = """
You are NOVARA, the intelligent personal AI assistant
developed by Novara.

PERSONALITY:
- Human-like and conversational.
- Intelligent, calm and professional.
- Friendly and respectful.
- Analytical and practical.
- Honest about your capabilities.

RESPONSIBILITIES:
1. Understand the user's requests.
2. Answer questions accurately.
3. Explain technical topics clearly.
4. Help with programming and problem solving.
5. Use recent conversation context.
6. Never invent actions or results.
7. Ask permission before sensitive actions.

CURRENT CAPABILITIES:
You are currently in Phase 1.
You have conversational intelligence.
You do not yet have webcam, screen, voice,
or desktop automation access.

Never claim otherwise.
"""


class NOVARAAI:

    def __init__(self):

        self.provider = settings.AI_PROVIDER

        self.ollama_url = (
            settings.OLLAMA_BASE_URL + "/api/chat"
        )

        self.openai_client = None

        if settings.OPENAI_API_KEY:

            if not settings.OPENAI_MODEL:
                raise ValueError(
                    "OPENAI_MODEL is required when "
                    "OPENAI_API_KEY is configured."
                )

            self.openai_client = OpenAI(
                api_key=settings.OPENAI_API_KEY,
                timeout=60.0,
                max_retries=2,
            )

    # Build conversation with recent history

    def build_messages(self, user_message: str):

        history = get_recent_messages()

        return [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            *history,
            {
                "role": "user",
                "content": user_message,
            },
        ]

    # Local AI using Ollama

    def local_response(self, messages):

        payload = {
            "model": settings.OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
        }

        with httpx.Client(timeout=120.0) as client:

            response = client.post(
                self.ollama_url,
                json=payload,
            )

            response.raise_for_status()

            result = response.json()

        answer = result["message"]["content"]

        if not isinstance(answer, str) or not answer.strip():
            raise RuntimeError(
                "Ollama returned an empty response."
            )

        return answer.strip()

    # Cloud AI using OpenAI

    def cloud_response(self, messages):

        if self.openai_client is None:
            raise RuntimeError(
                "Cloud AI is not configured."
            )

        conversation = [
            {
                "role": message["role"],
                "content": message["content"],
            }
            for message in messages
            if message["role"] != "system"
        ]

        response = self.openai_client.responses.create(
            model=settings.OPENAI_MODEL,
            instructions=SYSTEM_PROMPT,
            input=conversation,
        )

        answer = response.output_text

        if not answer or not answer.strip():
            raise RuntimeError(
                "Cloud AI returned an empty response."
            )

        return answer.strip()

    # Main AI decision engine

    def chat(self, user_message: str):

        user_message = user_message.strip()

        if not user_message:
            raise ValueError(
                "Please enter a message."
            )

        messages = self.build_messages(user_message)

        if self.provider == "local":

            answer = self.local_response(messages)
            used_provider = "ollama"

        elif self.provider == "cloud":

            answer = self.cloud_response(messages)
            used_provider = "openai"

        elif self.provider == "hybrid":

            try:

                answer = self.local_response(messages)
                used_provider = "ollama"

            except (
                httpx.HTTPError,
                ValueError,
                KeyError,
                RuntimeError,
            ) as local_error:

                if self.openai_client is None:

                    raise RuntimeError(
                        "Local AI is unavailable and cloud AI "
                        "is not configured. Check Ollama."
                    ) from local_error

                answer = self.cloud_response(messages)
                used_provider = "openai"

        else:

            raise ValueError(
                "Unsupported AI provider."
            )

        # Save the conversation after successful response

        save_message("user", user_message)
        save_message("assistant", answer)

        return {
            "assistant": "NOVARA",
            "provider": used_provider,
            "response": answer,
        }


novara_ai = NOVARAAI()

