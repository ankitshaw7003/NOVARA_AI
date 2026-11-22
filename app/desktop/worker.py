
import httpx

from PySide6.QtCore import QThread, Signal


class ChatWorker(QThread):

    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        api_url: str,
        message: str,
    ):

        super().__init__()

        self.api_url = api_url.rstrip("/")
        self.message = message

    def run(self):

        try:

            with httpx.Client(timeout=180.0) as client:

                response = client.post(
                    f"{self.api_url}/api/chat",
                    json={
                        "message": self.message
                    },
                )

                if response.is_error:

                    try:
                        error_data = response.json()

                        error_message = error_data.get(
                            "detail",
                            "AI request failed."
                        )

                    except ValueError:

                        error_message = "Invalid backend response."

                    raise RuntimeError(error_message)

                data = response.json()

                answer = data.get("response")

                if not isinstance(answer, str) or not answer.strip():

                    raise RuntimeError(
                        "NOVARA returned an empty response."
                    )

                self.succeeded.emit(answer.strip())

        except httpx.TimeoutException:

            self.failed.emit(
                "NOVARA took too long to respond. Please try again."
            )

        except httpx.ConnectError:

            self.failed.emit(
                "Cannot connect to NOVARA backend. "
                "Check whether FastAPI is running."
            )

        except (httpx.HTTPError, ValueError, RuntimeError) as error:

            self.failed.emit(str(error))

        except Exception:

            self.failed.emit(
                "An unexpected error occurred while communicating "
                "with NOVARA."
            )

