
from app.services.ai_service import novara_ai
from app.services.memory_service import initialize_memory


def main():

    initialize_memory()

    print("\n======================================")
    print("              NOVARA_AI")
    print("       PERSONAL AI ASSISTANT")
    print("======================================")

    print("Systems initialized.")
    print("Type 'exit' to close NOVARA.\n")

    while True:

        try:

            user_message = input("YOU: ").strip()

            if not user_message:
                continue

            if user_message.lower() in {
                "exit",
                "quit",
                "shutdown",
            }:

                print("\nNOVARA: Goodbye.")
                break

            result = novara_ai.chat(user_message)

            print(
                f"\nNOVARA [{result['provider']}]:"
            )

            print(result["response"])
            print()

        except KeyboardInterrupt:

            print("\nNOVARA: Shutting down.")
            break

        except Exception as error:

            print(
                f"\nNOVARA ERROR: {error}\n"
            )


if __name__ == "__main__":
    main()

