
import os
import json
import threading
import tkinter as tk
import uuid

from datetime import datetime

import httpx


API_BASE_URL = os.getenv(
    "NOVARA_API_URL",
    "http://127.0.0.1:8000",
)


class NovaraDesktop:

    def __init__(self, root):

        self.root = root
        self.root.title("NOVARA AI")
        self.root.geometry("1100x720")
        self.root.minsize(850, 600)
        self.root.configure(bg="#0b1020")

        self.is_waiting = False
        self.session_id = uuid.uuid4().hex

        self.build_interface()
        self.check_backend()

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_application,
        )

    def build_interface(self):

        main = tk.Frame(
            self.root,
            bg="#0b1020",
        )
        main.pack(fill="both", expand=True)

        sidebar = tk.Frame(
            main,
            bg="#11182b",
            width=230,
        )
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(
            sidebar,
            text="NOVARA",
            bg="#11182b",
            fg="#ffffff",
            font=("Helvetica", 25, "bold"),
        ).pack(
            anchor="w",
            padx=25,
            pady=(35, 0),
        )

        tk.Label(
            sidebar,
            text="PERSONAL AI ASSISTANT",
            bg="#11182b",
            fg="#7f8da8",
            font=("Helvetica", 8, "bold"),
        ).pack(
            anchor="w",
            padx=27,
            pady=(4, 35),
        )

        self.add_sidebar_item(
            sidebar,
            "●  AI Chat",
            True,
        )

        self.add_sidebar_item(
            sidebar,
            "◉  Voice Assistant",
            False,
        )

        self.add_sidebar_item(
            sidebar,
            "▣  Computer Vision",
            False,
        )

        self.add_sidebar_item(
            sidebar,
            "⚙  Settings",
            False,
        )

        tk.Label(
            sidebar,
            text="DEVELOPMENT BUILD  •  0.1.0",
            bg="#11182b",
            fg="#65718a",
            font=("Helvetica", 8),
        ).pack(
            side="bottom",
            anchor="w",
            padx=20,
            pady=20,
        )

        content = tk.Frame(
            main,
            bg="#0b1020",
        )
        content.pack(
            side="left",
            fill="both",
            expand=True,
        )

        header = tk.Frame(
            content,
            bg="#11182b",
            height=75,
        )
        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="AI Assistant",
            bg="#11182b",
            fg="#ffffff",
            font=("Helvetica", 17, "bold"),
        ).pack(
            side="left",
            padx=28,
        )

        self.backend_status = tk.Label(
            header,
            text="● Checking backend...",
            bg="#11182b",
            fg="#f0b44d",
            font=("Helvetica", 10),
        )
        self.backend_status.pack(
            side="right",
            padx=25,
        )

        welcome = tk.Frame(
            content,
            bg="#0b1020",
        )
        welcome.pack(
            fill="x",
            padx=30,
            pady=(25, 10),
        )

        tk.Label(
            welcome,
            text="Hello, I'm NOVARA.",
            bg="#0b1020",
            fg="#ffffff",
            font=("Helvetica", 23, "bold"),
        ).pack(anchor="w")

        tk.Label(
            welcome,
            text=(
                "Your personal AI assistant. "
                "How can I help you today?"
            ),
            bg="#0b1020",
            fg="#8996ad",
            font=("Helvetica", 11),
        ).pack(
            anchor="w",
            pady=(6, 0),
        )

        chat_container = tk.Frame(
            content,
            bg="#0b1020",
        )
        chat_container.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=15,
        )

        self.chat_display = tk.Text(
            chat_container,
            bg="#11182b",
            fg="#e8edf7",
            font=("Helvetica", 12),
            wrap="word",
            relief="flat",
            padx=20,
            pady=20,
            spacing1=5,
            spacing3=12,
            state="disabled",
            insertbackground="#ffffff",
        )

        self.chat_display.pack(
            fill="both",
            expand=True,
        )

        self.chat_display.tag_configure(
            "user",
            foreground="#75aaff",
            font=("Helvetica", 11, "bold"),
        )

        self.chat_display.tag_configure(
            "assistant",
            foreground="#70e0b0",
            font=("Helvetica", 11, "bold"),
        )

        self.chat_display.tag_configure(
            "body",
            foreground="#e8edf7",
            font=("Helvetica", 11),
        )

        self.chat_display.tag_configure(
            "system",
            foreground="#8794aa",
            font=("Helvetica", 9, "italic"),
        )

        self.add_chat_message(
            "NOVARA",
            "I'm ready. Send me a message to start our conversation.",
            "assistant",
        )

        input_area = tk.Frame(
            content,
            bg="#11182b",
            padx=18,
            pady=16,
        )

        input_area.pack(
            side="bottom",
            fill="x",
            padx=30,
            pady=(0, 25),
            before=chat_container,
        )

        self.message_input = tk.Entry(
            input_area,
            bg="#1a243a",
            fg="#ffffff",
            insertbackground="#ffffff",
            relief="flat",
            font=("Helvetica", 12),
        )

        self.message_input.pack(
            side="left",
            fill="x",
            expand=True,
            ipady=13,
            padx=(0, 12),
        )

        self.message_input.bind(
            "<Return>",
            self.handle_enter,
        )

        self.send_button = tk.Button(
            input_area,
            text="Send",
            command=self.send_message,
            bg="#3978f6",
            fg="#ffffff",
            activebackground="#2864d8",
            activeforeground="#ffffff",
            relief="flat",
            font=("Helvetica", 11, "bold"),
            padx=24,
            pady=10,
            cursor="hand2",
        )

        self.send_button.pack(side="right")

        self.message_input.focus_set()

    def add_sidebar_item(
        self,
        parent,
        text,
        active,
    ):

        background = (
            "#1d2b48"
            if active
            else "#11182b"
        )

        foreground = (
            "#ffffff"
            if active
            else "#8794aa"
        )

        item = tk.Label(
            parent,
            text=text,
            bg=background,
            fg=foreground,
            font=("Helvetica", 11),
            anchor="w",
            padx=18,
            pady=13,
        )

        item.pack(
            fill="x",
            padx=12,
            pady=3,
        )

    def add_chat_message(
        self,
        sender,
        message,
        message_type,
    ):

        self.chat_display.configure(
            state="normal",
        )

        timestamp = datetime.now().strftime(
            "%H:%M"
        )

        tag = (
            "user"
            if message_type == "user"
            else "assistant"
            if message_type == "assistant"
            else "system"
        )

        self.chat_display.insert(
            "end",
            f"{sender}  ·  {timestamp}\n",
            tag,
        )

        self.chat_display.insert(
            "end",
            f"{message}\n\n",
            (
                "body"
                if message_type != "system"
                else "system"
            ),
        )

        self.chat_display.configure(
            state="disabled",
        )

        self.chat_display.see("end")

    def start_assistant_message(self):

        self.chat_display.configure(
            state="normal",
        )

        timestamp = datetime.now().strftime(
            "%H:%M"
        )

        self.chat_display.insert(
            "end",
            f"NOVARA  ·  {timestamp}\n",
            "assistant",
        )

        self.chat_display.insert(
            "end",
            "",
            "body",
        )

        self.chat_display.configure(
            state="disabled",
        )

        self.chat_display.see("end")

    def append_stream_chunk(self, chunk):

        self.chat_display.configure(
            state="normal",
        )

        self.chat_display.insert(
            "end",
            chunk,
            "body",
        )

        self.chat_display.configure(
            state="disabled",
        )

        self.chat_display.see("end")

    def finish_assistant_message(self):

        self.chat_display.configure(
            state="normal",
        )

        self.chat_display.insert(
            "end",
            "\n\n",
            "body",
        )

        self.chat_display.configure(
            state="disabled",
        )

        self.chat_display.see("end")

    def check_backend(self):

        def check():

            try:

                response = httpx.get(
                    f"{API_BASE_URL}/api/health",
                    timeout=3,
                )

                response.raise_for_status()

                self.root.after(
                    0,
                    lambda: self.backend_status.config(
                        text="● Backend connected",
                        fg="#70e0b0",
                    ),
                )

            except httpx.HTTPError:

                self.root.after(
                    0,
                    lambda: self.backend_status.config(
                        text="● Backend offline",
                        fg="#ff7777",
                    ),
                )

        threading.Thread(
            target=check,
            daemon=True,
        ).start()

    def handle_enter(self, event):

        self.send_message()

        return "break"

    def send_message(self):

        if self.is_waiting:
            return

        message = self.message_input.get().strip()

        if not message:
            return

        self.message_input.delete(
            0,
            "end",
        )

        self.add_chat_message(
            "YOU",
            message,
            "user",
        )

        self.start_assistant_message()

        self.is_waiting = True

        self.send_button.config(
            state="disabled",
            text="Generating...",
        )

        threading.Thread(
            target=self.request_ai_response,
            args=(message,),
            daemon=True,
        ).start()

    def request_ai_response(self, message):

        try:

            payload = {
                "message": message,
                "session_id": self.session_id,
            }

            timeout = httpx.Timeout(
                connect=10.0,
                read=None,
                write=30.0,
                pool=10.0,
            )

            with httpx.stream(
                "POST",
                f"{API_BASE_URL}/api/chat/stream",
                json=payload,
                timeout=timeout,
            ) as response:

                response.raise_for_status()

                for line in response.iter_lines():

                    if not line.startswith("data:"):
                        continue

                    raw_data = line[5:].strip()

                    if not raw_data:
                        continue

                    event = json.loads(raw_data)

                    event_type = event.get("type")

                    if event_type == "chunk":

                        chunk = event.get(
                            "content",
                            "",
                        )

                        if chunk:

                            self.root.after(
                                0,
                                self.append_stream_chunk,
                                chunk,
                            )

                    elif event_type == "done":

                        self.root.after(
                            0,
                            self.finish_assistant_message,
                        )

                        break

                    elif event_type == "error":

                        raise RuntimeError(
                            event.get(
                                "message",
                                "NOVARA streaming failed.",
                            )
                        )

            self.root.after(
                0,
                self.request_finished,
            )

        except httpx.HTTPStatusError as error:

            detail = error.response.text

            self.root.after(
                0,
                self.handle_error,
                f"Backend returned an error: {detail}",
            )

        except httpx.HTTPError as error:

            self.root.after(
                0,
                self.handle_error,
                f"Could not connect to NOVARA: {error}",
            )

        except Exception as error:

            self.root.after(
                0,
                self.handle_error,
                str(error),
            )

    def handle_error(self, error):

        self.add_chat_message(
            "SYSTEM",
            error,
            "system",
        )

        self.request_finished()

    def request_finished(self):

        self.is_waiting = False

        self.send_button.config(
            state="normal",
            text="Send",
        )

        self.message_input.focus_set()

    def close_application(self):

        self.root.destroy()


def main():

    root = tk.Tk()

    NovaraDesktop(root)

    root.mainloop()


if __name__ == "__main__":

    main()

