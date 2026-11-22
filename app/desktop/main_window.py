
import html
import os

import httpx

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QTextBrowser,
    QLineEdit,
    QPushButton,
    QFrame,
)

from app.desktop.worker import ChatWorker


API_BASE_URL = os.getenv(
    "NOVARA_API_URL",
    "http://127.0.0.1:8000",
)


class NOVARAMainWindow(QMainWindow):

    def __init__(self):

        super().__init__()

        self.worker = None

        self.api_url = API_BASE_URL

        self.setWindowTitle("NOVARA_AI")

        self.resize(1100, 720)

        self.setMinimumSize(800, 550)

        self.setup_ui()

        self.check_backend()

    def setup_ui(self):

        central_widget = QWidget()

        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)

        main_layout.setContentsMargins(0, 0, 0, 0)

        main_layout.setSpacing(0)

        # Sidebar

        sidebar = QFrame()

        sidebar.setObjectName("sidebar")

        sidebar.setFixedWidth(230)

        sidebar_layout = QVBoxLayout(sidebar)

        sidebar_layout.setContentsMargins(20, 25, 20, 20)

        sidebar_layout.setSpacing(18)

        logo = QLabel("NOVARA")

        logo.setObjectName("logo")

        subtitle = QLabel("PERSONAL AI ASSISTANT")

        subtitle.setObjectName("subtitle")

        sidebar_layout.addWidget(logo)

        sidebar_layout.addWidget(subtitle)

        sidebar_layout.addSpacing(30)

        dashboard_label = QLabel("SYSTEM")

        dashboard_label.setObjectName("section_label")

        sidebar_layout.addWidget(dashboard_label)

        self.backend_status = QLabel("Checking backend...")

        self.backend_status.setObjectName("status")

        sidebar_layout.addWidget(self.backend_status)

        self.provider_status = QLabel("AI: Backend managed")

        self.provider_status.setObjectName("status")

        sidebar_layout.addWidget(self.provider_status)

        sidebar_layout.addSpacing(25)

        features_label = QLabel("CAPABILITIES")

        features_label.setObjectName("section_label")

        sidebar_layout.addWidget(features_label)

        self.voice_button = QPushButton("  Voice Assistant")

        self.voice_button.setObjectName("feature_button")

        self.voice_button.setEnabled(False)

        self.voice_button.setToolTip(
            "Voice functionality will be added in a future phase."
        )

        self.vision_button = QPushButton("  Computer Vision")

        self.vision_button.setObjectName("feature_button")

        self.vision_button.setEnabled(False)

        self.vision_button.setToolTip(
            "Vision functionality will be added in a future phase."
        )

        sidebar_layout.addWidget(self.voice_button)

        sidebar_layout.addWidget(self.vision_button)

        sidebar_layout.addStretch()

        footer = QLabel("NOVARA AI SYSTEMS\nVersion 0.2.0")

        footer.setObjectName("footer")

        sidebar_layout.addWidget(footer)

        # Main content

        content = QWidget()

        content_layout = QVBoxLayout(content)

        content_layout.setContentsMargins(30, 25, 30, 25)

        content_layout.setSpacing(18)

        # Header

        header = QHBoxLayout()

        heading = QLabel("NOVARA Intelligence")

        heading.setObjectName("heading")

        self.connection_label = QLabel("INITIALIZING")

        self.connection_label.setObjectName("connection")

        header.addWidget(heading)

        header.addStretch()

        header.addWidget(self.connection_label)

        content_layout.addLayout(header)

        # Welcome message

        welcome = QLabel(
            "Your intelligent personal assistant.\n"
            "Ask NOVARA anything to get started."
        )

        welcome.setObjectName("welcome")

        welcome.setWordWrap(True)

        content_layout.addWidget(welcome)

        # Chat history

        self.chat_view = QTextBrowser()

        self.chat_view.setObjectName("chat_view")

        self.chat_view.setOpenExternalLinks(False)

        self.chat_view.setReadOnly(True)

        self.chat_view.document().setDefaultFont(
            QFont("Arial", 12)
        )

        content_layout.addWidget(self.chat_view, 1)

        self.append_message(
            "NOVARA",
            "Hello! I'm NOVARA, your personal AI assistant. "
            "How can I help you today?",
            "#38BDF8",
        )

        # Input area

        input_container = QFrame()

        input_container.setObjectName("input_container")

        input_layout = QHBoxLayout(input_container)

        input_layout.setContentsMargins(12, 10, 12, 10)

        self.message_input = QLineEdit()

        self.message_input.setObjectName("message_input")

        self.message_input.setPlaceholderText(
            "Message NOVARA..."
        )

        self.message_input.returnPressed.connect(
            self.send_message
        )

        self.send_button = QPushButton("Send")

        self.send_button.setObjectName("send_button")

        self.send_button.clicked.connect(
            self.send_message
        )

        input_layout.addWidget(self.message_input, 1)

        input_layout.addWidget(self.send_button)

        content_layout.addWidget(input_container)

        # Assemble interface

        main_layout.addWidget(sidebar)

        main_layout.addWidget(content, 1)

        self.setStyleSheet(self.get_stylesheet())

    def get_stylesheet(self):

        return """
        QMainWindow {
            background-color: #0B1120;
        }

        QWidget {
            color: #E5E7EB;
            font-family: Arial;
        }

        #sidebar {
            background-color: #111827;
            border-right: 1px solid #263244;
        }

        #logo {
            color: #38BDF8;
            font-size: 29px;
            font-weight: bold;
            letter-spacing: 2px;
        }

        #subtitle {
            color: #94A3B8;
            font-size: 9px;
            letter-spacing: 1px;
        }

        #section_label {
            color: #64748B;
            font-size: 10px;
            font-weight: bold;
            letter-spacing: 1px;
        }

        #status {
            color: #CBD5E1;
            font-size: 11px;
        }

        #feature_button {
            background-color: #1E293B;
            color: #94A3B8;
            border: 1px solid #334155;
            padding: 11px;
            border-radius: 8px;
            text-align: left;
        }

        #footer {
            color: #64748B;
            font-size: 10px;
        }

        #heading {
            font-size: 23px;
            font-weight: bold;
            color: #F8FAFC;
        }

        #connection {
            color: #38BDF8;
            font-size: 10px;
            font-weight: bold;
        }

        #welcome {
            color: #94A3B8;
            font-size: 13px;
        }

        #chat_view {
            background-color: #111827;
            border: 1px solid #263244;
            border-radius: 12px;
            padding: 15px;
        }

        #input_container {
            background-color: #111827;
            border: 1px solid #334155;
            border-radius: 12px;
        }

        #message_input {
            background-color: transparent;
            border: none;
            color: #F8FAFC;
            padding: 10px;
            font-size: 14px;
        }

        #send_button {
            background-color: #0284C7;
            color: white;
            border: none;
            border-radius: 8px;
            padding: 11px 23px;
            font-weight: bold;
        }

        #send_button:hover {
            background-color: #0369A1;
        }

        QPushButton:disabled {
            background-color: #334155;
            color: #94A3B8;
        }
        """

    def check_backend(self):

        try:

            response = httpx.get(
                f"{self.api_url}/api/health",
                timeout=2.0,
            )

            response.raise_for_status()

            self.backend_status.setText(
                "● Backend connected"
            )

            self.backend_status.setStyleSheet(
                "color: #4ADE80;"
            )

            self.connection_label.setText(
                "SYSTEM ONLINE"
            )

            self.connection_label.setStyleSheet(
                "color: #4ADE80;"
            )

        except httpx.HTTPError:

            self.backend_status.setText(
                "● Backend disconnected"
            )

            self.backend_status.setStyleSheet(
                "color: #F87171;"
            )

            self.connection_label.setText(
                "BACKEND OFFLINE"
            )

            self.connection_label.setStyleSheet(
                "color: #F87171;"
            )

    def append_message(
        self,
        sender: str,
        message: str,
        color: str,
    ):

        safe_message = html.escape(message)

        safe_message = safe_message.replace(
            "\n",
            "<br>"
        )

        message_html = f"""
        <div style="margin: 12px 0;">
            <span style="
                color: {color};
                font-weight: bold;
                font-size: 13px;
            ">
                {html.escape(sender)}
            </span>

            <div style="
                color: #E2E8F0;
                margin-top: 5px;
                line-height: 1.6;
            ">
                {safe_message}
            </div>
        </div>
        """

        self.chat_view.append(message_html)

        scrollbar = self.chat_view.verticalScrollBar()

        scrollbar.setValue(
            scrollbar.maximum()
        )

    def send_message(self):

        message = self.message_input.text().strip()

        if not message:
            return

        if self.worker is not None:
            return

        self.append_message(
            "YOU",
            message,
            "#A78BFA",
        )

        self.message_input.clear()

        self.send_button.setEnabled(False)

        self.send_button.setText("Thinking...")

        self.connection_label.setText(
            "PROCESSING REQUEST"
        )

        self.worker = ChatWorker(
            self.api_url,
            message,
        )

        self.worker.succeeded.connect(
            self.handle_response
        )

        self.worker.failed.connect(
            self.handle_error
        )

        self.worker.finished.connect(
            self.request_finished
        )

        self.worker.finished.connect(
            self.worker.deleteLater
        )

        self.worker.start()

    def handle_response(self, response: str):

        self.append_message(
            "NOVARA",
            response,
            "#38BDF8",
        )

        self.connection_label.setText(
            "SYSTEM ONLINE"
        )

    def handle_error(self, error: str):

        self.append_message(
            "NOVARA SYSTEM",
            error,
            "#F87171",
        )

        self.connection_label.setText(
            "REQUEST FAILED"
        )

    def request_finished(self):

        self.worker = None

        self.send_button.setEnabled(True)

        self.send_button.setText("Send")

        self.message_input.setFocus()

        if self.backend_status.text().startswith("● Backend connected"):

            self.connection_label.setText(
                "SYSTEM ONLINE"
            )

