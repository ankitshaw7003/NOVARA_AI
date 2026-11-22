
import sys

from PySide6.QtWidgets import QApplication

from app.desktop.main_window import NOVARAMainWindow


def main():

    application = QApplication(sys.argv)

    application.setApplicationName("NOVARA_AI")

    application.setOrganizationName("Novara")

    application.setStyle("Fusion")

    window = NOVARAMainWindow()

    window.show()

    sys.exit(application.exec())


if __name__ == "__main__":

    main()

