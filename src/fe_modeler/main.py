import argparse
import sys
import threading
import time

from PySide6.QtWidgets import QApplication

from gui import MainWindow



def wait_to_initialize(window: MainWindow, delay: float):
    """Pause a moment, then initialize the FEProblem through the MainWindow.

    Makes sure the window and event loop are ready before running any of its code.  Hopefully I find a better way to do
    this.

    Args:
        window: The MainWindow of the application
        delay: How long to pause
    """

    time.sleep(delay)
    window.setEnabled(True)
    window.input_widget.apply_button.clicked.emit()


def main_gui():
    App = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    t = threading.Thread(target=wait_to_initialize, args=(window, 1))
    t.start()
    sys.exit(App.exec())


if __name__ == '__main__':
    main_gui()
