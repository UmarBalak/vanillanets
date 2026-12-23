"""Single-key input for a foreground terminal. Restore line mode on exit."""

import os
import sys


class TerminalKeys:
    def __init__(self):
        self.fd = None
        self.saved = None

    def start(self):
        if sys.stdin is None or not sys.stdin.isatty():
            return
        try:
            fd = sys.stdin.fileno()
            if not os.isatty(fd):
                return
            if os.name != "nt":
                import termios
                import tty
                if os.tcgetpgrp(fd) != os.getpgrp():
                    return
                self.saved = termios.tcgetattr(fd)
                tty.setcbreak(fd, termios.TCSANOW)
            self.fd = fd
        except (AttributeError, OSError, ValueError):
            return

    def read(self, wait=False):
        if self.fd is None:
            return ""
        if os.name == "nt":
            import msvcrt
            if not wait and not msvcrt.kbhit():
                return ""
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):
                msvcrt.getwch()
                return ""
            if key == "\x03":
                raise KeyboardInterrupt
            return key.lower()
        import select
        if not wait and not select.select([self.fd], [], [], 0)[0]:
            return ""
        return os.read(self.fd, 1).decode("ascii", "ignore").lower() or "\x1b"

    def stop(self):
        if self.fd is not None and self.saved is not None:
            import termios
            termios.tcsetattr(self.fd, termios.TCSANOW, self.saved)
        self.fd = None
