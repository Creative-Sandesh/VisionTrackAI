
import signal
import threading


class ShutdownHandler:

    def __init__(self):

        self.stop_requested = False
        self.previous_handlers = {}

    def request_shutdown(
        self,
        signum=None,
        frame=None
    ):

        # Request safe termination
        self.stop_requested = True

    def register(self):

        # Python only permits signal registration on the main thread.
        if threading.current_thread() is not threading.main_thread():
            return

        for signum in (signal.SIGINT, signal.SIGTERM):
            self.previous_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, self.request_shutdown)

    def restore(self):
        if threading.current_thread() is not threading.main_thread():
            return

        for signum, handler in self.previous_handlers.items():
            signal.signal(signum, handler)
        self.previous_handlers.clear()
