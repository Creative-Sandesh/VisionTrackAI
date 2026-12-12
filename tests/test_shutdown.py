import signal

from src.shutdown import ShutdownHandler


def test_shutdown_request_and_restore(monkeypatch):
    previous = object()
    calls = []
    monkeypatch.setattr(signal, "getsignal", lambda signum: previous)
    monkeypatch.setattr(
        signal, "signal", lambda signum, handler: calls.append((signum, handler))
    )
    handler = ShutdownHandler()
    handler.register()
    assert len(calls) == 2
    handler.request_shutdown(signal.SIGINT)
    assert handler.stop_requested
    handler.restore()
    assert calls[-2:] == [(signal.SIGINT, previous), (signal.SIGTERM, previous)]
    assert handler.previous_handlers == {}
