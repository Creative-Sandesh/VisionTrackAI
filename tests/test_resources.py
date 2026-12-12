import logging

from src.resources import ResourceManager


def test_cleanup_continues_after_failure(caplog):
    order = []
    manager = ResourceManager(logging.getLogger("resource-test"))
    manager.register("first", lambda: order.append("first"))

    def fail():
        order.append("failed")
        raise OSError("close failed")

    manager.register("broken", fail)
    manager.register("last", lambda: order.append("last"))
    with caplog.at_level(logging.ERROR):
        errors = manager.close()
    assert order == ["last", "failed", "first"]
    assert errors == ["broken"]
    assert "Failed to release: broken" in caplog.text
    assert manager.close() == []
