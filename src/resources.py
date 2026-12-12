
class ResourceManager:

    def __init__(self, logger):

        self.logger = logger
        self.callbacks = []

    def register(self, name, callback):

        # Register cleanup operation
        self.callbacks.append(
            (name, callback)
        )

    def close(self):

        # Release resources in reverse order
        while self.callbacks:

            name, callback = self.callbacks.pop()

            try:
                callback()

                self.logger.debug(
                    "Released resource: %s",
                    name
                )

            except Exception:

                self.logger.exception(
                    "Failed to release: %s",
                    name
                )
