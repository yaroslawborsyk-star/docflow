"""Error taxonomy: what the pipeline does next depends only on the class."""


class TransientError(Exception):
    """Network, rate limit, 5xx: the document is retried on a later run."""

    def __init__(self, message: str, retry_after: float | None = None, cost_usd: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after
        self.cost_usd = cost_usd  # what the failed extraction cost; None = unknown


class PermanentError(Exception):
    """Retrying cannot help: a human has to look at this document."""

    def __init__(self, message: str, cost_usd: float | None = None):
        super().__init__(message)
        self.cost_usd = cost_usd


class ReviewError(Exception):
    """A human decision cannot be applied; nothing has been changed."""


class ConfigError(Exception):
    """Bad key, no credit, unknown model: stop the run, blame no document."""

    counts: dict[str, int] | None = None  # what the stopped run had done by then; None = it never started


class ServiceDownError(ConfigError):
    """The model server is down or overloaded: also stops the run, but `watch` keeps trying.

    `maybe_document`: the server did answer, with a 5xx, so this document alone may be the cause.
    Then the run stops only if the next document sent to the model meets the same.
    """

    def __init__(self, message: str, maybe_document: bool = False):
        super().__init__(message)
        self.maybe_document = maybe_document
