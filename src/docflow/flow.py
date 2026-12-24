"""Scheduled runs. With a Prefect server: schedule, run history and alerts live there.
Without one: a plain loop, so `docflow watch` needs nothing else to be running."""

import logging
import time

from prefect import flow, task
from prefect.logging import get_run_logger
from prefect.settings import PREFECT_API_URL

from .config import get_settings
from .errors import ConfigError, ServiceDownError
from .logs import setup_logging
from .pipeline import Pipeline

log = logging.getLogger(__name__)


def _worth_retrying(task, run, state) -> bool:
    # A wrong key will still be wrong in 30 seconds.
    return not isinstance(state.result(raise_on_failure=False), ConfigError)


@task(retries=2, retry_delay_seconds=30, retry_condition_fn=_worth_retrying)
def process_inbox() -> dict[str, int]:
    settings = get_settings()
    setup_logging(settings.var)  # Prefect runs the flow in a process of its own
    pipeline = Pipeline(settings)
    try:
        return dict(pipeline.run())
    except ConfigError as e:
        log.error("run stopped", extra={"error": str(e), **(e.counts or {})})
        raise
    finally:
        pipeline.store.close()


@flow(name="docflow")
def docflow() -> dict[str, int]:
    counts = process_inbox()
    get_run_logger().info("result: %s", counts or "inbox is empty")
    return counts


def loop(interval: int) -> None:
    while True:
        try:
            process_inbox.fn()
        except ServiceDownError:
            pass  # already logged; the server may be back by the next run
        except ConfigError:
            raise  # a wrong key will still be wrong in a minute
        except Exception:
            log.exception("run failed, will retry", extra={"in_seconds": interval})
        time.sleep(interval)


def serve(interval: int) -> None:
    if not PREFECT_API_URL.value():
        return loop(interval)
    docflow.serve(name="inbox", interval=interval, limit=1)
