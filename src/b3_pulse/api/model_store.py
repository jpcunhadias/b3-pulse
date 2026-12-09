"""The served model, kept in memory and followed in the background.

Two things the API must not depend on:

- MLflow being up when the API starts. After a reboot the two come up in
  no fixed order, so the API starts without a model, answers /health, and
  keeps trying.
- Being restarted to pick up a new model. The weekly retrain moves the
  `champion` alias on its own, and a rollback moves it back by hand.

So a daemon thread asks the registry which version the alias points at,
loads that version when it is not the one in memory, and swaps it in.
Requests only read what is already loaded; none of them waits on MLflow.
If the registry is unreachable, the model in memory keeps serving.
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import mlflow

from b3_pulse.config import settings
from b3_pulse.models.registry import ServingSpec, serving_spec

logger = logging.getLogger(__name__)

# How long to wait before asking again while there is nothing to serve yet.
RETRY_SECONDS = 15.0


@dataclass(frozen=True)
class ServedModel:
    name: str
    version: str
    run_id: str | None
    model: Any  # mlflow.pyfunc.PyFuncModel
    spec: ServingSpec
    loaded_at: str

    @property
    def uri(self) -> str:
        return f"models:/{self.name}/{self.version}"


def resolve_version(name: str, alias: str) -> tuple[str, str | None]:
    """Which version the alias points at right now, and the run behind it."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    version = mlflow.MlflowClient().get_model_version_by_alias(name, alias)
    return str(version.version), version.run_id


def load_version(name: str, version: str) -> Any:
    """Load by version number, so what is served is exactly what was resolved."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return mlflow.pyfunc.load_model(f"models:/{name}/{version}")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class ModelStore:
    def __init__(
        self,
        name: str,
        alias: str,
        poll_seconds: float,
        resolve: Callable[[str, str], tuple[str, str | None]] = resolve_version,
        load: Callable[[str, str], Any] = load_version,
    ) -> None:
        self.name = name
        self.alias = alias
        self.poll_seconds = poll_seconds
        self._resolve = resolve
        self._load = load
        self._current: ServedModel | None = None
        self._error: str | None = None
        self._checked_at: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def current(self) -> ServedModel | None:
        return self._current

    def status(self) -> dict[str, Any]:
        """What /health reports: the version being served, or why there is none."""
        current = self._current
        return {
            "name": self.name,
            "alias": self.alias,
            "version": current.version if current else None,
            "run_id": current.run_id if current else None,
            "loaded_at": current.loaded_at if current else None,
            "checked_at": self._checked_at,
            "error": self._error,
        }

    def refresh(self) -> bool:
        """Ask the registry once. True if a different version was loaded."""
        try:
            version, run_id = self._resolve(self.name, self.alias)
            current = self._current
            if current is not None and current.version == version:
                self._error = None
                return False
            model = self._load(self.name, version)
            loaded = ServedModel(
                name=self.name,
                version=version,
                run_id=run_id,
                model=model,
                spec=serving_spec(model),
                loaded_at=_now(),
            )
        except Exception as exc:
            # Whatever went wrong, the thread must survive it and the model
            # already in memory must keep serving.
            self._error = f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.warning("Could not refresh %s@%s: %s", self.name, self.alias, self._error)
            return False
        finally:
            self._checked_at = _now()

        self._current = loaded
        self._error = None
        logger.info("Now serving %s (run %s)", loaded.uri, run_id)
        return True

    def start(self) -> None:
        if self._thread is not None:
            return
        # A fresh event per thread: a stopped thread that is still inside a
        # slow MLflow call must not be revived by the next start().
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._follow, args=(self._stop,), name="model-store", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread = None

    def _follow(self, stop: threading.Event) -> None:
        while not stop.is_set():
            self.refresh()
            wait = self.poll_seconds
            if self._current is None:
                wait = min(RETRY_SECONDS, self.poll_seconds)
            stop.wait(wait)


store = ModelStore(settings.served_model, settings.served_alias, settings.registry_poll_seconds)
