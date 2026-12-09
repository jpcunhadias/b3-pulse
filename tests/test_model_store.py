import time

from b3_pulse.api.model_store import ModelStore


class FakeModel:
    def __init__(self, metadata: dict | None = None) -> None:
        self.metadata = type("Meta", (), {"metadata": metadata})()


class FakeRegistry:
    """An alias that can be moved, and a registry that can be down."""

    def __init__(self) -> None:
        self.version = "1"
        self.down = False
        self.loads: list[str] = []

    def resolve(self, name: str, alias: str) -> tuple[str, str | None]:
        if self.down:
            raise ConnectionError("mlflow is not answering")
        return self.version, f"run-{self.version}"

    def load(self, name: str, version: str) -> FakeModel:
        self.loads.append(version)
        return FakeModel({"lookback": 30, "ticker": "PETR4.SA"})


def make_store(registry: FakeRegistry) -> ModelStore:
    return ModelStore("m", "champion", 60, resolve=registry.resolve, load=registry.load)


def test_starts_empty_and_says_why_when_the_registry_is_down():
    registry = FakeRegistry()
    registry.down = True
    store = make_store(registry)

    assert store.refresh() is False

    assert store.current() is None
    status = store.status()
    assert status["version"] is None
    assert "ConnectionError" in status["error"]


def test_loads_the_aliased_version_with_its_serving_spec():
    registry = FakeRegistry()
    store = make_store(registry)

    assert store.refresh() is True

    served = store.current()
    assert served is not None
    assert served.uri == "models:/m/1"
    assert served.run_id == "run-1"
    assert served.spec.lookback == 30
    assert store.status()["error"] is None


def test_does_not_reload_while_the_alias_stays_put():
    registry = FakeRegistry()
    store = make_store(registry)
    store.refresh()

    assert store.refresh() is False

    assert registry.loads == ["1"]


def test_follows_the_alias_when_it_moves():
    registry = FakeRegistry()
    store = make_store(registry)
    store.refresh()
    registry.version = "2"

    assert store.refresh() is True

    served = store.current()
    assert served is not None
    assert served.version == "2"


def test_keeps_serving_the_loaded_model_when_the_registry_goes_down():
    registry = FakeRegistry()
    store = make_store(registry)
    store.refresh()
    registry.down = True

    store.refresh()

    served = store.current()
    assert served is not None
    assert served.version == "1"
    assert "ConnectionError" in store.status()["error"]


def test_the_background_thread_loads_and_then_follows_the_alias():
    registry = FakeRegistry()
    store = ModelStore("m", "champion", 0.01, resolve=registry.resolve, load=registry.load)

    store.start()
    try:
        deadline = time.monotonic() + 5
        while store.current() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        registry.version = "2"
        while registry.loads != ["1", "2"] and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        store.stop()

    assert registry.loads == ["1", "2"]
