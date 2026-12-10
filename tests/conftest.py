import pytest

from qlbs import pipeline
from qlbs.config import Config, MarketParams


@pytest.fixture(scope="session")
def cfg() -> Config:
    return Config(market=MarketParams(n_paths=5000))


@pytest.fixture(scope="session")
def env(cfg):
    return pipeline.build_environment(cfg)
