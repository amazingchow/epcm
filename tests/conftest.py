from pathlib import Path

import pandas as pd
import pytest

from epcmbot.data import load_market_frame
from epcmbot.features import build_feature_frame


@pytest.fixture(scope="session")
def fixture_path() -> Path:
    return Path(__file__).parent / "fixtures" / "binance" / "roseusdt_20240115_1s.csv"


@pytest.fixture(scope="session")
def market_frame(fixture_path: Path) -> pd.DataFrame:
    return load_market_frame(fixture_path)


@pytest.fixture(scope="session")
def feature_frame(market_frame: pd.DataFrame) -> pd.DataFrame:
    return build_feature_frame(market_frame)
