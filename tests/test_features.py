import math

import pandas as pd

from epcmbot.features import build_feature_frame


def test_build_feature_frame_computes_expected_values() -> None:
    market_df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=6, freq="s", tz="UTC"),
            "symbol": ["TEST"] * 6,
            "bid_price": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "ask_price": [101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
            "bid_size": [10.0, 10.0, 12.0, 12.0, 14.0, 14.0],
            "ask_size": [8.0, 8.0, 6.0, 6.0, 5.0, 5.0],
            "buy_volume": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "sell_volume": [2.0, 3.0, 4.0, 5.0, 4.0, 3.0],
            "buy_vwap": [100.8, 101.7, 102.6, 103.5, 104.4, 105.3],
            "sell_vwap": [100.2, 101.1, 102.0, 102.9, 103.8, 104.7],
        }
    )

    features = build_feature_frame(market_df, horizon_seconds=3)
    first_row = features.iloc[0]

    assert math.isclose(first_row["mid_price"], 100.5)
    assert math.isclose(first_row["relative_spread"], 1.0 / 100.5)
    assert math.isclose(first_row["top_depth"], 18.0)
    assert math.isclose(first_row["depth_imbalance"], 2.0 / 18.0)
    assert math.isclose(first_row["net_volume"], 3.0)
    assert math.isclose(first_row["order_flow_imbalance"], 3.0 / 7.0)
    assert math.isclose(first_row["buy_vwap_deviation"], (100.8 - 100.5) / 100.5)
    assert math.isclose(first_row["sell_vwap_deviation"], (100.2 - 100.5) / 100.5)
    assert math.isclose(first_row["target_log_return"], math.log(103.5 / 100.5))
