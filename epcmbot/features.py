"""Feature engineering for the EPCM microstructure strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from epcmbot.schemas import DEFAULT_FEATURE_COLUMNS


def build_feature_frame(market_df: pd.DataFrame, horizon_seconds: int = 3) -> pd.DataFrame:
    """Build research features and the forward return target.

    Args:
        market_df: Validated market DataFrame.
        horizon_seconds: Forward horizon used by the paper.

    Returns:
        A feature DataFrame with the target column attached.
    """

    frame = market_df.copy()

    # 论文强调使用盘口顶部和同期成交流的紧凑特征，因此这里只保留最可迁移的一组。
    fill_columns = [
        "bid_price",
        "ask_price",
        "bid_size",
        "ask_size",
        "buy_volume",
        "sell_volume",
        "buy_vwap",
        "sell_vwap",
    ]
    frame[fill_columns] = frame[fill_columns].ffill()

    frame["mid_price"] = (frame["bid_price"] + frame["ask_price"]) / 2.0
    frame["spread"] = frame["ask_price"] - frame["bid_price"]
    frame["relative_spread"] = frame["spread"] / frame["mid_price"]
    frame["top_depth"] = frame["bid_size"] + frame["ask_size"]

    safe_top_depth = frame["top_depth"].replace(0.0, np.nan)
    safe_total_volume = (frame["buy_volume"] + frame["sell_volume"]).replace(0.0, np.nan)

    frame["depth_imbalance"] = (frame["bid_size"] - frame["ask_size"]) / safe_top_depth
    frame["net_volume"] = frame["buy_volume"] - frame["sell_volume"]
    frame["order_flow_imbalance"] = frame["net_volume"] / safe_total_volume
    frame["buy_vwap_deviation"] = (frame["buy_vwap"] - frame["mid_price"]) / frame["mid_price"]
    frame["sell_vwap_deviation"] = (frame["sell_vwap"] - frame["mid_price"]) / frame["mid_price"]
    frame["vwap_pressure"] = (
        (frame["buy_vwap"] * frame["buy_volume"]) - (frame["sell_vwap"] * frame["sell_volume"])
    ) / (safe_total_volume * frame["mid_price"])

    future_mid = frame["mid_price"].shift(-horizon_seconds)
    frame["target_log_return"] = np.log(future_mid / frame["mid_price"])
    frame["horizon_seconds"] = horizon_seconds

    frame = frame.dropna(subset=DEFAULT_FEATURE_COLUMNS + ["target_log_return"]).reset_index(drop=True)
    return frame
