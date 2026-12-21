"""
initial_state_loader.py

CSVを読み込み、シミュレーション t=0 の WorldState を実データで埋めて返すローダー。

CSVフォーマット（ワイド形式）:
  jp CSV : date 列 + JP変数列 + oil_price 列
  us CSV : date 列 + US変数列

設計方針:
  - base_date 以前の最新行を1行取得してフィールドに充てる
  - CSVが存在しない・列が欠損・読み込めない場合は例外を送出
    （デフォルト値へのフォールバックはしない）

使い方（engine.py から）:
    loader = InitialStateLoader(
        jp_path="data/jp_202602.csv",
        us_path="data/us_202602.csv",
        base_date="2026-02-01",
    )
    init_state = loader.build_world_state()
"""

from __future__ import annotations

import logging
import pathlib
from datetime import datetime
from typing import Optional

import pandas as pd

from src.states import JapanState, USState, WorldState

logger = logging.getLogger(__name__)

# jp CSVの列名 → JapanStateフィールド名（必須: 欠損時は例外）
_JP_COLUMNS: dict[str, str] = {
    "short_rate": "short_rate",
    "long_rate": "long_rate",
    "inflation": "inflation",
    "gdp": "gdp",
    "gdp_gap": "gdp_gap",
    "unemployment": "unemployment",
    "wage_growth": "wage_growth",
    "usd_jpy": "usd_jpy",
    "consumption": "consumption",
    "investment": "investment",
    "consumer_sentiment": "consumer_sentiment",
    "job_openings": "job_openings",
    "employment": "employment",  # 就業者数【万人】（一人当たり労働生産量の計算に使用）
}
_OIL_COLUMN = "oil_price"  # jp CSV 内の原油価格列

# jp CSVの列名 → JapanStateフィールド名（オプション: 欠損時は 0.0 で続行）
_JP_COLUMNS_OPT: dict[str, str] = {
    "housing_starts": "housing_starts",
    "production_inventory": "production_inventory",
    "export_volume": "export_volume",
    "corporate_goods_price": "corporate_goods_price",
    "tankan_all": "tankan_all",
    "economy_watcher": "economy_watcher",
    "operating_profit": "operating_profit",
}

# us CSVの列名 → USStateフィールド名（必須）
_US_COLUMNS: dict[str, str] = {
    "short_rate": "short_rate",
    "long_rate": "long_rate",
    "inflation": "inflation",
    "gdp": "gdp",
    "gdp_gap": "gdp_gap",
    "unemployment": "unemployment",
    "manufacturing_confidence": "manufacturing_confidence",
    "wage_growth": "wage_growth",
    "consumption": "consumption",
}

# us CSVの列名 → USStateフィールド名（オプション）
_US_COLUMNS_OPT: dict[str, str] = {}


class InitialStateLoader:
    """
    CSVからt=0のWorldStateを設定するローダー。

    パラメータ
    ----------
    jp_path : str
        日本マクロ指標CSVのパス
    us_path : str
        米国マクロ指標CSVのパス
    base_date : str, optional
        基準日。この日付以前の最新行を採用。
        フォーマット: "YYYY-MM-DD"（None の場合は今日）
    """

    def __init__(
        self,
        jp_path: str,
        us_path: str,
        base_date: Optional[str] = None,
    ):
        self._jp_path = pathlib.Path(jp_path)
        self._us_path = pathlib.Path(us_path)
        self._base_date = (
            datetime.strptime(base_date, "%Y-%m-%d") if base_date else datetime.today()
        )

    # ──────────────────────────────────────────────────────────────
    # Public
    # ──────────────────────────────────────────────────────────────

    def build_world_state(self) -> WorldState:
        """
        jp CSV / us CSV を読み込み、実データで埋めた WorldState(period=0) を返す。
        いずれかのCSV・列が欠損している場合は例外を送出する。
        """
        # JapanState + 原油価格
        jp_row = self._load_wide_row(self._jp_path)

        japan = JapanState()
        for col, field in _JP_COLUMNS.items():
            japan.__dict__[field] = self._require_float(jp_row, col, self._jp_path.name)
            logger.debug("  JP: %s = %.4f", field, japan.__dict__[field])

        for col, field in _JP_COLUMNS_OPT.items():
            val = self._parse_float(jp_row.get(col, ""))
            if val is not None:
                japan.__dict__[field] = val

        oil_price = self._require_float(jp_row, _OIL_COLUMN, self._jp_path.name)

        # スプレッド分解を実データから再計算
        japan.term_spread = japan.long_rate - japan.short_rate
        japan.inflation_premium = max(0.0, japan.inflation * 0.30)
        japan.risk_premium = max(0.0, japan.term_spread - japan.inflation_premium)

        # ── USState ──────────────────────────────────────────────
        us_row = self._load_wide_row(self._us_path)
        us = USState()
        for col, field in _US_COLUMNS.items():
            us.__dict__[field] = self._require_float(us_row, col, self._us_path.name)
            logger.debug("  US: %s = %.4f", field, us.__dict__[field])
        for col, field in _US_COLUMNS_OPT.items():
            val = self._parse_float(us_row.get(col, ""))
            if val is not None:
                us.__dict__[field] = val

        state = WorldState(period=0)
        state.japan = japan
        state.us = us
        state.oil_price = oil_price

        logger.info(
            "初期状態ロード完了 (基準日: %s)\n"
            "  JP: 短期金利=%.2f%%  長期金利=%.2f%%  CPI=%.1f%%\n"
            "      GDP YoY=%.1f%%  失業率=%.1f%%  USD/JPY=%.1f\n"
            "  US: FF=%.2f%%  10Y=%.2f%%  CPI=%.1f%%  GDP YoY=%.1f%%\n"
            "  原油: $%.1f",
            self._base_date.strftime("%Y-%m-%d"),
            japan.short_rate,
            japan.long_rate,
            japan.inflation,
            japan.gdp,
            japan.unemployment,
            japan.usd_jpy,
            us.short_rate,
            us.long_rate,
            us.inflation,
            us.gdp,
            oil_price,
        )
        return state

    def load_jp_series(self, cols: list) -> "pd.DataFrame":
        """
        jp CSV から指定列を base_date 以前の全行で返す（昇順）。
        HP フィルターなど全期間の時系列が必要な前処理で使用する。
        """
        df = self._resolve_df(self._jp_path)
        df = df.dropna(subset=["date"])
        df = (
            df[df["date"] <= self._base_date].sort_values("date").reset_index(drop=True)
        )
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"jp CSV に列が存在しません: {missing}")
        return df[cols]

    def build_historical_states(self, n: int = 12) -> list:
        """
        base_date 以前の n 期分の WorldState を返す（period = -n, ..., -1）。
        engine の history 先頭に prepend してシミュレーション前の実績期間として使う。
        """
        # ── JP ───────────────────────────────────────────────────
        _df_jp = self._resolve_df(self._jp_path)
        _df_jp = _df_jp.dropna(subset=["date"])
        _df_jp = _df_jp[_df_jp["date"] <= self._base_date].sort_values("date")
        jp_hist = _df_jp.tail(n + 1).head(n).reset_index(drop=True)

        # ── US ───────────────────────────────────────────────────
        _df_us = self._resolve_df(self._us_path)
        _df_us = _df_us.dropna(subset=["date"])
        _df_us = _df_us[_df_us["date"] <= self._base_date].sort_values("date")
        us_hist = _df_us.tail(n + 1).head(n).reset_index(drop=True)

        states = []
        for i in range(n):
            period = i - n  # -12, -11, ..., -1

            japan = JapanState()
            if i < len(jp_hist):
                row_jp = jp_hist.iloc[i].astype(str).to_dict()
                for col, field in _JP_COLUMNS.items():
                    val = self._parse_float(row_jp.get(col, ""))
                    if val is not None:
                        japan.__dict__[field] = val
                for col, field in _JP_COLUMNS_OPT.items():
                    val = self._parse_float(row_jp.get(col, ""))
                    if val is not None:
                        japan.__dict__[field] = val
                oil_price = self._parse_float(row_jp.get(_OIL_COLUMN, "")) or 0.0
            else:
                oil_price = 0.0

            us = USState()
            if i < len(us_hist):
                row_us = us_hist.iloc[i].astype(str).to_dict()
                for col, field in _US_COLUMNS.items():
                    val = self._parse_float(row_us.get(col, ""))
                    if val is not None:
                        us.__dict__[field] = val
                for col, field in _US_COLUMNS_OPT.items():
                    val = self._parse_float(row_us.get(col, ""))
                    if val is not None:
                        us.__dict__[field] = val

            ws = WorldState(period=period)
            ws.japan = japan
            ws.us = us
            ws.oil_price = oil_price
            states.append(ws)
            logger.debug("  historical state period=%d ロード完了", period)

        return states

    # ──────────────────────────────────────────────────────────────
    # Private
    # ──────────────────────────────────────────────────────────────

    def _resolve_df(self, path: pathlib.Path) -> "pd.DataFrame":
        """CSVを読み込み、date列をdatetime型に変換して返す。"""
        if not path.exists():
            raise FileNotFoundError(
                f"CSVファイルが見つかりません: {path}\n"
                f"params の jp_data / us_data にファイルパスを正しく指定してください。"
            )
        return pd.read_csv(path, encoding="utf-8-sig", parse_dates=["date"])

    def _load_wide_row(self, path: pathlib.Path) -> dict[str, str]:
        """
        ワイドフォーマットCSV（date列 + 複数変数列）から
        base_date 以前の最新行を dict[列名, 文字列値] で返す。

        Raises
        ------
        FileNotFoundError : ファイルが存在しない
        ValueError        : 有効なレコードがない、または基準日以前のデータがない
        """
        df = self._resolve_df(path)
        df = df.dropna(subset=["date"])

        if df.empty:
            raise ValueError(
                f"{path.name}: 有効なレコードがありません。date 列を確認してください。"
            )

        past = df[df["date"] <= self._base_date]
        if past.empty:
            raise ValueError(
                f"{path.name}: 基準日 {self._base_date.strftime('%Y-%m-%d')} "
                f"以前のデータがありません。"
            )

        latest_row = past.loc[past["date"].idxmax()]
        logger.debug(
            "  %s: %s の行を採用", path.name, latest_row["date"].strftime("%Y-%m-%d")
        )
        return latest_row.astype(str).to_dict()

    # ── ユーティリティ ────────────────────────────────────────────

    def _require_float(self, row: dict[str, str], col: str, csv_name: str) -> float:
        """rowから、列colをfloatで取得。欠損・不正値は ValueError。"""
        val = self._parse_float(row.get(col, ""))
        if val is None:
            raise ValueError(f"{csv_name}: 列 '{col}' が見つからないか値が不正です。")
        return val

    @staticmethod
    def _parse_float(s: str) -> float | None:
        try:
            return float(str(s).strip().replace(",", ""))
        except (ValueError, TypeError):
            return None