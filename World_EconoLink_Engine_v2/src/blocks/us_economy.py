"""
us_economy.py
米国マクロ経済ブロック。

notebookで学習・保存した pkl モデルをロードし、6ステップで計算する。
日本ブロックへの主要な波及経路:
  - us.long_rate   → JP USDJPY（日米金利差）
  - us.short_rate  → JP USDJPY（金利差）
  - us.inflation   → JP USDJPY（実質金利差）
  - us.gdp         → JP 輸出数量指数 → JP GDP  ※前年比 (%)
  - us.manufacturing_confidence → JP 日銀短観DI製造業

計算順序（完全版 ②〜⑦ に対応）:
  Step1: 米CPI・米失業率・米実質賃金（並列 / AR項のみ）
  Step2: 米FFrate（テイラールール / ★循環カット: GDPギャップ(t-1)使用）
  Step3: 米10年債利回り
  Step4: 製造業景況感・米個人消費（並列 / Step3完了後）
  Step5: 米実質GDP
  Step6: 米GDPギャップ

モデルファイルの配置:
    <model_dir>/
        us_unemployment_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [us_cpi_lag-1, us_real_gdp_lag-1]
            モデル出力: 失業率_前年差（diff12）
            後処理: レベル = hist_tm12.unemployment + pred_diff
        us_inflation_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [CL=F_lag-1, us_manufacturing_confidence_lag-8, us_unemployment_rate]
            ※ CL=F_lag-1                        = prev_oil_price
            ※ us_manufacturing_confidence_lag-8 = hist_tm8_us.manufacturing_confidence
            ※ us_unemployment_rate              = cur.unemployment（Step1確定後）
        us_wage_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [us_unemployment_rate_lag-3, us_cpi_lag-3, ff_rate]
            ※ ff_rate = cur.short_rate（Step2確定後に計算）
        us_short_rate_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [us_cpi_lag-6, us_unemployment_rate, gdp_gap_lag-1]
            ※ us_cpi_lag-6         = hist_tm6_us.inflation
            ※ us_unemployment_rate = cur.unemployment（Step1確定後）
            ※ gdp_gap_lag-1        = prev.gdp_gap
        us_long_rate_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [us_cpi_lag-1, gdp_gap_lag-1, ff_rate]
        us_manufacturing_confidence_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [us_cpi, us_10y_前年差, CL=F_前年比]
            ※ us_10y_前年差 = calc_diff12(cur.long_rate, hist_tm12_us.long_rate)
            ※ CL=F_前年比   = calc_yoy(oil_price, hist_tm12_oil)  ← % 単位（pct_change(12)×100 スケール）
        us_consumption_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [us_manufacturing_confidence_lag-3, us_unemployment_rate, us_cpi]
        us_real_gdp_yoy_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [us_manufacturing_confidence_lag-1, us_unemployment_rate, 米国_実質政策金利]
            ※ us_manufacturing_confidence_lag-1 = prev.manufacturing_confidence
            ※ us_unemployment_rate              = cur.unemployment（Step1確定後）
            ※ 米国_実質政策金利                  = cur.short_rate - cur.inflation
        us_gdp_gap_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [us_average_hourly_earning_lag-3, us_unemployment_rate, us_cpi, us_10y]
            ※ us_average_hourly_earning_lag-3 = hist_tm3_us.wage_growth
            ※ us_unemployment_rate            = cur.unemployment（Step1確定後）
            ※ us_cpi                          = cur.inflation（Step1確定後）
            ※ us_10y                          = cur.long_rate（Step3確定後）
"""

import pickle
import logging
import pathlib
import pandas as pd
import numpy as np

from src.states import USState
from src.utils.proc_for_predict import (
    level_from_diff,
    apply_scaler_with_const,
    calc_diff12,
    calc_yoy,
    predict_with_contributions,
)

logger = logging.getLogger(__name__)

_MODEL_FILES: dict[str, str] = {
    # Step1（並列）
    "unemployment": "us_unemployment_v1.pkl",
    "inflation": "us_inflation_v1.pkl",
    "wage": "us_wage_v1.pkl",
    # Step2
    "short_rate": "us_short_rate_v1.pkl",
    # Step3
    "long_rate": "us_long_rate_v1.pkl",
    # Step4（並列）
    "manufacturing_confidence": "us_manufacturing_confidence_v1.pkl",
    "consumption": "us_consumption_v1.pkl",
    # Step5
    "gdp": "us_real_gdp_yoy_v1.pkl",  # 実質GDP前年比 (%) を格納・予測する
    # Step6
    "gdp_gap": "us_gdp_gap_v1.pkl",
}

def _load_pkl(path: pathlib.Path):
    if not path.exists():
        raise FileNotFoundError(
            f"モデルファイルが見つかりません: {path}\n"
            f"models/ フォルダに {path.name} を配置してください。"
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def _predict(model, X: np.ndarray) -> float:
    result = model.predict(np.atleast_2d(X))
    return float(result[0]) if hasattr(result, "__len__") else float(result)


class USEconomyBlock:
    """
    学習済みモデルをロードして米国マクロ変数を計算するブロック。

    engine.py からは以下のように呼ばれる:
        block = USEconomyBlock(model_dir="models")
        cur.us = block.update(prev_state.us, oil_price, hist_tm12_us, hist_tm8_us, prev_oil_price)
    """

    def __init__(self, model_dir: str = "models", track_contributions: bool = False):
        self._track = track_contributions
        self.last_contributions: dict[str, dict] = {}
        self._model_dir = pathlib.Path(model_dir)
        self._models: dict = {}
        self._scalers: dict = {}
        self._load_all()

    def _load_all(self) -> None:
        for key, filename in _MODEL_FILES.items():
            path = self._model_dir / filename
            try:
                obj = _load_pkl(path)
                if isinstance(obj, dict) and "model" in obj:
                    self._models[key] = obj["model"]
                    if "scaler" in obj:
                        self._scalers[key] = obj["scaler"]
                else:
                    self._models[key] = obj
                logger.debug("ロード完了: %s", path)
            except (FileNotFoundError, ModuleNotFoundError) as e:
                logger.warning("モデルロード失敗 (%s): %s", filename, e)
                self._models[key] = None

    def _model(self, key: str):
        m = self._models.get(key)
        if m is None:
            raise RuntimeError(
                f"モデル '{key}' がロードされていません。"
                f"{self._model_dir / _MODEL_FILES[key]} を確認してください。"
            )
        return m

    def _predict_tracked(self, key: str, X: np.ndarray, feature_names: list) -> float:
        """predict() を呼び出し、track_contributions=True のとき各特徴量寄与を記録する。"""
        model = self._model(key)
        if self._track:
            val, contribs = predict_with_contributions(model, X, feature_names)
            self.last_contributions[key] = contribs
            return val
        return _predict(model, X)

    # ══════════════════════════════════════════════════════════════
    # Public
    # ══════════════════════════════════════════════════════════════

    def update(
        self,
        prev: USState,
        oil_price: float,
        hist_tm12_us: USState,
        hist_tm8_us: USState,
        hist_tm6_us: USState,
        hist_tm3_us: USState,
        prev_oil_price: float,
        hist_tm12_oil: float,
    ) -> USState:
        """
        前期状態 prev と原油価格から当期 USState を生成して返す。

        Parameters
        ----------
        prev          : 前期確定 USState (t-1)
        oil_price     : 当期 WTI 原油価格 ($/bbl)
        hist_tm12_us  : 12ヶ月前の USState (t-12) — 失業率足し戻し・製造業景況感の前年差に使用
        hist_tm8_us   : 8ヶ月前の USState  (t-8)  — インフレ率の製造業景況感ラグに使用
        hist_tm6_us   : 6ヶ月前の USState  (t-6)  — FF rate の CPI ラグに使用
        hist_tm3_us   : 3ヶ月前の USState  (t-3)  — 賃金・個人消費の景況感ラグに使用
        prev_oil_price: 前期 WTI 原油価格 ($/bbl)  — インフレ率の CL=F_lag-1 に使用
        hist_tm12_oil : 12ヶ月前の原油価格 ($/bbl) — 製造業景況感の CL=F 前年比に使用
        """
        self.last_contributions = {}
        cur = USState()

        # ── Step1: 失業率→CPI（インフレが失業率を特徴量に使うため失業率を先に計算） ──
        cur.unemployment = self._step_unemployment(prev, hist_tm12_us)
        cur.inflation = self._step_inflation(cur, prev_oil_price, hist_tm8_us)

        # ── Step2: FFrate ★循環カット（GDPギャップは t-1 を使用） ───
        cur.short_rate = self._step_ff_rate(prev, cur, hist_tm6_us)

        # ── Step2.5: 賃金（ff_rate確定後に計算） ────────────────────
        cur.wage_growth = self._step_wage(cur, hist_tm3_us)

        # ── Step3: 10年債利回り ────────────────────────────────────
        cur.long_rate = self._step_long_rate(prev, cur)

        # ── Step4: 製造業景況感・個人消費（並列） ─────────────────────────
        cur.manufacturing_confidence = self._step_manufacturing_confidence(
            cur, oil_price, hist_tm12_us, hist_tm12_oil
        )
        cur.consumption = self._step_consumption(cur, hist_tm3_us)

        # ── Step5: 実質GDP ─────────────────────────────────────────
        cur.gdp = self._step_gdp(prev, cur)

        # ── Step6: GDPギャップ ─────────────────────────────────────
        cur.gdp_gap = self._step_gdp_gap(cur, hist_tm3_us)

        return cur

    # ══════════════════════════════════════════════════════════════
    # Step1: CPI・失業率・賃金
    # ══════════════════════════════════════════════════════════════
    def _step_unemployment(
        self,
        prev: USState,
        hist_tm12_us: USState,
    ) -> float:
        """
        目的変数: 失業率_前年差（diff12）
        特徴量（StandardScaler適用後 + 定数列）:
          [us_cpi_lag-1, us_real_gdp_lag-1]
        ※ us_cpi_lag-1      = prev.inflation（CPI前年比 t-1）
        ※ us_real_gdp_lag-1 = prev.gdp（実質GDP前年比 % — USState.gdp は前年比で格納）
        後処理: レベル = hist_tm12_us.unemployment + pred_diff
        """
        scaler = self._scalers.get("unemployment")
        if scaler is None:
            raise RuntimeError(
                "us_unemployment_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/us_失業率_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                prev.inflation,  # us_cpi_lag-1
                prev.gdp,        # us_real_gdp_lag-1（前年比 %）
            ],
            scaler,
        )
        pred_diff = self._predict_tracked(
            "unemployment", X, ["cpi_t1", "gdp_t1"],
        )
        if self._track and "unemployment" in self.last_contributions:
            self.last_contributions["unemployment"]["lag12_level"] = hist_tm12_us.unemployment
        return level_from_diff(pred_diff, hist_tm12_us.unemployment)

    def _step_inflation(
        self,
        cur: USState,
        prev_oil_price: float,
        hist_tm8_us: USState,
    ) -> float:
        """
        目的変数: 米CPI前年比 (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [CL=F_lag-1, us_manufacturing_confidence_lag-8, us_unemployment_rate]
        ※ cur.unemployment は呼び出し前に確定済み
        """
        scaler = self._scalers.get("inflation")
        if scaler is None:
            raise RuntimeError(
                "us_inflation_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/us_インフレ率_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                prev_oil_price,  # CL=F_lag-1
                hist_tm8_us.manufacturing_confidence,  # us_manufacturing_confidence_lag-8
                cur.unemployment,  # us_unemployment_rate（当期）
            ],
            scaler,
        )
        return self._predict_tracked(
            "inflation", X, ["oil_t1", "mfg_conf_t8", "unemployment"],
        )

    def _step_wage(self, cur: USState, hist_tm3_us: USState) -> float:
        """
        目的変数: 平均時給前年比 (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [us_unemployment_rate_lag-3, us_cpi_lag-3, ff_rate]
        ※ us_unemployment_rate_lag-3 = hist_tm3_us.unemployment
        ※ us_cpi_lag-3              = hist_tm3_us.inflation
        ※ ff_rate                   = cur.short_rate（Step2確定後）
        """
        scaler = self._scalers.get("wage")
        if scaler is None:
            raise RuntimeError(
                "us_wage_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/us_平均時給_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                hist_tm3_us.unemployment,  # us_unemployment_rate_lag-3
                hist_tm3_us.inflation,     # us_cpi_lag-3
                cur.short_rate,            # ff_rate（当期）
            ],
            scaler,
        )
        return self._predict_tracked(
            "wage", X, ["unemployment_t3", "cpi_t3", "short_rate"],
        )

    # ══════════════════════════════════════════════════════════════
    # Step2: FFrate（テイラールール）
    # ══════════════════════════════════════════════════════════════

    def _step_ff_rate(self, prev: USState, cur: USState, hist_tm6_us: USState) -> float:
        """
        目的変数: FFrate (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [us_cpi_lag-6, us_unemployment_rate, gdp_gap_lag-1]
        ※ us_cpi_lag-6         = hist_tm6_us.inflation
        ※ us_unemployment_rate = cur.unemployment（Step1確定後）
        ※ gdp_gap_lag-1        = prev.gdp_gap（★循環カット）
        """
        scaler = self._scalers.get("short_rate")
        if scaler is None:
            raise RuntimeError(
                "us_short_rate_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/us_政策金利_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                hist_tm6_us.inflation,  # us_cpi_lag-6
                cur.unemployment,       # us_unemployment_rate（当期）
                prev.gdp_gap,           # gdp_gap_lag-1（★循環カット）
            ],
            scaler,
        )
        return self._predict_tracked(
            "short_rate", X, ["cpi_t6", "unemployment", "gdp_gap_t1"],
        )

    # ══════════════════════════════════════════════════════════════
    # Step3: 10年債利回り
    # ══════════════════════════════════════════════════════════════

    def _step_long_rate(self, prev: USState, cur: USState) -> float:
        """
        目的変数: 米10年債利回り (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [us_cpi_lag-1, gdp_gap_lag-1, ff_rate]
        ※ us_cpi_lag-1   = prev.inflation
        ※ gdp_gap_lag-1  = prev.gdp_gap
        ※ ff_rate        = cur.short_rate（Step2確定後）
        """
        scaler = self._scalers.get("long_rate")
        if scaler is None:
            raise RuntimeError(
                "us_long_rate_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/us_長期金利_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const([
            prev.inflation,   # us_cpi_lag-1
            prev.gdp_gap,     # gdp_gap_lag-1
            cur.short_rate,   # ff_rate（当期）
        ], scaler)
        return self._predict_tracked(
            "long_rate", X, ["cpi_t1", "gdp_gap_t1", "short_rate"],
        )

    # ══════════════════════════════════════════════════════════════
    # Step4: 製造業景況感・個人消費
    # ══════════════════════════════════════════════════════════════

    def _step_manufacturing_confidence(
        self,
        cur: USState,
        oil_price: float,
        hist_tm12_us: USState,
        hist_tm12_oil: float,
    ) -> float:
        """
        目的変数: 製造業景況感（OECD BCI）水準値
        特徴量（StandardScaler適用後 + 定数列）:
          [us_cpi, us_10y_前年差, CL=F_前年比]
        ※ us_cpi      = cur.inflation
        ※ us_10y_前年差 = calc_diff12(cur.long_rate, hist_tm12_us.long_rate)
        ※ CL=F_前年比  = calc_yoy(oil_price, hist_tm12_oil)  ← % 単位
        """
        scaler = self._scalers.get("manufacturing_confidence")
        if scaler is None:
            raise RuntimeError(
                "us_manufacturing_confidence_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/us_製造業信頼感_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        long_rate_diff12 = calc_diff12(cur.long_rate, hist_tm12_us.long_rate)
        oil_yoy          = calc_yoy(oil_price, hist_tm12_oil)
        X = apply_scaler_with_const([
            cur.inflation,      # us_cpi
            long_rate_diff12,   # us_10y_前年差
            oil_yoy,            # CL=F_前年比（%）
        ], scaler)
        return self._predict_tracked(
            "manufacturing_confidence", X,
            ["cpi", "long_rate_diff12", "oil_yoy"],
        )

    def _step_consumption(self, cur: USState, hist_tm3_us: USState) -> float:
        """
        目的変数: 個人消費支出
        特徴量（StandardScaler適用後 + 定数列）:
          [us_manufacturing_confidence_lag-3, us_unemployment_rate, us_cpi]
        ※ us_manufacturing_confidence_lag-3 = hist_tm3_us.manufacturing_confidence
        ※ us_unemployment_rate              = cur.unemployment（Step1確定後）
        ※ us_cpi                            = cur.inflation（Step1確定後）
        """
        scaler = self._scalers.get("consumption")
        if scaler is None:
            raise RuntimeError(
                "us_consumption_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/us_個人消費支出_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const([
            hist_tm3_us.manufacturing_confidence,  # us_manufacturing_confidence_lag-3
            cur.unemployment,                      # us_unemployment_rate
            cur.inflation,                         # us_cpi
        ], scaler)
        return self._predict_tracked(
            "consumption", X, ["mfg_conf_t3", "unemployment", "cpi"],
        )

    # ══════════════════════════════════════════════════════════════
    # Step5: 実質GDP
    # ══════════════════════════════════════════════════════════════

    def _step_gdp(self, prev: USState, cur: USState) -> float:
        """
        目的変数: 実質GDP前年比 (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [us_manufacturing_confidence_lag-1, us_unemployment_rate, 米国_実質政策金利]
        ※ us_manufacturing_confidence_lag-1 = prev.manufacturing_confidence
        ※ us_unemployment_rate              = cur.unemployment
        ※ 米国_実質政策金利                  = cur.short_rate - cur.inflation
        """
        scaler = self._scalers.get("gdp")
        if scaler is None:
            raise RuntimeError(
                "us_real_gdp_yoy_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/us_実質GDP前年比_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        real_rate = cur.short_rate - cur.inflation
        X = apply_scaler_with_const([
            prev.manufacturing_confidence,  # us_manufacturing_confidence_lag-1
            cur.unemployment,               # us_unemployment_rate
            real_rate,                      # 米国_実質政策金利
        ], scaler)
        return self._predict_tracked(
            "gdp", X, ["mfg_conf_t1", "unemployment", "real_rate"],
        )

    # ══════════════════════════════════════════════════════════════
    # Step6: GDPギャップ
    # ══════════════════════════════════════════════════════════════

    def _step_gdp_gap(self, cur: USState, hist_tm3_us: USState) -> float:
        """
        目的変数: GDPギャップ (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [us_average_hourly_earning_lag-3, us_unemployment_rate, us_cpi, us_10y]
        ※ us_average_hourly_earning_lag-3 = hist_tm3_us.wage_growth
        ※ us_unemployment_rate            = cur.unemployment
        ※ us_cpi                          = cur.inflation
        ※ us_10y                          = cur.long_rate（Step3確定後）
        """
        scaler = self._scalers.get("gdp_gap")
        if scaler is None:
            raise RuntimeError(
                "us_gdp_gap_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/us_gdpギャップ_前年比_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const([
            hist_tm3_us.wage_growth,  # us_average_hourly_earning_lag-3
            cur.unemployment,         # us_unemployment_rate
            cur.inflation,            # us_cpi
            cur.long_rate,            # us_10y
        ], scaler)
        return self._predict_tracked(
            "gdp_gap", X, ["wage_t3", "unemployment", "cpi", "long_rate"],
        )
