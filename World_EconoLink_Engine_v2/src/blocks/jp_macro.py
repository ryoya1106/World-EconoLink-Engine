"""
jp_macro.py
日本マクロ経済ブロック。

notebookで学習・保存した pkl モデルをロードし、12ステップで計算する。
計算ロジック（係数）はすべてモデルファイルに格納されており、
このクラスはフィーチャー組み立てと predict() 呼び出しのみを担当する。

計算順序（完全版 ⑧〜⑳ に対応）:
  Step⑧ : インフレ率・失業率・求人数（並列 / AR項 or 外生入力のみ）
  Step⑨ : 賃金
  Step⑩ : 就業者数
  Step⑪ : 長期金利（★循環カット: gdp_per_worker は t-1 保存値を使用）
  Step⑫ : USDJPY
  Step⑬ : USDJPY依存指標（日銀短観DI製造業・輸出数量指数・生産財在庫率・
                          企業物価指数・景気ウォッチャー）（並列）
  Step⑭ : 生産・景況感（消費者態度指数・鉱工業用生産財在庫率指数・住宅着工・業況判断DI）（並列）
  Step⑮ : 実質消費支出
  Step⑯ : 実質設備投資
  Step⑰ : 実質GDP
  Step⑱ : GDPギャップ
  Step⑲ : gdp_per_worker 状態更新（モデルなし）
  Step⑳ : 営業利益（前年比 %）

モデルファイルの配置:
    <model_dir>/
      ─ Step⑧ ────────────────────────────────────────────────────────
        jp_inflation_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [short_rate, usd_jpy(t-1), oil(t-6), tankan_DI(t-3)]

        jp_job_openings_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [economy_watcher(t-3), gdp_gap(t-1)]

        jp_unemployment_v2.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [unemployment_lag-1, 就業者_前年比(t-1), job_openings(t), log(inflation(t)+3)]
            ※ unemployment_lag-1 = prev.unemployment（AR項）
            ※ job_openings(t) を使うため求人数を失業率より先に計算する
      ─ Step⑨ ────────────────────────────────────────────────────────
        jp_wage_v2.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [総合CPI, operating_profit_lag-1, wage_growth_lag-1]
            ※ operating_profit_lag-1 = prev.operating_profit（前期の億円レベル）
            ※ wage_growth_lag-1      = prev.wage_growth（AR項）
      ─ Step⑩ ────────────────────────────────────────────────────────
        jp_employment_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [(一致)_C8営業利益(全産業)_lag-1, (先行)_L3新規求人数(除学卒)_lag-1, GDPギャップ_lag-1]
            モデル出力: 就業者数前年比 (%)
            ※ 営業利益_lag-1    = prev.operating_profit（前期の億円レベル）
            ※ 求人数_lag-1      = prev.job_openings（前期の新規求人数）
            ※ GDPギャップ_lag-1 = prev.gdp_gap
      ─ Step⑪ ────────────────────────────────────────────────────────
        jp_long_rate_v2.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [求人数_前年比, 政策金利_前年差, 総合CPI, 10年債利回り_前年差_lag-1]
            モデル出力: 10年債利回り_前年差（diff12）
            後処理: レベル = hist_tm12.long_rate + pred_diff
      ─ Step⑫ ────────────────────────────────────────────────────────
        jp_usd_jpy_v2.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [JPY=X_lag-1, 日本_実質政策金利, 日米金利差, 日米実質政策金利差, CL=F(原油)]
            ※ JPY=X_lag-1         = prev.usd_jpy
            ※ 日本_実質政策金利     = short_rate - inflation
            ※ 日米金利差           = us.long_rate - cur.long_rate
            ※ 日米実質政策金利差   = (us.short_rate - us.inflation) - (short_rate - inflation)
      ─ Step⑬ ────────────────────────────────────────────────────────
        jp_tankan_all_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [GDPギャップ_lag-1, 景気ウォッチャー(t-3),
               us_manufacturing_confidence(t-6), 営業利益_lag-1]
            ※ GDPギャップ_lag-1                = prev.gdp_gap
            ※ us_manufacturing_confidence(t-6) = hist_tm6.us.manufacturing_confidence
            ※ 営業利益_lag-1                   = prev.operating_profit
        jp_export_volume_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [usd_jpy, us_GDP_gap_lag-2, 鉱工業用生産財在庫率指数_lag-1]
            ※ us_GDP_gap_lag-2            = hist_tm2.us.gdp_gap
            ※ 鉱工業用生産財在庫率指数_lag-1 = prev.production_inventory
        jp_corporate_goods_price_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [usd_jpy, oil(t-1), us_cpi(t-1)]
            ※ oil(t-1)     = hist_tm1.oil_price
            ※ us_cpi(t-1)  = hist_tm1.us.inflation
        jp_economy_watcher_v2.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [求人数_前年比, 日本_実質政策金利差, wage_growth]
            ※ 求人数_前年比       = calc_yoy(cur.job_openings, hist_tm12.job_openings)
            ※ 日本_実質政策金利差 = cur.short_rate - cur.inflation
            ※ wage_growth       = cur.wage_growth
      ─ Step⑭ ────────────────────────────────────────────────────────
        jp_consumer_sent_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [wage_growth, inflation, usd_jpy, economy_watcher(t-1)]

        jp_production_inventory_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [export_volume, oil(t-3), tankan_all(t-3), usd_jpy]
            ※ oil(t-3)      = hist_tm3.oil_price
            ※ tankan_all(t-3) = hist_tm3.tankan_all
        jp_housing_starts_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [実質賃金_lag-3, (先行)_L6消費者態度指数_lag-1]
            モデル出力: 住宅着工床面積_前年比 (%)
            ※ 実質賃金_lag-3                = hist_tm3.wage_growth - hist_tm3.inflation
            ※ (先行)_L6消費者態度指数_lag-1 = prev.consumer_sentiment
      ─ Step⑮ ────────────────────────────────────────────────────────
        jp_consumption_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [economy_watcher(景気の現状判断水準), real_wage(=wage_growth-inflation)]
      ─ Step⑯ ────────────────────────────────────────────────────────
        jp_investment_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [景気の現状判断（水準）_合計_lag-3, (一致)_C8営業利益(全産業)_lag-1, JPY=X]
            モデル出力: 実質設備投資前年比 (%)
            ※ economy_watcher_lag-3  = hist_tm3.economy_watcher
            ※ operating_profit_lag-1 = prev.operating_profit（循環回避のため1期前を使用）
      ─ Step⑰ ────────────────────────────────────────────────────────
        jp_gdp_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [(先行)_L6消費者態度指数, 民間最終消費支出_家計最終消費支出]
            モデル出力: 実質GDP前年比 (%)
            ※ 消費者態度指数             = cur.consumer_sentiment (Step⑭確定)
            ※ 民間最終消費支出           = cur.consumption (Step⑮確定)
      ─ Step⑱ ────────────────────────────────────────────────────────
        jp_gdp_gap_v1.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [景気の現状判断（水準）_合計_lag-1, 輸出数量指数_lag-1, 米国GDPギャップ_lag-1]
            ※ economy_watcher_lag-1  = prev.economy_watcher
            ※ export_volume_lag-1    = prev.export_volume
            ※ 米国GDPギャップ_lag-1  = hist_tm1.us.gdp_gap (us_gdp_gap_v1.pkl の出力)
      ─ Step⑳ ────────────────────────────────────────────────────────
        jp_operating_profit_v2.pkl  {"model": OLS, "scaler": StandardScaler}
            特徴量（StandardScaler適用後 + 定数列）:
              [景気の現状判断（水準）_合計_lag-1, GDPギャップ_lag-1,
               10年債利回り_前年差, operating_profit_lag-1]
            モデル出力: 営業利益（億円）— 景気動向指数 一致系列 C8
            ※ economy_watcher_lag-1  = prev.economy_watcher
            ※ GDPギャップ_lag-1      = prev.gdp_gap（日本のGDPギャップ）
            ※ 10年債利回り_前年差     = calc_diff12(cur.long_rate, hist_tm12.long_rate)
            ※ operating_profit_lag-1 = prev.operating_profit（AR項）

"""

import pickle
import logging
import pathlib

import numpy as np

from src.states import JapanState
from src.utils.proc_for_predict import (
    calc_yoy,
    calc_diff12,
    level_from_diff,
    apply_scaler_with_const,
    predict_with_contributions,
)

logger = logging.getLogger(__name__)

# ── モデルファイル名マッピング ────────────────────────────────────────
_MODEL_FILES: dict[str, str] = {
    # ─ Step⑧ ─────────────────────────────────────────────────────
    "inflation": "jp_inflation_v1.pkl",
    "unemployment": "jp_unemployment_v2.pkl",
    "job_openings": "jp_job_openings_v1.pkl",
    # ─ Step⑨ ─────────────────────────────────────────────────────
    "wage": "jp_wage_v2.pkl",
    # ─ Step⑩ ─────────────────────────────────────────────────────
    "employment": "jp_employment_v1.pkl",
    # ─ Step⑪ ─────────────────────────────────────────────────────
    "long_rate": "jp_long_rate_v2.pkl",
    # ─ Step⑫ ─────────────────────────────────────────────────────
    # todo : このモデルには大きな問題あり。精度高いが昨今ドル円は投機的な動きをしているので
    # 実態との誤差が大きすぎる。
    # "fx": "jp_usd_jpy_v1.pkl",
    "fx": "jp_usd_jpy_v2.pkl",
    # ─ Step⑬ ─────────────────────────────────────────────────────
    "tankan_all": "jp_tankan_all_v1.pkl",
    "export_volume": "jp_export_volume_v1.pkl",
    "corporate_goods_price": "jp_corporate_goods_price_v1.pkl",
    "economy_watcher": "jp_economy_watcher_v2.pkl",
    # ─ Step⑭ ─────────────────────────────────────────────────────
    "consumer_sent": "jp_consumer_sent_v1.pkl",
    "production_inventory": "jp_production_inventory_v1.pkl",
    "housing_starts": "jp_housing_starts_v1.pkl",
    # ─ Step⑮ ─────────────────────────────────────────────────────
    "consumption": "jp_consumption_v1.pkl",
    # ─ Step⑯ ─────────────────────────────────────────────────────
    "investment": "jp_investment_v1.pkl",
    # ─ Step⑰ ─────────────────────────────────────────────────────
    "gdp": "jp_gdp_v1.pkl",
    # ─ Step⑱ ─────────────────────────────────────────────────────
    "gdp_gap": "jp_gdp_gap_v1.pkl",
    # ─ Step⑳ ─────────────────────────────────────────────────────
    "operating_profit": "jp_operating_profit_v2.pkl",
}


def _load_pkl(path: pathlib.Path):
    if not path.exists():
        raise FileNotFoundError(f"モデルファイルが見つかりません: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def _predict(model, X: np.ndarray) -> float:
    """model.predict(X) を呼び出してスカラーを返す共通ヘルパー。"""
    result = model.predict(X)
    return float(result[0]) if hasattr(result, "__len__") else float(result)


# ══════════════════════════════════════════════════════════════════════
class JapanMacroBlock:
    """
    学習済みモデルをロードして日本マクロ変数を計算するブロック。

    engine.py からは以下のように呼ばれる:
        block = JapanMacroBlock(cpi_mode=params["cpi_mode"])
        cur.japan = block.update(prev_state.japan, jp_inp)
    """

    def __init__(
        self,
        model_dir: str = "models",
        cpi_mode: str = "hybrid",
        track_contributions: bool = False,
    ):
        self.cpi_mode = cpi_mode
        self._track = track_contributions
        self.last_contributions: dict[str, dict] = {}
        self._model_dir = pathlib.Path(model_dir)
        self._models: dict = {}
        self._scalers: dict = {}  # "long_rate" キーに StandardScaler を格納
        self._load_all()

    # ─── モデルロード ────────────────────────────────────────────────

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
        """モデルを取得。未ロードなら RuntimeError。"""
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

    # ══════════════════════════════════════════════════════════════════
    # Public: update
    # ══════════════════════════════════════════════════════════════════

    def update(self, prev: JapanState, inp: dict) -> JapanState:
        """
        前期状態 prev と外部インプット inp から当期 JapanState を生成して返す。

        inp キー
        ---------
        short_rate : float          日本政策金利 (%)
        long_rate  : float | None   長期金利 (None → モデル推計)
        inflation  : float | None   CPI前年比 (None → cpi_mode に従い推計)
        oil_price  : float          WTI原油価格 ($/bbl)
        oil_t6     : float | None   WTI原油価格(t-6) (None → oil_price で代替)
        us_state   : USState        当期米国状態（USEconomyBlock が計算済み）
        hist_tm12 : WorldState     period t-12 の状態（前年同期）
        hist_tm13 : WorldState     period t-13 の状態（prev の前年同期）
        hist_tm6  : WorldState     period t-6  の状態（6ヶ月前）
        hist_tm3  : WorldState     period t-3  の状態（3ヶ月前）
        hist_tm2  : WorldState     period t-2  の状態（2ヶ月前）
        hist_tm1  : WorldState     period t-1  の状態（前期 = prev と同値）
        """
        self.last_contributions = {}
        cur = JapanState()
        oil = inp["oil_price"]
        oil_t6 = inp.get("oil_t6", oil)  # WTI原油(t-6)。未指定時は当期値で代替
        us = inp["us_state"]
        hist_tm12 = inp["hist_tm12"].japan  # period t-12
        hist_tm13 = inp["hist_tm13"].japan  # period t-13
        hist_tm6_world = inp.get("hist_tm6", inp["hist_tm1"])  # period t-6 WorldState
        us_manuf_conf_tm6 = (
            hist_tm6_world.us.manufacturing_confidence
        )  # us_manufacturing_confidence(t-6)
        hist_tm3 = inp["hist_tm3"].japan  # period t-3
        hist_tm2_world = inp["hist_tm2"]  # period t-2 WorldState
        hist_tm1 = inp["hist_tm1"].japan  # period t-1
        hist_tm1_world = inp["hist_tm1"]  # period t-1 WorldState

        # ── Step⑧: インフレ率・求人数・失業率 ────────────────────────
        # job_openings を unemployment より先に計算（失業率の特徴量として使用するため）
        cur.short_rate = inp["short_rate"]
        cur.inflation = self._step_inflation(prev, inp, hist_tm3, oil_t6)
        cur.job_openings = self._step_job_openings(hist_tm1, hist_tm3)
        cur.unemployment = self._step_unemployment(prev, cur)

        # ── Step⑨: 賃金 ─────────────────────────────────────────────
        cur.wage_growth = self._step_wage(prev, cur)

        # ── Step⑩: 就業者数 ─────────────────────────────────────────
        cur.employment = self._step_employment(prev)

        # ── Step⑪: 長期金利 ─────────────────────────────────────────
        cur.long_rate = self._step_long_rate(prev, inp, hist_tm12, hist_tm13)

        # スプレッド分解
        cur.term_spread = cur.long_rate - cur.short_rate
        cur.inflation_premium = max(0.0, cur.inflation * 0.30)
        cur.risk_premium = max(0.0, cur.term_spread - cur.inflation_premium)

        # ── Step⑫: USDJPY ───────────────────────────────────────────
        cur.usd_jpy = self._step_fx(prev, cur, us, oil)

        # ── Step⑬: USDJPY依存指標（並列） ───────────────────────────
        cur.tankan_all = self._step_tankan_all(prev, hist_tm3, us_manuf_conf_tm6)
        cur.export_volume = self._step_export_volume(prev, cur, hist_tm2_world.us.gdp_gap)
        cur.corporate_goods_price = self._step_corporate_goods_price(
            cur,
            hist_tm1_world.oil_price,
            hist_tm1_world.us.inflation,
        )
        cur.economy_watcher = self._step_economy_watcher(cur, hist_tm12)

        # ── Step⑭: 生産・景況感（並列） ─────────────────────────────
        cur.consumer_sentiment = self._step_consumer_sent(prev, cur)
        cur.production_inventory = self._step_production_inventory(
            cur, hist_tm3, inp["hist_tm3"].oil_price
        )
        cur.housing_starts = self._step_housing_starts(prev, hist_tm3)

        # ── Step⑮: 実質消費支出 ─────────────────────────────────────
        cur.consumption = self._step_consumption(cur)

        # ── Step⑯: 実質設備投資 ─────────────────────────────────────
        cur.investment = self._step_investment(prev, cur, hist_tm3)

        # ── Step⑰: 実質GDP ──────────────────────────────────────────
        cur.gdp = self._step_gdp(cur)

        # ── Step⑱: GDPギャップ ──────────────────────────────────────
        us_gdp_gap_tm1 = hist_tm1_world.us.gdp_gap
        cur.gdp_gap = self._step_gdp_gap(prev, us_gdp_gap_tm1)

        # ── Step⑲: 状態更新（モデルなし） ───────────────────────────
        # gdp は前年比 (%) のため gdp_per_worker の動的更新は行わない

        # ── Step⑳: 営業利益（前年比 %） ─────────────────────────────
        cur.operating_profit = self._step_operating_profit(
            prev, cur, hist_tm12
        )

        return cur

    # ══════════════════════════════════════════════════════════════════
    # Step⑧: インフレ率・失業率・求人数
    # ══════════════════════════════════════════════════════════════════

    def _step_inflation(
        self,
        prev: JapanState,
        inp: dict,
        hist_tm3: JapanState,
        oil_t6: float,
    ) -> float:
        """
        cpi_mode に応じてインフレを決定。
          "exog"   → inp["inflation"] を強制採用
          "model"  → 常にモデル推計
          "hybrid" → inp["inflation"] が None のときモデル推計

        特徴量（StandardScaler適用後 + 定数列）:
          [short_rate, usd_jpy(t-1), oil(t-6), tankan_DI(t-3)]
        ※ usd_jpy は Step⑫ より前のため prev(t-1) を使用
        """
        if self.cpi_mode == "exog":
            return float(inp.get("inflation") or prev.inflation)
        if self.cpi_mode == "hybrid" and inp.get("inflation") is not None:
            return float(inp["inflation"])

        scaler = self._scalers.get("inflation")
        if scaler is None:
            raise RuntimeError(
                "jp_inflation_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/インフレ率_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )

        X = apply_scaler_with_const(
            [
                inp["short_rate"],  # コールレート（現在）
                prev.usd_jpy,  # JPY=X (t-1)
                oil_t6,  # CL=F (t-6)
                hist_tm3.tankan_all,  # 日銀短観DI 全産業 (t-3)
            ],
            scaler,
        )
        return self._predict_tracked(
            "inflation", X,
            ["short_rate", "usd_jpy_t1", "oil_t6", "tankan_all_t3"],
        )

    def _step_unemployment(
        self,
        prev: JapanState,
        cur: JapanState,
    ) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [就業者_前年比(t-1), job_openings(t), log(inflation(t)+3), unemployment_lag-1]
        ※ 順序はノートブック X_cols に準拠（AR項 unemployment_lag-1 は末尾）
        ※ cur.job_openings・cur.inflation は呼び出し前に確定済み
        ※ 就業者_前年比(t-1) = prev.employment（employment は前年比(%)で格納）
        """
        scaler = self._scalers.get("unemployment")
        if scaler is None:
            raise RuntimeError(
                "jp_unemployment_v2.pkl に StandardScaler が含まれていません。\n"
                "notebooks/失業率_予測モデル_v2.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )

        X = apply_scaler_with_const(
            [
                prev.employment,           # 就業者_前年比(t-1)
                cur.job_openings,          # (先行)_L3新規求人数
                np.log(cur.inflation + 3), # CPI_log
                prev.unemployment,         # unemployment_lag-1（AR項、末尾）
            ],
            scaler,
        )
        return self._predict_tracked(
            "unemployment", X,
            ["employment_t1", "job_openings", "log_inflation", "unemployment_t1"],
        )

    def _step_job_openings(
        self,
        hist_tm1: JapanState,
        hist_tm3: JapanState,
    ) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [economy_watcher(t-3), gdp_gap(t-1)]
        """
        scaler = self._scalers.get("job_openings")
        if scaler is None:
            raise RuntimeError(
                "jp_job_openings_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/求人数_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                hist_tm3.economy_watcher,  # 景気の現状判断（水準）_合計(t-3)
                hist_tm1.gdp_gap,  # GDPギャップ(t-1)
            ],
            scaler,
        )
        return self._predict_tracked(
            "job_openings", X,
            ["economy_watcher_t3", "gdp_gap_t1"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑨: 賃金
    # ══════════════════════════════════════════════════════════════════

    def _step_wage(self, prev: JapanState, cur: JapanState) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [総合CPI, operating_profit_lag-1, wage_growth_lag-1]
        ※ 総合CPI              = cur.inflation（Step⑧確定済み）
        ※ operating_profit_lag-1 = prev.operating_profit（前期の億円レベル）
        ※ wage_growth_lag-1    = prev.wage_growth（AR項）
        """
        scaler = self._scalers.get("wage")
        if scaler is None:
            raise RuntimeError(
                "jp_wage_v2.pkl に StandardScaler が含まれていません。\n"
                "notebooks/賃金_予測モデル_v2.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                cur.inflation,         # 総合CPI（当期）
                prev.operating_profit, # 営業利益（前期・億円）
                prev.wage_growth,      # wage_growth_lag-1（AR項）
            ],
            scaler,
        )
        return self._predict_tracked(
            "wage", X,
            ["inflation", "operating_profit_t1", "wage_growth_t1"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑩: 就業者数
    # ══════════════════════════════════════════════════════════════════

    def _step_employment(self, prev: JapanState) -> float:
        """
        モデル出力: 就業者数前年比 (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [(一致)_C8営業利益(全産業)_lag-1, (先行)_L3新規求人数(除学卒)_lag-1, GDPギャップ_lag-1]
        ※ 求人数_lag-1      = prev.job_openings
        ※ GDPギャップ_lag-1 = prev.gdp_gap
        """
        scaler = self._scalers.get("employment")
        if scaler is None:
            raise RuntimeError(
                "jp_employment_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/就業者数_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                prev.operating_profit,  # (一致)_C8営業利益(全産業)_lag-1
                prev.job_openings,      # (先行)_L3新規求人数(除学卒)_lag-1
                prev.gdp_gap,           # GDPギャップ_lag-1
            ],
            scaler,
        )
        return self._predict_tracked(
            "employment", X,
            ["operating_profit_t1", "job_openings_t1", "gdp_gap_t1"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑪: 長期金利
    # ══════════════════════════════════════════════════════════════════

    def _step_long_rate(
        self,
        prev: JapanState,
        inp: dict,
        hist_tm12: JapanState,
        hist_tm13: JapanState,
    ) -> float:
        """
        外生指定がある場合はそのまま採用。ない場合は v2 モデルで推計。

        ★循環カット: gdp_per_worker は prev(t-1) と hist_tm13(t-13) の保存値を使用
          → 当期 GDP に依存しないため循環なし

        v2 モデル特徴量（StandardScaler適用後 + 定数列）:
          [求人数_前年比, 政策金利_前年差, 総合CPI, 10年債利回り_前年差_lag-1]
        ※ 求人数_前年比 = calc_yoy() — % 単位（pct_change(12)×100 スケール）
        ※ 政策金利_前年差・10年債利回り_前年差_lag-1 = calc_diff12()
        モデル出力: 10年債利回り_前年差（diff12）
        後処理: レベル = hist_tm12.long_rate + pred_diff
        """
        if inp.get("long_rate") is not None:
            return float(inp["long_rate"])

        scaler = self._scalers.get("long_rate")
        if scaler is None:
            raise RuntimeError(
                "jp_long_rate_v2.pkl に StandardScaler が含まれていません。\n"
                "notebooks/10年債利回り_予測モデル_v2.ipynb の最終セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )

        X = apply_scaler_with_const(
            [
                calc_yoy(prev.job_openings, hist_tm13.job_openings),  # 求人数_前年比（%）
                calc_diff12(inp["short_rate"], hist_tm12.short_rate),  # 政策金利_前年差
                prev.inflation,  # 総合CPI
                calc_diff12(prev.long_rate, hist_tm13.long_rate),  # 10年債利回り_前年差_lag-1
            ],
            scaler,
        )
        pred_diff = self._predict_tracked(
            "long_rate", X,
            ["job_openings_yoy", "short_rate_diff12", "inflation", "long_rate_diff12_t1"],
        )
        if self._track and "long_rate" in self.last_contributions:
            self.last_contributions["long_rate"]["lag12_level"] = hist_tm12.long_rate
        return level_from_diff(pred_diff, hist_tm12.long_rate)

    # ══════════════════════════════════════════════════════════════════
    # Step⑫: USDJPY
    # ══════════════════════════════════════════════════════════════════

    def _step_fx(self, prev: JapanState, cur: JapanState, us, oil: float) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [JPY=X_lag-1, 日本_実質政策金利, 日米金利差, 日米実質政策金利差, CL=F]
        ※ JPY=X_lag-1 = prev.usd_jpy
        """
        scaler = self._scalers.get("fx")
        if scaler is None:
            raise RuntimeError(
                "jp_usd_jpy_v2.pkl に StandardScaler が含まれていません。\n"
                "notebooks/ドル円_予測モデル_v2.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        jp_real_rate = cur.short_rate - cur.inflation      # 日本_実質政策金利
        us_real_rate = us.short_rate - us.inflation        # 米国_実質政策金利
        rate_spread = us.long_rate - cur.long_rate         # 日米金利差
        real_rate_spread = us_real_rate - jp_real_rate     # 日米実質政策金利差
        X = apply_scaler_with_const(
            [
                prev.usd_jpy,      # JPY=X_lag-1
                jp_real_rate,      # 日本_実質政策金利
                rate_spread,       # 日米金利差
                real_rate_spread,  # 日米実質政策金利差
                oil,               # CL=F
            ],
            scaler,
        )
        return self._predict_tracked(
            "fx", X,
            ["usd_jpy_t1", "jp_real_rate", "rate_spread", "real_rate_spread", "oil"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑬: USDJPY依存指標
    # ══════════════════════════════════════════════════════════════════

    def _step_tankan_all(
        self,
        prev: JapanState,
        hist_tm3: JapanState,
        us_manuf_conf_tm6: float,
    ) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [GDPギャップ_lag-1, 景気ウォッチャー(t-3),
           us_manufacturing_confidence(t-6), 営業利益_lag-1]
        ※ us_manufacturing_confidence(t-6) = us_manuf_conf_tm6
        """
        scaler = self._scalers.get("tankan_all")
        if scaler is None:
            raise RuntimeError(
                "jp_tankan_all_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/短観DI_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                prev.gdp_gap,  # GDPギャップ_lag-1
                hist_tm3.economy_watcher,  # 景気ウォッチャー(t-3)
                us_manuf_conf_tm6,  # us_manufacturing_confidence(t-6)
                prev.operating_profit,  # (一致)_C8営業利益(全産業)_lag-1
            ],
            scaler,
        )
        return self._predict_tracked(
            "tankan_all", X,
            ["gdp_gap_t1", "economy_watcher_t3", "us_mfg_conf_t6", "operating_profit_t1"],
        )

    def _step_export_volume(
        self, prev: JapanState, cur: JapanState, us_gdp_gap_tm2: float
    ) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [usd_jpy, us_GDP_gap_lag-2, 鉱工業用生産財在庫率指数_lag-1]
        ※ us_GDP_gap_lag-2            = hist_tm2.us.gdp_gap
        ※ 鉱工業用生産財在庫率指数_lag-1 = prev.production_inventory
        """
        scaler = self._scalers.get("export_volume")
        if scaler is None:
            raise RuntimeError(
                "jp_export_volume_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/輸出数量指数_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                cur.usd_jpy,              # JPY=X
                us_gdp_gap_tm2,           # us_GDP_gap_lag-2
                prev.production_inventory,  # 鉱工業用生産財在庫率指数_lag-1
            ],
            scaler,
        )
        return self._predict_tracked(
            "export_volume", X,
            ["usd_jpy", "us_gdp_gap_t2", "production_inventory_t1"],
        )

    def _step_corporate_goods_price(
        self,
        cur: JapanState,
        prev_oil: float,
        prev_us_cpi: float,
    ) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [usd_jpy, CL=F_lag-1, us_cpi_lag-1]
        ※ CL=F_lag-1   = hist_tm1.oil_price
        ※ us_cpi_lag-1 = hist_tm1.us.inflation
        """
        scaler = self._scalers.get("corporate_goods_price")
        if scaler is None:
            raise RuntimeError(
                "jp_corporate_goods_price_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/国内企業物価指数_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                cur.usd_jpy,  # JPY=X
                prev_oil,  # CL=F_lag-1
                prev_us_cpi,  # us_cpi_lag-1
            ],
            scaler,
        )
        return self._predict_tracked(
            "corporate_goods_price", X,
            ["usd_jpy", "oil_t1", "us_cpi_t1"],
        )

    def _step_economy_watcher(
        self, cur: JapanState, hist_tm12: JapanState
    ) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [求人数_前年比, 日本_実質政策金利差, wage_growth]
        ※ 求人数_前年比       = calc_yoy(cur.job_openings, hist_tm12.job_openings)
        ※ 日本_実質政策金利差 = cur.short_rate - cur.inflation
        ※ wage_growth       = cur.wage_growth（きまって支給する給与 前年同月比）
        """
        scaler = self._scalers.get("economy_watcher")
        if scaler is None:
            raise RuntimeError(
                "jp_economy_watcher_v2.pkl に StandardScaler が含まれていません。\n"
                "notebooks/景気ウォッチャー_予測モデル_v2.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                calc_yoy(cur.job_openings, hist_tm12.job_openings),  # 求人数_前年比（%）
                cur.short_rate - cur.inflation,                       # 日本_実質政策金利差
                cur.wage_growth,                                      # wage_growth（前年同月比%）
            ],
            scaler,
        )
        return self._predict_tracked(
            "economy_watcher", X,
            ["job_openings_yoy", "jp_real_rate", "wage_growth"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑭: 生産・景況感
    # ══════════════════════════════════════════════════════════════════

    def _step_consumer_sent(self, prev: JapanState, cur: JapanState) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [wage_growth, inflation, usd_jpy, economy_watcher(t-1)]
        ※ economy_watcher(t-1) = prev.economy_watcher
          （本来は景気の先行き判断（方向性）_合計_lag-1 だが、
            JapanState に未保持のため景気ウォッチャー水準指数で代用）
        """
        scaler = self._scalers.get("consumer_sent")
        if scaler is None:
            raise RuntimeError(
                "jp_consumer_sent_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/消費者態度指数_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                cur.wage_growth,  # （前年同月比）きまって支給する給与【%】
                cur.inflation,  # 総合CPI
                cur.usd_jpy,  # JPY=X
                prev.economy_watcher,  # 景気の先行き判断（方向性）_合計_lag-1 代用
            ],
            scaler,
        )
        return self._predict_tracked(
            "consumer_sent", X,
            ["wage_growth", "inflation", "usd_jpy", "economy_watcher_t1"],
        )

    def _step_production_inventory(
        self,
        cur: JapanState,
        hist_tm3: JapanState,
        oil_t3: float,
    ) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [export_volume, oil(t-3), tankan_all(t-3), usd_jpy]
        """
        scaler = self._scalers.get("production_inventory")
        if scaler is None:
            raise RuntimeError(
                "jp_production_inventory_v1.pkl に StandardScaler が含まれていません。"
            )
        X = apply_scaler_with_const(
            [
                cur.export_volume,  # (一致)_C10輸出数量指数
                oil_t3,  # CL=F_lag-3
                hist_tm3.tankan_all,  # D.I./業況/大企業/全産業/実績_lag-3
                cur.usd_jpy,  # JPY=X
            ],
            scaler,
        )
        return self._predict_tracked(
            "production_inventory", X,
            ["export_volume", "oil_t3", "tankan_all_t3", "usd_jpy"],
        )

    def _step_housing_starts(self, prev: JapanState, hist_tm3: JapanState) -> float:
        """
        モデル出力: 住宅着工床面積_前年比 (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [実質賃金_lag-3, (先行)_L6消費者態度指数_lag-1]
        ※ 実質賃金_lag-3                = hist_tm3.wage_growth - hist_tm3.inflation
        ※ (先行)_L6消費者態度指数_lag-1 = prev.consumer_sentiment
        """
        scaler = self._scalers.get("housing_starts")
        if scaler is None:
            raise RuntimeError(
                "jp_housing_starts_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/住宅着工件数_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                hist_tm3.wage_growth - hist_tm3.inflation,  # 実質賃金_lag-3
                prev.consumer_sentiment,                    # (先行)_L6消費者態度指数_lag-1
            ],
            scaler,
        )
        return self._predict_tracked(
            "housing_starts", X,
            ["real_wage_t3", "consumer_sentiment_t1"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑮: 実質消費支出
    # ══════════════════════════════════════════════════════════════════

    def _step_consumption(self, cur: JapanState) -> float:
        """
        特徴量（StandardScaler適用後 + 定数列）:
          [economy_watcher(景気の現状判断水準), real_wage(=wage_growth-inflation)]
        """
        scaler = self._scalers.get("consumption")
        if scaler is None:
            raise RuntimeError(
                "jp_consumption_v1.pkl に StandardScaler が含まれていません。"
            )
        X = apply_scaler_with_const(
            [
                cur.economy_watcher,  # 景気の現状判断（水準）_合計
                cur.wage_growth - cur.inflation,  # 実質賃金
            ],
            scaler,
        )
        return self._predict_tracked(
            "consumption", X,
            ["economy_watcher", "real_wage"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑯: 実質設備投資
    # ══════════════════════════════════════════════════════════════════

    def _step_investment(
        self, prev: JapanState, cur: JapanState, hist_tm3: JapanState
    ) -> float:
        """
        目的変数: 実質設備投資前年比 (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [景気の現状判断（水準）_合計_lag-3, (一致)_C8営業利益(全産業)_lag-1, JPY=X]
        ※ operating_profit_lag-1 = prev.operating_profit（Step⑳未到達のため1期前で代替）
        """
        scaler = self._scalers.get("investment")
        if scaler is None:
            raise RuntimeError(
                "jp_investment_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/実質設備投資_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                hist_tm3.economy_watcher,  # 景気の現状判断（水準）_合計_lag-3
                prev.operating_profit,     # (一致)_C8営業利益(全産業)_lag-1
                cur.usd_jpy,               # JPY=X
            ],
            scaler,
        )
        return self._predict_tracked(
            "investment", X,
            ["economy_watcher_t3", "operating_profit_t1", "usd_jpy"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑰: 実質GDP
    # ══════════════════════════════════════════════════════════════════

    def _step_gdp(self, cur: JapanState) -> float:
        """
        目的変数: 実質GDP前年比 (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [(先行)_L6消費者態度指数, 民間最終消費支出_家計最終消費支出]
        ※ 消費者態度指数  = cur.consumer_sentiment (Step⑭確定)
        ※ 民間最終消費支出 = cur.consumption (Step⑮確定)
        """
        scaler = self._scalers.get("gdp")
        if scaler is None:
            raise RuntimeError(
                "jp_gdp_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/実質GDP_前年比_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                cur.consumer_sentiment,  # (先行)_L6消費者態度指数
                cur.consumption,         # 民間最終消費支出_家計最終消費支出
            ],
            scaler,
        )
        return self._predict_tracked(
            "gdp", X,
            ["consumer_sentiment", "consumption"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑱: GDPギャップ
    # ══════════════════════════════════════════════════════════════════

    def _step_gdp_gap(self, prev: JapanState, us_gdp_gap_tm1: float) -> float:
        """
        目的変数: GDPギャップ (%)
        特徴量（StandardScaler適用後 + 定数列）:
          [景気の現状判断（水準）_合計_lag-1, 輸出数量指数_lag-1, 米国GDPギャップ_lag-1]
        ※ economy_watcher_lag-1 = prev.economy_watcher
        ※ export_volume_lag-1   = prev.export_volume
        ※ 米国GDPギャップ_lag-1 = us_gdp_gap_tm1 (hist_tm1.us.gdp_gap)
        """
        scaler = self._scalers.get("gdp_gap")
        if scaler is None:
            raise RuntimeError(
                "jp_gdp_gap_v1.pkl に StandardScaler が含まれていません。\n"
                "notebooks/GDPギャップ_予測モデル_v1.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                prev.economy_watcher,  # 景気の現状判断（水準）_合計_lag-1
                prev.export_volume,    # 輸出数量指数_lag-1
                us_gdp_gap_tm1,        # 米国GDPギャップ_lag-1 (us_gdp_gap_v1.pkl)
            ],
            scaler,
        )
        return self._predict_tracked(
            "gdp_gap", X,
            ["economy_watcher_t1", "export_volume_t1", "us_gdp_gap_t1"],
        )

    # ══════════════════════════════════════════════════════════════════
    # Step⑳: 営業利益
    # ══════════════════════════════════════════════════════════════════

    def _step_operating_profit(
        self,
        prev: JapanState,
        cur: JapanState,
        hist_tm12: JapanState,
    ) -> float:
        """
        目的変数: 営業利益（億円）— 景気動向指数 一致系列 C8
        特徴量（StandardScaler適用後 + 定数列）:
          [景気の現状判断（水準）_合計_lag-1, GDPギャップ_lag-1,
           10年債利回り_前年差, operating_profit_lag-1]
        ※ economy_watcher_lag-1  = prev.economy_watcher
        ※ GDPギャップ_lag-1      = prev.gdp_gap（日本のGDPギャップ）
        ※ 10年債利回り_前年差     = calc_diff12(cur.long_rate, hist_tm12.long_rate)
        ※ operating_profit_lag-1 = prev.operating_profit（AR項）
        """
        scaler = self._scalers.get("operating_profit")
        if scaler is None:
            raise RuntimeError(
                "jp_operating_profit_v2.pkl に StandardScaler が含まれていません。\n"
                "notebooks/営業利益_予測モデル_v2.ipynb の保存セルで\n"
                '  pickle.dump({"model": model, "scaler": scaler}, f)\n'
                "として保存し直してください。"
            )
        X = apply_scaler_with_const(
            [
                prev.economy_watcher,                            # 景気の現状判断（水準）_合計_lag-1
                prev.gdp_gap,                                    # GDPギャップ_lag-1（日本）
                calc_diff12(cur.long_rate, hist_tm12.long_rate), # 10年債利回り_前年差
                prev.operating_profit,                           # operating_profit_lag-1（AR項）
            ],
            scaler,
        )
        return self._predict_tracked(
            "operating_profit", X,
            ["economy_watcher_t1", "gdp_gap_t1", "long_rate_diff12", "operating_profit_t1"],
        )
