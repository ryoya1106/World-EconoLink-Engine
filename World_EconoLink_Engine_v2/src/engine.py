"""
engine.py
時間軸ループと経済ブロック間の伝播順序を制御するコアエンジン。

インプット（params キー）
-----------------------
periods       : int              シミュレーション期数
cpi_mode      : str              "hybrid" | "exog" | "model"
jp_short_rate : list[float]      政策金利 (%)  — 長さ periods
jp_long_rate  : list[float|None] 長期金利 (%) — None でモデル推計
jp_inflation  : list[float|None] CPI前年比 (%) — None でモデル推計
oil_price     : list[float]      WTI原油価格 ($/bbl) — 長さ periods
report        : bool             True (デフォルト) で analysis_summary.pdf を出力
run_name      : str              出力ファイル名（省略時: macro_indicators.csv / analysis_summary.pdf）

初期状態（t=0）の設定:
  jp_data   : str   日本マクロ指標CSVのパス
  us_data   : str   米国マクロ指標CSVのパス
  base_date : str   初期値の基準日 "YYYY-MM-DD"（デフォルト: 今日）
  ※ jp_gdp_init など個別上書き値を params に含めると CSV 値より優先される

計算順序（3ステップ）:
  Step0: 米国マクロ更新（②〜⑦: CPI→失業率→賃金→FFrate→US10Y→製造業景況感/消費→GDP→GDPギャップ）
  Step1: 日本マクロ更新（⑧〜⑲: インフレ率/失業率/求人数→賃金→就業者数→長期金利
                                   →USDJPY→短観/輸出/在庫/企業物価/景気ウォッチャー
                                   →消費者態度/鉱工業生産/住宅着工/業況判断DI
                                   →消費→設備投資→GDP→GDPギャップ→gdp_per_worker更新）
  Step2: 結果保存

history インデックスと period の対応:
  history[i] = period (i - 12)
  history[t]      = period t-12  （前年同期）
  history[t-1]    = period t-13  （prev_state の前年同期）
  history[t + 9]  = period t-3   （3ヶ月前）
  history[t + 10] = period t-2   （2ヶ月前）
  history[t + 11] = period t-1   （前期）
"""

import pandas as pd
import numpy as np
import copy
import logging
from typing import List

from src.states import WorldState, JapanState
from src.blocks.jp_macro import JapanMacroBlock
from src.blocks.us_economy import USEconomyBlock
from src.utils.exporter import Exporter
from src.utils.initial_state_loader import InitialStateLoader

logger = logging.getLogger(__name__)


class WorldEconoLinkEngine:
    """
    全期間シミュレーションを駆動するコアエンジン。

    使い方:
        engine = WorldEconoLinkEngine(params)
        engine.run()
        df = engine.to_dataframe()
    """

    # WorldEconoLinkEngineがインスタンス化された際、t=0の値セット、モデルのセット、フォルダの作成が行われる。
    def __init__(self, params: dict):
        """
        Parameters
        ----------
        params : dict
            シナリオ設定（periods, cpi_mode, jp_short_rate, jp_data, us_data, ... など）
        """
        # paramsは、辞書で変数のSCENARIOに当たる
        self.params = params
        self.report: bool = params.get("report", True)
        self.periods: int = params["periods"]
        # middle_value が設定されているとき各モデルの特徴量寄与を追跡する
        # True / False でも受け付け、dict に正規化する（True → {}、False → None）
        _mv = params.get("middle_value", None)
        if _mv is True:
            _mv = {}                         # 追跡ON、基準線なし
        elif _mv is False or _mv is None:
            _mv = None                       # 追跡OFF
        elif not isinstance(_mv, dict):
            _mv = {}
        self.middle_value: dict | None = _mv
        # history は WorldState オブジェクトだけを入れるリスト
        self.history: List[WorldState] = []
        # 予測期間の特徴量寄与履歴（middle_value が None のとき空のまま）
        self._contributions: list[dict] = []

        # loader をインスタンス変数として保持（build_historical_states でも再利用）
        p = params
        self._loader = InitialStateLoader(
            jp_path=p["jp_data"],
            us_path=p["us_data"],
            base_date=p.get("base_date", None),
        )

        # 初期状態（t=0）
        # この段階で過去データの最新あるいはパラメータ設定の値が_init_stateに入っている
        self._init_state = self._build_initial_state()

        # ブロック初期化
        # こっから先、学習済みのモデルを呼び、次のt値を算出する
        # model_dir（利用者設定のフォルダ）から学習済みモデルを読み込んでいく。デフォではmodelsフォルダ
        # ここではjp, usの各クラスのインスタンス化をする。モデル自体は、.update()で呼ばれ計算される
        _track = self.middle_value is not None
        self.us_block = USEconomyBlock(
            model_dir=params.get("model_dir", "models"),
            track_contributions=_track,
        )
        self.jp_block = JapanMacroBlock(
            model_dir=params.get("model_dir", "models"),
            # 引数でモード設定しない場合、デフォはhybridモードで呼び出される
            cpi_mode=params.get("cpi_mode", "hybrid"),
            track_contributions=_track,
        )

        # インスタンス化のみ。インスタンス化した際、outputsフォルダが作成される
        self.exporter = Exporter(
            output_dir="outputs",
            run_name=params.get("run_name", None),
            base_date=params.get("base_date", None),
        )

    # ─────────────────────────────────────────
    # Public
    # ─────────────────────────────────────────

    # ここからが計算のクラス関数
    def run(self):
        """メインループ実行"""
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logger.info("=" * 60)
        logger.info("  World EconoLink Engine  開始")
        logger.info("=" * 60)

        # 過去12期の実績を history の先頭に prepend（period = -12 〜 -1）
        # これにより history[t] が「シミュレーション期 t の 12ヶ月前」に対応する
        self.history = [
            copy.deepcopy(s) for s in self._loader.build_historical_states(12)
        ]

        # _init_state(t=0のcsv取得の初期値データ)をprev_state（過去の状態）に代入
        prev_state = copy.deepcopy(self._init_state)

        # history[12] = period 0（現在）
        self.history.append(prev_state)

        # periods=10の場合、1, 2, 3, 4, 5, 6, 7, 8, 9, 10のループ
        for t in range(1, self.periods + 1):
            logger.info(f"\n--- Period {t} ---")
            cur = copy.deepcopy(prev_state)
            cur.period = t
            # 原油のデータは、パラメータで設定した値で、csv内に存在しない
            cur.oil_price = float(self.params["oil_price"][t - 1])

            # ── Step0: 米国マクロ ────────────────────────────
            # 最初のアップデートは米国ブロックから
            # history[t]   = period t-12（失業率足し戻し・製造業景況感の前年差用）
            # history[t+4] = period t-8 （インフレ率の製造業景況感ラグ用）
            # history[t+6] = period t-6 （FF rate の CPI ラグ用）
            # history[t+9] = period t-3 （賃金・個人消費の景況感ラグ用）
            cur.us = self.us_block.update(
                prev_state.us,
                cur.oil_price,
                hist_tm12_us=self.history[t].us,
                hist_tm8_us=self.history[t + 4].us,
                hist_tm6_us=self.history[t + 6].us,
                hist_tm3_us=self.history[t + 9].us,
                prev_oil_price=prev_state.oil_price,
                hist_tm12_oil=self.history[t].oil_price,
            )

            # ── Step1: 日本マクロ ────────────────────────────
            # history[t]      = period t-12（前年同期）
            # history[t-1]    = period t-13（prev_state の前年同期）
            # history[t+9]    = period t-3 （3ヶ月前）
            # history[t+10]   = period t-2 （2ヶ月前）
            # history[t+11]   = period t-1 （前期）
            # 特徴量の組み立ては jp_block.update() 内で行う

            jp_inp = {
                "short_rate": self.params["jp_short_rate"][t - 1],
                "long_rate": self.params["jp_long_rate"][t - 1],  # None 可
                "inflation": self.params["jp_inflation"][t - 1],  # None 可
                "oil_price": cur.oil_price,
                "us_state": cur.us,
                "hist_tm12": self.history[t],      # period t-12（前年同期）
                "hist_tm13": self.history[t - 1],  # period t-13（prev_state の前年同期）
                "hist_tm6": self.history[t + 6],   # period t-6 （6ヶ月前）
                "hist_tm3": self.history[t + 9],   # period t-3 （3ヶ月前）
                "hist_tm2": self.history[t + 10],  # period t-2 （2ヶ月前）
                "hist_tm1": self.history[t + 11],  # period t-1 （前期）
            }
            cur.japan = self.jp_block.update(prev_state.japan, jp_inp)

            # ── Step2: 保存 ─────────────────────────────────
            self.history.append(cur)
            self._log_period(cur)

            # ── 寄与度記録（middle_value 設定時のみ） ────────
            if self.middle_value is not None:
                self._contributions.append({
                    "period": t,
                    "date": self.exporter._period_to_date(t),
                    "jp": dict(self.jp_block.last_contributions),
                    "us": dict(self.us_block.last_contributions),
                })

            prev_state = cur

        logger.info("\n" + "=" * 60)
        logger.info("  出力ファイルを生成中...")
        self.exporter.export(
            self.history,
            report=self.report,
            contributions=self._contributions or None,
            middle_value=self.middle_value,
        )
        logger.info("  完了: outputs/ フォルダを確認してください")

    def to_dataframe(self):
        """ヒストリをマクロ指標 DataFrame に変換して返す。"""
        rows = []
        for s in self.history:
            j = s.japan
            u = s.us
            rows.append(
                {
                    "period": s.period,
                    "type": "past" if s.period < 0 else "forecast",
                    "oil_price": s.oil_price,
                    # ── 米国 ────────────────────────────────────────────
                    "us_short_rate": u.short_rate,
                    "us_long_rate": u.long_rate,
                    "us_inflation": u.inflation,
                    "us_gdp": u.gdp,
                    "us_gdp_gap": u.gdp_gap,
                    "us_unemployment": u.unemployment,
                    "us_manufacturing_confidence": u.manufacturing_confidence,
                    "us_wage_growth": u.wage_growth,
                    "us_consumption": u.consumption,
                    # ── 日本: 金利・為替 ─────────────────────────────────
                    "jp_short_rate": j.short_rate,
                    "jp_long_rate": j.long_rate,
                    "jp_term_spread": j.term_spread,
                    "jp_inflation": j.inflation,
                    "jp_usd_jpy": j.usd_jpy,
                    # ── 日本: 労働市場 ───────────────────────────────────
                    "jp_unemployment": j.unemployment,
                    "jp_job_openings": j.job_openings,
                    "jp_employment": j.employment,
                    "jp_wage_growth": j.wage_growth,
                    "jp_gdp_per_worker": j.gdp_per_worker,
                    # ── 日本: 景況感 ─────────────────────────────────────
                    "jp_tankan_all": j.tankan_all,
                    "jp_economy_watcher": j.economy_watcher,
                    "jp_consumer_sentiment": j.consumer_sentiment,
                    # ── 日本: 実物経済 ───────────────────────────────────
                    "jp_export_volume": j.export_volume,
                    "jp_production_inventory": j.production_inventory,
                    "jp_corporate_goods_price": j.corporate_goods_price,
                    "jp_housing_starts": j.housing_starts,
                    # ── 日本: 需要・生産 ─────────────────────────────────
                    "jp_consumption": j.consumption,
                    "jp_investment": j.investment,
                    "jp_gdp": j.gdp,
                    "jp_gdp_gap": j.gdp_gap,
                    # ── 日本: 企業収益 ────────────────────────────────────
                    "jp_operating_profit": j.operating_profit,
                }
            )
        return pd.DataFrame(rows).set_index("period")

    # ─────────────────────────────────────────
    # Private
    # ─────────────────────────────────────────

    # WorldStateの初期状態を設定する
    def _build_initial_state(self) -> WorldState:
        """
        t=0 の初期 WorldState を構築。

        優先順位:
          1. data/ フォルダの CSV（実データ）
          2. params に個別上書き値があればそれで上書き
        """
        p = self.params

        # CSVから実データをロード（self._loader を再利用）
        # csvデータの最新の行のみ取得しセットされている
        s = self._loader.build_world_state()

        # paramsで個別上書き（CSVより優先したい値だけ書けばよい）
        if "jp_gdp_init" in p:
            s.japan.gdp = p["jp_gdp_init"]
        if p["jp_short_rate"][0] is not None:
            s.japan.short_rate = p["jp_short_rate"][0]
        if p["jp_inflation"][0] is not None:
            s.japan.inflation = p["jp_inflation"][0]
        if p["oil_price"][0] is not None:
            s.oil_price = float(p["oil_price"][0])

        return s

    def _log_period(self, s: WorldState):
        j = s.japan
        u = s.us
        logger.info(
            f"  US: GDP YoY={u.gdp:.1f}%  FF={u.short_rate:.2f}%"
            f"  10Y={u.long_rate:.2f}%  CPI={u.inflation:.1f}%"
            f"  失業率={u.unemployment:.1f}%  MfgConf={u.manufacturing_confidence:.1f}"
        )
        logger.info(
            f"  JP: GDP YoY={j.gdp:.1f}%  短期={j.short_rate:.2f}%"
            f"  長期={j.long_rate:.2f}%  CPI={j.inflation:.1f}%"
            f"  失業率={j.unemployment:.1f}%  USD/JPY={j.usd_jpy:.1f}"
        )
        logger.info(f"  原油: ${s.oil_price:.1f}")
