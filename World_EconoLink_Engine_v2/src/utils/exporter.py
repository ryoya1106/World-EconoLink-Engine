"""
exporter.py
シミュレーション結果を書き出す Exporter クラス。

出力ファイル:
  1. macro_indicators.csv  — マクロ指標の時系列
  2. analysis_summary.pdf  — 主要指標グラフ
"""

from __future__ import annotations
import csv
import logging
import os
from typing import List
import pandas as pd
from datetime import date as _date
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

logger = logging.getLogger(__name__)



class Exporter:

    def __init__(
        self,
        output_dir: str = "outputs",
        run_name: str | None = None,
        base_date: str | None = None,
    ):
        self.out = output_dir
        self.run_name = run_name
        self._base_date = base_date
        # フォルダを作成する。exist_okは、すでにフォルダが存在してもエラーにしない
        os.makedirs(output_dir, exist_ok=True)

    def _period_to_date(self, period: int) -> str:
        """period を "YYYY-MM" 文字列に変換。base_date が未指定なら今日を基点とする。"""
        base_str = self._base_date or _date.today().strftime("%Y-%m-%d")
        ts = pd.Timestamp(base_str) + pd.DateOffset(months=period)
        return ts.strftime("%Y-%m")

    def export(
        self,
        history: List,
        report: bool = True,
        contributions: list | None = None,
        middle_value: dict | None = None,
    ) -> None:
        """マクロ CSV と PDF を出力する。report=False のとき PDF 生成をスキップ。"""
        self._macro_csv(history)
        if contributions:
            self._contributions_csv(contributions)
        if report:
            mv = middle_value if isinstance(middle_value, dict) else {}
            self._summary_pdf(history, contributions=contributions, middle_value=mv)

    # ──────────────────────────────────────────────────────────
    #  1. macro_indicators.csv
    # ──────────────────────────────────────────────────────────

    def _macro_csv(self, history: List) -> None:
        fname = f"{self.run_name}.csv" if self.run_name else "macro_indicators.csv"
        path = os.path.join(self.out, fname)
        fields = [
            "period",
            "date",
            # ── JP 需要・GDP ──────────────────────────
            "jp_gdp",
            "jp_gdp_gap",
            "jp_consumption",
            "jp_investment",
            # ── JP インフレ・金利 ─────────────────────
            "jp_inflation",
            "jp_short_rate",
            "jp_long_rate",
            "jp_term_spread",
            "jp_risk_premium",
            "jp_inflation_premium",
            # ── JP 為替 ───────────────────────────────
            "jp_usd_jpy",
            # ── JP 労働市場 ───────────────────────────
            "jp_unemployment",
            "jp_job_openings",
            "jp_employment",
            "jp_gdp_per_worker",
            "jp_wage_growth",
            # ── JP 景況感 ─────────────────────────────
            "jp_tankan_all",
            "jp_economy_watcher",
            "jp_consumer_sentiment",
            # ── JP 実物経済 ───────────────────────────
            "jp_export_volume",
            "jp_production_inventory",
            "jp_corporate_goods_price",
            "jp_housing_starts",
            # ── JP 企業収益 ───────────────────────────
            "jp_operating_profit",
            # ── US ───────────────────────────────────
            "us_gdp",
            "us_gdp_gap",
            "us_consumption",
            "us_inflation",
            "us_short_rate",
            "us_long_rate",
            "us_unemployment",
            "us_wage_growth",
            "us_manufacturing_confidence",
            "oil_price",
        ]
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for s in history:
                j = s.japan
                u = s.us
                w.writerow(
                    {
                        "period": s.period,
                        "date": self._period_to_date(s.period),
                        # ── JP 需要・GDP ──────────────────────────
                        "jp_gdp": j.gdp,
                        "jp_gdp_gap": j.gdp_gap,
                        "jp_consumption": j.consumption,
                        "jp_investment": j.investment,
                        # ── JP インフレ・金利 ─────────────────────
                        "jp_inflation": j.inflation,
                        "jp_short_rate": j.short_rate,
                        "jp_long_rate": j.long_rate,
                        "jp_term_spread": j.term_spread,
                        "jp_risk_premium": j.risk_premium,
                        "jp_inflation_premium": j.inflation_premium,
                        # ── JP 為替 ───────────────────────────────
                        "jp_usd_jpy": j.usd_jpy,
                        # ── JP 労働市場 ───────────────────────────
                        "jp_unemployment": j.unemployment,
                        "jp_job_openings": j.job_openings,
                        "jp_employment": j.employment,
                        "jp_gdp_per_worker": j.gdp_per_worker,
                        "jp_wage_growth": j.wage_growth,
                        # ── JP 景況感 ─────────────────────────────
                        "jp_tankan_all": j.tankan_all,
                        "jp_economy_watcher": j.economy_watcher,
                        "jp_consumer_sentiment": j.consumer_sentiment,
                        # ── JP 実物経済 ───────────────────────────
                        "jp_export_volume": j.export_volume,
                        "jp_production_inventory": j.production_inventory,
                        "jp_corporate_goods_price": j.corporate_goods_price,
                        "jp_housing_starts": j.housing_starts,
                        # ── JP 企業収益 ───────────────────────────
                        "jp_operating_profit": j.operating_profit,
                        # ── US ───────────────────────────────────
                        "us_gdp": u.gdp,
                        "us_gdp_gap": u.gdp_gap,
                        "us_consumption": u.consumption,
                        "us_inflation": u.inflation,
                        "us_short_rate": u.short_rate,
                        "us_long_rate": u.long_rate,
                        "us_unemployment": u.unemployment,
                        "us_wage_growth": u.wage_growth,
                        "us_manufacturing_confidence": u.manufacturing_confidence,
                        "oil_price": s.oil_price,
                    }
                )
        logger.info(f"  ✓ {path}")

    # ──────────────────────────────────────────────────────────
    #  2. contributions.csv
    # ──────────────────────────────────────────────────────────

    def _contributions_csv(self, contributions: list) -> None:
        """特徴量寄与の内訳を CSV に出力する。"""
        fname = (
            f"{self.run_name}_contributions.csv"
            if self.run_name
            else "contributions.csv"
        )
        path = os.path.join(self.out, fname)
        fields = ["period", "date", "indicator", "feature", "contribution"]
        rows = []
        for entry in contributions:
            period = entry["period"]
            date = entry["date"]
            for block_key in ("jp", "us"):
                for indicator, feat_dict in entry.get(block_key, {}).items():
                    for feat_name, feat_val in feat_dict.items():
                        rows.append({
                            "period": period,
                            "date": date,
                            "indicator": f"{block_key}_{indicator}",
                            "feature": feat_name,
                            "contribution": round(float(feat_val), 6),
                        })
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        logger.info(f"  ✓ {path}")

    # ──────────────────────────────────────────────────────────
    #  3. analysis_summary.pdf
    # ──────────────────────────────────────────────────────────

    def _summary_pdf(
        self,
        history: List,
        contributions: list | None = None,
        middle_value: dict | None = None,
    ) -> None:
        try:
            import matplotlib
            # 既に pyplot がインポート済みの場合はバックエンド切り替えをスキップ
            if "matplotlib.pyplot" not in __import__("sys").modules:
                matplotlib.use("Agg")
            from matplotlib.backends.backend_pdf import PdfPages

            # 過去（実績）と予測に分割。period=0 は両系列に含めて接続点とする
            past = [s for s in history if s.period <= 0]
            forecast = [s for s in history if s.period >= 0]
            pp = [s.period for s in past]
            fp = [s.period for s in forecast]

            # 横軸ラベル用: 全 period → "YYYY-MM" 文字列マップ
            all_periods = sorted({s.period for s in history})
            _date_labels = {p: self._period_to_date(p) for p in all_periods}
            # 表示間隔: 全期間数に応じて3ヶ月または6ヶ月刻み
            _step = 6 if len(all_periods) > 24 else 3
            _tick_periods = all_periods[::_step]

            PAST_COLOR = "#9CA3AF"

            def _plot_line(ax, past_vals, fore_vals, color, title):
                ax.plot(
                    pp, past_vals, "o-", color=PAST_COLOR, linewidth=1.5, markersize=3
                )
                ax.plot(fp, fore_vals, "o--", color=color, linewidth=1.8, markersize=3)
                ax.axvline(0, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.8)
                ax.set_title(title, fontsize=9)
                ax.grid(alpha=0.3)
                ax.tick_params(labelsize=7)

            def _plot_bar(ax, past_vals, fore_vals, title):
                past_pers = [s.period for s in past if s.period < 0]
                past_v = [v for s, v in zip(past, past_vals) if s.period < 0]
                ax.bar(past_pers, past_v, color=PAST_COLOR, alpha=0.6)
                ax.bar(
                    fp,
                    fore_vals,
                    color=["#2563EB" if v >= 0 else "#DC2626" for v in fore_vals],
                    alpha=0.75,
                )
                ax.axhline(0, color="gray", linewidth=0.8)
                ax.axvline(0, color="#6B7280", linestyle=":", linewidth=1.0, alpha=0.8)
                ax.set_title(title, fontsize=9)
                ax.grid(alpha=0.3)
                ax.tick_params(labelsize=7)

            # (title, getter, color, chart_type)
            PANELS = [
                # ── JP 需要・GDP ─────────────────────────────────────────
                ("JP Real GDP YoY (%)", lambda s: s.japan.gdp, "#2563EB", "line"),
                ("JP GDP Gap (%)", lambda s: s.japan.gdp_gap, "#DC2626", "bar"),
                (
                    "JP Consumption (兆円)",
                    lambda s: s.japan.consumption,
                    "#2563EB",
                    "line",
                ),
                (
                    "JP Investment YoY (%)",
                    lambda s: s.japan.investment,
                    "#7C3AED",
                    "line",
                ),
                # ── JP インフレ・金利 ─────────────────────────────────────
                ("JP CPI YoY (%)", lambda s: s.japan.inflation, "#DC2626", "line"),
                ("JP Policy Rate (%)", lambda s: s.japan.short_rate, "#059669", "line"),
                (
                    "JP Long Rate 10Y (%)",
                    lambda s: s.japan.long_rate,
                    "#7C3AED",
                    "line",
                ),
                (
                    "JP Term Spread (%)",
                    lambda s: s.japan.term_spread,
                    "#D97706",
                    "line",
                ),
                # ── 為替・外需 ──────────────────────────────────────────
                ("USD/JPY", lambda s: s.japan.usd_jpy, "#D97706", "line"),
                ("WTI Oil ($/bbl)", lambda s: s.oil_price, "#DC2626", "line"),
                (
                    "JP Export Volume Index",
                    lambda s: s.japan.export_volume,
                    "#2563EB",
                    "line",
                ),
                # ── JP 労働市場 ──────────────────────────────────────────
                (
                    "JP Unemployment (%)",
                    lambda s: s.japan.unemployment,
                    "#059669",
                    "line",
                ),
                (
                    "JP Employment (万人)",
                    lambda s: s.japan.employment,
                    "#2563EB",
                    "line",
                ),
                (
                    "JP Job Openings (万件)",
                    lambda s: s.japan.job_openings,
                    "#7C3AED",
                    "line",
                ),
                (
                    "JP Wage Growth (%)",
                    lambda s: s.japan.wage_growth,
                    "#D97706",
                    "line",
                ),
                (
                    "JP GDP per Worker",
                    lambda s: s.japan.gdp_per_worker,
                    "#059669",
                    "line",
                ),
                # ── JP 景況感 ────────────────────────────────────────────
                ("JP Tankan All DI", lambda s: s.japan.tankan_all, "#2563EB", "line"),
                (
                    "JP Economy Watcher DI",
                    lambda s: s.japan.economy_watcher,
                    "#059669",
                    "line",
                ),
                (
                    "JP Consumer Sentiment",
                    lambda s: s.japan.consumer_sentiment,
                    "#D97706",
                    "line",
                ),
                # ── JP 実物経済 ──────────────────────────────────────────
                (
                    "JP Prod. Inventory Index",
                    lambda s: s.japan.production_inventory,
                    "#2563EB",
                    "line",
                ),
                (
                    "JP Corp. Goods Price Index",
                    lambda s: s.japan.corporate_goods_price,
                    "#7C3AED",
                    "line",
                ),
                (
                    "JP Housing Starts YoY (%)",
                    lambda s: s.japan.housing_starts,
                    "#059669",
                    "line",
                ),
                # ── JP 企業収益 ──────────────────────────────────────────
                (
                    "JP Operating Profit (億円)",
                    lambda s: s.japan.operating_profit,
                    "#2563EB",
                    "line",
                ),
                # ── US 需要・GDP ─────────────────────────────────────────
                ("US Real GDP YoY (%)", lambda s: s.us.gdp, "#1D4ED8", "line"),
                ("US GDP Gap (%)", lambda s: s.us.gdp_gap, "#B91C1C", "bar"),
                (
                    "US Consumption (billion $)",
                    lambda s: s.us.consumption,
                    "#1D4ED8",
                    "line",
                ),
                # ── US インフレ・金利 ─────────────────────────────────────
                ("US CPI YoY (%)", lambda s: s.us.inflation, "#B91C1C", "line"),
                ("US FF Rate (%)", lambda s: s.us.short_rate, "#047857", "line"),
                ("US Long Rate 10Y (%)", lambda s: s.us.long_rate, "#6D28D9", "line"),
                # ── US 労働市場 ──────────────────────────────────────────
                ("US Unemployment (%)", lambda s: s.us.unemployment, "#047857", "line"),
                ("US Wage Growth (%)", lambda s: s.us.wage_growth, "#B45309", "line"),
                # ── US 景況感 ────────────────────────────────────────────
                (
                    "US Mfg. Confidence (ISM)",
                    lambda s: s.us.manufacturing_confidence,
                    "#1D4ED8",
                    "line",
                ),
            ]

            COLS = 2
            ROWS_PER_PAGE = 4
            PANELS_PER_PAGE = COLS * ROWS_PER_PAGE

            fname = f"{self.run_name}.pdf" if self.run_name else "analysis_summary.pdf"
            path = os.path.join(self.out, fname)

            with PdfPages(path) as pdf:
                # ── 変数チャートページ（8変数/ページ） ─────────────────
                for page_start in range(0, len(PANELS), PANELS_PER_PAGE):
                    page_panels = PANELS[page_start : page_start + PANELS_PER_PAGE]
                    rows = (len(page_panels) + COLS - 1) // COLS
                    page_num = page_start // PANELS_PER_PAGE + 1

                    fig, axes = plt.subplots(rows, COLS, figsize=(14, rows * 3.5))
                    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
                    fig.suptitle(
                        f"World EconoLink Engine — JP / US Macro Dashboard  (Page {page_num})\n"
                        "（グレー実線: 過去実績  /  カラー破線: 予測  /  点線: 現在）",
                        fontsize=11,
                        fontweight="bold",
                    )

                    for i, (title, getter, color, ctype) in enumerate(page_panels):
                        ax = axes_flat[i]
                        past_vals = [getter(s) for s in past]
                        fore_vals = [getter(s) for s in forecast]
                        if ctype == "bar":
                            _plot_bar(ax, past_vals, fore_vals, title)
                        else:
                            _plot_line(ax, past_vals, fore_vals, color, title)
                        # 横軸を period 番号 → "YYYY-MM" 日付ラベルに変換
                        ax.set_xticks(_tick_periods)
                        ax.set_xticklabels(
                            [_date_labels[p] for p in _tick_periods],
                            rotation=45, ha="right", fontsize=6,
                        )

                    for j in range(len(page_panels), len(axes_flat)):
                        axes_flat[j].set_visible(False)

                    plt.tight_layout(rect=[0, 0, 1, 0.93])
                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)

                # ── 寄与度内訳ページ（middle_value 設定時のみ） ──────
                if contributions:
                    try:
                        self._contribution_bar_pages(
                            pdf, contributions,
                            middle_value if isinstance(middle_value, dict) else {},
                            _date_labels, _tick_periods,
                        )
                    except Exception as contrib_err:
                        import traceback
                        logger.warning(f"  寄与度内訳ページ生成エラー: {contrib_err}")
                        logger.warning(traceback.format_exc())

            logger.info(f"  ✓ {path}")

        except ImportError:
            logger.warning(
                "  matplotlib 未インストール。PDF 生成スキップ。(pip install matplotlib)"
            )
        except Exception as e:
            logger.warning(f"  PDF 生成エラー: {e}")

    # ──────────────────────────────────────────────────────────
    #  4. 寄与度積み上げ棒グラフページ
    # ──────────────────────────────────────────────────────────

    def _contribution_bar_pages(
        self,
        pdf,
        contributions: list,
        middle_value: dict,
        date_labels: dict,
        tick_periods: list,
    ) -> None:
        """
        各マクロ指標の予測値を特徴量寄与に分解した積み上げ棒グラフを PDF に追加する。

        棒グラフの構造:
          - 正の寄与 → ゼロ軸より上に積み上げ
          - 負の寄与 → ゼロ軸より下に積み上げ
          - 合計 = 予測値（赤い点でプロット）
          - middle_value が設定された指標には基準線を描画
        """

        # 描画対象: (表示タイトル, block_key, contribution_key, middle_value_key)
        CONTRIB_PANELS = [
            # ── JP ───────────────────────────────────────────
            ("JP CPI YoY (%)\n[寄与度内訳]",          "jp", "inflation",            "jp_inflation"),
            ("JP Unemployment (%)\n[寄与度内訳]",      "jp", "unemployment",         "jp_unemployment"),
            ("JP Job Openings\n[寄与度内訳]",          "jp", "job_openings",         "jp_job_openings"),
            ("JP Wage Growth (%)\n[寄与度内訳]",       "jp", "wage",                 "jp_wage_growth"),
            ("JP Employment YoY (%)\n[寄与度内訳]",    "jp", "employment",           "jp_employment"),
            ("JP Long Rate 10Y (%)\n[寄与度内訳]",     "jp", "long_rate",            "jp_long_rate"),
            ("USD/JPY\n[寄与度内訳]",                  "jp", "fx",                   "jp_usd_jpy"),
            ("JP Tankan DI\n[寄与度内訳]",             "jp", "tankan_all",           "jp_tankan_all"),
            ("JP Export Volume\n[寄与度内訳]",         "jp", "export_volume",        "jp_export_volume"),
            ("JP Corp. Goods Price\n[寄与度内訳]",     "jp", "corporate_goods_price","jp_corporate_goods_price"),
            ("JP Economy Watcher\n[寄与度内訳]",       "jp", "economy_watcher",      "jp_economy_watcher"),
            ("JP Consumer Sentiment\n[寄与度内訳]",    "jp", "consumer_sent",        "jp_consumer_sentiment"),
            ("JP Prod. Inventory\n[寄与度内訳]",       "jp", "production_inventory", "jp_production_inventory"),
            ("JP Housing Starts (%)\n[寄与度内訳]",    "jp", "housing_starts",       "jp_housing_starts"),
            ("JP Consumption\n[寄与度内訳]",           "jp", "consumption",          "jp_consumption"),
            ("JP Investment (%)\n[寄与度内訳]",        "jp", "investment",           "jp_investment"),
            ("JP GDP YoY (%)\n[寄与度内訳]",           "jp", "gdp",                  "jp_gdp"),
            ("JP GDP Gap (%)\n[寄与度内訳]",           "jp", "gdp_gap",              "jp_gdp_gap"),
            ("JP Operating Profit\n[寄与度内訳]",      "jp", "operating_profit",     "jp_operating_profit"),
            # ── US ───────────────────────────────────────────
            ("US CPI YoY (%)\n[寄与度内訳]",           "us", "inflation",            "us_inflation"),
            ("US Unemployment (%)\n[寄与度内訳]",      "us", "unemployment",         "us_unemployment"),
            ("US FF Rate (%)\n[寄与度内訳]",           "us", "short_rate",           "us_short_rate"),
            ("US Wage Growth (%)\n[寄与度内訳]",       "us", "wage",                 "us_wage_growth"),
            ("US Long Rate 10Y (%)\n[寄与度内訳]",     "us", "long_rate",            "us_long_rate"),
            ("US Mfg. Confidence\n[寄与度内訳]",       "us", "manufacturing_confidence", "us_manufacturing_confidence"),
            ("US Consumption\n[寄与度内訳]",           "us", "consumption",          "us_consumption"),
            ("US GDP YoY (%)\n[寄与度内訳]",           "us", "gdp",                  "us_gdp"),
            ("US GDP Gap (%)\n[寄与度内訳]",           "us", "gdp_gap",              "us_gdp_gap"),
        ]

        # 有効な寄与データがあるパネルのみ描画
        valid_panels = []
        for title, bk, ik, mvk in CONTRIB_PANELS:
            if any(ik in e.get(bk, {}) for e in contributions):
                valid_panels.append((title, bk, ik, mvk))

        if not valid_panels:
            # どのキーが contributions に存在するか診断ログを出力
            found_keys = {
                f"{bk}:{k}"
                for entry in contributions
                for bk in ("jp", "us")
                for k in entry.get(bk, {}).keys()
            }
            logger.warning(
                "  寄与度内訳ページ: 描画対象指標が見つかりません。"
                f" contributions に存在するキー: {sorted(found_keys)}"
            )
            return

        logger.info(f"  寄与度内訳ページ: {len(valid_panels)} 指標を描画中...")

        import matplotlib.pyplot as _plt  # ローカルで確実に取得
        COLS = 2
        ROWS_PER_PAGE = 4
        PANELS_PER_PAGE = COLS * ROWS_PER_PAGE

        # カラーパレット（特徴量ごとに色を割り当て）
        PALETTE = [
            "#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED",
            "#0891B2", "#BE185D", "#65A30D", "#EA580C", "#6366F1",
        ]

        forecast_periods = [e["period"] for e in contributions]
        bar_width = 0.7

        for page_start in range(0, len(valid_panels), PANELS_PER_PAGE):
            page_panels = valid_panels[page_start: page_start + PANELS_PER_PAGE]
            rows = (len(page_panels) + COLS - 1) // COLS
            page_num = page_start // PANELS_PER_PAGE + 1

            fig, axes = _plt.subplots(rows, COLS, figsize=(14, rows * 3.5))
            axes_flat = (
                axes.flatten() if hasattr(axes, "flatten") else [axes]
            )
            fig.suptitle(
                f"World EconoLink Engine — 予測値 寄与度内訳  (Page {page_num})\n"
                "（各棒 = 1予測期間 / セグメント = 特徴量の寄与 / 赤点 = 予測値合計）",
                fontsize=11,
                fontweight="bold",
            )

            BASELINE_KEYS = {"intercept", "lag12_level"}

            for ax_i, (title, bk, ik, mvk) in enumerate(page_panels):
                ax = axes_flat[ax_i]

                # 全期間に登場するすべての特徴量名を収集（baseline除外、順序保持）
                all_features_raw: list[str] = []
                for entry in contributions:
                    for fname in entry.get(bk, {}).get(ik, {}).keys():
                        if fname not in all_features_raw:
                            all_features_raw.append(fname)
                all_features = [f for f in all_features_raw if f not in BASELINE_KEYS]

                feat_colors = {
                    f: PALETTE[i % len(PALETTE)] for i, f in enumerate(all_features)
                }
                legend_added: set[str] = set()

                # baseline（切片 + lag12_level）を期間ごとに集計
                baseline_per_period: dict[int, float] = {}
                for entry in contributions:
                    p = entry["period"]
                    fd = entry.get(bk, {}).get(ik, {})
                    baseline_per_period[p] = sum(fd.get(k, 0.0) for k in BASELINE_KEYS)

                # 各期間の棒を描画（baseline除外）
                for entry in contributions:
                    period = entry["period"]
                    feat_dict = entry.get(bk, {}).get(ik, {})
                    pos_bottom = baseline_per_period.get(period, 0.0)
                    neg_bottom = baseline_per_period.get(period, 0.0)
                    total = sum(feat_dict.values())

                    for fname in all_features:
                        val = feat_dict.get(fname, 0.0)
                        color = feat_colors[fname]
                        label = fname if fname not in legend_added else ""
                        if label:
                            legend_added.add(fname)

                        if val >= 0:
                            ax.bar(
                                period, val, bottom=pos_bottom,
                                width=bar_width, color=color,
                                label=label, alpha=0.85,
                            )
                            pos_bottom += val
                        else:
                            ax.bar(
                                period, val, bottom=neg_bottom,
                                width=bar_width, color=color,
                                label=label, alpha=0.85,
                            )
                            neg_bottom += val

                    # 予測値合計を赤い点でプロット
                    ax.plot(period, total, "o", color="#FF0000", markersize=5, zorder=5)

                # baseline をステップ折れ線で描画
                if baseline_per_period:
                    bp_sorted = sorted(baseline_per_period.keys())
                    bp_vals = [baseline_per_period[p] for p in bp_sorted]
                    ax.step(
                        bp_sorted, bp_vals, where="mid",
                        color="navy", linestyle="-", linewidth=1.5,
                        label="baseline(切片)", zorder=4,
                    )

                # middle_value 基準線
                mv = middle_value.get(mvk)
                if mv is not None:
                    ax.axhline(
                        mv, color="red", linestyle="--",
                        linewidth=1.2, label=f"基準値={mv}",
                    )

                ax.axhline(0, color="#6B7280", linewidth=0.7)
                ax.set_title(title, fontsize=8)
                ax.legend(fontsize=5, loc="upper left", ncol=2)
                ax.grid(alpha=0.25)
                ax.tick_params(labelsize=7)

                # 横軸ラベル
                tick_fp = [p for p in tick_periods if p in forecast_periods]
                if tick_fp:
                    ax.set_xticks(tick_fp)
                    ax.set_xticklabels(
                        [date_labels.get(p, str(p)) for p in tick_fp],
                        rotation=45, ha="right", fontsize=6,
                    )

            for j in range(len(page_panels), len(axes_flat)):
                axes_flat[j].set_visible(False)

            _plt.tight_layout(rect=[0, 0, 1, 0.93])
            pdf.savefig(fig, bbox_inches="tight")
            _plt.close(fig)
