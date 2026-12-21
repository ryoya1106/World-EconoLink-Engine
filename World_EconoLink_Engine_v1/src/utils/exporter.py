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
        import pandas as pd
        from datetime import date as _date
        base_str = self._base_date or _date.today().strftime("%Y-%m-%d")
        ts = pd.Timestamp(base_str) + pd.DateOffset(months=period)
        return ts.strftime("%Y-%m")

    def export(self, history: List, report: bool = True) -> None:
        """マクロ CSV と PDF を出力する。report=False のとき PDF 生成をスキップ。"""
        self._macro_csv(history)
        if report:
            self._summary_pdf(history)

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
    #  2. analysis_summary.pdf
    # ──────────────────────────────────────────────────────────

    def _summary_pdf(self, history: List) -> None:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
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

            logger.info(f"  ✓ {path}")

        except ImportError:
            logger.warning(
                "  matplotlib 未インストール。PDF 生成スキップ。(pip install matplotlib)"
            )
        except Exception as e:
            logger.warning(f"  PDF 生成エラー: {e}")
