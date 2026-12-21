"""
states.py
1期分の全経済変数（マクロ・セクター）を保持するデータクラス。
ループ間の t-1 参照はこのオブジェクトを介して行う。
"""

from dataclasses import dataclass, field


@dataclass
class JapanState:
    """
    日本マクロ変数 - 1期分スナップショット。
    初期値（t=0）は InitialStateLoader が CSV から上書きする。
    ここの数値は Python のデータクラス構文上の形式的なプレースホルダー。
    変数が増えたら、追加する必要がある。クラスをインスタンス化するための一応の値。
    """

    # ── インプット由来 ──────────────────────────
    short_rate: float = 0.0  # 政策金利 (%)
    long_rate: float = 0.0  # 長期金利 (%)
    inflation: float = 0.0  # CPI前年比 (%)

    # ── モデル生成: 労働市場 ────────────────────
    unemployment: float = 0.0  # 完全失業率 (%)
    job_openings: float = 0.0  # 有効求人数（万件）
    employment: float = 0.0  # 就業者数前年比 (%)
    gdp_per_worker: float = 0.0  # 一人当たり労働生産量（兆円/万人）※ gdp が前年比になったため更新停止
    wage_growth: float = 0.0  # 賃金上昇率 (%)

    # ── モデル生成: 金融・金利 ──────────────────
    term_spread: float = 0.0  # long - short
    risk_premium: float = 0.0  # リスクプレミアム
    inflation_premium: float = 0.0  # 期待インフレプレミアム

    # ── モデル生成: 為替 ────────────────────────
    usd_jpy: float = 0.0  # USD/JPY

    # ── モデル生成: 景況感指標 ──────────────────
    tankan_all: float = 0.0  # 日銀短観 全産業業況判断DI
    economy_watcher: float = 0.0  # 景気ウォッチャー調査DI
    consumer_sentiment: float = 0.0  # 消費者マインド指数

    # ── モデル生成: 実物経済 ────────────────────
    export_volume: float = 0.0  # 輸出数量指数
    production_inventory: float = 0.0  # 鉱工業用生産財在庫率指数
    corporate_goods_price: float = 0.0  # 企業物価指数（CGPI）
    housing_starts: float = 0.0  # 住宅着工床面積_前年比 (%)

    # ── モデル生成: 需要・生産 ──────────────────
    consumption: float = 0.0  # 実質消費支出（兆円）
    investment: float = 0.0  # 実質設備投資前年比 (%)
    gdp: float = 0.0  # 実質GDP前年比 (%)
    gdp_gap: float = 0.0  # GDPギャップ (%)

    # ── モデル生成: 企業収益 ────────────────────
    operating_profit: float = 0.0  # 営業利益（億円）— 景気動向指数 一致系列 C8


@dataclass
class USState:
    """
    米国マクロ変数 - 1期分スナップショット。
    初期値（t=0）は InitialStateLoader が CSV から上書きする。
    """

    short_rate: float = 0.0  # フェデラルファンドレート (%)
    long_rate: float = 0.0  # 10年債利回り (%)
    inflation: float = 0.0  # CPI前年比 (%)
    gdp: float = 0.0  # 実質GDP前年比 (%)
    gdp_gap: float = 0.0  # GDPギャップ (%)
    unemployment: float = 0.0  # 失業率 (%)
    manufacturing_confidence: float = 0.0  # 製造業景況感（OECD BSCICP02USM460S）
    wage_growth: float = 0.0  # 実質賃金上昇率 (%)
    consumption: float = 0.0  # 個人消費（十億ドル）


@dataclass
class WorldState:
    """1期分の全世界状態コンテナ"""

    period: int = 0
    japan: JapanState = field(default_factory=JapanState)
    us: USState = field(default_factory=USState)
    oil_price: float = 0.0  # 初期値は InitialStateLoader が CSV から上書き
