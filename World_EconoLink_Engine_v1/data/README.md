# data/

初期状態（t=0）のラグ値として使う過去CSVデータを格納するフォルダ。

## 必須ファイル

| ファイル名 | 内容 | 必須列 |
|---|---|---|
| `jp_short_rate.csv` | 日本政策金利 (%) | `date`, `value` |
| `jp_long_rate.csv` | 日本10年債利回り (%) | `date`, `value` |
| `jp_inflation.csv` | CPI前年比 (%) | `date`, `value` |
| `jp_gdp.csv` | GDP 兆円（四半期→月次補間可） | `date`, `value` |
| `jp_gdp_gap.csv` | GDPギャップ (%) | `date`, `value` |
| `jp_unemployment.csv` | 完全失業率 (%) | `date`, `value` |
| `jp_wage_growth.csv` | 実質賃金上昇率 (%) | `date`, `value` |
| `jp_usd_jpy.csv` | USD/JPY | `date`, `value` |
| `jp_consumption.csv` | 消費支出 兆円 | `date`, `value` |
| `jp_investment.csv` | 設備投資 兆円 | `date`, `value` |
| `jp_consumer_sentiment.csv` | 消費者態度指数 | `date`, `value` |
| `oil_price.csv` | WTI原油価格 ($/bbl) | `date`, `value` |
| `sector_indices.csv` | セクター別ETF株価・指数 | `date`, `鉄鋼`, `非鉄金属`, ...（全33セクター列） |

## date列のフォーマット

`YYYY-MM-DD` または `YYYYMM` どちらでも読み込める（ローダーが自動変換）。

## データソース例

- 政策金利・長期金利: 日本銀行 時系列統計データ
- CPI・失業率: 総務省統計局
- GDP・GDPギャップ: 内閣府 国民経済計算
- 賃金: 厚生労働省 毎月勤労統計
- 消費者態度指数: 内閣府 消費動向調査
- USD/JPY, 原油: Yahoo Finance / FRED
