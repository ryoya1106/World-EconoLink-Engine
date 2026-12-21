import pandas as pd
import numpy as np
from fredapi.fred import Fred
import requests
import gc
import time


class EconomicDataFetcher:
    """
    各APIキーを設定し、統計名を指定してデータを取得するクラス。

    Parameters
    ----------
    estat_key : str
        e-Stat APIキー
    fred_key : str
        FRED APIキー

    対応統計
    --------
    e-Stat: 法人企業統計, 景気動向指数_要素, 景気動向指数_本体, 家計調査, 機械受注,
            名目国民経済計算_前年比, 実質国民経済計算_前年比, 実質国民経済計算_原系列,
            消費者物価, 景気ウォッチャー
    FRED:   GDP, インターバンクレート, 製造業CI

    Usage
    -----
    fetcher = EconomicDataFetcher(estat_key="...", fred_key="...")
    df = fetcher.get("実質国民経済計算_前年比")
    dfs = fetcher.get_multiple(["GDP", "消費者物価"])
    """

    AVAILABLE_STATS = [
        '法人企業統計', '景気動向指数_要素', '景気動向指数_本体', '家計調査', '機械受注',
        '名目国民経済計算_前年比', '実質国民経済計算_前年比', '実質国民経済計算_原系列',
        '消費者物価', '景気ウォッチャー', 'GDP', 'インターバンクレート', '製造業CI', 'WELE_v1'
    ]

    # freq パラメータを受け取れる FRED 系統計
    _FRED_STATS = {'GDP', 'インターバンクレート', '製造業CI', 'WELE_v1'}

    def __init__(self, estat_key: str, fred_key: str):
        self.estat_key = estat_key
        self.fred = Fred(api_key=fred_key)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, stat_name: str, freq: str | None = None) -> pd.DataFrame:
        """統計名を指定してDataFrameを返す

        Parameters
        ----------
        stat_name : str
            取得する統計名
        freq : str | None
            FRED系統計のみ有効。取得粒度を指定する。
            'd'=日次, 'w'=週次, 'm'=月次, 'q'=四半期, 'a'=年次
            None の場合は各系列のネイティブ頻度で返す。
            e-Stat系統計に指定しても無視される。
        """
        method_map = {
            '法人企業統計':             self._get_法人企業統計,
            '景気動向指数_要素':         self._get_景気動向指数_要素,
            '景気動向指数_本体':         self._get_景気動向指数_本体,
            '家計調査':                 self._get_家計調査,
            '機械受注':                 self._get_機械受注,
            '名目国民経済計算_前年比':   self._get_名目国民経済計算_前年比,
            '実質国民経済計算_前年比':   self._get_実質国民経済計算_前年比,
            '実質国民経済計算_原系列':   self._get_実質国民経済計算_原系列,
            '消費者物価':               self._get_消費者物価,
            '景気ウォッチャー':          self._get_景気ウォッチャー,
            'GDP':                      self._get_GDP,
            'インターバンクレート':      self._get_インターバンクレート,
            '製造業CI':                 self._get_製造業CI,
            'WELE_v1':                  self._get_WELE_v1
        }
        if stat_name not in method_map:
            raise ValueError(
                f"'{stat_name}' は対応していません。\n対応統計: {self.AVAILABLE_STATS}"
            )
        if freq is not None and stat_name in self._FRED_STATS:
            return method_map[stat_name](freq=freq)
        return method_map[stat_name]()

    def get_multiple(self, stat_names: list, freq: str | None = None) -> dict:
        """複数の統計名を指定して dict[str, DataFrame] を返す"""
        return {name: self.get(name, freq=freq) for name in stat_names}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fetch_estat(self, url: str) -> list:
        res = requests.get(url)
        res.raise_for_status()
        return res.json()['GET_STATS_DATA']['STATISTICAL_DATA']['DATA_INF']['VALUE']

    def _pivot_estat(self, df: pd.DataFrame, label_map: dict, cat_col: str = '@cat01') -> pd.DataFrame:
        """e-Statの共通ピボット処理: カテゴリ→列名変換して時系列DataFrameに整形"""
        df = df.copy()
        df['name'] = df[cat_col].map(label_map)
        df = df[['name', '@time', '$']]
        result = pd.DataFrame()
        for col_name in df['name'].unique():
            sub = df[df['name'] == col_name].set_index('@time').rename(columns={'$': col_name})
            result = pd.concat([result, sub[col_name]], axis=1)
        return result

    # ------------------------------------------------------------------
    # e-Stat fetchers
    # ------------------------------------------------------------------

    def _get_法人企業統計(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdCat02=104&cdCat03=26'
            f'&cdCat01=013%2C027%2C040%2C078%2C086%2C093%2C138%2C143%2C154'
            f'&appId={self.estat_key}&lang=J&statsDataId=0003060191'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        df = pd.DataFrame(self._fetch_estat(url))
        label = {
            '013': '資産合計(当期末)',
            '027': '利益剰余金(当期末純資産)',
            '040': '設備投資(当期末新設固定資産合計)',
            '078': '売上高(当期末)',
            '086': '経常利益(当期末)',
            '093': '人件費計(当期末)',
            '138': '人件費比率(当期末)',
            '143': '自己資本比率(当期末)',
            '154': '売上高経常利益率(当期末)',
        }
        result = self._pivot_estat(df, label)
        int_cols = [
            '資産合計(当期末)', '利益剰余金(当期末純資産)', '設備投資(当期末新設固定資産合計)',
            '売上高(当期末)', '経常利益(当期末)', '人件費計(当期末)',
        ]
        float_cols = ['人件費比率(当期末)', '自己資本比率(当期末)', '売上高経常利益率(当期末)']
        for c in int_cols:
            result[c] = result[c].astype(int)
        for c in float_cols:
            result[c] = result[c].replace('*', '0').astype(float)
        return result

    def _get_景気動向指数_要素(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdCat01=1010%2C1020%2C1030%2C1040%2C1050%2C1060%2C1070%2C1080'
            f'%2C1101%2C1102%2C1110%2C2010%2C2020%2C2030%2C2050%2C2060%2C2070'
            f'%2C2080%2C2090%2C2100%2C3030%2C3040%2C3050%2C3060%2C3080%2C3090'
            f'&appId={self.estat_key}&lang=J&statsDataId=0003446462'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        df = pd.DataFrame(self._fetch_estat(url))
        label = {
            '1010': '(先行)_L1最終需要財在庫率指数(逆サイクル)',
            '1020': '(先行)_L2鉱工業用生産財在庫率指数(逆サイクル)',
            '1030': '(先行)_L3新規求人数(除学卒)',
            '1040': '(先行)_L4実質機械受注(製造業)',
            '1050': '(先行)_L5新設住宅着工床面積',
            '1060': '(先行)_L6消費者態度指数',
            '1070': '(先行)_L7日経商品指数(42種)',
            '1080': '(先行)_L8マネーストック(M2)(前年同月比)',
            '1101': '(先行)_L10A総資本営業利益率(製造業)',
            '1102': '(先行)_L10B長期国債(10年)新発債流通利回り',
            '1110': '(先行)_L11中小企業売上げ見通しDI',
            '2010': '(一致)_C1生産指数(鉱工業)',
            '2020': '(一致)_C2鉱工業用生産財出荷指数',
            '2030': '(一致)_C3耐久消費財出荷指数',
            '2050': '(一致)_C5投資財出荷指数(除輸送機械)',
            '2060': '(一致)_C6商業販売額(小売業)(前年同月比)',
            '2070': '(一致)_C7商業販売額(卸売業)(前年同月比)',
            '2080': '(一致)_C8営業利益(全産業)',
            '2090': '(一致)_C9有効求人倍率(除学卒)',
            '2100': '(一致)_C10輸出数量指数',
            '3030': '(遅行)_Lg3実質法人企業設備投資(全産業)',
            '3040': '(遅行)_Lg4家計消費支出(勤労者世帯)(前年同月比)',
            '3050': '(遅行)_Lg5法人税収入',
            '3060': '(遅行)_Lg6完全失業率(逆サイクル)',
            '3080': '(遅行)_Lg8消費者物価指数(生鮮食品を除く総合)(前年同月比)',
            '3090': '(遅行)_Lg9最終需要財在庫指数',
        }
        result = self._pivot_estat(df, label).fillna(0)
        astype_map = {
            '(先行)_L1最終需要財在庫率指数(逆サイクル)':          'float',
            '(先行)_L2鉱工業用生産財在庫率指数(逆サイクル)':      'float',
            '(先行)_L3新規求人数(除学卒)':                        'int',
            '(先行)_L4実質機械受注(製造業)':                      'int',
            '(先行)_L5新設住宅着工床面積':                        'int',
            '(先行)_L6消費者態度指数':                            'float',
            '(先行)_L7日経商品指数(42種)':                        'float',
            '(先行)_L8マネーストック(M2)(前年同月比)':            'float',
            '(先行)_L10A総資本営業利益率(製造業)':                'float',
            '(先行)_L10B長期国債(10年)新発債流通利回り':          'float',
            '(先行)_L11中小企業売上げ見通しDI':                   'float',
            '(一致)_C1生産指数(鉱工業)':                          'float',
            '(一致)_C2鉱工業用生産財出荷指数':                    'float',
            '(一致)_C3耐久消費財出荷指数':                        'float',
            '(一致)_C5投資財出荷指数(除輸送機械)':                'float',
            '(一致)_C6商業販売額(小売業)(前年同月比)':            'float',
            '(一致)_C7商業販売額(卸売業)(前年同月比)':            'float',
            '(一致)_C8営業利益(全産業)':                          'int',
            '(一致)_C9有効求人倍率(除学卒)':                      'float',
            '(一致)_C10輸出数量指数':                             'float',
            '(遅行)_Lg3実質法人企業設備投資(全産業)':             'int',
            '(遅行)_Lg4家計消費支出(勤労者世帯)(前年同月比)':     'float',
            '(遅行)_Lg5法人税収入':                               'int',
            '(遅行)_Lg6完全失業率(逆サイクル)':                   'float',
            '(遅行)_Lg8消費者物価指数(生鮮食品を除く総合)(前年同月比)': 'float',
            '(遅行)_Lg9最終需要財在庫指数':                       'float',
        }
        return result.astype(astype_map)

    def _get_景気動向指数_本体(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdCat01=100%2C110&cdTab=100%2C120'
            f'&appId={self.estat_key}&lang=J&statsDataId=0003446461'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        res = requests.get(url)
        res.raise_for_status()
        values = res.json()['GET_STATS_DATA']['STATISTICAL_DATA']['DATA_INF']['VALUE']
        df = pd.DataFrame(values)
        df = df[df['@unit'].notnull()]
        label = {'100': 'CI_先行指数', '110': 'CI_一致指数'}
        return self._pivot_estat(df, label).astype('float')

    def _get_家計調査(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdCat01=059%2C060%2C098%2C102%2C107%2C112%2C122%2C140'
            f'%2C145%2C152%2C156%2C165%2C233%2C249'
            f'&cdCat02=03&cdArea=00000&appId={self.estat_key}&lang=J'
            f'&statsDataId=0002070001'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        df = pd.DataFrame(self._fetch_estat(url))
        label = {
            '059': '消費支出',
            '060': '消費支出_食料',
            '098': '消費支出_外食',
            '102': '消費支出_住居',
            '107': '消費支出_光熱・水道',
            '112': '消費支出_家具・家事用品',
            '122': '消費支出_被服及び履物',
            '140': '消費支出_保健医療',
            '145': '消費支出_交通・通信',
            '152': '消費支出_教育',
            '156': '消費支出_教養娯楽',
            '165': 'その他の消費支出',
            '233': '可処分所得',
            '249': '平均消費性向',
        }
        result = self._pivot_estat(df, label)
        return result.replace('-', np.nan).dropna(how='all').astype('int')

    def _get_機械受注(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdTab=100&cdCat02=100'
            f'&cdCat01=100%2C110%2C120%2C130%2C140%2C170%2C180%2C190%2C200%2C210%2C220'
            f'&appId={self.estat_key}&lang=J&statsDataId=0003355222'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        df = pd.DataFrame(self._fetch_estat(url))
        label = {
            '100': '受注額合計',
            '110': '受注額合計(船舶を除く)',
            '120': '海外需要',
            '130': '官公需計',
            '140': '民間需要合計',
            '170': '民間需要_製造業計',
            '180': '民間需要_非製造業計',
            '190': '民間需要_非製造業(船舶を除く)',
            '200': '民間需要_非製造業(船舶・電力を除く)',
            '210': '代理店',
            '220': '内需',
        }
        result = self._pivot_estat(df, label)
        result = result.replace('-', np.nan).dropna(how='all').astype('float')
        return result.sort_index(ascending=True)

    def _get_名目国民経済計算_前年比(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdCat01=11%2C12%2C13%2C14%2C15%2C16%2C18%2C21%2C22%2C23&cdTab=14'
            f'&appId={self.estat_key}&lang=J&statsDataId=0003113646'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        df = pd.DataFrame(self._fetch_estat(url))
        label = {
            '11': '国内総生産(支出側)',
            '12': '民間最終消費支出',
            '13': '民間最終消費支出_家計最終消費支出',
            '14': '民間最終消費支出_家計最終消費支出_除く持ち家の帰属家賃',
            '15': '民間住宅',
            '16': '民間企業設備',
            '18': '政府最終消費支出',
            '21': '財貨・サービス_純輸出',
            '22': '財貨・サービス_輸出',
            '23': '財貨・サービス_輸入',
        }
        return self._pivot_estat(df, label).astype('float')

    def _get_実質国民経済計算_前年比(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdCat01=11%2C12%2C13%2C14%2C15%2C16%2C18%2C21%2C22%2C23&cdTab=14'
            f'&appId={self.estat_key}&lang=J&statsDataId=0003113542'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        df = pd.DataFrame(self._fetch_estat(url))
        label = {
            '11': '国内総生産(支出側)',
            '12': '民間最終消費支出',
            '13': '民間最終消費支出_家計最終消費支出',
            '14': '民間最終消費支出_家計最終消費支出_除く持ち家の帰属家賃',
            '15': '民間住宅',
            '16': '民間企業設備',
            '18': '政府最終消費支出',
            '21': '財貨・サービス_純輸出',
            '22': '財貨・サービス_輸出',
            '23': '財貨・サービス_輸入',
        }
        return self._pivot_estat(df, label).astype('float')

    def _get_実質国民経済計算_原系列(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdCat01=11%2C12'
            f'&appId={self.estat_key}&lang=J&statsDataId=0003109766'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        df = pd.DataFrame(self._fetch_estat(url))
        label = {
            '11': '国内総生産(支出側)',
            '12': '民間最終消費支出',
        }
        return self._pivot_estat(df, label).astype('float')

    def _get_消費者物価(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdCat01=0001%2C0046%2C0161%2C0178%2C0202%2C0220&cdTab=3&cdArea=00000'
            f'&appId={self.estat_key}&lang=J&statsDataId=0003427113'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        df = pd.DataFrame(self._fetch_estat(url))
        label = {
            '0001': '総合CPI',
            '0046': '家賃CPI',
            '0161': 'コアCPI',
            '0178': 'コアコアCPI',
            '0202': '財CPI',
            '0220': 'サービスCPI',
        }
        result = self._pivot_estat(df, label).astype('float')
        result.sort_index(ascending=True, inplace=True)
        return result

    def _get_景気ウォッチャー(self) -> pd.DataFrame:
        url = (
            f'http://api.e-stat.go.jp/rest/3.0/app/json/getStatsData'
            f'?cdCat01=100%2C120%2C320%2C370%2C540%2C620%2C800'
            f'&appId={self.estat_key}&lang=J&statsDataId=0003348425'
            f'&metaGetFlg=Y&cntGetFlg=N&explanationGetFlg=Y'
            f'&annotationGetFlg=Y&sectionHeaderFlg=1&replaceSpChars=0'
        )
        df = pd.DataFrame(self._fetch_estat(url))
        label1 = {
            '100': '合計',
            '120': '家計動向関連_小売関連',
            '320': '家計動向関連_飲食関連',
            '370': '家計動向関連_サービス関連',
            '540': '家計動向関連_住宅関連',
            '620': '企業動向関連_製造業',
            '800': '企業動向関連_非製造業',
        }
        label2 = {
            '100': '景気の現状判断（方向性）',
            '110': '景気の先行き判断（方向性）',
            '120': '景気の現状判断（水準）',
        }
        df['name'] = df['@cat01'].map(label1)
        df['name2'] = df['@cat02'].map(label2)
        df = df[['name', 'name2', '@time', '$']]

        result = pd.DataFrame()
        for col_name in df['name'].unique():
            sub = df[df['name'] == col_name].set_index('@time').rename(columns={'$': col_name})
            pivot = sub.pivot(columns='name2', values=col_name)
            pivot = pivot.rename(columns=lambda x: f'{x}_{col_name}')
            result = pd.concat([result, pivot], axis=1)

        result = result.astype('float')
        result.sort_index(ascending=True, inplace=True)
        return result

    # ------------------------------------------------------------------
    # FRED fetchers
    # ------------------------------------------------------------------

    def _get_製造業CI(self) -> pd.DataFrame:
        series = {
            'US_製造業CI': 'BSCICP02USM460S',
            'DE_製造業CI': 'BSCICP02DEM460S',
            'EU_製造業CI': 'BSCICP02EZM460S',
            'GB_製造業CI': 'BSCICP02GBM460S',
            'IN_製造業CI': 'BSCICP02INQ460S',
            'BR_製造業CI': 'BSCICP02BRM460S',
            'KR_製造業CI': 'BSCICP02KRM460S',
            'CN_製造業CI': 'CHNBSCICP02STSAM',
            'JP_製造業CI': 'JPNBSCICP02STSAQ',
        }
        return pd.DataFrame({name: self.fred.get_series(sid) for name, sid in series.items()})

    def _get_インターバンクレート(self) -> pd.DataFrame:
        series = {
            'US_インターバンクレート': 'IRSTCI01USM156N',
            'DE_インターバンクレート': 'IRSTCI01DEM156N',
            'EU_インターバンクレート': 'IRSTCI01EZM156N',
            'GB_インターバンクレート': 'IRSTCI01GBM156N',
            'IN_インターバンクレート': 'IRSTCI01INM156N',
            'BR_インターバンクレート': 'IRSTCI01BRM156N',
            'KR_インターバンクレート': 'IRSTCI01KRM156N',
            'JP_インターバンクレート': 'IRSTCB01JPM156N',
        }
        return pd.DataFrame({name: self.fred.get_series(sid) for name, sid in series.items()})

    def _get_GDP(self) -> pd.DataFrame:
        real_series = {
            'US_実質GDP': 'GDPC1',
            'DE_実質GDP': 'CLVMNACSCAB1GQDE',
            'EU_実質GDP': 'CLVMEURSCAB1GQEA19',
            'GB_実質GDP': 'NGDPRSAXDCGBQ',
            'BR_実質GDP': 'NGDPRSAXDCBRQ',
            'KR_実質GDP': 'NGDPRSAXDCKRQ',
            'JP_実質GDP': 'NGDPRSAXDCJPQ',
        }
        nominal_series = {
            'US_名目GDP': 'GDP',
            'DE_名目GDP': 'CPMNACSCAB1GQDE',
            'EU_名目GDP': 'CPMNACSCAB1GQEU272020',
            'GB_名目GDP': 'UKNGDP',
            'KR_名目GDP': 'NGDPSAXDCKRQ',
            'BR_名目GDP': 'NGDPSAXDCBRQ',
            'JP_名目GDP': 'JPNNGDP',
        }
        all_series = {**real_series, **nominal_series}
        df = pd.DataFrame({name: self.fred.get_series(sid) for name, sid in all_series.items()})

        for prefix in ['US', 'DE', 'EU', 'GB', 'BR', 'KR', 'JP']:
            for kind in ['実質', '名目']:
                col = f'{prefix}_{kind}GDP'
                df[f'{prefix}_{kind}GDP前年同期比'] = df[col].diff(4) / df[col].shift(4) * 100

        return df
    

    # ------------------------------------------------------------------
    # World EconoLink Engine version1 datasetを取得
    # ------------------------------------------------------------------

    def _get_WELE_v1(self, freq: str | None = None) -> pd.DataFrame:
        """WELE v1 データセットを取得する

        Parameters
        ----------
        freq : str | None
            取得粒度。FREDの frequency コードを指定する。
            'd'=日次, 'w'=週次, 'm'=月次, 'q'=四半期, 'a'=年次
            None の場合は各系列のネイティブ頻度で返す。
            指定した粒度に対応していない系列（例: 四半期系列に'm'を指定）は
            自動的にネイティブ頻度にフォールバックする。
        """
        series = {
            'us_cpi': 'CPIAUCSL',
            'us_10y': 'DGS10',
            'ff_rate': 'FEDFUNDS',
            'us_manufacturing_confidence': 'BSCICP02USM460S',
            'us_unemployment_rate': 'UNRATE',
            'us_potential_gdp': 'GDPPOT',
            'us_real_gdp': 'GDPC1',
            'us_average_hourly_earning': 'CES0500000003',
            'personal_consumption_expenditures': 'PCE'
        }
        result = {}
        for name, sid in series.items():
            if freq is not None:
                try:
                    result[name] = self.fred.get_series(sid, frequency=freq)
                except ValueError:
                    # 四半期系列など、指定粒度より粗い系列はネイティブ頻度で取得
                    result[name] = self.fred.get_series(sid)
            else:
                result[name] = self.fred.get_series(sid)
            time.sleep(1)
        return pd.DataFrame(result)
