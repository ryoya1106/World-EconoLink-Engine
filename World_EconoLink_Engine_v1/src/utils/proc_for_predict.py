"""
proc_for_predict.py
予測モデルで共通して使う変換ユーティリティ。

設計方針:
  - このファイルは float/list を受け取る純粋な変換関数のみを置く
  - JapanState・USState などのドメインオブジェクトは知らない（引数はすべて float）
  - モデル固有の「どのフィールドを使うか」は各ブロック（jp_macro.py 等）が担う

追加ルール:
  新しい変換パターンが必要になったら末尾にセクションを追加すること。
  モデル固有の処理をここに書かないこと。
"""

from __future__ import annotations

import numpy as np

# ══════════════════════════════════════════════════════════════════════
# 前年比・前年差の計算
# ══════════════════════════════════════════════════════════════════════


def calc_yoy(now: float, lag12: float) -> float:
    """
    前年比（pct_change(12)*100 形式、% 単位）を返す。

    Parameters
    ----------
    now   : 当期値
    lag12 : 12ヶ月前の値

    Returns
    -------
    float : (now / lag12 - 1) * 100  (例: 2%成長なら 2.0)
            lag12 == 0 のときは 0.0 を返す
    """
    return (now / lag12 - 1.0) * 100.0 if lag12 != 0.0 else 0.0


def calc_diff12(now: float, lag12: float) -> float:
    """
    前年差（diff12）を返す。

    Parameters
    ----------
    now   : 当期値
    lag12 : 12ヶ月前の値

    Returns
    -------
    float : now - lag12  (例: 金利が 0.5→0.75 なら +0.25)
    """
    return now - lag12


# ══════════════════════════════════════════════════════════════════════
# 予測値 → レベル値への変換（後処理）
# ══════════════════════════════════════════════════════════════════════


def level_from_diff(pred_diff: float, lag12: float) -> float:
    """
    前年差予測値をレベル値に変換する。

    使用例: 長期金利・政策金利など「前年差を予測してレベルに戻す」モデル全般

    Parameters
    ----------
    pred_diff : モデルが出力した前年差予測値
    lag12     : 12ヶ月前のレベル値

    Returns
    -------
    float : lag12 + pred_diff
    """
    return lag12 + pred_diff


def level_from_pct(pred_pct: float, lag12: float) -> float:
    """
    前年比予測値（小数）をレベル値に変換する。

    使用例: GDP・消費など「前年比を予測してレベルに戻す」モデル全般

    Parameters
    ----------
    pred_pct : モデルが出力した前年比予測値（小数, 例: 0.02 for 2%）
    lag12    : 12ヶ月前のレベル値

    Returns
    -------
    float : lag12 * (1 + pred_pct)
    """
    return lag12 * (1.0 + pred_pct)


# ══════════════════════════════════════════════════════════════════════
# 標準化OLSモデル向け前処理
# ══════════════════════════════════════════════════════════════════════


def apply_scaler_with_const(features: list, scaler) -> np.ndarray:
    """
    特徴量リストに StandardScaler を適用し、OLS 定数列（1.0）を先頭に付与する。

    statsmodels OLS は sm.add_constant() で学習しているため、
    predict() に渡す X の先頭列に 1.0 が必要。

    Parameters
    ----------
    features : list of float  生の特徴量（スケーリング前）
    scaler   : sklearn.preprocessing.StandardScaler  学習時に fit したもの

    Returns
    -------
    np.ndarray shape (1, n_features + 1)
        [[1.0, scaled_feat1, scaled_feat2, ...]]
    """
    raw = np.array([features], dtype=float)
    scaled = scaler.transform(raw)
    return np.concatenate([[1.0], scaled[0]]).reshape(1, -1)
