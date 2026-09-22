# -*- coding: utf-8 -*-
"""일봉 기반 단타 기법 신호 생성.

공통 규칙
  - 종목 선정은 D-1 종가까지의 정보만 사용 (p_* 컬럼)
  - 진입 조건에 쓰는 값은 장중 실시간으로 관측 가능한 것만 사용 (당일 시가, 돌파가)
  - rank(우선순위)는 유니버스 정의에 따름 (RVOL 상위 / 거래대금 상위)
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM

UNIVERSES = {"RVOL급증": "rank_rvol", "거래대금상위": "rank_val"}

def load_cand(universe="RVOL급증", topn=20):
    c = pd.read_parquet(os.path.join(INTERIM, "candidates.parquet"))
    rc = UNIVERSES[universe]
    c = c[c[rc] <= topn].copy()
    c["rk"] = c[rc]
    c["gap"] = c["open"] / c["p_close"] - 1
    c["p_range"] = c["p_high"] - c["p_low"]
    return c

def _sig(df, entry_type, entry_level=np.nan, exit_type="close",
         stop_pct=np.nan, tp_pct=np.nan):
    out = df[["date", "code"]].copy()
    out["rank"] = df["rk"].values
    out["entry_type"] = entry_type
    out["entry_level"] = entry_level if np.isscalar(entry_level) else np.asarray(entry_level)
    out["exit_type"] = exit_type
    out["stop_pct"] = stop_pct
    out["tp_pct"] = tp_pct
    return out.reset_index(drop=True)


def build_all(c):
    """기법명 -> 신호 DataFrame."""
    S = {}
    # ── A. 돌파 계열 ────────────────────────────────────────────────
    for k in (0.3, 0.5, 0.7):
        d = c[c["p_range"].notna()]
        S[f"A1.변동성돌파 K={k}"] = _sig(d, "level", d["open"] + k * d["p_range"])
    d = c[c["p_range"].notna()]
    S["A2.변동성돌파 K=0.5+손절3%"] = _sig(d, "level", d["open"] + 0.5 * d["p_range"], stop_pct=0.03)
    S["A3.변동성돌파 K=0.5+익절5%"] = _sig(d, "level", d["open"] + 0.5 * d["p_range"], stop_pct=0.03, tp_pct=0.05)
    d = c[c["p_high"].notna()]
    S["A4.전일고가 돌파"] = _sig(d, "level", d["p_high"])
    S["A5.전일고가 돌파+손절3%"] = _sig(d, "level", d["p_high"], stop_pct=0.03)
    d = c[(c["p_ma5"] > c["p_ma20"]) & c["p_range"].notna()]
    S["A6.변동성돌파+정배열필터"] = _sig(d, "level", d["open"] + 0.5 * d["p_range"])
    d = c[(c["gap"].between(0, 0.03)) & c["p_high"].notna()]
    S["A7.완만한갭+전일고가돌파"] = _sig(d, "level", d["p_high"])

    # ── B. 갭 계열 ─────────────────────────────────────────────────
    d = c[c["gap"].between(0.02, 0.10)]
    S["B1.갭상승 추격(2~10%)"] = _sig(d, "open")
    S["B2.갭상승 추격+손절3%"] = _sig(d, "open", stop_pct=0.03)
    d = c[c["gap"] <= -0.03]
    S["B3.갭하락 반등(-3%↓)"] = _sig(d, "open")
    d = c[c["gap"] >= 0.05]
    S["B4.갭상승 역추세(5%↑ 매수)"] = _sig(d, "open")

    # ── C. 모멘텀/역추세 계열 ──────────────────────────────────────
    d = c[c["p_ret"] >= 0.15]
    S["C1.전일 급등주 추격(+15%↑)"] = _sig(d, "open")
    d = c[c["p_ret"] >= 0.25]
    S["C2.전일 상한가권 추격(+25%↑)"] = _sig(d, "open")
    d = c[c["p_ret"] <= -0.10]
    S["C3.전일 급락주 반등(-10%↓)"] = _sig(d, "open")

    # ── D. 보유구간 비교 (구조 분해) ───────────────────────────────
    S["D1.시가매수-종가매도(장중)"] = _sig(c, "open")
    S["D2.종가베팅(오버나이트)"] = _sig(c, "close", exit_type="next_open")
    d = c[c["p_ret"] >= 0.15]
    S["D3.급등주 종가베팅"] = _sig(d, "close", exit_type="next_open")
    return S
