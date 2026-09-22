# -*- coding: utf-8 -*-
"""60분봉 기반 장중(진성 단타) 기법 검증.

바 구성: bar0=09시, bar1=10시 … bar5=14시.
  - ORB : bar0(개장 60분) 레인지 고가를 bar1~bar5 중 처음 돌파하는 시점에 진입
  - 청산 : 일봉 종가(장 마감 동시호가 포함) 또는 손절선
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM
from engine import TAX, FEE_BUY, FEE_SELL, SLIP

def _costed(entry, exit_, year, slip=SLIP):
    tax = pd.Series(year).map(TAX).fillna(0.0018).values
    buy = entry * (1 + slip) * (1 + FEE_BUY)
    sell = exit_ * (1 - slip) * (1 - FEE_SELL - tax)
    return exit_ / entry - 1, sell / buy - 1


def prepare(universe="RVOL급증", topn=20):
    t = pd.read_parquet(os.path.join(INTERIM, "intraday.parquet"))
    c = pd.read_parquet(os.path.join(INTERIM, "candidates.parquet"))
    rc = {"RVOL급증": "rank_rvol", "거래대금상위": "rank_val"}[universe]
    c = c[(c[rc] <= topn) & c["date"].between("2024-01-02", "2026-09-21")]
    key = c[["code", "date", rc, "p_atr14", "p_close", "close", "open", "high", "low"]].rename(
        columns={rc: "rank", "close": "d_close", "open": "d_open",
                 "high": "d_high", "low": "d_low"})
    t = t.merge(key, on=["code", "date"], how="inner")
    # ── 스케일 정합화 ───────────────────────────────────────────────
    # Yahoo 시간봉과 네이버 일봉은 수정주가 기준이 달라 같은 날 가격 수준이
    # 어긋나는 경우가 있다(분할/병합 반영 시점 차이). 당일 시가 비율로 보정하고,
    # 보정 후에도 2% 넘게 어긋나면 그 (종목,날짜)는 분석에서 제외한다.
    b0 = t[t["bar"] == 0].groupby(["code", "date"])["open"].first().rename("h_open0")
    t = t.merge(b0, on=["code", "date"], how="left")
    t["scale"] = t["d_open"] / t["h_open0"]
    ok = t["scale"].between(0.5, 2.0) & t["h_open0"].gt(0)
    t = t[ok].copy()
    for c_ in ("open", "high", "low", "close", "vwap", "or_open", "or_high", "or_low", "or_close"):
        if c_ in t.columns:
            t[c_] = t[c_] * t["scale"]
    # 보정 후 일봉 고가/저가 범위를 벗어나는 날은 데이터 불일치로 간주해 제외
    agg = t.groupby(["code", "date"]).agg(hh=("high", "max"), ll=("low", "min"),
                                          dh=("d_high", "first"), dl=("d_low", "first"))
    bad = agg.index[(agg["hh"] > agg["dh"] * 1.02) | (agg["ll"] < agg["dl"] * 0.98)]
    t = t.set_index(["code", "date"]).drop(index=bad, errors="ignore").reset_index()
    t = t.sort_values(["code", "date", "bar"]).reset_index(drop=True)
    # 누적 VWAP은 해당 봉 자신을 포함하므로 그대로 쓰면 룩어헤드가 된다.
    # 봉 시작 시점에 관측 가능한 값 = 직전 봉까지의 VWAP.
    t["vwap_prev"] = t.groupby(["code", "date"])["vwap"].shift(1)
    return t


def orb(t, stop_mode=None, target_R=None, or_bars=1):
    """개장 레인지 돌파. stop_mode: None | 'range'(레인지 저가) | 'atr'(0.1*ATR)"""
    # 개장 레인지 = bar < or_bars 구간
    ob = t[t["bar"] < or_bars].groupby(["code", "date"]).agg(
        rh=("high", "max"), rl=("low", "min")).reset_index()
    x = t.merge(ob, on=["code", "date"], how="left")
    post = x[x["bar"] >= or_bars].copy()
    post["hit"] = post["high"] >= post["rh"]
    first = post[post["hit"]].groupby(["code", "date"], as_index=False).first()
    if first.empty:
        return first
    first["entry"] = np.maximum(first["rh"], first["open"])
    # 손절선
    if stop_mode == "range":
        first["stop"] = first["rl"]
    elif stop_mode == "atr":
        first["stop"] = first["entry"] - 0.1 * first["p_atr14"]
    else:
        first["stop"] = np.nan
    # 진입 이후 바들의 저가/고가로 손절·목표 판정
    post2 = post.merge(first[["code", "date", "bar", "entry", "stop"]],
                       on=["code", "date"], suffixes=("", "_e"))
    post2 = post2[post2["bar"] >= post2["bar_e"]]
    agg = post2.groupby(["code", "date"]).agg(low_after=("low", "min"),
                                              high_after=("high", "max")).reset_index()
    f = first.merge(agg, on=["code", "date"], how="left")
    exit_px = f["d_close"].astype(float).values                 # 기본: 종가 청산
    ent = f["entry"].values.astype(float)
    if stop_mode:
        st = f["stop"].values.astype(float)
        hit_s = np.isfinite(st) & (f["low_after"].values <= st) & (st < ent)
        exit_px = np.where(hit_s, st, exit_px)
        if target_R:
            R = ent - st
            tgt = ent + target_R * R
            hit_t = (~hit_s) & (f["high_after"].values >= tgt)
            exit_px = np.where(hit_t, tgt, exit_px)
    f["gross_ret"], f["net_ret"] = _costed(ent, exit_px, f["date"].dt.year)
    f["exit_px"] = exit_px
    return f[["code", "date", "rank", "bar", "entry", "exit_px", "gross_ret", "net_ret"]]


def vwap_pullback(t, touch_bar_min=2):
    """오전 VWAP 위 유지 → 이후 VWAP 터치(눌림목) 매수 → 종가 청산."""
    x = t.copy()
    am = x[x["bar"] <= 1].groupby(["code", "date"])["close"].min().rename("am_min")
    vw = x[x["bar"] == 1].set_index(["code", "date"])["vwap"].rename("vwap1")
    x = x.merge(am, on=["code", "date"]).merge(vw, on=["code", "date"])
    x = x[x["am_min"] > x["vwap1"]]                      # 오전 내내 VWAP 위
    post = x[(x["bar"] >= touch_bar_min) & x["vwap_prev"].notna()].copy()
    post["hit"] = post["low"] <= post["vwap_prev"]
    f = post[post["hit"]].groupby(["code", "date"], as_index=False).first()
    if f.empty:
        return f
    f["entry"] = np.minimum(f["vwap_prev"], f["open"])
    f["gross_ret"], f["net_ret"] = _costed(f["entry"].values.astype(float),
                                           f["d_close"].values.astype(float), f["date"].dt.year)
    return f[["code", "date", "rank", "bar", "entry", "gross_ret", "net_ret"]]


def vwap_reversion(t, dev=0.03):
    """VWAP 대비 -dev 이상 이탈 시 매수(역추세) → 종가 청산."""
    x = t[(t["bar"] >= 1) & t["vwap_prev"].notna()].copy()
    x["lim"] = x["vwap_prev"] * (1 - dev)
    x["hit"] = x["low"] <= x["lim"]
    f = x[x["hit"]].groupby(["code", "date"], as_index=False).first()
    if f.empty:
        return f
    f["entry"] = np.minimum(f["lim"], f["open"])
    f["gross_ret"], f["net_ret"] = _costed(f["entry"].values.astype(float),
                                           f["d_close"].values.astype(float), f["date"].dt.year)
    return f[["code", "date", "rank", "bar", "entry", "gross_ret", "net_ret"]]
