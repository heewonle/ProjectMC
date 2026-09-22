# -*- coding: utf-8 -*-
"""비율(무한분할) 기반 백테스트 — '기법 자체의 엣지'를 자본제약과 분리해 측정.

정수 주 제약·현금 잔여를 없애고, 매일 상위 N종목에 동일비중 투자했다고 가정한다.
총비용은 gross/net 두 가지로 산출해 '비용이 얼마나 먹는지'를 분해한다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import TAX, FEE_BUY, FEE_SELL, SLIP


def trade_returns(signals, prices, slip=SLIP, fee=True):
    """신호별 1회 매매 수익률(비용 반영/미반영)을 계산."""
    px = prices[["code", "date", "open", "high", "low", "close", "next_open"]]
    s = signals.merge(px, on=["code", "date"], how="inner").copy()
    o, h, l, c = s["open"].values, s["high"].values, s["low"].values, s["close"].values

    et = s["entry_type"].values
    lv = s["entry_level"].values.astype(float)
    entry = np.where(et == "open", o, np.where(et == "close", c, np.maximum(lv, o)))
    # 돌파 주문(stop-buy)은 고가가 돌파선에 닿으면 체결. 갭으로 이미 위면 시가 체결.
    filled = np.where(et == "level", h >= lv, True)

    ex = np.where(s["exit_type"].values == "next_open", s["next_open"].values, c).astype(float)
    # 장중 손절/익절 (보수적: 손절 우선)
    sp, tp = s["stop_pct"].values.astype(float), s["tp_pct"].values.astype(float)
    has_s, has_t = np.isfinite(sp), np.isfinite(tp)
    # 돌파(level) 진입은 시가 이후에 체결되므로 '시가 갭' 보정을 적용하지 않는다.
    is_open_entry = (et == "open")
    sl_lv = entry * (1 - sp)
    hit_s = has_s & (l <= sl_lv)
    ex = np.where(hit_s, np.where(is_open_entry & (o < sl_lv), o, sl_lv), ex)
    tp_lv = entry * (1 + tp)
    hit_t = has_t & (~hit_s) & (h >= tp_lv)
    ex = np.where(hit_t, np.where(is_open_entry & (o > tp_lv), o, tp_lv), ex)

    s["filled"] = filled & np.isfinite(entry) & np.isfinite(ex) & (entry > 0)
    s["gross_ret"] = ex / entry - 1
    yr = s["date"].dt.year.map(TAX).fillna(0.0018).values
    buy = entry * (1 + slip) * (1 + (FEE_BUY if fee else 0))
    sell = ex * (1 - slip) * (1 - ((FEE_SELL + yr) if fee else 0))
    s["net_ret"] = sell / buy - 1
    return s[s["filled"]].copy()


def portfolio(tr, topn=20, col="net_ret", start=None, end=None, init=100_000):
    """매일 상위 topn 종목 동일비중 → 일별 포트폴리오 수익률로 복리."""
    t = tr.sort_values(["date", "rank"])
    if start: t = t[t["date"] >= pd.Timestamp(start)]
    if end:   t = t[t["date"] <= pd.Timestamp(end)]
    t = t.groupby("date").head(topn)
    daily = t.groupby("date")[col].mean()
    n = t.groupby("date").size()
    eq = init * (1 + daily).cumprod()
    return eq, daily, n


def summarize(eq, daily, n, name, init=100_000):
    if len(eq) == 0:
        return {}
    total = eq.iloc[-1] / init - 1
    ann = (1 + total) ** (252 / len(eq)) - 1
    mdd = (eq / eq.cummax() - 1).min()
    sh = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else np.nan
    return dict(전략=name, 최종자산=round(eq.iloc[-1]), 총수익률=total, 연환산=ann, MDD=mdd,
                Sharpe=sh, 매매일수=len(eq), 일평균종목수=round(n.mean(), 1),
                일평균수익률=daily.mean())
