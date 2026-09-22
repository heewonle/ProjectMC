# -*- coding: utf-8 -*-
"""백테스트 엔진: 초기자금 10만원, 정수 주 단위, 실제 거래비용/슬리피지 반영.

신호 스키마 (전략이 반환하는 DataFrame):
  date, code, rank            : 매매일, 종목, 우선순위(작을수록 먼저)
  entry_type                  : 'open' | 'close' | 'level'  (시가 / 종가 / 돌파 진입)
  entry_level                 : entry_type='level'일 때 돌파 가격
  exit_type                   : 'close' | 'next_open'
  stop_pct, tp_pct            : 손절/익절 (진입가 대비 비율, NaN이면 미사용)
가격 컬럼(당일 OHLC)과 next_open은 엔진이 붙인다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW_D, INTERIM

INIT_CASH = 100_000

# 거래비용
FEE_BUY  = 0.00015          # 위탁수수료 0.015%
FEE_SELL = 0.00015
# 증권거래세+농어촌특별세 (연도별 실제 세율)
TAX = {2015: 0.0030, 2016: 0.0030, 2017: 0.0030, 2018: 0.0030, 2019: 0.0028,
       2020: 0.0025, 2021: 0.0023, 2022: 0.0023, 2023: 0.0020, 2024: 0.0018,
       2025: 0.0015, 2026: 0.0020}
SLIP = 0.0010               # 편도 슬리피지 0.10% (호가 스프레드+체결 불리)


def _tick(p):
    """KRX 호가단위(2023.1 개편 기준) — 손절/돌파가 반올림용."""
    p = np.asarray(p, dtype=float)
    return np.select(
        [p < 2000, p < 5000, p < 20000, p < 50000, p < 200000, p < 500000],
        [1, 5, 10, 50, 100, 500], 1000)


def load_prices():
    d = pd.read_parquet(os.path.join(INTERIM, "daily_clean.parquet"))
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["next_open"]  = g["open"].shift(-1)
    d["next_close"] = g["close"].shift(-1)
    return d


def simulate(signals, prices, init_cash=INIT_CASH, slots=1, slip=SLIP,
             fee_buy=FEE_BUY, fee_sell=FEE_SELL, start=None, end=None, name="strategy"):
    """신호를 받아 일별로 자금을 배분하며 체결을 시뮬레이션한다."""
    px = prices[["code", "date", "open", "high", "low", "close", "next_open"]]
    s = signals.merge(px, on=["code", "date"], how="inner")
    if start: s = s[s["date"] >= pd.Timestamp(start)]
    if end:   s = s[s["date"] <= pd.Timestamp(end)]
    s = s.sort_values(["date", "rank"]).reset_index(drop=True)

    cash = float(init_cash)
    trades, equity = [], []
    all_days = sorted(prices[(prices.date >= (pd.Timestamp(start) if start else prices.date.min())) &
                             (prices.date <= (pd.Timestamp(end) if end else prices.date.max()))]["date"].unique())
    by_day = {d: g for d, g in s.groupby("date")}

    for day in all_days:
        g = by_day.get(day)
        if g is None or cash <= 0:
            equity.append((day, cash)); continue
        budget_per = cash / slots
        used = 0
        day_pnl = 0.0
        for _, r in g.iterrows():
            if used >= slots:
                break
            o, h, l, c = r["open"], r["high"], r["low"], r["close"]
            # --- 진입 ---
            if r["entry_type"] == "open":
                entry = o
            elif r["entry_type"] == "close":             # 종가 진입 (종가베팅)
                entry = c
            else:                                        # level breakout
                lv = r["entry_level"]
                if not (h >= lv):                        # 고가가 돌파선에 닿지 않음 → 미체결
                    continue
                entry = max(lv, o)                       # 갭으로 이미 위면 시가 체결
            if not np.isfinite(entry) or entry <= 0:
                continue
            buy_px = entry * (1 + slip)
            qty = int(budget_per // (buy_px * (1 + fee_buy)))
            if qty < 1:
                continue                                  # 1주도 못 사면 다음 후보로
            # --- 청산 ---
            stop_p = r.get("stop_pct", np.nan)
            tp_p   = r.get("tp_pct", np.nan)
            exit_reason = r["exit_type"]
            if r["exit_type"] == "next_open":
                exit_px_raw = r["next_open"]
                if not np.isfinite(exit_px_raw):
                    continue
            else:
                exit_px_raw = c
                # 장중 손절/익절 (보수적: 둘 다 닿으면 손절 우선)
                # 돌파(level) 진입은 시가 이후 체결 → '시가 갭' 보정 미적용
                is_open_entry = (r["entry_type"] == "open")
                if np.isfinite(stop_p):
                    sl = entry * (1 - stop_p)
                    if l <= sl:
                        exit_px_raw = o if (is_open_entry and o < sl) else sl
                        exit_reason = "stop"
                if exit_reason != "stop" and np.isfinite(tp_p):
                    tp = entry * (1 + tp_p)
                    if h >= tp:
                        exit_px_raw = o if (is_open_entry and o > tp) else tp
                        exit_reason = "tp"
            sell_px = exit_px_raw * (1 - slip)
            yr = pd.Timestamp(day).year
            tax = TAX.get(yr, 0.0018)
            cost_buy  = buy_px * qty * (1 + fee_buy)
            proceeds  = sell_px * qty * (1 - fee_sell - tax)
            pnl = proceeds - cost_buy
            day_pnl += pnl
            used += 1
            trades.append(dict(date=day, code=r["code"], qty=qty, entry=buy_px, exit=sell_px,
                               reason=exit_reason, cost=cost_buy, proceeds=proceeds, pnl=pnl,
                               ret=pnl / cost_buy))
        cash += day_pnl
        equity.append((day, cash))

    eq = pd.DataFrame(equity, columns=["date", "equity"]).set_index("date")
    tr = pd.DataFrame(trades)
    return dict(name=name, equity=eq, trades=tr)


def stats(res, init_cash=INIT_CASH):
    eq, tr = res["equity"], res["trades"]
    if eq.empty:
        return {}
    e = eq["equity"]
    ret_total = e.iloc[-1] / init_cash - 1
    dd = (e / e.cummax() - 1).min()
    dret = e.pct_change().fillna(0)
    ann = (1 + ret_total) ** (252 / max(len(e), 1)) - 1
    sharpe = (dret.mean() / dret.std() * np.sqrt(252)) if dret.std() > 0 else np.nan
    n = len(tr)
    win = (tr["pnl"] > 0).mean() if n else np.nan
    avg = tr["ret"].mean() if n else np.nan
    pf = (tr.loc[tr.pnl > 0, "pnl"].sum() / -tr.loc[tr.pnl < 0, "pnl"].sum()) if n and (tr.pnl < 0).any() else np.nan
    return dict(전략=res["name"], 최종자산=round(e.iloc[-1]), 총수익률=ret_total, 연환산=ann,
                MDD=dd, Sharpe=sharpe, 거래수=n, 승률=win, 평균손익률=avg, ProfitFactor=pf)
