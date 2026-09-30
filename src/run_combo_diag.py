# -*- coding: utf-8 -*-
"""조합 설계 전 진단 — 지금까지 검정한 신호들은 '어디서' 지는가.

세 가지를 잰다 (5분봉 59일 전 종목, 비용 전 수익률, 진입 = 신호 다음 봉 시가).
  1) 보유기간 프로파일: 5·15·30·60·120분 뒤 / 당일 종가(15:30 단일가) / 다음날 시가.
     신호의 정보가 몇 분짜리인지, 청산을 어디에 둬야 하는지를 정한다.
  2) 손절 피해: 1% 손절에 걸린 거래가 그냥 들고 있었으면 종가에 얼마였나.
  3) 시간대: 무작위 진입의 진입 시각별 종가·다음날 시가까지 수익.
모든 값은 **같은 시각대 무작위 진입 대비 초과분**도 함께 낸다(시장 전체 움직임 제거).
출력: results/combo_diag_profile.csv, combo_diag_stop.csv, combo_diag_tod.csv
"""
import os, sys, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM, RESULTS, RAW_H
from run_youtube import (daily_long, universe_all, base_panel, aggregate, pick, FIVE,
                         y1_dante, y2_hero, y3_yang, y4_breakout, y5_onecandle)

HORIZ = [5, 15, 30, 60, 120]


def add_more(b):
    """역추세·추세 신호용 지표(당일 기준)."""
    g = [b["code"], b["date"]]
    tp = (b["high"] + b["low"] + b["close"]) / 3
    cv = b.groupby(g)["volume"].cumsum().replace(0, np.nan)
    b["vwap"] = ((tp * b["volume"]).groupby(g).cumsum() / cv).fillna(b["close"])
    b["vwap_p"] = b.groupby(g)["vwap"].shift(1)
    d = b.groupby(g)["close"].diff()
    ew = lambda x: x.groupby(g).transform(lambda s: s.ewm(alpha=1 / 14, adjust=False).mean())
    up, dn = ew(d.clip(lower=0)), ew((-d).clip(lower=0))
    b["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    b.loc[b["k"] < 14, "rsi"] = np.nan
    b["rsi_p"] = b.groupby(g)["rsi"].shift(1)
    b["rsi_min5"] = b.groupby(g)["rsi"].transform(lambda s: s.rolling(5, min_periods=1).min())
    mu = b.groupby("code")["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    sd = b.groupby("code")["close"].transform(lambda s: s.rolling(20, min_periods=20).std())
    b["bb_lo"] = mu - 2 * sd
    b["bb_lo_p"] = b.groupby("code")["bb_lo"].shift(1)
    b["gap"] = b["o0"] / b["p_close"] - 1
    b["day_ret"] = b["close"] / b["o0"] - 1
    b["bull3"] = b["bull"].groupby(g).transform(lambda s: s.rolling(3, min_periods=3).sum()) == 3
    return b


def signals(b, base, R):
    S = {}
    S["R1 VWAP 이격 역추세"] = pick(b, (b["hm"] >= 930) & (b["close"] <= b["vwap"] * 0.97) &
                                  (b["close_p"] > b["vwap_p"] * 0.97), cap=3, cool=3)
    S["R2 RSI 과매도 반등"] = pick(b, (b["rsi"] >= 30) & (b["rsi_p"] < 30) & (b["rsi_min5"] <= 25), cap=3, cool=3)
    S["R3 볼린저 하단 복귀"] = pick(b, (b["close_p"] < b["bb_lo_p"]) & (b["close"] > b["bb_lo"]), cap=3, cool=3)
    S["R4 갭하락 반등"] = pick(b, (b["k"] == 0) & (b["gap"] <= -0.03) & b["bull"], cap=1)
    S["M1 3연속 양봉 추격"] = pick(b, (b["hm"] >= 915) & b["bull3"] &
                                (b["close"] / b["close_p"] - 1 >= 0.002 * R), cap=5, cool=2)
    S["M2 당일 신고가 돌파"] = pick(b, (b["hm"] >= 930) & (b["close"] > b["hod_prev"]) & (b["day_ret"] >= 0.03),
                                 cap=3, cool=3)
    S["Y1 주식단테"] = y1_dante(b)[0]
    S["Y2 차트영웅"] = y2_hero(b, base)[0]
    S["Y3 양매매윤"] = y3_yang(b, R)[0]
    S["Y4 1분봉 돌파"] = y4_breakout(b, R)[0]
    S["Y5a 슈퍼트레이더"] = y5_onecandle(b)[0][0]
    S["00 무작위"] = pick(b, (b["hm"] % 100 == 0) | (b["hm"] % 100 == 30), cap=13)
    return S


def profile(b, sig, R, dclose):
    """진입 = 신호 다음 봉 시가. 같은 종목일 안의 k분 뒤 종가, 당일 KRX 종가, 다음날 시가."""
    code, date, k = b["code"].to_numpy(), b["date"].to_numpy(), b["k"].to_numpy()
    same_next = np.r_[(code[1:] == code[:-1]) & (date[1:] == date[:-1]), False]
    e = sig[same_next[sig]] + 1
    O, C = b["open"].to_numpy(), b["close"].to_numpy()
    n_in_day = b.groupby(["code", "date"])["k"].transform("max").to_numpy()
    out = pd.DataFrame({"e": e, "date": date[e], "hm": b["hm"].to_numpy()[e], "ent": O[e]})
    for h in HORIZ:
        j = e + h // R - 1
        ok = (k[e] + h // R - 1) <= n_in_day[e]
        out[f"r{h}"] = np.where(ok, C[np.minimum(j, len(C) - 1)] / O[e] - 1, np.nan)
    key = pd.MultiIndex.from_arrays([code[e], date[e]])
    dc = dclose.reindex(key)
    out["r_close"] = dc["close"].to_numpy() / O[e] - 1
    out["r_next"] = dc["next_open"].to_numpy() / O[e] - 1
    out["r_night"] = dc["next_open"].to_numpy() / dc["close"].to_numpy() - 1
    out["tick"] = b["tick"].to_numpy()[e] / O[e]
    return out


def day_t(x, dates):
    s = pd.Series(x).groupby(dates).mean().dropna()
    return s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 2 else np.nan


def main():
    d = daily_long()
    b0 = pd.read_parquet(os.path.join(RAW_H, FIVE), columns=["dt"])
    days = sorted(x for x in b0["dt"].dt.tz_localize(None).dt.normalize().unique()
                  if x < pd.Timestamp("2026-09-30"))
    uni = universe_all(d, days)
    base, R = base_panel("5m", uni)
    b = add_more(aggregate(base, R, R))
    dclose = d.assign(next_open=d.groupby("code")["open"].shift(-1)).set_index(["code", "date"])[["close", "next_open"]]
    S = signals(b, base, R)
    P = {n: profile(b, i, R, dclose) for n, i in S.items()}
    # 같은 시각대 무작위와 비교: 무작위의 (날짜, 시각) 평균을 빼서 초과분을 만든다
    rnd = P["00 무작위"]
    cols = [f"r{h}" for h in HORIZ] + ["r_close", "r_next", "r_night"]
    rbase = rnd.groupby(["date", (rnd["hm"] // 100)])[cols].mean()
    rows = []
    for n, p in P.items():
        ref = rbase.reindex(pd.MultiIndex.from_arrays([p["date"], p["hm"] // 100])).to_numpy()
        row = {"signal": n, "n": len(p), "days": p["date"].nunique(), "tick": p["tick"].mean()}
        for j, c in enumerate(cols):
            row[c] = p[c].mean()
            row[c + "_ex"] = np.nanmean(p[c].to_numpy() - ref[:, j])
            row[c + "_t"] = day_t(p[c].to_numpy() - ref[:, j], p["date"].to_numpy())
        rows.append(row)
    prof = pd.DataFrame(rows)
    prof.to_csv(os.path.join(RESULTS, "combo_diag_profile.csv"), index=False, encoding="utf-8-sig")
    # 손절 피해: 진입 후 장중 -1% 스톱에 걸린 거래의 당일 종가 수익
    L = b["low"].to_numpy()
    code, date = b["code"].to_numpy(), b["date"].to_numpy()
    last = b.groupby(["code", "date"]).cumcount(ascending=False).to_numpy()
    st = []
    for n, p in P.items():
        e = p["e"].to_numpy()
        W = 72
        J = e[:, None] + np.arange(W)[None, :]
        valid = np.arange(W)[None, :] <= last[e][:, None]
        Jc = np.minimum(J, len(L) - 1)
        hit = (valid & (L[Jc] <= (p["ent"].to_numpy() * 0.99)[:, None])).any(1)
        rc = p["r_close"].to_numpy()
        st.append({"signal": n, "stop_rate": hit.mean(), "close_ret_if_stopped": np.nanmean(rc[hit]),
                   "share_stopped_but_up_at_close": np.nanmean(rc[hit] > 0),
                   "close_ret_not_stopped": np.nanmean(rc[~hit])})
    pd.DataFrame(st).to_csv(os.path.join(RESULTS, "combo_diag_stop.csv"), index=False, encoding="utf-8-sig")
    # 시간대
    tod = rnd.assign(h=rnd["hm"] // 100).groupby("h").agg(
        n=("r_close", "size"), r60=("r60", "mean"), r_close=("r_close", "mean"), r_next=("r_next", "mean"))
    tod.to_csv(os.path.join(RESULTS, "combo_diag_tod.csv"), encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(prof[["signal", "n"] + [c + "_ex" for c in cols]].round(4).to_string())
    print(prof[["signal"] + [c + "_t" for c in cols]].round(1).to_string())
    print(pd.DataFrame(st).round(4).to_string())
    print(tod.round(4).to_string())


if __name__ == "__main__":
    main()
