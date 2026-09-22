# -*- coding: utf-8 -*-
"""봉 해상도 민감도 실험 — ORB 결과가 5분/15분/30분/60분에서 뒤집히는가.

REPORT.md §4.5에서 'ORB 논문 재현 = 미검증'으로 분류한 이유가
"60분봉으로는 5분 개장레인지를 정의할 수 없다"였다. 이 실험은 그 가정을 직접 검정한다.

제약: Yahoo는 60분 미만 봉을 최근 60일까지만 준다 → 2026-06-26~2026-09-21 한정(약 60거래일).
      따라서 결론은 '이 구간에서 해상도가 부호를 바꾸는가'에 한정된다.

두 가지를 분리해서 본다.
  (A) 개장레인지 길이 = 봉 길이   : 5분 ORB / 15분 ORB / 30분 ORB / 60분 ORB  (논문 정의)
  (B) 개장레인지 길이 30분 고정   : 탐지 해상도만 5분/15분/30분으로 변경
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RAW_H, INTERIM, RESULTS
from engine import TAX, FEE_BUY, FEE_SELL, SLIP

WIN = ("2026-06-26", "2026-09-21")
MINUTES = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}


def load_bars(interval):
    f = "hourly.parquet" if interval == "1h" else f"bars_{interval}.parquet"
    h = pd.read_parquet(os.path.join(RAW_H, f))
    h["dt"] = pd.to_datetime(h["dt"], utc=True).dt.tz_convert("Asia/Seoul")
    h["date"] = h["dt"].dt.normalize().dt.tz_localize(None)
    h = h[h["date"].between(*WIN)]
    h["mins"] = h["dt"].dt.hour * 60 + h["dt"].dt.minute - 9 * 60   # 09:00 기준 경과분
    h = h[(h["mins"] >= 0) & (h["mins"] < 390)]
    return h.sort_values(["code", "date", "mins"]).reset_index(drop=True)


def align(h, universe="RVOL급증", topn=20):
    """후보 결합 + 일봉 대비 가격 스케일 정합화 (Yahoo/네이버 수정주가 기준 차이 보정)."""
    c = pd.read_parquet(os.path.join(INTERIM, "candidates.parquet"))
    rc = {"RVOL급증": "rank_rvol", "거래대금상위": "rank_val"}[universe]
    c = c[(c[rc] <= topn) & c["date"].between(*WIN)]
    key = c[["code", "date", rc, "p_atr14", "open", "high", "low", "close"]].rename(
        columns={rc: "rank", "open": "d_open", "high": "d_high",
                 "low": "d_low", "close": "d_close"})
    t = h.merge(key, on=["code", "date"], how="inner")
    if t.empty:
        return t
    b0 = t.groupby(["code", "date"])["open"].first().rename("h_open0")
    t = t.merge(b0, on=["code", "date"], how="left")
    t = t[t["h_open0"] > 0].copy()
    t["scale"] = t["d_open"] / t["h_open0"]
    t = t[t["scale"].between(0.5, 2.0)]
    for col in ("open", "high", "low", "close"):
        t[col] = t[col] * t["scale"]
    agg = t.groupby(["code", "date"]).agg(hh=("high", "max"), ll=("low", "min"),
                                          dh=("d_high", "first"), dl=("d_low", "first"))
    bad = agg.index[(agg["hh"] > agg["dh"] * 1.02) | (agg["ll"] < agg["dl"] * 0.98)]
    t = t.set_index(["code", "date"]).drop(index=bad, errors="ignore").reset_index()
    return t.sort_values(["code", "date", "mins"]).reset_index(drop=True)


def orb(t, or_minutes, stop_mode=None, target_R=None):
    """개장 or_minutes 레인지 돌파 → 일봉 종가 청산 (손절 옵션)."""
    if t.empty:
        return t
    ob = t[t["mins"] < or_minutes].groupby(["code", "date"]).agg(
        rh=("high", "max"), rl=("low", "min")).reset_index()
    x = t.merge(ob, on=["code", "date"], how="inner")
    post = x[x["mins"] >= or_minutes].copy()
    hit = post[post["high"] >= post["rh"]]
    if hit.empty:
        return hit
    f = hit.groupby(["code", "date"], as_index=False).first()
    f["entry"] = np.maximum(f["rh"], f["open"])
    if stop_mode == "range":
        f["stop"] = f["rl"]
    elif stop_mode == "atr":
        f["stop"] = f["entry"] - 0.1 * f["p_atr14"]
    else:
        f["stop"] = np.nan
    # 진입 이후 구간의 저가/고가
    p2 = post.merge(f[["code", "date", "mins"]], on=["code", "date"], suffixes=("", "_e"))
    p2 = p2[p2["mins"] >= p2["mins_e"]]
    agg = p2.groupby(["code", "date"]).agg(lo=("low", "min"), hi=("high", "max")).reset_index()
    f = f.merge(agg, on=["code", "date"], how="left")

    ent = f["entry"].values.astype(float)
    ex = f["d_close"].values.astype(float)
    if stop_mode:
        st = f["stop"].values.astype(float)
        hit_s = np.isfinite(st) & (f["lo"].values <= st) & (st < ent)
        ex = np.where(hit_s, st, ex)
        if target_R:
            R = ent - st
            tgt = ent + target_R * R
            ex = np.where((~hit_s) & (f["hi"].values >= tgt), tgt, ex)
    tax = f["date"].dt.year.map(TAX).fillna(0.0018).values
    buy = ent * (1 + SLIP) * (1 + FEE_BUY)
    sell = ex * (1 - SLIP) * (1 - FEE_SELL - tax)
    f["gross_ret"] = ex / ent - 1
    f["net_ret"] = sell / buy - 1
    return f[["code", "date", "rank", "mins", "entry", "gross_ret", "net_ret"]]


def summarize(f, label, n_days):
    if f is None or len(f) == 0:
        return dict(구분=label, 체결수=0)
    g = f.sort_values(["date", "rank"]).groupby("date").head(10)
    d = g.groupby("date")["net_ret"].mean()
    dg = g.groupby("date")["gross_ret"].mean()
    t = d.mean() / d.std() * np.sqrt(len(d)) if d.std() > 0 else np.nan
    return dict(구분=label, 체결수=len(f), 일평균체결=round(len(f) / max(n_days, 1), 1),
                비용前=dg.mean(), 비용後=d.mean(), t값=t,
                누적_비용後=(1 + d).prod() - 1)


def main(universe="RVOL급증"):
    rows = []
    cache = {}
    for iv in ("5m", "15m", "30m", "1h"):
        try:
            t = align(load_bars(iv), universe)
        except FileNotFoundError:
            print(f"  {iv}: 파일 없음 — 건너뜀"); continue
        cache[iv] = t
        nd = t["date"].nunique()
        # (A) 레인지 길이 = 봉 길이 (논문 정의)
        rows.append({**summarize(orb(t, MINUTES[iv]), f"(A) {iv} ORB (레인지 {MINUTES[iv]}분)", nd),
                     "실험": "A. 레인지=봉길이", "해상도": iv})
        rows.append({**summarize(orb(t, MINUTES[iv], stop_mode="atr", target_R=10),
                                 f"(A) {iv} ORB +ATR손절+10R", nd),
                     "실험": "A. 레인지=봉길이(논문식 손절)", "해상도": iv})
        # (B) 레인지 30분 고정, 탐지 해상도만 변경
        if MINUTES[iv] <= 30:
            rows.append({**summarize(orb(t, 30), f"(B) 레인지 30분 / 탐지 {iv}", nd),
                         "실험": "B. 레인지30분 고정", "해상도": iv})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, f"multires_{universe}.csv"), index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)
    print(f"\n■ 봉 해상도 민감도 — {universe} (2026-06-26 ~ 2026-09-21, 약 60거래일)")
    show = df[["실험", "해상도", "체결수", "일평균체결", "비용前", "비용後", "t값", "누적_비용後"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    return df


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "RVOL급증")
