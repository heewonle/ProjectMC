# -*- coding: utf-8 -*-
"""금요일 효과의 인과 규명 (2015~2026).

§4.11~4.14에서 금요일 오버나이트 프리미엄이 실재함을 확인했다. 왜 그런가.
경쟁 가설을 하나씩 검정한다.

  H-A 글로벌 스필오버 : 월요일 한국 시가는 금요일 밤 미국장을 반영할 뿐이다.
                        → 검정: 미국 당일 수익률로 회귀. 금요일만 베타·설명력이
                          크거나, 통제 후 금요일 알파가 사라지면 이 가설이 맞다.
  H-B 주말 관심 가설  : 개인이 주말에 종목을 찾아보고 월요일 시초에 산다.
                        → 검정: 외국인 지분율이 낮을수록(개인 비중↑) 프리미엄이 커야 한다.
                          코스닥 > 코스피, 저가주 > 고가주 도 같은 방향이어야 한다.
  H-C 시간 누적       : 장이 닫혀 있는 기간이 길수록 커진다.
                        → 검정: 연휴로 3일/4일/5~6일 주말이 생긴 경우를 비교.
                          단 전 종목에서는 이 스케일링이 성립하지 않았다(§4.11).
  H-D 시장 전체 현상  : 지수 자체가 월요일에 갭상승한다.
                        → 검정: KOSPI·KOSDAQ 지수의 요일별 시가 갭.
  H-E 소멸 추세       : 알려지면서 줄어드는가. 연도별 추세.
"""
import os, sys, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, RAW_D, get
from run_regime import load_clean
from run_friday_final import panel
from run_friday import tstat

DOWS = ["월", "화", "수", "목", "금"]
ROW = re.compile(r'\["?(\d{8})"?,\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*([\d.]+),\s*(\d+)')


def us_market():
    """미국 시장 일별 수익률 — 보유 데이터에서 거래대금 가중으로 산출."""
    us = pd.read_parquet(os.path.join(RAW_D, "us_daily.parquet"))
    us = us[us["date"] >= "2014-12-01"].sort_values(["code", "date"])
    g = us.groupby("code", sort=False)
    us["ret"] = g["close"].pct_change()
    us["val"] = us["close"] * us["volume"]
    us = us[(us["ret"].abs() < 0.5) & (us["val"] > 1e6)]
    w = us.groupby("date").apply(
        lambda x: np.average(x["ret"], weights=x["val"]), include_groups=False)
    w.name = "us_ret"
    return w


def kr_index(sym):
    r = get("https://api.finance.naver.com/siseJson.naver",
            params={"symbol": sym, "requestType": 1, "startTime": "20141201",
                    "endTime": "20260921", "timeframe": "day"})
    rows = ROW.findall(r.text)
    d = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    d["date"] = pd.to_datetime(d["date"], format="%Y%m%d")
    for c in ("open", "high", "low", "close"):
        d[c] = d[c].astype(float)
    return d.set_index("date")


def ols(y, X):
    """상수항 포함 최소제곱 + HC0 표준오차."""
    X = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ b
    XtXi = np.linalg.pinv(X.T @ X)
    V = XtXi @ (X.T @ (X * (r ** 2)[:, None])) @ XtXi
    se = np.sqrt(np.diag(V))
    r2 = 1 - r.var() / y.var() if y.var() > 0 else np.nan
    return b, se, b / se, r2


def main():
    d0 = load_clean()
    c = panel(d0)
    c["frgn"] = c["frgn"].astype(float)
    # 시장 구분 부착 (상장 + 상폐 종목)
    u = pd.read_csv(os.path.join(os.path.dirname(RESULTS), "data", "interim",
                                 "universe.csv"), dtype={"itemCode": str})
    mkt = dict(zip(u["itemCode"], u["market"]))
    dl = pd.read_csv(os.path.join(os.path.dirname(RESULTS), "data", "external",
                                  "delisted_codes.csv"), dtype={"code": str})
    mkt.update({r["code"]: ("KOSPI" if r["market"] == "유가증권" else "KOSDAQ")
                for _, r in dl.iterrows()})
    c["market"] = c["code"].map(mkt)
    pd.set_option("display.width", 230, "display.unicode.east_asian_width", True)
    fm = lambda v: f"{v:+.4f}"

    # ── H-A 글로벌 스필오버 ──────────────────────────────────────────
    print("=" * 78)
    print("■ H-A. 글로벌 스필오버 — 월요일 시가는 금요일 밤 미국장의 반영인가")
    print("=" * 78)
    um = us_market()
    dm = c.groupby(["date", "buy_dow"])["on"].mean().reset_index()
    dm = dm.merge(um.rename("us_ret"), left_on="date", right_index=True, how="inner")
    rows = []
    for k in DOWS:
        x = dm[dm["buy_dow"] == k].dropna(subset=["on", "us_ret"])
        b, se, t, r2 = ols(x["on"].values, x["us_ret"].values)
        rows.append(dict(매수요일=k, n=len(x), 미국베타=b[1], t_베타=t[1],
                         설명력R2=r2, 통제후알파=b[0], t_알파=t[0],
                         단순평균=x["on"].mean()))
    t1 = pd.DataFrame(rows)
    print(t1.to_string(index=False, float_format=fm))
    print("  → 금요일 알파가 통제 후에도 크게 남으면 스필오버 가설은 기각된다.")
    t1.to_csv(os.path.join(RESULTS, "causal_spillover.csv"), index=False, encoding="utf-8-sig")

    # ── H-D 시장 전체인가 ────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ H-D. 지수 자체도 월요일에 갭상승하는가")
    print("=" * 78)
    rows = []
    for sym in ("KOSPI", "KOSDAQ"):
        ix = kr_index(sym)
        ix["p_close"] = ix["close"].shift(1)
        ix["p_date"] = ix.index.to_series().shift(1)
        ix = ix[(ix.index - ix["p_date"]).dt.days <= 5]
        ix["gap"] = ix["open"] / ix["p_close"] - 1
        ix["pdow"] = ix["p_date"].dt.dayofweek.map(dict(enumerate(DOWS)))
        for k in DOWS:
            g = ix[ix["pdow"] == k]["gap"]
            rows.append(dict(지수=sym, 매수요일=k, n=len(g), 평균갭=g.mean(), t값=tstat(g)))
    t2 = pd.DataFrame(rows)
    print(t2.pivot(index="매수요일", columns="지수", values=["평균갭", "t값"])
          .reindex(DOWS).to_string(float_format=fm))
    print("  → 지수에 없고 개별 급등주에만 있으면 '종목 단위 관심' 현상이다.")
    t2.to_csv(os.path.join(RESULTS, "causal_index.csv"), index=False, encoding="utf-8-sig")

    # ── H-B 주말 관심 (개인 비중) ────────────────────────────────────
    print()
    print("=" * 78)
    print("■ H-B. 개인 비중이 높을수록 프리미엄이 큰가")
    print("=" * 78)
    c["frgn_q"] = pd.qcut(c["frgn"], 5, labels=["Q1(외인↓=개인↑)", "Q2", "Q3", "Q4",
                                                "Q5(외인↑)"], duplicates="drop")
    rows = []
    for q, g in c.groupby("frgn_q", observed=True):
        f = g[g["buy_dow"] == "금"]["on"]; o = g[g["buy_dow"] != "금"]["on"]
        rows.append(dict(외인지분=q, 금요일=f.mean(), 그외=o.mean(),
                         차이=f.mean() - o.mean(), 배수=f.mean() / o.mean() if o.mean() else np.nan,
                         금건수=len(f)))
    t3 = pd.DataFrame(rows)
    print(t3.to_string(index=False, float_format=fm))

    print("\n  시장 구분별 (코스닥이 개인 비중 높음)")
    rows = []
    for m, g in c.dropna(subset=["market"]).groupby("market"):
        f = g[g["buy_dow"] == "금"]["on"]; o = g[g["buy_dow"] != "금"]["on"]
        rows.append(dict(시장=m, 금요일=f.mean(), 그외=o.mean(),
                         차이=f.mean() - o.mean(), 금건수=len(f)))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))

    print("\n  주가 수준별 (저가주가 개인 선호)")
    c["px_q"] = pd.cut(c["close"], [0, 2000, 5000, 20000, 50000, 1e9],
                       labels=["~2천", "2~5천", "5천~2만", "2~5만", "5만↑"])
    rows = []
    for q, g in c.groupby("px_q", observed=True):
        f = g[g["buy_dow"] == "금"]["on"]; o = g[g["buy_dow"] != "금"]["on"]
        rows.append(dict(주가대=q, 금요일=f.mean(), 그외=o.mean(),
                         차이=f.mean() - o.mean(), 금건수=len(f)))
    print(pd.DataFrame(rows).to_string(index=False, float_format=fm))
    t3.to_csv(os.path.join(RESULTS, "causal_retail.csv"), index=False, encoding="utf-8-sig")

    # ── H-C 시간 누적 ────────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ H-C. 장이 닫혀 있는 기간이 길수록 커지는가 (금요일 매수 건만)")
    print("=" * 78)
    f = c[c["buy_dow"] == "금"]
    rows = []
    for h, g in f.groupby("hold_days"):
        if len(g) < 30: continue
        rows.append(dict(휴장일수=int(h), 건수=len(g), 평균=g["on"].mean(),
                         중앙=g["on"].median(), 일수당=g["on"].mean() / h))
    t4 = pd.DataFrame(rows)
    print(t4.to_string(index=False, float_format=fm))
    wk1 = c[(c["buy_dow"] != "금") & (c["hold_days"] == 1)]["on"].mean()
    print(f"  비교) 평일 매수 1일 갭 평균: {wk1:+.5f}")

    # ── H-E 소멸 추세 ────────────────────────────────────────────────
    print()
    print("=" * 78)
    print("■ H-E. 효과가 줄고 있는가 — 연도별 프리미엄 추세")
    print("=" * 78)
    rows = []
    for y, g in c.groupby(c["date"].dt.year):
        fr = g[g["buy_dow"] == "금"]["on"]; ot = g[g["buy_dow"] != "금"]["on"]
        rows.append(dict(연도=y, 금요일=fr.mean(), 그외=ot.mean(),
                         프리미엄=fr.mean() - ot.mean()))
    t5 = pd.DataFrame(rows)
    b, se, tt, r2 = ols(t5["프리미엄"].values, (t5["연도"] - 2015).values.astype(float))
    print(t5.to_string(index=False, float_format=fm))
    print(f"\n  추세 회귀: 기울기 {b[1]:+.6f}/년 (t={tt[1]:+.2f}), 절편 {b[0]:+.5f}")
    print("  → 기울기가 유의한 음수면 소멸 중, 아니면 아직 유지되는 중이다.")
    t5.to_csv(os.path.join(RESULTS, "causal_trend.csv"), index=False, encoding="utf-8-sig")
    return c


if __name__ == "__main__":
    main()
