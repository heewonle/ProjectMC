# -*- coding: utf-8 -*-
"""금요일 효과 규명 (2015~2026).

§4.10에서 금요일 종가→월요일 시가 오버나이트가 +0.69%로 다른 요일(+0.22~0.34%)의
2~3배로 나왔다(t=19.2). 이것이 무엇인지 판별한다.

경쟁 가설
  H1 경과시간  : 오버나이트 수익은 경과한 달력일수에 비례한다.
                 금~월은 3일이므로 1일짜리의 약 3배가 되는 것이 당연하다.
                 → 반증: 공휴일로 생긴 '금요일이 아닌 3일 갭'도 똑같이 커야 한다.
  H2 요일고유  : 금요일이라는 날짜 자체에 무언가 있다(주말 리스크 프리미엄 등).
                 → 반증: 경과일수를 통제해도 금요일 더미가 유의해야 한다.
  H3 상쇄      : 프리미엄이 실재해도 월요일 장중에 되돌려져 순효과가 0이다.
                 → 검정: 금요일 종가 → 월요일 종가 전체 수익률.

판별 결과는 §4.11에 기록한다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VAL, MIN_VALMA
from frictions import limit_up

DOW = {0: "월", 1: "화", 2: "수", 3: "목", 4: "금"}


def tstat(s):
    return s.mean() / s.std() * np.sqrt(len(s)) if len(s) > 1 and s.std() > 0 else np.nan


def daily_panel(d):
    """전 종목 패널: 오버나이트·장중 수익률 + 경과일수 + 요일."""
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["p_close"] = g["close"].shift(1)
    d["p_date"] = g["date"].shift(1)
    d["gap_days"] = (d["date"] - d["p_date"]).dt.days
    d = d[d["gap_days"].between(1, 10)]
    d["on"] = d["open"] / d["p_close"] - 1          # 직전 종가 → 당일 시가
    d["it"] = d["close"] / d["open"] - 1            # 당일 시가 → 당일 종가
    d["cc"] = d["close"] / d["p_close"] - 1
    d = d[d["on"].abs() < 0.35]
    d["prev_dow"] = d["p_date"].dt.dayofweek.map(DOW)   # 매수 시점(직전 거래일) 요일
    d["dow"] = d["date"].dt.dayofweek.map(DOW)
    return d


def rvol_panel(d, topn=20):
    """RVOL 급증 상위 유니버스(§4.10과 동일 정의)로 좁힌 패널."""
    d = d.sort_values(["code", "date"]).reset_index(drop=True)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["rvol"] = d["val"] / d["val_ma"]
    d["days_span"] = g["date"].transform(lambda s: (s - s.shift(RVOL_WIN)).dt.days)
    d["p_close_sel"] = g["close"].shift(1)
    d["n_open"] = g["open"].shift(-1)
    d["n_date"] = g["date"].shift(-1)
    d["n_close"] = g["close"].shift(-1)
    ok = (d["close"] >= MIN_PRICE) & (d["val"] >= MIN_VAL) & (d["val_ma"] >= MIN_VALMA) & \
         d["rvol"].notna() & (d["days_span"] <= 34) & d["n_open"].notna()
    c = d[ok].copy()
    c["rk"] = c.groupby("date")["rvol"].rank(ascending=False, method="first")
    c = c[c["rk"] <= topn].copy()
    # 매수일(D) 기준으로 요일·경과일수를 매긴다 — D 종가 매수 → D+1 시가 매도
    c["hold_days"] = (c["n_date"] - c["date"]).dt.days
    c = c[c["hold_days"].between(1, 10)]
    c["on"] = c["n_open"] / c["close"] - 1
    c["next_it"] = c["n_close"] / c["n_open"] - 1
    c["cc"] = c["n_close"] / c["close"] - 1
    c = c[c["on"].abs() < 0.35]
    c["buy_dow"] = c["date"].dt.dayofweek.map(DOW)
    c["limit_up_close"] = limit_up(c["p_close_sel"].values, c["close"].values,
                                   c["date"].values, "KOSPI")
    return c


def by(x, keys, col="on"):
    g = x.groupby(keys)
    r = pd.DataFrame({"건수": g[col].size(), "평균": g[col].mean(), "중앙": g[col].median()})
    # 일별 평균 후 t검정 (같은 날 종목 간 상관을 감안)
    ts = []
    for k, sub in x.groupby(keys):
        dm = sub.groupby("date")[col].mean()
        ts.append(tstat(dm))
    r["t값"] = ts
    return r


def main():
    d0 = load_clean()
    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)
    fmt = lambda v: f"{v:+.4f}"
    out = {}

    # ── 전 종목 대조군 ────────────────────────────────────────────────
    p = daily_panel(d0.copy())
    print("=" * 76)
    print("■ F1. 전 종목 — 매수 시점(직전 거래일) 요일별 오버나이트")
    print("=" * 76)
    t = by(p, "prev_dow").reindex(["월", "화", "수", "목", "금"])
    t["평균경과일"] = p.groupby("prev_dow")["gap_days"].mean().reindex(t.index)
    print(t.to_string(float_format=fmt))
    out["전종목_요일"] = t

    print()
    print("=" * 76)
    print("■ F2. 경과 달력일수별 (요일 무시) — H1 경과시간 가설")
    print("=" * 76)
    t = by(p, "gap_days")
    t["일수당"] = t["평균"] / t.index
    print(t.to_string(float_format=fmt))
    out["전종목_경과일"] = t

    print()
    print("=" * 76)
    print("■ F3. 결정적 검정 — '3일 갭'을 금요일발과 그 외로 나눈다")
    print("=" * 76)
    g3 = p[p["gap_days"] == 3].copy()
    g3["구분"] = np.where(g3["prev_dow"] == "금", "금요일발 3일갭(정상 주말)",
                          "그 외 3일갭(공휴일 등)")
    t = by(g3, "구분")
    print(t.to_string(float_format=fmt))
    print("  → 두 값이 비슷하면 H1(경과시간), 금요일만 크면 H2(요일고유).")
    out["3일갭_분해"] = t

    print()
    print("=" * 76)
    print("■ F4. 경과일수 통제 후 요일 효과 — 1일 갭만 놓고 비교")
    print("=" * 76)
    g1 = p[p["gap_days"] == 1]
    t = by(g1, "prev_dow").reindex(["월", "화", "수", "목"])
    print(t.to_string(float_format=fmt))
    print("  (1일 갭에는 금요일발이 존재하지 않는다 — 금요일 다음 거래일은 최소 3일 뒤)")
    out["1일갭_요일"] = t

    # ── RVOL 유니버스 (§4.10과 동일) ─────────────────────────────────
    c = rvol_panel(d0.copy())
    cf = c[~c["limit_up_close"]]
    print()
    print("=" * 76)
    print("■ F5. RVOL 급증 상위20 (체결 가능분) — 매수 요일별")
    print("=" * 76)
    t = by(cf, "buy_dow").reindex(["월", "화", "수", "목", "금"])
    t["평균보유일"] = cf.groupby("buy_dow")["hold_days"].mean().reindex(t.index)
    t["일수당"] = t["평균"] / t["평균보유일"]
    print(t.to_string(float_format=fmt))
    out["RVOL_요일"] = t

    print()
    print("=" * 76)
    print("■ F6. H3 상쇄 검정 — 다음 거래일 장중에 되돌리는가")
    print("=" * 76)
    rows = []
    for k in ["월", "화", "수", "목", "금"]:
        s = cf[cf["buy_dow"] == k]
        rows.append(dict(매수요일=k, 건수=len(s),
                         오버나이트=s["on"].mean(), t_on=tstat(s.groupby("date")["on"].mean()),
                         다음날장중=s["next_it"].mean(),
                         t_it=tstat(s.groupby("date")["next_it"].mean()),
                         합계=s["cc"].mean(), t_cc=tstat(s.groupby("date")["cc"].mean())))
    t = pd.DataFrame(rows).set_index("매수요일")
    print(t.to_string(float_format=fmt))
    out["상쇄검정"] = t

    print()
    print("=" * 76)
    print("■ F7. 연도별 안정성 — 금요일 프리미엄이 매년 나타나는가")
    print("=" * 76)
    rows = []
    for y, x in cf.groupby(cf["date"].dt.year):
        fri = x[x["buy_dow"] == "금"]; oth = x[x["buy_dow"] != "금"]
        rows.append(dict(연도=y, 금요일=fri["on"].mean(), 그외=oth["on"].mean(),
                         차이=fri["on"].mean() - oth["on"].mean(),
                         t_금=tstat(fri.groupby("date")["on"].mean()), 건수=len(fri)))
    t = pd.DataFrame(rows).set_index("연도")
    print(t.to_string(float_format=fmt))
    print(f"  금요일 > 그외 인 해: {(t['차이']>0).sum()}/{len(t)}개년")
    out["연도별"] = t

    for k, v in out.items():
        v.to_csv(os.path.join(RESULTS, f"friday_{k}.csv"), encoding="utf-8-sig")
    return out


if __name__ == "__main__":
    main()
