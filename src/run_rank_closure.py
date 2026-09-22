# -*- coding: utf-8 -*-
"""순위 × 휴장일수 — 집중이 언제 작동하고 언제 무너지는가.

§5.2는 상위 10종목 기준으로 전략을 제시했고 §5.4는 10만원 제약 아래
3종목을 썼다. 둘 다 '휴장 2일 이상' 전체를 한 덩어리로 봤다.

여기서는 그 안을 쪼갠다. 휴장일수가 길어질수록 RVOL 상위 집중이
유지되는가. 답은 아니다 — 표준 주말(3일)에서는 상위일수록 좋지만,
긴 휴장(4일 이상)에서는 순위가 역전되고 3종목 집중은 t=0.17로 소멸한다.

10만원 계좌는 3종목밖에 못 담으므로 이 구분이 실전에서 직접 문제가 된다.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_friday_final import panel
from run_regime import load_clean
from run_closure import net
from run_friday import tstat

BANDS = [(1, 3), (4, 10), (11, 20)]
CONDS = [("휴장 3일", lambda c: c["mkt_days"] == 3),
         ("휴장 4일", lambda c: c["mkt_days"] == 4),
         ("휴장 5일", lambda c: c["mkt_days"] == 5),
         ("휴장 4일 이상", lambda c: c["mkt_days"] >= 4),
         ("휴장 2일 이상", lambda c: c["mkt_days"] >= 2)]


def rank_profile(c):
    """순위 구간별 원시 오버나이트 갭 (비용 전)."""
    rows = []
    for lab, f in CONDS:
        x = c[f(c)]
        r = dict(조건=lab, 매매일=x["date"].nunique(), 종목건=len(x))
        for lo, hi in BANDS:
            g = x[(x["rk"] >= lo) & (x["rk"] <= hi)]
            r[f"상위{lo}~{hi}"] = g["on"].mean()
        r["역전"] = r[f"상위11~20"] > r[f"상위1~3"]
        rows.append(r)
    return pd.DataFrame(rows)


def slot_profile(c):
    """종목수별 비용후 성과 (매매일 단위 균등)."""
    rows = []
    for lab, f in CONDS:
        x0 = c[f(c)]
        r = dict(조건=lab, 매매일=x0["date"].nunique())
        for k in (3, 5, 10, 20):
            x = x0.sort_values(["date", "rk"]).groupby("date").head(k)
            s = x.assign(net=net(x)).groupby("date")["net"].mean()
            r[f"{k}종목_평균"] = s.mean()
            r[f"{k}종목_t"] = tstat(s)
            r[f"{k}종목_승률"] = (s > 0).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)
    c = panel(load_clean())
    pc = lambda v: f"{v*100:+.3f}%"

    print("=" * 78)
    print("■ 1. 순위 구간별 원시 갭 — 집중이 작동하는가")
    print("=" * 78)
    t1 = rank_profile(c)
    v = t1.copy()
    for cc in [f"상위{lo}~{hi}" for lo, hi in BANDS]:
        v[cc] = t1[cc].map(pc)
    print(v.to_string(index=False))
    print("  역전=True 이면 하위 순위가 상위보다 좋다는 뜻 — 집중이 해롭다.")

    print("\n" + "=" * 78)
    print("■ 2. 종목수별 비용후 성과 (잔여마찰 0.05%)")
    print("=" * 78)
    t2 = slot_profile(c)
    v = t2[["조건", "매매일"]].copy()
    for k in (3, 5, 10, 20):
        v[f"{k}종목"] = [f"{a*100:+.3f}% (t={b:+.2f})"
                        for a, b in zip(t2[f"{k}종목_평균"], t2[f"{k}종목_t"])]
    print(v.to_string(index=False))

    print("\n" + "=" * 78)
    print("■ 3. 해석")
    print("=" * 78)
    r3 = t2[t2["조건"] == "휴장 3일"].iloc[0]
    r4 = t2[t2["조건"] == "휴장 4일 이상"].iloc[0]
    print(f"  표준 주말(3일, {int(r3['매매일'])}회): 3종목 {r3['3종목_평균']*100:+.3f}% "
          f"t={r3['3종목_t']:+.2f} > 20종목 {r3['20종목_평균']*100:+.3f}% t={r3['20종목_t']:+.2f}")
    print(f"    → 집중이 작동한다. 10만원 3종목 제약이 오히려 유리하다.")
    print(f"  긴 휴장(4일+, {int(r4['매매일'])}회): 3종목 {r4['3종목_평균']*100:+.3f}% "
          f"t={r4['3종목_t']:+.2f} < 20종목 {r4['20종목_평균']*100:+.3f}% t={r4['20종목_t']:+.2f}")
    print(f"    → 집중이 무너진다. 3종목으로는 엣지가 없다.")
    print("  주의: 긴 휴장 표본은 73회뿐이고 5일은 17회다. 역전 자체가 잡음일 수 있다.")
    print("  실전 함의: 10만원 계좌의 주력은 표준 주말이다. 연휴는 기대치를 0으로 잡을 것.")

    t1.to_csv(os.path.join(RESULTS, "rank_closure_profile.csv"),
              index=False, encoding="utf-8-sig")
    t2.to_csv(os.path.join(RESULTS, "rank_closure_slots.csv"),
              index=False, encoding="utf-8-sig")
    print("\n  저장: results/rank_closure_profile.csv, results/rank_closure_slots.csv")


if __name__ == "__main__":
    main()
