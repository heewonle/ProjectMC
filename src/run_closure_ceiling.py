# -*- coding: utf-8 -*-
"""휴장 프리미엄 선별의 천장 — 관심도 지표를 더 모을 가치가 있는가.

물음
  §9-1 은 '지속적 관심' 가설이 살아 있다고 적었고, 그래서 검색량(네이버
  DataLab)이나 유튜브 관심도를 붙이자는 이야기가 나온다. **모으기 전에
  개선 여지의 크기를 먼저 재야 한다.**

  §4.7 에서 같은 방법을 썼고 그 계산이 맞았다 — 문턱 rho 0.08 을 미리
  계산해 뒀더니 공시(+0.0008)도 뉴스(+0.0044)도 못 넘었다. 수집 전에
  문턱을 못 박는 것이 이 프로젝트가 배운 방식이다.

지금 구조
  매매일마다 유동성 조건을 만족하는 후보 중 RVOL 상위 N 을 산다.
  후보는 하루 수백 종목이고 그중 10종목을 고른다. **고르는 방식이
  나아지면 얼마나 좋아지는가**가 이 절의 물음이다.

재는 것
  1. 현재(RVOL) / 무작위 / 완전예지 — 선별의 상한과 하한
  2. 부분예지 rho — 결과와 상관 rho 인 신호를 RVOL 에 **더했을 때** 개선폭
  3. 손익분기가 아니라 **의미 있는 개선**의 문턱
     (휴장 프리미엄은 이미 양수다. 여기서는 '비용을 넘느냐'가 아니라
      '얼마나 더 버느냐'가 물음이다)
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_friday import tstat
from run_combine import panel as cpanel, net as cnet

SEED = 20260928
SLOTS = 10


def zday(s, dates):
    g = s.groupby(dates)
    return ((s - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)


def base_panel():
    c = cpanel()
    x = c[c["mkt_days"] >= 2].copy()
    x["net"] = cnet(x)
    x["rk_rvol"] = x.groupby("date")["rvol"].rank(ascending=False, method="first")
    x["n_cand"] = x.groupby("date")["rvol"].transform("size")
    return x


def pick_stats(x, score, n=SLOTS, asc=False):
    y = x.sort_values(["date", score], ascending=[True, asc]).groupby("date").head(n)
    s = y.groupby("date")["net"].mean()
    yrs = (s.index.max() - s.index.min()).days / 365.25
    eq = (1 + s).cumprod()
    return dict(회당=s.mean(), t값=tstat(s), 승률=(s > 0).mean(),
                연환산=eq.iloc[-1] ** (1 / yrs) - 1,
                MDD=(eq / eq.cummax() - 1).min(), 매매=len(s))


def show(t):
    v = t.copy()
    for c in ("회당",):
        v[c] = t[c].map(lambda z: f"{z*100:+.4f}%")
    for c in ("승률", "연환산", "MDD"):
        v[c] = t[c].map(lambda z: f"{z*100:.1f}%")
    v["t값"] = t["t값"].map(lambda z: f"{z:+.2f}")
    print(v.to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)
    rng = np.random.default_rng(SEED)
    x = base_panel()
    nd = x["date"].nunique()
    print("=" * 96)
    print("■ 휴장 프리미엄 선별의 천장")
    print("=" * 96)
    print(f"  매매일 {nd}회 / 후보 {len(x):,}건 / 일평균 후보 {len(x)/nd:.0f}종목")
    print(f"  현재 규칙: RVOL 상위 {SLOTS}종목 균등")

    zn = zday(pd.Series(x["net"].values, index=x.index), x["date"])
    x = x.assign(_z=zn.values)
    x["_rank_rvol_z"] = -zday(pd.Series(x["rk_rvol"].values, index=x.index), x["date"])

    rows = []
    rows.append(dict(선별="무작위 10종목",
                     **pick_stats(x.assign(_r=rng.standard_normal(len(x))), "_r")))
    rows.append(dict(선별="후보 전체 균등", **pick_stats(x, "_rank_rvol_z", n=10_000)))
    rows.append(dict(선별=f"**현재 — RVOL 상위{SLOTS}**",
                     **pick_stats(x, "rk_rvol", asc=True)))
    rows.append(dict(선별="완전예지 상위10", **pick_stats(x, "net")))
    t1 = pd.DataFrame(rows)
    print()
    print("[1] 선별의 상한과 하한")
    show(t1)
    gap = t1.iloc[-1]["회당"] - t1.iloc[2]["회당"]
    print(f"  현재와 완전예지의 격차: {gap*100:+.3f}%p  <- 선별 개선으로 얻을 수 있는 최대치")

    # ── 2. RVOL 에 rho 짜리 신호를 더하면 ────────────────────────────
    print()
    print("=" * 96)
    print("[2] RVOL 에 '결과와 상관 rho 인 신호'를 더하면 얼마나 좋아지는가")
    print("=" * 96)
    eps = zday(pd.Series(rng.standard_normal(len(x)), index=x.index), x["date"])
    base_z = x["_rank_rvol_z"]
    rows = []
    for rho in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0):
        sig = rho * x["_z"] + math.sqrt(max(1 - rho ** 2, 0)) * eps
        for w, lab in ((0.5, "RVOL과 반반"), (1.0, "신호만")):
            sc = (1 - w) * base_z + w * zday(pd.Series(sig.values, index=x.index),
                                             x["date"])
            r = pick_stats(x.assign(_s=sc.values), "_s")
            rows.append(dict(rho=rho, 결합=lab, **r))
    t2 = pd.DataFrame(rows)
    piv = t2.pivot(index="rho", columns="결합", values="회당")
    cur = t1.iloc[2]["회당"]
    v = piv.map(lambda z: f"{z*100:+.4f}%")
    v["현재대비(반반)"] = (piv["RVOL과 반반"] - cur).map(lambda z: f"{z*100:+.4f}%p")
    print(v.to_string())
    print(f"  현재(RVOL 상위10) = {cur*100:+.4f}%")

    # ── 3. 판정 ─────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("[3] 판정 — 새 관심도 지표를 모을 가치가 있는가")
    print("=" * 96)
    half = piv["RVOL과 반반"]
    better = half[half > cur]
    if len(better):
        rho0 = better.index.min()
        print(f"  · RVOL 과 반반 결합 시, rho >= {rho0:.2f} 부터 현재를 넘는다")
        for r_ in (0.05, 0.10, 0.20):
            if r_ in piv.index:
                d = piv.loc[r_, "RVOL과 반반"] - cur
                print(f"    rho={r_:.2f} -> {d*100:+.4f}%p "
                      f"(연 55회면 연 {((1+piv.loc[r_,'RVOL과 반반'])**55-1)*100:+.1f}% "
                      f"vs 현재 {((1+cur)**55-1)*100:+.1f}%)")
    else:
        print("  · 검정한 rho 범위에서 RVOL 단독을 못 넘는다")
    print()
    print("  참고 — 지금까지 측정된 관심도 지표의 rho (§4.9, 장중 전략 기준)")
    print("    가격·거래량 16종 합계  0.026")
    print("    + 공시                 +0.0008")
    print("    + 뉴스                 +0.0044")
    print("  같은 계열 지표가 rho 0.10 을 혼자 만들어낸 적은 없다.")

    for nm, t in (("closure_ceiling_pick", t1), ("closure_ceiling_rho", t2)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/closure_ceiling_*.csv")


if __name__ == "__main__":
    main()
