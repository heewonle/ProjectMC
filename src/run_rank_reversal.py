# -*- coding: utf-8 -*-
"""긴 연휴의 순위 역전은 진짜인가 (§5.6 미해결 건).

§5.6 은 이렇게 남겨 두었다.
  휴장 3일   3종목 +0.527% (t=4.96) > 20종목 +0.312%   — 집중이 유리
  휴장 4일↑  3종목 +0.040% (t=0.17) < 20종목 +0.513%   — 분산이 유리
  "표본 73회뿐이라 역전 자체가 잡음일 가능성을 배제할 수 없다. 미해결."

**이것은 운영 규칙이다.** 10만원 계좌는 3종목만 담으므로(§5.4) 긴 연휴
전날의 기대치를 0으로 잡고 있다. 2026-10-02 실전이 휴장 4일이라 당장 걸린다.
그러니 '잡음인가'를 결론내야 한다.

세 가지로 친다.
  1. 표본이 늘었다 — 상장폐지 609종목을 넣고 다시 잰다(§5.8 에서 편입).
  2. 잡음 검정 — 순위 기울기를 통계량으로 만들어 무작위 재배치와 비교한다.
     '긴 연휴'라는 꼬리표를 섞어도 같은 크기의 역전이 나오면 잡음이다.
  3. 대안 설명 — 상한가 근접 종목이 상위 RVOL 에 몰려 되돌리는 것인가.

**순위 기울기**를 이렇게 정의한다.
    slope = (상위1~3 평균) - (상위11~20 평균)
  양수면 집중이 유리(순위가 작동), 음수면 역전.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from run_friday import tstat
from run_combine import panel as cpanel, net as cnet

SEED = 20260929
NBOOT = 20000


def panel(include_delisted=True):
    c = cpanel()
    x = c[c["mkt_days"] >= 2].copy()
    x["net"] = cnet(x)
    x["rk"] = x.groupby("date")["rvol"].rank(ascending=False, method="first")
    x["long"] = x["mkt_days"] >= 4
    return x


def slope_by_day(x):
    """매매일별 순위 기울기 = 상위1~3 평균 - 상위11~20 평균."""
    hi = x[x["rk"] <= 3].groupby("date")["net"].mean()
    lo = x[(x["rk"] >= 11) & (x["rk"] <= 20)].groupby("date")["net"].mean()
    j = pd.concat([hi.rename("hi"), lo.rename("lo")], axis=1).dropna()
    j["slope"] = j["hi"] - j["lo"]
    md = x.groupby("date")["mkt_days"].first()
    j["mkt_days"] = md.reindex(j.index)
    j["long"] = j["mkt_days"] >= 4
    return j


def show(t, pct=(), pc1=()):
    v = t.copy()
    for c in pct:
        if c in v:
            v[c] = t[c].map(lambda z: f"{z*100:+.3f}%")
    for c in pc1:
        if c in v:
            v[c] = t[c].map(lambda z: f"{z*100:.1f}%")
    for c in ("t값", "t"):
        if c in v:
            v[c] = t[c].map(lambda z: f"{z:+.2f}")
    print(v.to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 205, "display.unicode.east_asian_width", True)
    rng = np.random.default_rng(SEED)
    x = panel()
    j = slope_by_day(x)
    print("=" * 100)
    print("■ 긴 연휴의 순위 역전 — 잡음인가")
    print("=" * 100)
    print(f"  매매일 {len(j)}회 (짧은 {int((~j['long']).sum())} / "
          f"긴 {int(j['long'].sum())})  "
          f"{j.index.min().date()}~{j.index.max().date()}")
    print(f"  상장폐지 609종목 편입 후 패널 (§5.8)")

    # ── 1. 순위 기울기 ───────────────────────────────────────────────
    print()
    print("[1] 순위 기울기 = 상위1~3 − 상위11~20  (양수면 집중 유리)")
    rows = []
    for lab, m in (("휴장 3일 (표준)", ~j["long"]), ("휴장 4일 이상", j["long"])):
        s = j.loc[m, "slope"]
        rows.append(dict(조건=lab, 매매일=len(s), 기울기=s.mean(),
                         t값=tstat(s), 양수비율=(s > 0).mean(),
                         중앙=s.median()))
    t1 = pd.DataFrame(rows)
    show(t1, pct=("기울기", "중앙"), pc1=("양수비율",))
    d_obs = t1.loc[0, "기울기"] - t1.loc[1, "기울기"]
    print(f"  관측된 차이(짧은 − 긴) = {d_obs*100:+.3f}%p")

    # ── 2. 꼬리표를 섞어 본다 ────────────────────────────────────────
    print()
    print("=" * 100)
    print("[2] 잡음 검정 — '긴 연휴' 꼬리표를 무작위로 섞으면 같은 역전이 나오는가")
    print("=" * 100)
    n_long = int(j["long"].sum())
    sl = j["slope"].values
    diffs = np.empty(NBOOT)
    for i in range(NBOOT):
        idx = rng.permutation(len(sl))
        lg = sl[idx[:n_long]]
        sh = sl[idx[n_long:]]
        diffs[i] = sh.mean() - lg.mean()
    p = float((np.abs(diffs) >= abs(d_obs)).mean())
    print(f"  무작위 재배치 {NBOOT:,}회 (긴 연휴 {n_long}회로 고정)")
    print(f"    섞었을 때 차이 분포: 평균 {diffs.mean()*100:+.4f}%p  "
          f"표준편차 {diffs.std()*100:.3f}%p")
    print(f"    |차이| ≥ 관측치({abs(d_obs)*100:.3f}%p) 인 비율 = **p = {p:.4f}**")
    print(f"  -> {'유의하다 (잡음으로 보기 어렵다)' if p < 0.05 else '**잡음과 구분되지 않는다**'}")

    # ── 3. 연도별 안정성 ─────────────────────────────────────────────
    print()
    print("=" * 100)
    print("[3] 긴 연휴의 기울기가 해마다 일관된가")
    print("=" * 100)
    lg = j[j["long"]].copy()
    lg["연도"] = lg.index.year
    rows = []
    for y, g in lg.groupby("연도"):
        if len(g) < 3:
            continue
        rows.append(dict(연도=y, 매매일=len(g), 기울기=g["slope"].mean(),
                         양수비율=(g["slope"] > 0).mean()))
    t3 = pd.DataFrame(rows)
    show(t3, pct=("기울기",), pc1=("양수비율",))
    if len(t3):
        print(f"  음수(역전)인 해 {int((t3['기울기'] < 0).sum())}/{len(t3)}년")
        print(f"  -> {'일관된 현상' if (t3['기울기']<0).mean() > 0.7 else '**해마다 뒤집힌다 — 안정적 현상이 아니다**'}")

    # ── 4. 한 해를 빼면 사라지는가 ───────────────────────────────────
    print()
    print("=" * 100)
    print("[4] 특정 해를 빼면 역전이 사라지는가 (잭나이프)")
    print("=" * 100)
    rows = []
    for y in sorted(set(lg["연도"])):
        k = j[~((j["long"]) & (j.index.year == y))]
        a = k.loc[~k["long"], "slope"].mean()
        b = k.loc[k["long"], "slope"].mean()
        rows.append(dict(제외연도=y, 남은긴연휴=int((k["long"]).sum()),
                         차이=a - b))
    t4 = pd.DataFrame(rows).sort_values("차이")
    show(t4, pct=("차이",))
    if len(t4):
        print(f"  전체 차이 {d_obs*100:+.3f}%p / "
              f"범위 {t4['차이'].min()*100:+.3f} ~ {t4['차이'].max()*100:+.3f}%p")
        flip = int((np.sign(t4["차이"]) != np.sign(d_obs)).sum())
        print(f"  한 해를 빼면 부호가 바뀌는 경우 {flip}/{len(t4)}")

    # ── 5. 메커니즘 ──────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("[5] 메커니즘 — 증폭과 되돌림이 충돌하는가")
    print("=" * 100)
    print("  §6.2: 휴장은 당일 추세를 **증폭**한다(교차항 양수).")
    print("  가설: 극단 이벤트는 **되돌린다**. 휴장이 길수록 되돌릴 시간이 많다.")
    print("        상위 RVOL 은 더 극단적이므로 긴 휴장에서 되돌림이 이긴다.")
    print()
    g1 = x[x["rk"] <= 3]
    g2 = x[(x["rk"] >= 11) & (x["rk"] <= 20)]
    rows = []
    for lab, g in (("상위1~3", g1), ("상위11~20", g2)):
        for cl, m in (("휴장3일", ~ (g["mkt_days"] >= 4)),
                      ("휴장4일↑", g["mkt_days"] >= 4)):
            h = g[m]
            rows.append(dict(순위=lab, 조건=cl, n=len(h),
                             당일등락=h["ret"].mean(),
                             절대등락=h["ret"].abs().mean(),
                             갭=h["on"].mean()))
    t5 = pd.DataFrame(rows)
    v = t5.copy()
    for c in ("당일등락", "절대등락", "갭"):
        v[c] = t5[c].map(lambda z: f"{z*100:+.3f}%")
    v["n"] = t5["n"].map(lambda z: f"{z:,}")
    print(v.to_string(index=False))
    print()
    print("  ** 상위1~3 이 더 극단적이면(절대등락 큼) 되돌림 가설과 맞는다. **")

    # 당일등락을 통제하면 역전이 사라지는가
    print()
    print("  [당일등락 통제] 같은 등락 구간 안에서 순위 기울기를 다시 잰다")
    xx = x.dropna(subset=["ret", "on"]).copy()
    xx["ret_q"] = xx.groupby("date")["ret"].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    rows = []
    for q in sorted(xx["ret_q"].dropna().unique()):
        z = xx[xx["ret_q"] == q]
        for cl, m in (("휴장3일", ~(z["mkt_days"] >= 4)), ("휴장4일↑", z["mkt_days"] >= 4)):
            h = z[m]
            a = h[h["rk"] <= 3]["net"].mean()
            b = h[(h["rk"] >= 11) & (h["rk"] <= 20)]["net"].mean()
            if np.isnan(a) or np.isnan(b):
                continue
            rows.append(dict(등락분위=int(q) + 1, 조건=cl, 기울기=a - b, n=len(h)))
    t5b = pd.DataFrame(rows)
    if len(t5b):
        piv = t5b.pivot(index="등락분위", columns="조건", values="기울기")
        piv["차이"] = piv.get("휴장3일", 0) - piv.get("휴장4일↑", 0)
        print(piv.map(lambda z: f"{z*100:+.3f}%").to_string())
        still = (piv["차이"] > 0).mean() if "차이" in piv else np.nan
        print(f"  등락 분위 5칸 중 차이가 양수인 칸 {int((piv['차이']>0).sum())}/{len(piv)}")
        print(f"  -> {'등락을 통제해도 역전이 남는다 — 등락만으로는 설명 안 된다' if still > 0.6 else '등락으로 상당 부분 설명된다'}")

    print()
    print("=" * 100)
    print("■ 판정")
    print("=" * 100)
    print(f"  치환검정 p = {p:.4f}")
    if p >= 0.05:
        print("  **역전은 잡음과 구분되지 않는다.** §5.6 의 '긴 연휴에는 분산'")
        print("  규칙은 73회 표본의 우연일 가능성이 높다. 다만 긴 연휴의")
        print("  3종목 수익이 낮은 것(+0.040%)은 사실이므로, 기대치를 0으로")
        print("  잡는 운영 규칙 자체는 유지해도 손해가 없다.")
    else:
        print("  역전이 잡음보다 크다. 메커니즘 규명이 필요하다.")

    for nm, t in (("reversal_slope", t1), ("reversal_yearly", t3),
                  ("reversal_jackknife", t4)):
        if len(t):
            t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False,
                     encoding="utf-8-sig")
    print()
    print("  저장: results/reversal_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
