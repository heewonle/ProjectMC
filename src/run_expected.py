# -*- coding: utf-8 -*-
"""휴장 프리미엄 기대수익 계산표 — 직접 계산해 볼 수 있게 수치를 편다.

전략 (§5.1)
  휴장 2일 이상인 날(주말·연휴 전날) 15:20 에 유동성 조건을 만족하는 종목을
  RVOL 순으로 정렬해 상위 N 을 종가 동시호가(MOC)로 매수,
  재개일 시초가(MOO)로 전량 매도. 상한가 마감 종목은 매수 불가라 제외.

내는 것
  1. 회당 수익 분포 (평균·중앙·표준편차·분위)
  2. 종목수별 성과 (비율 기반 = 자본 제약 없음)
  3. 자금 규모별 (정수 주 제약이 소액에서 얼마나 손해인가)
  4. 연도별
  5. 마찰 민감도 — 가정이 틀렸을 때 얼마나 버티는가
  6. **1년 후 분포** — 기대값 하나가 아니라 폭으로 본다

주의
  · 이 숫자는 전부 **백테스트**다. 실거래로는 아직 T1(체결 충실도)이 미검증이다.
  · 잔여 마찰 0.05%(편도) 가정에 결과가 민감하다. 손익분기는 0.221%다.
  · 연 55회뿐이라 1년 성과의 표준편차가 크다. '기대 연 20%'는 중심값일 뿐이다.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from run_friday import tstat
from run_combine import panel, net as netfn

SEED = 20260923


def series(c, n=10, cross=False, slip=0.0005):
    x = c[c["mkt_days"] >= 2].copy()
    rk = lambda col: x.groupby("date")[col].rank(ascending=False, method="first")
    if cross:
        x = x[(rk("rvol") <= 100) & (rk("ret") <= 20)]
        x = x[x.groupby("date")["rvol"].rank(ascending=False, method="first") <= n]
    else:
        x = x[rk("rvol") <= n]
    return x.assign(net=netfn(x, slip)).groupby("date")["net"].mean(), x


def cash_sim(x, slots, capital, slip=0.0005):
    """정수 주 제약이 있는 실제 계좌 시뮬레이션."""
    cash = float(capital)
    eq = []
    for dt, g in x.sort_values(["date", "rvol"], ascending=[True, False]).groupby("date"):
        per, used, pnl = cash / slots, 0, 0.0
        for _, r in g.iterrows():
            if used >= slots:
                break
            bp = r["close"] * (1 + slip) * (1 + FEE_BUY)
            q = int(per // bp)
            if q < 1:
                continue
            sp = r["n_open"] * (1 - slip) * (1 - FEE_SELL - TAX.get(dt.year, 0.0020))
            pnl += q * (sp - bp)
            used += 1
        cash += pnl
        eq.append((dt, cash))
    return pd.Series(dict(eq)).sort_index()


def stats(s, label, capital=None):
    yrs = (s.index.max() - s.index.min()).days / 365.25
    eq = (1 + s).cumprod()
    return dict(구분=label, 매매=len(s), 연빈도=len(s) / yrs,
                회당=s.mean(), 중앙=s.median(), 표준편차=s.std(),
                t값=tstat(s), 승률=(s > 0).mean(),
                연환산=eq.iloc[-1] ** (1 / yrs) - 1,
                MDD=(eq / eq.cummax() - 1).min(),
                최종=(capital or 100_000) * eq.iloc[-1])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 225, "display.unicode.east_asian_width", True)
    c = panel()
    s10, x10 = series(c, 10)
    yrs = (s10.index.max() - s10.index.min()).days / 365.25
    print(f"■ 휴장 프리미엄 기대수익 계산표")
    print(f"  표본 {s10.index.min().date()} ~ {s10.index.max().date()} "
          f"({yrs:.1f}년) / 매매 {len(s10)}회 / 연 {len(s10)/yrs:.1f}회")
    print(f"  가정: 잔여 마찰 편도 0.05%, 수수료 0.015%x2, 증권거래세 연도별")

    # ── 1. 회당 분포 ─────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ 1. 회당 수익 분포 (RVOL 상위10, 균등)")
    print("=" * 100)
    q = s10.quantile([.05, .25, .5, .75, .95])
    print(f"  평균 {s10.mean()*100:+.4f}%   중앙 {s10.median()*100:+.4f}%   "
          f"표준편차 {s10.std()*100:.4f}%   승률 {(s10>0).mean():.1%}")
    print(f"  분위:  5% {q.iloc[0]*100:+.2f}  25% {q.iloc[1]*100:+.2f}  "
          f"50% {q.iloc[2]*100:+.2f}  75% {q.iloc[3]*100:+.2f}  95% {q.iloc[4]*100:+.2f}")
    print(f"  최악 {s10.min()*100:+.2f}%   최고 {s10.max()*100:+.2f}%")

    # ── 2. 종목수별 ──────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ 2. 종목수별 (비율 기반 — 자본 제약 없음)")
    print("=" * 100)
    rows = []
    for n in (1, 3, 5, 10, 20):
        s, _ = series(c, n)
        rows.append(stats(s, f"상위 {n}종목"))
    s, _ = series(c, 10, cross=True)
    rows.append(stats(s, "RVOL100∩등락20 상위10"))
    t2 = pd.DataFrame(rows)
    v = t2.copy()
    for k in ("회당", "중앙", "표준편차"):
        v[k] = t2[k].map(lambda z: f"{z*100:+.4f}%")
    v["t값"] = t2["t값"].map(lambda z: f"{z:+.2f}")
    v["승률"] = t2["승률"].map(lambda z: f"{z*100:.1f}%")
    v["연환산"] = t2["연환산"].map(lambda z: f"{z*100:+.1f}%")
    v["MDD"] = t2["MDD"].map(lambda z: f"{z*100:.1f}%")
    v["최종"] = t2["최종"].map(lambda z: f"{z:,.0f}")
    v["연빈도"] = t2["연빈도"].map(lambda z: f"{z:.0f}회")
    print(v.drop(columns=["매매"]).to_string(index=False))
    print(f"  '최종' = 10만원으로 시작해 {yrs:.1f}년 뒤 (정수 주 제약 없음, 이론값)")

    # ── 3. 자금 규모별 (정수 주 제약) ───────────────────────────────
    print()
    print("=" * 100)
    print("■ 3. 자금 규모별 — 정수 주 제약이 소액에서 얼마나 손해인가")
    print("=" * 100)
    rows = []
    for cap in (100_000, 300_000, 1_000_000, 5_000_000, 20_000_000):
        for slots in (3, 5, 10):
            eq = cash_sim(x10, slots, cap)
            r = eq.iloc[-1] / cap
            dd = (eq / eq.cummax() - 1).min()
            rows.append(dict(자금=cap, 종목수=slots, 최종=eq.iloc[-1],
                             배수=r, 연환산=r ** (1 / yrs) - 1, MDD=dd))
    t3 = pd.DataFrame(rows)
    v = t3.copy()
    v["자금"] = t3["자금"].map(lambda z: f"{z:,.0f}")
    v["최종"] = t3["최종"].map(lambda z: f"{z:,.0f}")
    v["배수"] = t3["배수"].map(lambda z: f"{z:.2f}배")
    v["연환산"] = t3["연환산"].map(lambda z: f"{z*100:+.1f}%")
    v["MDD"] = t3["MDD"].map(lambda z: f"{z*100:.1f}%")
    print(v.to_string(index=False))
    print("  자금이 커질수록 비율 기반 이론값에 수렴한다. 소액은 정수 주 잡음이 크다.")

    # ── 4. 연도별 ────────────────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ 4. 연도별 (RVOL 상위10)")
    print("=" * 100)
    rows = []
    for y, g in s10.groupby(s10.index.year):
        eq = (1 + g).cumprod()
        rows.append(dict(연도=y, 매매=len(g), 회당=g.mean(), t값=tstat(g),
                         승률=(g > 0).mean(), 연수익=eq.iloc[-1] - 1))
    t4 = pd.DataFrame(rows)
    v = t4.copy()
    v["회당"] = t4["회당"].map(lambda z: f"{z*100:+.3f}%")
    v["t값"] = t4["t값"].map(lambda z: f"{z:+.2f}")
    v["승률"] = t4["승률"].map(lambda z: f"{z*100:.1f}%")
    v["연수익"] = t4["연수익"].map(lambda z: f"{z*100:+.1f}%")
    print(v.to_string(index=False))
    print(f"  양수 연도 {(t4['연수익']>0).sum()}/{len(t4)}   "
          f"최악 {t4['연수익'].min()*100:+.1f}%   최고 {t4['연수익'].max()*100:+.1f}%")

    # ── 5. 마찰 민감도 ───────────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ 5. 마찰 민감도 — 가정이 틀렸을 때")
    print("=" * 100)
    rows = []
    for slip in (0.0, 0.0005, 0.0010, 0.0015, 0.0020, 0.0025):
        s, _ = series(c, 10, slip=slip)
        eq = (1 + s).cumprod()
        rows.append(dict(편도마찰=slip, 회당=s.mean(), t값=tstat(s),
                         연환산=eq.iloc[-1] ** (1 / yrs) - 1,
                         최종10만=100_000 * eq.iloc[-1]))
    t5 = pd.DataFrame(rows)
    v = t5.copy()
    v["편도마찰"] = t5["편도마찰"].map(lambda z: f"{z*100:.2f}%")
    v["회당"] = t5["회당"].map(lambda z: f"{z*100:+.4f}%")
    v["t값"] = t5["t값"].map(lambda z: f"{z:+.2f}")
    v["연환산"] = t5["연환산"].map(lambda z: f"{z*100:+.1f}%")
    v["최종10만"] = t5["최종10만"].map(lambda z: f"{z:,.0f}")
    print(v.to_string(index=False))

    # ── 6. 1년 후 분포 ───────────────────────────────────────────────
    print()
    print("=" * 100)
    print("■ 6. 1년 후 분포 — 기대값 하나가 아니라 폭으로 본다")
    print("=" * 100)
    rng = np.random.default_rng(SEED)
    n_year = int(round(len(s10) / yrs))
    rows = []
    for lab, n in (("상위3", 3), ("상위10", 10)):
        s, _ = series(c, n)
        draws = rng.choice(s.values, size=(20000, n_year), replace=True)
        yearly = (1 + draws).prod(axis=1) - 1
        rows.append(dict(구분=lab, 회당=s.mean(), 연평균=yearly.mean(),
                         하위5=np.percentile(yearly, 5),
                         하위25=np.percentile(yearly, 25),
                         중앙=np.percentile(yearly, 50),
                         상위75=np.percentile(yearly, 75),
                         상위95=np.percentile(yearly, 95),
                         손실확률=(yearly < 0).mean()))
    t6 = pd.DataFrame(rows)
    v = t6.copy()
    for k in ("회당", "연평균", "하위5", "하위25", "중앙", "상위75", "상위95"):
        v[k] = t6[k].map(lambda z: f"{z*100:+.1f}%")
    v["손실확률"] = t6["손실확률"].map(lambda z: f"{z*100:.1f}%")
    print(v.to_string(index=False))
    print(f"  연 {n_year}회를 과거 분포에서 복원추출해 2만 번 돌린 결과다.")
    print("  '연 20%'는 중앙값 근처일 뿐이고, 1년 단위로는 마이너스도 흔하다.")

    for nm, t in (("expected_slots", t2), ("expected_capital", t3),
                  ("expected_yearly", t4), ("expected_slip", t5),
                  ("expected_dist", t6)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/expected_*.csv")


if __name__ == "__main__":
    main()
