# -*- coding: utf-8 -*-
"""2025~2026 성과 집계 — '최근에 좋았던 것'을 고를 때의 함정까지 같이 잰다.

최근 2년만 보고 좋은 것을 고르면 반드시 무언가 나온다. 두 가지 이유다.

  (1) **강세장 베타.** 2025 KOSPI +75.7%, 2026(9월까지) +62.6%.
      매수 편향 전략은 전부 좋아 보인다. 알파가 아니라 베타다.
  (2) **다중검정.** 60종을 2년 구간에서 재면 우연히 t>2 인 것이 여럿 나온다.
      N종을 검정할 때 귀무가설 하에서 최대 t 의 기대값은 대략 sqrt(2·ln N) 이다.
      N=60 이면 2.86, N=100 이면 3.03. **t가 3 언저리면 증거가 아니다.**

그래서 여기서는 세 가지를 같이 낸다.
  · 2025~26 원시 성과 (10만원 기준)
  · **벤치마크 초과분** — 같은 기간 KOSPI/KOSDAQ 보유 대비
  · **전체 기간과의 대조** — 최근에만 좋은 것은 잡음일 가능성이 높다

판정 기준
  R1 2025~26 비용 후 t >= 다중검정 문턱
  R2 벤치마크(KOSPI 보유) 초과
  R3 전체 기간에서도 양수 — 최근에만 좋으면 탈락
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VALMA
from run_friday import tstat
from benchmarks import index_series

RECENT = ("2025-01-01", "2026-12-31")
SLIP_D = 0.0010        # 일반 일봉 전략 편도
SLIP_A = 0.0005        # 동시호가 전략 편도 (휴장 프리미엄)


def cost(year_series, slip):
    return 2 * slip + FEE_BUY + FEE_SELL + year_series.map(TAX).fillna(0.0020)


def bench(start, end):
    out = {}
    for nm in ("KOSPI", "KOSDAQ"):
        s = index_series(nm, start=start.replace("-", ""))
        s = s[(s.index >= start) & (s.index <= end)]
        if len(s) > 1:
            out[nm] = s.iloc[-1] / s.iloc[0] - 1
    return out


def summarize(s, label, kind, all_days=None):
    """일별 수익 시계열 -> 요약. s 는 매매일별 평균 순수익.

    강세장에서 절대수익만 보면 오해한다. 노출(매매일/전체 거래일)과
    위험조정 지표를 같이 낸다. 휴장 프리미엄은 노출이 23%뿐이라
    나머지 77%의 자본은 놀고 있다 — 그 기회비용이 벤치마크 격차의 정체다.
    """
    if s is None or len(s) < 20:
        return None
    yrs = (s.index.max() - s.index.min()).days / 365.25
    eq = (1 + s).cumprod()
    sd = s.std()
    expo = (len(s) / all_days) if all_days else np.nan
    return dict(전략=label, 분류=kind, 매매=len(s), 회당=s.mean(), t값=tstat(s),
                승률=(s > 0).mean(), 누적=eq.iloc[-1] - 1,
                연환산=eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan,
                자산10만=100_000 * eq.iloc[-1],
                MDD=(eq / eq.cummax() - 1).min(),
                샤프=s.mean() / sd * np.sqrt(len(s) / yrs) if sd and yrs else np.nan,
                노출=expo,
                노출당=(eq.iloc[-1] - 1) / expo if expo else np.nan)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 245, "display.unicode.east_asian_width", True)
    lo, hi = RECENT

    b = bench(lo, hi)
    print(f"■ 2025~2026 성과 집계  ({lo} ~ 2026-09)")
    print(f"  벤치마크: KOSPI {b.get('KOSPI', float('nan'))*100:+.1f}%  "
          f"KOSDAQ {b.get('KOSDAQ', float('nan'))*100:+.1f}%")
    print(f"  10만원 기준: KOSPI {100_000*(1+b.get('KOSPI',0)):,.0f}원  "
          f"KOSDAQ {100_000*(1+b.get('KOSDAQ',0)):,.0f}원")

    rows = []

    # ── A. 휴장 프리미엄 (동시호가) ──────────────────────────────────
    from run_combine import panel as cpanel, net as cnet
    c = cpanel()
    sig = c[(c["mkt_days"] >= 2) & (c["date"] >= lo) & (c["date"] <= hi)].copy()
    full = c[c["mkt_days"] >= 2].copy()
    for lab, n, cross in (("휴장 프리미엄 RVOL상위10", 10, False),
                          ("휴장 프리미엄 RVOL상위3", 3, False),
                          ("휴장 프리미엄 RVOL100∩등락20", 10, True)):
        for period, dd in (("recent", sig), ("full", full)):
            x = dd.copy()
            rk = lambda col: x.groupby("date")[col].rank(ascending=False, method="first")
            if cross:
                x = x[(rk("rvol") <= 100) & (rk("ret") <= 20)]
                x = x[x.groupby("date")["rvol"].rank(ascending=False,
                                                     method="first") <= n]
            else:
                x = x[rk("rvol") <= n]
            s = x.assign(net=cnet(x)).groupby("date")["net"].mean()
            r = summarize(s, lab, "휴장")
            if r:
                r["기간"] = period
                rows.append(r)

    # ── B. 일봉 지표·이상현상 (§4.5) ─────────────────────────────────
    from run_indicators import prep as iprep
    d = iprep()
    d["ret_q"] = d.groupby("date")["ret"].transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    d["max_q"] = d.groupby("date")["max20"].transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    specs = [
        ("RSI<30 과매도 매수", d["rsi"] < 30, False),
        ("RSI>70 과매수 공매도", d["rsi"] > 70, True),
        ("골든크로스 9>20", (d["ma9"] > d["ma20"]) & (d["ma9_p"] <= d["ma20_p"]), False),
        ("볼린저 하단 이탈", d["close"] < d["bb_low"], False),
        ("볼린저 상단 공매도", d["close"] > d["bb_up"], True),
        ("거래량3배+양봉", (d["vspike"] >= 3) & (d["close"] > d["open"]), False),
        ("단기반전 하위10% 매수", d["ret_q"] == 0, False),
        ("단기반전 상위10% 공매도", d["ret_q"] == 9, True),
        ("MAX 상위10% 공매도", d["max_q"] == 9, True),
        ("52주 신고가 98%↑", d["near_hi"] >= 0.98, False),
    ]
    for lab, mask, short in specs:
        for period, sub in (("recent", d[(d["date"] >= lo) & (d["date"] <= hi)]),
                            ("full", d)):
            m = mask.reindex(sub.index, fill_value=False)
            g = sub[m & sub["liq"]]
            if len(g) < 1000:
                continue
            if short:
                g = g[~g["short_ban"]]
            r_ = g["n_close"] / g["close"] - 1
            gross = -r_ if short else r_
            s = (gross - cost(g["date"].dt.year, SLIP_D)).groupby(g["date"]).mean()
            rr = summarize(s, lab, "공매도" if short else "지표")
            if rr:
                rr["기간"] = period
                rows.append(rr)

    t = pd.DataFrame(rows)
    rec = t[t["기간"] == "recent"].set_index("전략")
    ful = t[t["기간"] == "full"].set_index("전략")
    j = rec.join(ful[["회당", "t값", "연환산"]], rsuffix="_전체")
    j["벤치초과"] = j["누적"] - b.get("KOSPI", 0)
    n_tested = len(j)
    thr = math.sqrt(2 * math.log(max(n_tested, 2)))
    j["R1_통계"] = j["t값"] >= thr
    j["R2_벤치"] = j["벤치초과"] > 0
    j["R3_전체"] = j["회당_전체"] > 0
    j["통과"] = j[["R1_통계", "R2_벤치", "R3_전체"]].all(axis=1)
    j = j.sort_values("회당", ascending=False)

    print()
    print("=" * 130)
    print(f"■ 2025~2026 성과 — {n_tested}종  (다중검정 문턱 t >= {thr:.2f})")
    print("=" * 130)
    v = j.reset_index()[["전략", "분류", "매매", "회당", "t값", "승률", "누적",
                         "자산10만", "MDD", "회당_전체", "t값_전체", "벤치초과",
                         "R1_통계", "R2_벤치", "R3_전체", "통과"]].copy()
    for c_ in ("회당", "회당_전체"):
        v[c_] = j[c_].values if c_ != "회당" else j["회당"].values
    v["회당"] = j["회당"].map(lambda x: f"{x*100:+.3f}%").values
    v["회당_전체"] = j["회당_전체"].map(lambda x: f"{x*100:+.3f}%").values
    v["t값"] = j["t값"].map(lambda x: f"{x:+.2f}").values
    v["t값_전체"] = j["t값_전체"].map(lambda x: f"{x:+.2f}").values
    v["승률"] = j["승률"].map(lambda x: f"{x*100:.1f}%").values
    v["누적"] = j["누적"].map(lambda x: f"{x*100:+.1f}%").values
    v["벤치초과"] = j["벤치초과"].map(lambda x: f"{x*100:+.1f}%p").values
    v["자산10만"] = j["자산10만"].map(lambda x: f"{x:,.0f}").values
    v["MDD"] = j["MDD"].map(lambda x: f"{x*100:.1f}%").values
    for c_ in ("R1_통계", "R2_벤치", "R3_전체", "통과"):
        v[c_] = j[c_].map(lambda x: "O" if x else "X").values
    print(v.to_string(index=False))

    print()
    print("=" * 130)
    print("■ 판정")
    print("=" * 130)
    print(f"  R1 2025~26 t >= {thr:.2f} (다중검정 문턱)  {int(j['R1_통계'].sum())}/{n_tested}")
    print(f"  R2 KOSPI 보유 초과                        {int(j['R2_벤치'].sum())}/{n_tested}")
    print(f"  R3 전체 기간에서도 양수                   {int(j['R3_전체'].sum())}/{n_tested}")
    p = j[j["통과"]]
    print(f"  셋 다 통과                                {len(p)}/{n_tested}")
    if len(p):
        for nm, r in p.iterrows():
            print(f"    · {nm}  회당 {r['회당']*100:+.3f}% (t={r['t값']:+.2f}) "
                  f"/ 누적 {r['누적']*100:+.1f}% / 10만원 → {r['자산10만']:,.0f}원 "
                  f"/ 벤치 대비 {r['벤치초과']*100:+.1f}%p")
    else:
        print("    없음")

    # ── D3 검증: 답표에서 유일하게 KOSPI 를 이긴 전략 ───────────────
    print()
    print("=" * 130)
    print("■ D3.급등주 종가베팅 — 답표에서 2025~26 +299.3%(399,305원)로 유일하게 KOSPI 초과")
    print("=" * 130)
    cc = cpanel().sort_values(["code", "date"])
    cc["p_ret"] = cc.groupby("code", sort=False)["ret"].shift(1)
    y3 = cc[cc["p_ret"] >= 0.15].copy()
    y3["net"] = cnet(y3)
    s3 = y3.groupby("date")["net"].mean()
    rows3 = []
    for lab, sub in (("전체 2015~2026", s3), ("2015~2024", s3[s3.index < lo]),
                     ("2025~2026", s3[s3.index >= lo])):
        eq = (1 + sub).cumprod()
        yy = (sub.index.max() - sub.index.min()).days / 365.25
        rows3.append(dict(구간=lab, 매매일=len(sub), 회당=sub.mean(), t값=tstat(sub),
                          누적=eq.iloc[-1] - 1,
                          MDD=(eq / eq.cummax() - 1).min()))
    t3 = pd.DataFrame(rows3)
    v3 = t3.copy()
    v3["회당"] = t3["회당"].map(lambda x: f"{x*100:+.4f}%")
    v3["t값"] = t3["t값"].map(lambda x: f"{x:+.2f}")
    v3["누적"] = t3["누적"].map(lambda x: f"{x*100:+.1f}%")
    v3["MDD"] = t3["MDD"].map(lambda x: f"{x*100:.1f}%")
    print(v3.to_string(index=False))
    print("  비율 기반(하루 평균 7.1종목 균등)으로 재면 2025~26 이 +14.4%(t=0.56)다.")
    print("  답표의 +299.3% 는 **3종목 정수주 집중**에서 온 분산이지 엣지가 아니다.")
    print("  전체 기간은 -98.8%(t=-4.48). §5.4 가 경고한 '정수주 잡음'의 교과서적 사례다.")
    t3.to_csv(os.path.join(RESULTS, "recent_d3.csv"), index=False, encoding="utf-8-sig")

    j.reset_index().to_csv(os.path.join(RESULTS, "recent_2526.csv"),
                           index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/recent_2526.csv")


if __name__ == "__main__":
    main()
