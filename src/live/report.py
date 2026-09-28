# -*- coding: utf-8 -*-
"""전진검증 누적 리포트 — '증명 가능한 것'만 표적으로 삼는다.

10만원 실거래로 수익률의 통계적 유의성을 얻으려면 3종목 기준 83주(t=1.96)가
필요하다. 그건 이 검증의 목표가 아니다. 대신 표본 몇 건으로 판정되는 세 가지를
잰다. 이 셋은 보고서 §8에 '가정'으로 남아 있던 항목들이다.

  T1 체결 충실도 : 실제 체결가가 종가·시가와 같은가. 동일성 검정이라 n=1~5면 된다.
                   §5.5의 잔여마찰 0.05% 가정이 맞는지가 여기서 갈린다.
  T2 선정 재현성 : 15:20 실시간 순위가 백테스트(당일 전체 거래대금) 순위를
                   재현하는가. 상위 3/10 중복도로 잰다.
  T3 추적오차    : 실제 - 모델. 0.2%p 체계적 이탈은 9주면 탐지된다.
"""
import os, sys, json, glob, datetime as _dt
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, INTERIM
import source
from run_regime import RVOL_WIN, MIN_PRICE, MIN_VAL, MIN_VALMA

LIVE = source.LIVE
INIT_CASH = 100_000


def tstat(s):
    s = pd.Series(s).dropna()
    return s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 and s.std(ddof=1) else np.nan


def weeks_needed(sigma, delta, t=1.96):
    return int(np.ceil((t * sigma / delta) ** 2)) if sigma and delta else np.nan


def backtest_rank(buy_date, topn=20):
    """사후에 백테스트와 동일한 방식(당일 전체 거래대금)으로 순위를 다시 매긴다.
    로컬 일봉이 매수일까지 갱신돼 있어야 한다. 아니면 None."""
    bd = pd.Timestamp(buy_date)
    if pd.Timestamp(source.last_date()) < bd:
        return None
    d = source.recent(bd, lookback_days=90)
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["span"] = g["date"].transform(lambda s: (s - s.shift(RVOL_WIN)).dt.days)
    x = d[d["date"] == bd].copy()
    x["rvol"] = x["val"] / x["val_ma"]
    x = x[(x["close"] >= MIN_PRICE) & (x["val"] >= MIN_VAL) &
          (x["val_ma"] >= MIN_VALMA) & x["rvol"].notna() & (x["span"] <= 34)]
    return x.sort_values("rvol", ascending=False)["code"].head(topn).tolist()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)
    files = sorted(glob.glob(os.path.join(LIVE, "settle_*.json")))
    if not files:
        print("정산 기록이 없다. src/live/settle.py 를 먼저 실행할 것.")
        return
    metas = [json.load(open(f, encoding="utf-8")) for f in files]
    tabs = {m["tag"]: pd.read_csv(os.path.join(LIVE, f"settle_{m['tag']}.csv"),
                                  dtype={"code": str}) for m in metas}
    m = pd.DataFrame(metas)
    n = len(m)

    print("=" * 78)
    print(f"■ 전진검증 누적 리포트  ({n}회 매매: {m['buy_date'].iloc[0]} ~ {m['buy_date'].iloc[-1]})")
    print("=" * 78)
    if "mode" not in m:
        m["mode"] = "paper"
    if "source" not in m:
        m["source"] = "reconstructed"
    n_live = int((m["mode"] == "live").sum())
    ok = m["source"] == "realtime"      # 검정에 쓸 수 있는 표본
    print(f"  모의 {n - n_live}회 / 실전 {n_live}회 "
          f"(T1·T3은 실전 기록에서만 나온다)")
    print(f"  실시간 {int(ok.sum())}회 / 재구성·불명 {int((~ok).sum())}회 "
          f"(검정은 실시간 기록만 쓴다)")
    valid = set(m.loc[ok, "tag"].astype(str))
    cols = [c for c in ["buy_date", "resume", "closure_days", "mode", "source",
                        "model_mean", "real_mean", "track_err"] if c in m]
    v = m[cols].copy()
    for c in ("model_mean", "real_mean", "track_err"):
        if c in v:
            v[c] = (v[c] * 100).round(3)
    print(v.to_string(index=False))

    # ── T1 체결 충실도 ──────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("■ T1. 체결 충실도 — 실제 체결가 = 동시호가 가격인가 (§8-1 가정의 검정)")
    print("=" * 78)
    usable = {k: t for k, t in tabs.items() if k in valid}
    all_f = pd.concat([t for t in usable.values() if "buy_slip" in t], ignore_index=True) \
        if any("buy_slip" in t for t in usable.values()) else None
    if all_f is None or all_f["buy_slip"].notna().sum() == 0:
        print(f"  실제 체결가 미기록. {os.path.join(LIVE, 'fills_<매매일>.csv')} 를 "
              f"채우면 계산된다.")
    else:
        f = all_f[all_f["buy_slip"].notna()]
        for lab, key in (("매수(종가 대비)", "buy_slip"), ("매도(시가 대비)", "sell_slip")):
            s = f[key].dropna()
            if len(s) and s.abs().max() == 0:
                verdict = "전건 정확히 일치"
            elif len(s) > 1 and s.std(ddof=1):
                verdict = f"0과 다른가 t={tstat(s):+.2f}"
            else:
                verdict = "표본 부족"
            print(f"  {lab}: n={len(s)}  평균 {s.mean()*100:+.4f}%  "
                  f"최대 {s.abs().max()*100:.4f}%  {verdict}")
        tot = (f["buy_slip"].abs() + f["sell_slip"].abs()).dropna()
        print(f"  왕복 마찰 실측 {tot.mean()*100:.4f}%  vs 백테스트 가정 0.1000% "
              f"→ {'가정이 보수적' if tot.mean() < 0.001 else '가정이 낙관적'}")

    # ── T2 선정 재현성 ──────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("■ T2. 선정 재현성 — 15:20 실시간 순위가 백테스트 순위를 재현하는가")
    print("=" * 78)
    rows = []
    for mm in metas:
        if mm.get("source") != "realtime":
            continue   # 재구성 기록은 백테스트와 같은 데이터라 중복도가 자명하게 1.00이다
        bt = backtest_rank(mm["buy_date"])
        if bt is None:
            continue
        lv = tabs[mm["tag"]].sort_values("rank")["code"].str.zfill(6).tolist()
        r = dict(매수일=mm["buy_date"])
        for k in (3, 10, 20):
            r[f"상위{k} 중복"] = len(set(lv[:k]) & set(bt[:k])) / k
        rows.append(r)
    if rows:
        t2 = pd.DataFrame(rows)
        print(t2.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print("  (모의·실전 모두에서 측정된다 — 실제 주문과 무관한 검정이다)")
        print("  (재구성 기록은 제외했다. 백테스트와 같은 데이터라 1.00이 자명하다)")
    else:
        if not valid:
            print("  실시간 선정 기록이 없다. pick.py 를 매매일 장중에 실행해야 측정된다.")
        else:
            print("  로컬 일봉이 매수일까지 갱신되지 않았다. python src/live/refresh.py 실행 후 재시도.")

    # ── T3 추적오차 + 검정력 ────────────────────────────────────────
    print("\n" + "=" * 78)
    print("■ T3. 추적오차 — 실제가 모델을 따라가는가")
    print("=" * 78)
    mo = m[ok]
    if "track_err" in mo and mo["track_err"].notna().sum() >= 1:
        s = mo["track_err"].dropna()
        sig = s.std(ddof=1) if len(s) > 1 else np.nan
        print(f"  n={len(s)}  평균 {s.mean()*100:+.4f}%p  "
              f"σ={sig*100:.4f}%p  t={tstat(s):+.2f}" if len(s) > 1
              else f"  n={len(s)}  평균 {s.mean()*100:+.4f}%p  (σ는 2회차부터)")
        if len(s) >= 5 and sig:
            print()
            print("  체계적 이탈 탐지에 필요한 매매 횟수 (t=1.96, 관측 σ 기준)")
            for dl in (0.001, 0.002, 0.003):
                print(f"    {dl*100:.1f}%p 이탈 : {weeks_needed(sig, dl)}회")
        elif len(s) > 1:
            print(f"  (σ 추정이 불안정하다 — 검정력 계산은 실전 5회부터. 현재 {len(s)}회)")
    else:
        print("  실제 체결 기록이 없어 계산 불가.")

    # ── 참고: 자산 추이 (증명 대상 아님) ────────────────────────────
    print("\n" + "=" * 78)
    print("■ 참고. 10만원 자산 추이 — 유의성 판정 대상이 아니다")
    print("=" * 78)
    # 모의와 실전은 섞지 않는다. 모의 손익은 실제 돈이 아니다.
    for lab, sub in (("모의", m[ok & (m["mode"] != "live")]),
                     ("실전", m[ok & (m["mode"] == "live")])):
        if not len(sub):
            continue
        src = []   # 실전은 실제 체결 결과 우선, 없으면 모델값에 표시
        for _, row in sub.iterrows():
            rm = row.get("real_mean")
            src.append((row["buy_date"], rm, "") if pd.notna(rm)
                       else (row["buy_date"], row["model_mean"], "(모델)"))
        r = pd.Series([v for _, v, _ in src])
        eq = INIT_CASH * (1 + r).cumprod()
        print()
        print(f"  [{lab} {len(sub)}회]")
        for (d, v, mk), e in zip(src, eq):
            print(f"    {d}  {v*100:+7.3f}% {mk:<6s} →  {e:>10,.0f}원")
        line = f"    누적 {eq.iloc[-1]/INIT_CASH-1:+.2%}  평균 {r.mean()*100:+.3f}%/회"
        if len(r) > 1:
            line += f"  t={tstat(r):+.2f}"
        print(line)
        if lab == "실전" and len(r) > 1 and r.mean() > 0:
            need = weeks_needed(r.std(ddof=1), r.mean())
            print(f"    관측치 기준 t=1.96 도달에 {need}회 필요 (현재 {len(r)}회)")
    print()
    print("  → 수익률 유의성은 이 검증의 목표가 아니다. T1~T3이 목표다.")
    print("  → 모의 손익은 실제 돈이 아니다. 두 곡선을 합산하지 않는다.")


if __name__ == "__main__":
    main()
