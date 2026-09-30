# -*- coding: utf-8 -*-
"""시간 분할 코어-위성 모델의 운용 원칙·개선점 분석 (SCALPING_PORTFOLIO.md 후속)

새 규칙을 찾는 분석이 아니라 운용 판단에 필요한 사실을 잰다. 규칙을 바꾸는 후보가 나오면 '개선 후보'로만 적고
사후 선택임을 표시한다(검증되지 않은 규칙을 모델에 넣지 않는다).

  A 위성 신호의 모양   : 문턱 −1%~−4% 용량-반응(매끄러운가), 한국 전일 하락 여부와의 상호작용
  B 코어 비용 여유     : 잔여마찰(0~0.3%)·거래세(0.15~0.25%) 격자에서 연 수익 → '단일가 주문' 원칙의 값
  C 자금 규모별 설계   : 10만·30만·100만·300만·1000만원 × 코어 3/5/10종목, 정수 주 시뮬
  D 손실 기간          : 코어의 연속 손실·원금 회복 기간, 20·50회 이동 평균의 분포 → 중단 기준의 오경보율
  E 상호작용·국면      : 위성 신호가 있는 주의 코어 성과, 연휴 길이별 코어, KOSPI 추세 국면별 조합 성과
출력: results/portfolio/ops_*.csv
"""
import os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import run as pf                                   # src/portfolio/run.py
from engine import TAX, FEE_BUY, FEE_SELL

OUT = pf.OUT


def core_net(c, topn, slip=0.0005, tax=None, min_days=2):
    x = c[c["mkt_days"] >= min_days].sort_values(["date", "rk"]).groupby("date").head(topn)
    tx = x["date"].dt.year.map(TAX).fillna(0.0020).values if tax is None else tax
    buy = x["close"].values * (1 + slip) * (1 + FEE_BUY)
    sell = x["n_open"].values * (1 - slip) * (1 - FEE_SELL - tx)
    return x.assign(net=sell / buy - 1).groupby("date")["net"].mean()


def cagr(s):
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    return (1 + s).prod() ** (1 / yrs) - 1


def main():
    t0 = time.time()
    E, Q, _ = pf.h1_series()
    _, c = pf.closure_series(5)
    c = c[(c["date"] >= pf.START) & (c["date"] <= pf.END)]
    cal = pd.Index(sorted(c["date"].unique()))

    # ── A 위성 신호 모양 (30년: 1997-2008 지수 근사 + 2009~ ETF) ─────────────
    import importlib.util
    usc = pf.c4.us_close_series(pd.read_parquet(os.path.join(pf.C4DATA, "IDX_GSPC_1d.parquet")))
    sp = importlib.util.spec_from_file_location("a2f", os.path.join(pf.SRC, "arena2", "final", "run.py"))
    a2f = importlib.util.module_from_spec(sp); sp.loader.exec_module(a2f)
    ks = a2f.index_daily(a2f.yahoo_index("^KS11"))
    etf, _ = a2f.etf_series()
    fi, fe = pf.c4.day_frame(ks, usc), pf.c4.day_frame(etf, usc)
    allday = pd.concat([pf.c4.add_net(fi[fi.index < "2009-01-01"]), pf.c4.add_net(fe[fe.index >= "2009-04-01"])])
    A = []
    for th in (-0.01, -0.015, -0.02, -0.025, -0.03, -0.035, -0.04):
        x = allday[allday["us"] <= th]
        lo, hi, p0 = pf.c4.boot(x["net"].to_numpy(), x.index.values)
        A.append({"threshold_%": th * 100, "n": len(x), "per_year": len(x) / 29.4, "net_mean_%": x["net"].mean() * 100,
                  "ci_lo_%": lo * 100, "ci_hi_%": hi * 100, "p_le0": p0, "worst_%": x["net"].min() * 100})
    bins = [-1, -0.04, -0.03, -0.02, -0.015, -0.01]
    g = allday[allday["us"] <= -0.01].copy()
    g["bin"] = pd.cut(g["us"], bins)
    Abin = g.groupby("bin", observed=True)["net"].agg(["size", "mean"]).reset_index()
    Abin["mean"] *= 100
    # 한국 전일 수익과의 상호작용 (H1 날만)
    h = allday[allday["us"] <= -0.02].copy()
    h["kr_prev_dn"] = h["kr_prev"] <= -0.01
    Akr = h.groupby("kr_prev_dn")["net"].agg(["size", "mean"]).reset_index()
    Akr["mean"] *= 100
    pd.DataFrame(A).to_csv(os.path.join(OUT, "ops_A_threshold.csv"), index=False, encoding="utf-8-sig")
    Abin.to_csv(os.path.join(OUT, "ops_A_bins.csv"), index=False, encoding="utf-8-sig")
    Akr.to_csv(os.path.join(OUT, "ops_A_krprev.csv"), index=False, encoding="utf-8-sig")
    print("[A 문턱]"); print(pd.DataFrame(A).round(3).to_string(index=False))
    print("[A 구간]"); print(Abin.round(3).to_string(index=False))
    print("[A 한국 전일 ≤ -1%]"); print(Akr.round(3).to_string(index=False))

    # ── B 코어 비용 여유 ─────────────────────────────────────────────
    B = []
    for slip in (0.0, 0.0005, 0.001, 0.002, 0.003):
        for tax in (0.0015, 0.0020, 0.0025):
            s = core_net(c, 5, slip=slip, tax=tax)
            B.append({"slip_one_way_%": slip * 100, "tax_%": tax * 100, "mean_%": s.mean() * 100, "CAGR_%": cagr(s) * 100})
    B = pd.DataFrame(B)
    B.to_csv(os.path.join(OUT, "ops_B_cost.csv"), index=False, encoding="utf-8-sig")
    print("[B 비용]"); print(B.pivot(index="slip_one_way_%", columns="tax_%", values="CAGR_%").round(1).to_string())

    # ── C 자금 규모 × 코어 종목 수 (정수 주, 위성 포함) ──────────────────
    et = pf.E_raw_trades()
    C = []
    yrs = (cal[-1] - cal[0]).days / 365.25
    for init in (100_000, 300_000, 1_000_000, 3_000_000, 10_000_000):
        for n in (3, 5, 10):
            fin, mdd = pf.cash_sim_100k(c, et, cal, True, True, slots=n, init=init)
            C.append({"capital": init, "core_n": n, "final": fin, "CAGR_%": ((fin / init) ** (1 / yrs) - 1) * 100,
                      "MDD_%": mdd * 100})
    C = pd.DataFrame(C)
    C.to_csv(os.path.join(OUT, "ops_C_capital.csv"), index=False, encoding="utf-8-sig")
    print("[C 자금 규모]"); print(C.pivot(index="capital", columns="core_n", values="CAGR_%").round(1).to_string())
    print(C.pivot(index="capital", columns="core_n", values="MDD_%").round(1).to_string())

    # ── D 손실 기간과 중단 기준 오경보율 (코어 5종목, 비율 기반) ─────────────
    s = core_net(c, 5)
    eq = (1 + s).cumprod()
    under = eq < eq.cummax()
    runs, cur, start = [], 0, None
    for d, u in under.items():
        if u:
            cur += 1
            start = start or d
        elif cur:
            runs.append((start, d, cur)); cur, start = 0, None
    longest = max(runs, key=lambda r: r[2]) if runs else None
    streak, mx = 0, 0
    for v in s.values:
        streak = streak + 1 if v <= 0 else 0
        mx = max(mx, streak)
    D = {"trades": len(s), "mean_%": s.mean() * 100, "sd_%": s.std() * 100,
         "max_losing_streak": mx, "longest_underwater_trades": longest[2] if longest else 0,
         "longest_underwater_from": str(longest[0].date()) if longest else "",
         "longest_underwater_to": str(longest[1].date()) if longest else ""}
    for w in (20, 50):
        r = s.rolling(w).mean().dropna()
        D[f"roll{w}_p1_%"] = np.percentile(r, 1) * 100
        D[f"roll{w}_p5_%"] = np.percentile(r, 5) * 100
        D[f"roll{w}_min_%"] = r.min() * 100
        D[f"roll{w}_share_le0"] = (r <= 0).mean()
    pd.DataFrame([D]).to_csv(os.path.join(OUT, "ops_D_drawdown.csv"), index=False, encoding="utf-8-sig")
    print("[D 손실 기간]", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in D.items()})

    # ── E 상호작용·국면 ─────────────────────────────────────────────
    E_ = E[(E.index >= pf.START) & (E.index <= pf.END)]
    wk_sig = set(E_.index.to_period("W"))
    sw = s.groupby(s.index.to_period("W").isin(list(wk_sig))).agg(["size", "mean"]).reset_index()
    sw.columns = ["week_has_H1", "n", "core_mean"]
    sw["core_mean"] *= 100
    x = c[c["mkt_days"] >= 2].sort_values(["date", "rk"]).groupby("date").head(5)
    hl = x.groupby("date")["mkt_days"].first()
    hol = pd.DataFrame({"days": hl.reindex(s.index), "net": s}).assign(
        days=lambda z: z["days"].clip(upper=5)).groupby("days")["net"].agg(["size", "mean"]).reset_index()
    hol["mean"] *= 100
    # KOSPI 국면: 신호일 기준 KOSPI 종가가 200일 이동평균 위/아래 (과거 정보)
    kma = ks["close"].rolling(200).mean()
    up = (ks["close"] > kma).shift(1).reindex(s.index, method="ffill")   # 매수 시점엔 당일 종가를 모르므로 전일 기준
    reg = s.groupby(up).agg(["size", "mean"]).reset_index()
    reg.columns = ["kospi_above_200dma", "n", "core_mean"]
    reg["core_mean"] *= 100
    upE = (ks["close"] > kma).shift(1).reindex(E_.index, method="ffill")
    regE = E_.groupby(upE).agg(["size", "mean"]).reset_index()
    regE.columns = ["kospi_above_200dma_prev", "n", "H1_mean"]
    regE["H1_mean"] *= 100
    for nm, df in (("ops_E_week", sw), ("ops_E_holiday", hol), ("ops_E_regime_core", reg), ("ops_E_regime_H1", regE)):
        df.to_csv(os.path.join(OUT, nm + ".csv"), index=False, encoding="utf-8-sig")
        print(f"[{nm}]"); print(df.round(3).to_string(index=False))
    print(f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
