# -*- coding: utf-8 -*-
"""스캘핑 13종 × 청산 격자 × 유니버스 2종 × 해상도 2층 검정.

질문: 어느 스캘핑 기법이 (1) 수익률이 가장 높고 (2) 적중률이 가장 높은가.
     그리고 그 둘이 같은 기법인가.

  1층 1분봉  : 네이버, 6거래일(2026-09-18~09-29), 정규장. 스캘핑 본래 해상도.
  2층 5분봉  : Yahoo, 60거래일(2026-06-26~09-21). 1분봉 6일로는 날짜 표본이 너무 적어서
               같은 규칙을 5분 해상도로 10배 긴 구간에 돌린다. 전반 30일에 최적 청산을
               고르고 후반 30일에 검증한다(전진분석).

출력: results/scalp_grid.csv       — 전 조합 요약
      results/scalp_default.csv    — 기본 청산(익절1%/손절1%/60분) 기법별 요약
      results/scalp_best.csv       — 기법별 최고 조합(다중검정 주의)
      results/scalp_wf.csv         — 5분봉 전진분석
      results/scalp_sim.csv        — 10만원 순차 매매
      results/scalp_hitrate.csv    — 적중률과 미달 시 손실의 관계
"""
import os, sys, time, itertools
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import INTERIM, RESULTS
from scalp_engine import add_features, strategies, pick_entries, Book, SLIPS, FEE, TAX

PCT_TP = [0.005, 0.01, 0.02, 0.03]
PCT_SL = [0.005, 0.01, 0.02]
TIMES = [5, 15, 60, None]                       # 분, None = 장마감
TICK_TP = [2, 3, 5]
TICK_SL = [2, 3, 5]
TICK_TIMES = [5, 15]
DEFAULT = ("pct", 0.01, 0.01, 60)


def load(tier):
    if tier == "1m":
        m = pd.read_parquet(os.path.join(INTERIM, "scalp_min1.parquet"))
        u = pd.read_parquet(os.path.join(INTERIM, "scalp_universe_1m.parquet"))
    else:
        m = pd.read_parquet(os.path.join(INTERIM, "scalp_min5.parquet"))
        u = pd.read_parquet(os.path.join(INTERIM, "scalp_universe_5m.parquet"))
    m = m.merge(u[["date", "code", "p_close", "inplay", "liquid"]], on=["date", "code"])
    return m


def summarize(tr, dates):
    """tr: net, gross, reason. dates: 진입일."""
    if len(tr) < 1:
        return None
    net = tr["net"].to_numpy()
    win, loss = net[net > 0], net[net <= 0]
    aw = win.mean() if len(win) else 0.0
    al = loss.mean() if len(loss) else 0.0
    dm = pd.Series(net).groupby(dates.to_numpy()).mean()
    nd = len(dm)
    t_day = dm.mean() / (dm.std(ddof=1) / np.sqrt(nd)) if nd > 2 and dm.std() > 0 else np.nan
    return {
        "n": len(net), "days": nd,
        "win_rate": (net > 0).mean(),                     # 적중률 = 비용 후 이긴 거래 비율
        "tp_rate": (tr["reason"] == 1).mean(),            # 익절가 도달률
        "sl_rate": (tr["reason"] == 2).mean(),
        "gross_mean": tr["gross"].mean(), "net_mean": net.mean(), "net_median": np.median(net),
        "avg_win": aw, "avg_loss": al,
        "be_win_rate": -al / (aw - al) if aw - al > 0 else np.nan,  # 손익분기 적중률
        "pf": win.sum() / -loss.sum() if loss.sum() < 0 else np.nan,
        "pos_days": (dm > 0).mean(), "t_day": t_day,
        "hold_mean": tr["hold"].mean(),
    }


def sim_100k(tr, m, bm, init=100_000):
    """10만원, 한 번에 한 종목, 정수 주, 시간순으로 비어 있을 때만 진입."""
    if tr.empty:
        return init, 0
    t_in = m["dt"].to_numpy()[tr["i"].to_numpy()]
    order = np.argsort(t_in, kind="stable")
    cash, free_at, n = float(init), np.datetime64("1970-01-01"), 0
    for j in order:
        r = tr.iloc[j]
        if t_in[j] < free_at:
            continue
        q = int(cash // (r["entry"] * (1 + FEE)))
        if q < 1:
            continue
        cost = q * r["entry"] * (1 + FEE)
        cash += q * r["exit"] * (1 - FEE - TAX) - cost
        free_at = t_in[j] + np.timedelta64(int(r["hold"] * bm), "m")
        n += 1
    return cash, n


def exit_grid(bm):
    g = [("pct", a, b, t) for a, b, t in itertools.product(PCT_TP, PCT_SL, TIMES)]
    g += [("tick", a, b, t) for a, b, t in itertools.product(TICK_TP, TICK_SL, TICK_TIMES)]
    return g


def run_tier(tier):
    bm = 1 if tier == "1m" else 5
    t0 = time.time()
    m = add_features(load(tier), bm)
    gap = m["o0"] / m["p_close"] - 1
    book = Book(m, last_entry_hm=1500)
    dates = m["date"]
    S = strategies(m, bm, gap)
    print(f"[{tier}] 특징 {time.time()-t0:.0f}s, {m['date'].nunique()}일 {len(m):,}봉")
    rows, keep = [], {}
    for name, (cond, cap, cool) in S.items():
        sig = pick_entries(m, cond, cap, cool, bm)
        e_all = book.valid_entries(sig)
        for uni in ("inplay", "liquid"):
            e = e_all[m[uni].to_numpy()[e_all]]
            if len(e) == 0:
                continue
            for mode, tp, sl, tmin in exit_grid(bm):
                tb = None if tmin is None else max(1, int(round(tmin / bm)))
                for sname, slip in SLIPS.items():
                    if sname != "half" and (mode, tp, sl, tmin) != DEFAULT:
                        continue            # 슬리피지 민감도는 기본 청산에서만
                    tr = book.run(e, tp, sl, tb, slip, mode)
                    s = summarize(tr, dates.iloc[tr["i"]])
                    s.update({"tier": tier, "strategy": name, "universe": uni, "mode": mode,
                              "tp": tp, "sl": sl, "tmin": tmin if tmin else "EOD", "slip": sname})
                    rows.append(s)
                    if sname == "half":
                        keep[(name, uni, mode, tp, sl, tmin)] = tr
        print(f"  {name}: 신호 {len(sig):,} → 진입 {len(e_all):,}  ({time.time()-t0:.0f}s)")
    return pd.DataFrame(rows), keep, m, bm


def walk_forward(grid_rows, keep, m):
    """5분봉: 전반 30일에서 기법별 최적 청산 → 후반 30일 성과."""
    days = np.sort(m["date"].unique())
    cut = days[len(days) // 2]
    d = m["date"].to_numpy()
    out = []
    for (name, uni, mode, tp, sl, tmin), tr in keep.items():
        di = d[tr["i"].to_numpy()]
        a, b = tr[di < cut], tr[di >= cut]
        if len(a) < 30 or len(b) < 10:
            continue
        out.append({"strategy": name, "universe": uni, "mode": mode, "tp": tp, "sl": sl,
                    "tmin": tmin if tmin else "EOD", "n_in": len(a), "net_in": a["net"].mean(),
                    "win_in": (a["net"] > 0).mean(), "n_out": len(b), "net_out": b["net"].mean(),
                    "win_out": (b["net"] > 0).mean()})
    w = pd.DataFrame(out)
    best = w.loc[w.groupby(["strategy", "universe"])["net_in"].idxmax()]
    return w, best.sort_values("net_out", ascending=False)


def main():
    all_rows, sims, wf_best, wf_all = [], [], None, None
    for tier in ("1m", "5m"):
        g, keep, m, bm = run_tier(tier)
        all_rows.append(g)
        half = g[g["slip"] == "half"]
        # 10만원 시뮬레이션: 기본 청산 + 기법별 최고 청산
        best = half[half["n"] >= 30].sort_values("net_mean").groupby(["strategy", "universe"]).tail(1)
        for _, r in best.iterrows():
            for label, key in (("default", (r.strategy, r.universe) + DEFAULT),
                               ("best", (r.strategy, r.universe, r["mode"], r.tp, r.sl,
                                         None if r.tmin == "EOD" else r.tmin))):
                tr = keep.get(key)
                if tr is None:
                    continue
                fin, n = sim_100k(tr, m, bm)
                sims.append({"tier": tier, "strategy": r.strategy, "universe": r.universe,
                             "exit": label, "exit_spec": str(key[2:]), "trades": n, "final": round(fin)})
        if tier == "5m":
            wf_all, wf_best = walk_forward(g, keep, m)
    grid = pd.concat(all_rows, ignore_index=True)
    grid.to_csv(os.path.join(RESULTS, "scalp_grid.csv"), index=False, encoding="utf-8-sig")
    half = grid[grid["slip"] == "half"]
    is_def = (half["mode"] == DEFAULT[0]) & (half["tp"] == DEFAULT[1]) & (half["sl"] == DEFAULT[2]) & \
             (half["tmin"].astype(str) == str(DEFAULT[3]))
    half[is_def].sort_values(["tier", "universe", "net_mean"], ascending=[True, True, False]).to_csv(
        os.path.join(RESULTS, "scalp_default.csv"), index=False, encoding="utf-8-sig")
    half[half["n"] >= 30].sort_values("net_mean").groupby(["tier", "strategy", "universe"]).tail(1) \
        .sort_values(["tier", "universe", "net_mean"], ascending=[True, True, False]).to_csv(
        os.path.join(RESULTS, "scalp_best.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(sims).to_csv(os.path.join(RESULTS, "scalp_sim.csv"), index=False, encoding="utf-8-sig")
    wf_best.to_csv(os.path.join(RESULTS, "scalp_wf.csv"), index=False, encoding="utf-8-sig")
    # 적중률 ↔ 미달 시 손실: 모든 조합을 적중률 구간으로 묶는다
    h = half[half["n"] >= 30].copy()
    h["win_bin"] = pd.cut(h["win_rate"], [0, .2, .3, .4, .5, .6, .7, .8, 1])
    h.groupby(["tier", "win_bin"], observed=True).agg(
        combos=("n", "size"), net_mean=("net_mean", "mean"), avg_win=("avg_win", "mean"),
        avg_loss=("avg_loss", "mean"), be_win=("be_win_rate", "mean"),
        pos_share=("net_mean", lambda s: (s > 0).mean())).reset_index().to_csv(
        os.path.join(RESULTS, "scalp_hitrate.csv"), index=False, encoding="utf-8-sig")
    print("완료")


if __name__ == "__main__":
    main()
