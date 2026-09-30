# -*- coding: utf-8 -*-
"""운용 자금 100만원, 시간 분할 코어-위성 모델의 1·2·3년 뒤 예상 수익률 (재표본 시뮬레이션)

모델: 코어 휴장 프리미엄 5종목(100만원이면 정수 주 손실이 거의 없다 — ops_C) + 위성 H1 + 대기 CMA
방법: 2015-01~2026-09 모델의 주간 수익률을 4주 블록으로 재표본해 52·104·156주 경로 20,000개.
      블록 재표본은 연속 손실·국면 뭉침을 일부 보존한다(단순 주 단위 재표본보다 꼬리가 두껍다).
시나리오 (앞으로의 조건은 과거보다 나쁘다고 가정하는 쪽으로)
  S1 백테스트 그대로   : 코어 편도 잔여마찰 0.05%, 거래세 0.20% 고정(2026 세율), CMA 연 2.0%
  S2 체결이 나쁨       : 코어 편도 잔여마찰 0.10% (실제 체결이 가정보다 편도 0.05%p 나쁨)
  S3 비관              : S2 + 코어 회당 초과수익을 절반으로 깎음(엣지 감쇠) + 위성 수익 0
  참고 S0 NXT 전만     : S1을 2025-02까지의 주간 수익으로만 재표본(네이버 종가 NXT 오염 가능 구간 제외)
출력: results/portfolio/projection.csv
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import run as pf
from ops import core_net

INIT = 1_000_000
CASH = 0.02
BLOCK = 4
NPATH = 20000
HORIZONS = {"1년": 52, "2년": 104, "3년": 156}


def weekly(eq):
    w = eq["eq"].resample("W-FRI").last().dropna()
    return w.pct_change().dropna()


def simulate(r, seed):
    rng = np.random.default_rng(seed)
    r = r.to_numpy()
    n = len(r)
    nblk = int(np.ceil(max(HORIZONS.values()) / BLOCK))
    starts = rng.integers(0, n - BLOCK + 1, (NPATH, nblk))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(NPATH, -1)
    paths = np.cumprod(1 + r[idx], axis=1)
    out = {}
    for lab, h in HORIZONS.items():
        v = paths[:, h - 1]
        dd = (paths[:, :h] / np.maximum.accumulate(paths[:, :h], axis=1) - 1).min(1)
        out[lab] = {"p5": np.percentile(v, 5), "p25": np.percentile(v, 25), "p50": np.median(v),
                    "p75": np.percentile(v, 75), "p95": np.percentile(v, 95), "mean": v.mean(),
                    "loss_prob": (v < 1).mean(), "mdd_median": np.median(dd), "mdd_p5": np.percentile(dd, 5)}
    return out


def main():
    E, _, _ = pf.h1_series()
    _, c = pf.closure_series(5)
    cal = pd.Index(sorted(c["date"].unique()))
    cal = cal[(cal >= pf.START) & (cal <= pf.END)]
    E_ = E[(E.index >= pf.START) & (E.index <= pf.END)]
    c = c[(c["date"] >= pf.START) & (c["date"] <= pf.END)]
    H1 = core_net(c, 5, slip=0.0005, tax=0.0020)
    H2 = core_net(c, 5, slip=0.0010, tax=0.0020)
    H3 = H2 - 0.5 * H2.mean()                               # 회당 평균을 절반으로(분포 모양은 유지)
    Z = pd.Series(0.0, index=E_.index)
    sc = {
        "S1 백테스트 그대로": pf.combine(cal, E_, H1, cash=CASH, pre_hol=True),
        "S2 체결이 나쁨(편도 0.10%)": pf.combine(cal, E_, H2, cash=CASH, pre_hol=True),
        "S3 비관(엣지 절반, 위성 0)": pf.combine(cal, Z, H3, cash=CASH, pre_hol=True),
    }
    rows = []
    for i, (nm, df) in enumerate(sc.items()):
        r = weekly(df)
        for lab, v in simulate(r, i).items():
            rows.append({"scenario": nm, "horizon": lab, **v, "hist_weekly_mean_%": r.mean() * 100})
    r0 = weekly(sc["S1 백테스트 그대로"])
    r0 = r0[r0.index < pf.NXT_CUT]
    for lab, v in simulate(r0, 9).items():
        rows.append({"scenario": "S0 참고: S1, NXT 전(~2025-02)만", "horizon": lab, **v, "hist_weekly_mean_%": r0.mean() * 100})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(pf.OUT, "projection.csv"), index=False, encoding="utf-8-sig")
    show = res.copy()
    for k in ("p5", "p25", "p50", "p75", "p95", "mean"):
        show[k] = (show[k] * INIT).round(-3).astype(int)
    for k in ("loss_prob", "mdd_median", "mdd_p5"):
        show[k] = (show[k] * 100).round(1)
    pd.set_option("display.width", 250)
    print(show.drop(columns="hist_weekly_mean_%").to_string(index=False))


if __name__ == "__main__":
    main()
