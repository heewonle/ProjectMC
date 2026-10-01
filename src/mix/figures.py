# -*- coding: utf-8 -*-
"""혼합 연구 그림 — results/figs/mix_*.png"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streams import load, OUT        # noqa: E402
from mix import mix                  # noqa: E402

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
FIG = os.path.join(os.path.dirname(OUT), "figs")


def main(tr=False):
    suf, strat, idx = ("_tr", "재무모델 TR", "KOSPI200 TR") if tr else ("", "재무모델", "KOSPI")
    g = pd.read_csv(os.path.join(OUT, f"mix_fixed{suf}.csv"))
    g = g[(g["전략"] == strat) & (g["재조정"] == "M")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for h, st in (("설계 2017-21", "o-"), ("검증 2022-26", "s-"), ("전체", "k^--")):
        x = g[g["구간"] == h]
        axes[0].plot(x["지수비중"] * 100, x["샤프"], st, ms=4, label=h)
        axes[1].plot(x["지수비중"] * 100, x["MDD"] * 100, st, ms=4, label=h)
    axes[0].axvspan(50, 60, color="gold", alpha=.25)
    axes[1].axvspan(50, 60, color="gold", alpha=.25)
    axes[0].set_title("샤프 — 설계 최적(0%)은 검증에서 최악", fontsize=10)
    axes[1].set_title("최대낙폭 (%)", fontsize=10)
    for a in axes[:2]:
        a.set_xlabel("지수 비중 (%)")
        a.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    d = load()
    for w, lab in ((0, "재무모델 100%"), (0.6, "재무모델 40% + 지수 60%"), (1, f"{idx} 100%")):
        r = mix(d[strat], d[idx], w, "B")
        eq = (1 + r).cumprod()
        axes[2].plot(eq.index.to_timestamp(), eq, label=lab, lw=1.4)
    axes[2].set_yscale("log")
    axes[2].axvline(pd.Timestamp("2022-01-01"), color="gray", lw=.8)
    axes[2].set_title("자산 곡선 (월, 비용 후, ±10%p 띠 재조정)", fontsize=10)
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=.25)
    fig.tight_layout()
    if tr:
        fig.suptitle("배당 포함 (전략: DART 배당 복원, 지수: KOSPI200 TR)", fontsize=10)
        fig.tight_layout()
    name = "mix_2_tr.png" if tr else "mix_1.png"
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("results/figs/" + name)


if __name__ == "__main__":
    main("--tr" in sys.argv)
