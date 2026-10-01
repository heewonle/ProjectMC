# -*- coding: utf-8 -*-
"""보유기간 연구 그림 — results/figs/hold_*.png"""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RESULTS

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
R = os.path.join(RESULTS, "holding")
FIG = os.path.join(RESULTS, "figs")


def main():
    es = pd.read_csv(os.path.join(R, "event_horizon.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    show = ["재무 BCD 상위 20% + 추세", "재무 BCD 상위 50", "12-1 모멘텀 상위 10%", "새 추세 시작(200일선 돌파)"]
    for ax, half in zip(axes[:2], ("설계 2017-21", "검증 2022-26")):
        for s in show:
            x = es[(es["구간"] == half) & (es["신호"] == s)]
            ax.plot(x["보유개월"], x["유니버스초과"] * 100, "o-", ms=3, label=s)
        ax.axhline(0, color="k", lw=.6)
        ax.set_title(f"같은 유니버스 대비 누적 초과 — {half}", fontsize=10)
        ax.set_xlabel("보유 개월")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("누적 초과수익 (%)")
    axes[0].legend(fontsize=7.5)
    k = pd.read_csv(os.path.join(R, "trend_survival.csv"))
    axes[2].plot(k["개월"], k["생존"], "o-", ms=3, color="#C44E52")
    axes[2].axhline(0.5, color="gray", lw=.6, ls="--")
    axes[2].set_title("200일선 추세의 생존곡선 (중앙 수명 3개월)", fontsize=10)
    axes[2].set_xlabel("추세 시작 후 개월")
    axes[2].set_ylabel("아직 추세인 비율")
    axes[2].set_xlim(0, 24)
    axes[2].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hold_1_horizon.png"))
    plt.close(fig)

    t = pd.read_csv(os.path.join(R, "exit_rules.csv"))
    x = t[(t["진입"] == "재무 상위 20% + 추세(신규 편입)") & (t["구간"] != "전체")]
    v = x.pivot(index="청산", columns="구간", values="유니버스초과_연") * 100
    v = v.sort_values("검증 2022-26")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(v))
    ax.barh(y - .2, v["설계 2017-21"], .4, label="설계 2017-21")
    ax.barh(y + .2, v["검증 2022-26"], .4, label="검증 2022-26")
    ax.set_yticks(y, v.index, fontsize=8.5)
    ax.axvline(0, color="k", lw=.6)
    ax.set_xlabel("같은 유니버스 대비 연 초과 (%p, 비용 후)")
    ax.set_title("청산 규칙 비교 — 재무 상위 20% + 추세 신규 편입 종목", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=.25, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "hold_2_exits.png"))
    plt.close(fig)
    print("results/figs/hold_1~2.png")


if __name__ == "__main__":
    main()
