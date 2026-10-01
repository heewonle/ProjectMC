# -*- coding: utf-8 -*-
"""펀더멘털 연구 그림 — results/figs/fund_*.png"""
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
R = os.path.join(RESULTS, "fundamental")
FIG = os.path.join(RESULTS, "figs")
os.makedirs(FIG, exist_ok=True)


def fig_quintiles():
    q = pd.read_csv(os.path.join(R, "lens_quintiles.csv"))
    q = q[q["구간"] != "전체"]
    lens = q["렌즈"].unique()
    fig, axes = plt.subplots(1, len(lens), figsize=(12, 3.4), sharey=True)
    for ax, l in zip(axes, lens):
        x = q[q["렌즈"] == l]
        for i, (h, col) in enumerate((("설계 2017-21", "#4C72B0"), ("검증 2022-26", "#DD8452"))):
            v = x[x["구간"] == h][["Q1", "Q2", "Q3", "Q4", "Q5"]].values[0] * 100
            ax.bar(np.arange(5) + (i - .5) * .38, v, .38, color=col, label=h)
        ax.axhline(0, color="k", lw=.6)
        ax.set_xticks(range(5), ["Q1\n나쁨", "Q2", "Q3", "Q4", "Q5\n좋음"], fontsize=8)
        ax.set_title(l, fontsize=10)
        ax.grid(alpha=.25, axis="y")
    axes[0].set_ylabel("익월 평균 수익 (%/월, 비용 전)")
    axes[0].legend(fontsize=8)
    fig.suptitle("투자자의 네 질문 — 점수 5분위별 다음 달 수익", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fund_1_lenses.png"))
    plt.close(fig)


def fig_equity():
    c = pd.read_csv(os.path.join(R, "risk_curves_BCD_50.csv"), index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for col, lab, st in (("기본(동일가중)", "모델: 안정+성장+저평가 상위 50", "-"),
                         ("시장 국면(200일선 아래 50%)", "모델 + 국면 관리", "-"),
                         ("KOSPI", "KOSPI 지수", "--")):
        s = c[col].dropna()
        ax.plot(s.index, s / s.iloc[0], st, lw=1.4, label=lab)
    ax.axvline(pd.Timestamp("2021-12-31"), color="gray", lw=.8)
    ax.text(pd.Timestamp("2022-01-15"), ax.get_ylim()[1] * .93, "검증구간 →", fontsize=8.5, color="gray")
    ax.set_yscale("log")
    ax.set_ylabel("자산 (시작=1, 로그)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=.25)
    ax.set_title("최종 모델 일별 시뮬레이션 (비용 후, 2017-04 ~ 2026-08)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fund_2_equity.png"))
    plt.close(fig)


def fig_yearly():
    y = pd.read_csv(os.path.join(R, "robust_yearly.csv"), index_col=0)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = .27
    for i, (col, lab) in enumerate((("모델", "모델"), ("유니버스EW", "유니버스 동일가중"), ("KOSPI", "KOSPI"))):
        ax.bar(np.arange(len(y)) + (i - 1) * w, y[col] * 100, w, label=lab)
    ax.set_xticks(range(len(y)), y.index.astype(str))
    ax.axhline(0, color="k", lw=.6)
    ax.set_ylabel("연 수익 (%)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=.25, axis="y")
    ax.set_title("연도별(결과월 기준) — 유니버스는 10개 연도 중 9번 이겼고, 2025~26 대형 반도체 장세에서 KOSPI 에 크게 졌다",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fund_3_yearly.png"))
    plt.close(fig)


if __name__ == "__main__":
    fig_quintiles()
    fig_equity()
    fig_yearly()
    print("results/figs/fund_1~3.png")
