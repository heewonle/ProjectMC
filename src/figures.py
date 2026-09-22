# -*- coding: utf-8 -*-
"""보고서용 그림 생성."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, INTERIM
from engine import load_prices
from engine_ratio import trade_returns, portfolio
from strategies_daily import build_all, load_cand
from benchmarks import index_series

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130
from matplotlib.ticker import FuncFormatter

def _won(v, _=None):
    """로그축 눈금을 원 단위 평문으로 (mathtext 마이너스 글리프 깨짐 회피)."""
    if v >= 1e8: return f"{v/1e8:.0f}억"
    if v >= 1e4: return f"{v/1e4:,.0f}만"
    if v >= 1:   return f"{v:,.0f}"
    return f"{v:.2g}"

def _mult(v, _=None):
    if v >= 1: return f"{v:,.0f}배"
    return f"{v:.2g}배"

def _plain(ax, fmt):
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
FIG = os.path.join(RESULTS, "figs")
os.makedirs(FIG, exist_ok=True)
START, END = "2024-01-02", "2026-09-21"
C = dict(bad="#c0392b", mid="#e67e22", good="#27ae60", bm="#2c3e50", bm2="#7f8c8d")


def fig1_equity():
    px = load_prices()
    c = load_cand("RVOL급증", topn=20)
    S = build_all(c)
    pick = {"D3.급등주 종가베팅": C["good"], "D2.종가베팅(오버나이트)": "#16a085",
            "D1.시가매수-종가매도(장중)": C["mid"], "A1.변동성돌파 K=0.5": C["bad"],
            "A4.전일고가 돌파": "#8e44ad"}
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ends = []
    for nm, col in pick.items():
        tr = trade_returns(S[nm], px)
        eq, _, _ = portfolio(tr, topn=10, col="net_ret", start=START, end=END)
        ax.plot(eq.index, eq.values, lw=1.7, color=col, label=nm)
        ends.append((eq.index[-1], eq.iloc[-1], col, nm))
    ks = index_series("KOSPI"); ks = ks[(ks.index >= START) & (ks.index <= END)]
    kv = 100000 * ks / ks.iloc[0]
    ax.plot(kv.index, kv.values, lw=2.4, color=C["bm"], ls="--", label="KOSPI 그냥 보유")
    ends.append((kv.index[-1], kv.iloc[-1], C["bm"], "KOSPI"))
    ax.axhline(100000, color="k", lw=1.0, alpha=.6)
    ax.text(kv.index[3], 108000, "원금 10만원", fontsize=8.5, color="k", alpha=.7)
    ax.set_yscale("log"); ax.set_ylim(200, 1.2e6)
    ax.set_ylabel("자산 (원, 로그축)"); _plain(ax, _won)
    for x, y, col, nm in ends:
        ax.annotate(_won(max(y, 210)), xy=(x, max(y, 210)), xytext=(6, 0),
                    textcoords="offset points", fontsize=8, color=col, va="center")
    ax.set_title("단타 기법별 자산곡선 — 초기자금 10만원 (2024.01~2026.09, 거래비용 반영)")
    ax.legend(fontsize=8.5, loc="lower left", framealpha=.92); ax.grid(alpha=.25)
    ax.margins(x=.06)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig1_equity.png")); plt.close(fig)


def fig2_decomp():
    d = pd.read_parquet(os.path.join(INTERIM, "candidates.parquet"))
    d = d[d.date.between(START, END)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, (rc, lab) in zip(axes, [("rank_rvol", "거래량 급증 상위 20종목"),
                                    ("rank_val", "거래대금 상위 20종목")]):
        t = d[d[rc] <= 20].copy()
        t["overnight"] = t.open / t.p_close - 1
        t["intraday"] = t.close / t.open - 1
        on = t.groupby("date")["overnight"].mean()
        it = t.groupby("date")["intraday"].mean()
        ax.plot(on.index, (1 + on).cumprod(), color=C["good"], lw=1.7,
                label=f"오버나이트 보유 (전일종가→시가)  일평균 {on.mean():+.3%}")
        ax.plot(it.index, (1 + it).cumprod(), color=C["bad"], lw=1.7,
                label=f"장중 보유 (시가→종가)  일평균 {it.mean():+.3%}")
        ax.set_yscale("log"); ax.axhline(1, color="k", lw=.8, alpha=.5); _plain(ax, _mult)
        ax.set_title(lab, fontsize=10.5); ax.legend(fontsize=8); ax.grid(alpha=.25)
        ax.set_ylabel("누적 배수 (비용 前, 로그축)")
    fig.suptitle("수익은 전부 '장 시작 갭'에서 나온다 — 장중 구간은 체계적 마이너스", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_decomp.png")); plt.close(fig)


def fig3_timeofday():
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    w = 0.38
    for i, uni in enumerate(["RVOL급증", "거래대금상위"]):
        t = pd.read_csv(os.path.join(RESULTS, f"timeofday_{uni}.csv"), index_col=0)
        x = np.arange(len(t))
        ax.bar(x + (i - .5) * w, t["mean"] * 100, w,
               color=[C["good"], C["bad"]][i], alpha=.85,
               label={"RVOL급증": "거래량 급증 상위20", "거래대금상위": "거래대금 상위20"}[uni])
        ax.set_xticks(x); ax.set_xticklabels(t.index)
    ax.axhline(0, color="k", lw=.9)
    ax.set_ylabel("시간대 평균 수익률 (%)")
    ax.set_title("장중 시간대별 평균 수익률 (60분봉, 2024.01~2026.09, 비용 前)")
    ax.legend(fontsize=9); ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_timeofday.png")); plt.close(fig)


def fig4_slippage():
    d = pd.read_csv(os.path.join(RESULTS, "sensitivity_slippage.csv"))
    d = d[(d.유니버스 == "RVOL급증") & d.전략.isin(
        ["D3.급등주 종가베팅", "D2.종가베팅(오버나이트)", "D1.시가매수-종가매도(장중)"])]
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for nm, g in d.groupby("전략"):
        g = g.sort_values("슬리피지")
        ax.plot(g["슬리피지"], g["최종자산"], marker="o", lw=1.8, label=nm)
    ax.axhline(100000, color="k", ls="--", lw=1, label="원금 10만원")
    ax.set_yscale("log"); ax.set_ylabel("1년 9개월 뒤 자산 (원, 로그축)"); _plain(ax, _won)
    ax.set_xlabel("편도 슬리피지 가정")
    ax.set_title("유일하게 남는 '종가베팅'도 체결 품질에 전적으로 의존")
    ax.legend(fontsize=8.5); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_slippage.png")); plt.close(fig)


def fig5_ranking():
    d = pd.read_csv(os.path.join(RESULTS, "ratio_results.csv"))
    d = d[(d.유니버스 == "RVOL급증") & (d.비용 == "비용後")].copy()
    h = pd.read_csv(os.path.join(RESULTS, "hourly_results.csv"))
    h = h[(h.유니버스 == "RVOL급증") & (h.비용 == "비용後")][["전략", "일평균수익률"]]
    d = pd.concat([d[["전략", "일평균수익률"]], h]).sort_values("일평균수익률")
    fig, ax = plt.subplots(figsize=(9.5, 7.4))
    col = [C["good"] if v > 0 else C["bad"] for v in d["일평균수익률"]]
    ax.barh(d["전략"], d["일평균수익률"] * 100, color=col, alpha=.85)
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("1회 매매당 평균 수익률 (%, 거래비용 반영)")
    ax.set_title("검증한 25개 단타 기법 — 1회 매매당 기대수익 (2024.01~2026.09)")
    ax.grid(alpha=.25, axis="x"); ax.tick_params(labelsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_ranking.png")); plt.close(fig)


if __name__ == "__main__":
    for f in (fig1_equity, fig2_decomp, fig3_timeofday, fig4_slippage, fig5_ranking):
        f(); print("ok", f.__name__, flush=True)


# ── 후속 연구 그림 ──────────────────────────────────────────────────────

def fig6_regime():
    """2015~2026 연도별 오버나이트 vs 장중 — 레짐 의존성 검정."""
    d = pd.read_csv(os.path.join(RESULTS, "regime.csv"))
    d = d[d["구분"] == "RVOL급증 상위20"].sort_values("연도")
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(d)); w = 0.38
    ax.bar(x - w/2, d["오버나이트"]*100, w, color=C["good"], alpha=.9, label="오버나이트 (전일종가→시가)")
    ax.bar(x + w/2, d["장중"]*100, w, color=C["bad"], alpha=.9, label="장중 (시가→종가)")
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(y)}\n{'약세' if s=='약세' else ('강세' if s=='강세' else '보합')}"
                        for y, s in zip(d["연도"], d["장세"])], fontsize=8.5)
    for i, s in enumerate(d["장세"]):
        if s == "약세":
            ax.axvspan(i-.5, i+.5, color="#34495e", alpha=.10, zorder=0)
    ax.set_ylabel("일평균 수익률 (%, 비용 前)")
    ax.set_title("12년 내내 같은 구조 — 장중은 12/12개년 마이너스 (회색=약세장)")
    ax.legend(fontsize=9); ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_regime.png")); plt.close(fig)


def fig7_multires():
    """봉 해상도별 ORB 성과 — 해상도가 결론을 바꾸는가."""
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    order = ["5m", "15m", "30m", "1h"]
    for uni, col, mk in (("RVOL급증", C["bad"], "o"), ("거래대금상위", C["mid"], "s")):
        p = os.path.join(RESULTS, f"multires_{uni}.csv")
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        for exp, ls in (("A. 레인지=봉길이", "-"), ("A. 레인지=봉길이(논문식 손절)", "--")):
            x = d[d["실험"] == exp].set_index("해상도").reindex(order).dropna(subset=["비용後"])
            lab = f"{uni} · {'논문식 손절' if '손절' in exp else '무손절'}"
            ax.plot(range(len(x)), x["비용後"]*100, ls, marker=mk, color=col, lw=1.8,
                    alpha=.95 if ls == "-" else .55, label=lab)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["5분봉", "15분봉", "30분봉", "60분봉"])
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("1회 매매당 평균 수익률 (%, 비용 후)")
    ax.set_title("ORB는 5분봉에서도 음수 — 봉 해상도는 원인이 아니다\n(2026-06-26~09-21, 약 60거래일)",
                 fontsize=11)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig7_multires.png")); plt.close(fig)


def fig8_overnight():
    """오버나이트 프리미엄의 장기 지속성과 체결비용 민감도."""
    d = pd.read_csv(os.path.join(RESULTS, "overnight_longrun.csv"))
    d = d[d["구분"] == "미체결무시"].sort_values("연도")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    ax.bar(d["연도"], d["일평균_비용前"]*100, color=C["good"], alpha=.9)
    for i, (y, k) in enumerate(zip(d["연도"], d["KOSPI"])):
        if k < -0.05:
            ax.axvspan(y-.5, y+.5, color="#34495e", alpha=.12, zorder=0)
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("일평균 수익률 (%, 비용 前)")
    ax.set_title("오버나이트 프리미엄: 12/12개년 양수\n(회색=약세장)", fontsize=10.5)
    ax.grid(alpha=.25, axis="y"); ax.tick_params(labelsize=8.5)
    ax = axes[1]
    for c_, col in (("잔여0.00%", "#16a085"), ("잔여0.05%", C["good"]),
                    ("잔여0.10%", C["mid"]), ("잔여0.20%", C["bad"])):
        ax.plot(d["연도"], d[c_]*100, marker="o", ms=4, lw=1.7, color=col, label=c_)
    ax.axhline(0, color="k", lw=1)
    ax.set_yscale("symlog", linthresh=10)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
    ax.set_ylabel("연 수익률 (%, symlog)")
    ax.set_title("체결 제약을 빼고 보면 마찰에 둔감해 보인다\n(제약을 넣은 결과는 fig9)", fontsize=10.5)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25); ax.tick_params(labelsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig8_overnight.png")); plt.close(fig)


def fig9_frictions():
    """실측 마찰 모델 — 오버나이트 프리미엄은 살 수 없는 종목이 만든다."""
    d = pd.read_csv(os.path.join(RESULTS, "overnight_longrun.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    ax = axes[0]
    dec = pd.read_csv(os.path.join(RESULTS, "decomp_등락구간.csv"), index_col=0)
    dec2 = pd.read_csv(os.path.join(RESULTS, "decomp_등락구간_체결가능.csv"), index_col=0)
    x = np.arange(len(dec)); w = 0.38
    ax.bar(x - w/2, dec["평균"]*100, w, color=C["bad"], alpha=.9, label="전체 (상한가 포함)")
    ax.bar(x + w/2, dec2.reindex(dec.index)["평균"]*100, w, color=C["good"], alpha=.9,
           label="실제 매수 가능한 것만")
    ax.set_xticks(x); ax.set_xticklabels(dec.index, fontsize=8.5, rotation=20)
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("익일 오버나이트 수익률 (%, 비용 前)")
    ax.set_title("프리미엄은 상한가 종목이 만든다\n그런데 그 종목은 종가에 살 수 없다", fontsize=10.5)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25, axis="y")

    ax = axes[1]
    for lab, col, mk in (("미체결무시", C["bad"], "o"), ("체결가능만", C["good"], "s")):
        g = d[d["구분"] == lab].sort_values("연도")
        ax.plot(g["연도"], g["잔여0.05%"]*100, marker=mk, lw=1.8, color=col, ms=5,
                label=f"{lab} (잔여마찰 0.05%)")
    ax.axhline(0, color="k", lw=1.2)
    ax.set_yscale("symlog", linthresh=20)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, p: ""))
    ax.set_ylabel("연 수익률 (%, symlog)")
    ax.set_title("체결 제약을 넣으면 12년 중 4년만 흑자\n(넣지 않으면 12/12 흑자)", fontsize=10.5)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25); ax.tick_params(labelsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig9_frictions.png")); plt.close(fig)


def fig10_friday():
    """금요일 효과 — 위약검정 · 자산곡선 · 마찰 민감도."""
    pl = pd.read_csv(os.path.join(RESULTS, "friday_final_placebo.csv"))
    yr = pd.read_csv(os.path.join(RESULTS, "friday_final_yearly.csv"))
    eq = pd.read_csv(os.path.join(RESULTS, "friday_final_equity.csv"),
                     index_col=0, header=None, names=["date", "equity"], skiprows=1)
    eq.index = pd.to_datetime(eq.index)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    ax = axes[0]
    col = [C["good"] if v > 0 else C["bad"] for v in pl["평균"]]
    ax.bar(pl["매수요일"], pl["평균"]*100, color=col, alpha=.9)
    for i, (v, t) in enumerate(zip(pl["평균"], pl["t값"])):
        ax.text(i, v*100/2, f"t={t:.1f}", ha="center", va="center",
                fontsize=8.5, color="white", fontweight="bold")
    ax.axhline(0, color="k", lw=1)
    ax.margins(y=.12)
    ax.set_ylabel("1회 매매 평균 수익률 (%, 비용 후)")
    ax.set_title("요일 위약검정 — 금요일만 양수\n(2015~2026, 551회)", fontsize=10.5)
    ax.grid(alpha=.25, axis="y")

    ax = axes[1]
    ax.plot(eq.index, eq["equity"], lw=1.8, color=C["good"], label="금요일 전략 (3종목)")
    ks = index_series("KOSPI", start="20141201")
    ks = ks[ks.index >= eq.index[0]]
    ax.plot(ks.index, 100000 * ks / ks.iloc[0], lw=2, ls="--", color=C["bm"],
            label="KOSPI 그냥 보유")
    ax.axhline(100000, color="k", lw=.9, alpha=.6)
    ax.set_yscale("log"); _plain(ax, _won)
    ax.set_ylabel("자산 (원, 로그축)")
    ax.set_title("10만원 → 149만원 (KOSPI 36만원)\nMDD -12.8%, 11/12개년 흑자", fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper left"); ax.grid(alpha=.25)

    ax = axes[2]
    sl = ["0.00%", "0.05%", "0.10%", "0.20%", "0.30%", "0.50%"]
    ann = [28.06, 21.57, 15.41, 4.01, -6.26, -23.87]
    col = [C["good"] if v > 0 else C["bad"] for v in ann]
    ax.bar(range(len(sl)), ann, color=col, alpha=.9)
    ax.set_xticks(range(len(sl))); ax.set_xticklabels(sl, fontsize=9)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("편도 잔여마찰 가정")
    ax.set_ylabel("연환산 수익률 (%)")
    ax.set_title("주 1회 매매라 마찰에 견딘다\n0.3%부터 음수", fontsize=10.5)
    ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig10_friday.png")); plt.close(fig)


def fig11_validation():
    """전진분석 · 파라미터 격자 · 타 시장 재현."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (1) 전진분석 표본외 연수익
    ty = pd.read_csv(os.path.join(RESULTS, "walkforward_yearly.csv"))
    ax = axes[0]
    x = np.arange(len(ty)); w = 0.38
    ax.bar(x - w/2, ty["연수익"]*100, w, color=C["good"], alpha=.9, label="전략 (표본외)")
    ax.bar(x + w/2, ty["KOSPI"]*100, w, color=C["bm"], alpha=.7, label="KOSPI")
    ax.set_xticks(x); ax.set_xticklabels(ty["연도"].astype(int), fontsize=8.5, rotation=45)
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("연수익률 (%)")
    ax.set_title("전진분석 — 요일 선택까지 매년 재적합\n9/9개년 표본외 흑자, 9/9 금요일 선택",
                 fontsize=10.5)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25, axis="y")

    # (2) 파라미터 격자 히트맵
    g = pd.read_csv(os.path.join(RESULTS, "walkforward_grid.csv"), index_col=0)
    ax = axes[1]
    im = ax.imshow(g.values, cmap="RdYlGn", vmin=-7, vmax=7, aspect="auto")
    ax.set_xticks(range(len(g.columns))); ax.set_xticklabels(g.columns, fontsize=9)
    ax.set_yticks(range(len(g.index))); ax.set_yticklabels(g.index, fontsize=9)
    for i in range(len(g.index)):
        for j in range(len(g.columns)):
            ax.text(j, i, f"{g.values[i, j]:+.1f}", ha="center", va="center",
                    fontsize=9, color="black")
    ax.set_xlabel("종목수"); ax.set_ylabel("매수 요일")
    ax.set_title("파라미터 격자 t값 — 봉우리가 아니라 평원\n금요일 행 전체가 +5 이상", fontsize=10.5)

    # (3) 타 시장 비교
    kr = pd.read_csv(os.path.join(RESULTS, "crossmarket_kr.csv"), index_col=0)
    us = pd.read_csv(os.path.join(RESULTS, "crossmarket_us.csv"), index_col=0)
    ax = axes[2]
    x = np.arange(5); w = 0.38
    ax.bar(x - w/2, kr["평균"].values*100, w, color=C["good"], alpha=.9, label="한국")
    ax.bar(x + w/2, us["평균"].values*100, w, color=C["mid"], alpha=.9, label="미국")
    ax.set_xticks(x); ax.set_xticklabels(["월", "화", "수", "목", "금"])
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("오버나이트 평균 수익률 (%)")
    ax.set_title("타 시장 재현 — 금요일 우위는 양쪽 다\n다만 미국은 기저선이 음수라 수익 불가",
                 fontsize=10.5)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig11_validation.png")); plt.close(fig)


def fig12_causal():
    """인과 규명 — 금요일이 아니라 '휴장 일수'가 전부다."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (1) 휴장일수 vs 오버나이트 — 원점을 지나는 직선
    t = pd.read_csv(os.path.join(RESULTS, "closure_bydays.csv"))
    ax = axes[0]
    ok = t["건수"] >= 100
    ax.scatter(t.loc[ok, "mkt_days"], t.loc[ok, "평균"]*100,
               s=np.sqrt(t.loc[ok, "건수"])*3, color=C["good"], alpha=.85, zorder=3,
               label="실제 관측 (원 크기=표본수)")
    xs = np.linspace(0, 6.5, 50)
    ax.plot(xs, 0.214*xs, ls="--", lw=1.8, color=C["bm"],
            label="적합: 0.214% × 휴장일수")
    for _, r in t[ok].iterrows():
        ax.annotate(f"{int(r['mkt_days'])}일", (r["mkt_days"], r["평균"]*100),
                    xytext=(5, -10), textcoords="offset points", fontsize=8)
    ax.axhline(0, color="k", lw=.9); ax.set_xlim(0, 6.6)
    ax.set_xlabel("실제 휴장 달력일수"); ax.set_ylabel("오버나이트 평균 수익률 (%)")
    ax.set_title("프리미엄은 휴장 일수에 정비례한다\n절편 +0.011% (t=0.41, 무의미)", fontsize=10.5)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25)

    # (2) 요일 더미 — 통제 전후
    ax = axes[1]
    raw = pd.read_csv(os.path.join(RESULTS, "causal_dummies.csv"))
    x = np.arange(len(raw)); w = 0.38
    ax.bar(x - w/2, raw["통제전"]*100, w, color=C["bad"], alpha=.9, label="휴장일수 통제 전")
    ax.bar(x + w/2, raw["통제후"]*100, w, color=C["good"], alpha=.9, label="휴장일수 통제 후")
    ax.set_xticks(x); ax.set_xticklabels(raw["요일"])
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("금요일 대비 차이 (%p)")
    ax.set_title("휴장일수를 통제하면 요일 효과가 사라진다\n네 요일 모두 t<1.5", fontsize=10.5)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25, axis="y")

    # (3) 가설 판정 요약
    ax = axes[2]
    sp = pd.read_csv(os.path.join(RESULTS, "causal_spillover.csv"))
    x = np.arange(5); w = 0.38
    ax.bar(x - w/2, sp["단순평균"]*100, w, color=C["mid"], alpha=.9, label="원래 평균")
    ax.bar(x + w/2, sp["통제후알파"]*100, w, color=C["good"], alpha=.9,
           label="미국장 통제 후 알파")
    ax.set_xticks(x); ax.set_xticklabels(sp["매수요일"])
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("오버나이트 수익률 (%)")
    ax.set_title("미국장 스필오버로는 설명 안 된다\n통제 후 금요일 알파 +0.68% (t=12.2)", fontsize=10.5)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig12_causal.png")); plt.close(fig)


def fig13_puzzle():
    """수수께끼 해소 — 주말 프리미엄은 '당일 상승폭'에 붙고, 두 시장에서 재현된다."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # (1) RVOL별 평일 vs 주말 갭
    t = pd.read_csv(os.path.join(RESULTS, "puzzle_rvol.csv"))
    ax = axes[0]
    x = np.arange(len(t)); w = 0.38
    ax.bar(x - w/2, t["평일1일"]*100, w, color=C["bm2"], alpha=.9, label="평일 (1일 휴장)")
    ax.bar(x + w/2, t["주말3일"]*100, w, color=C["good"], alpha=.9, label="주말 (3일 휴장)")
    ax.set_xticks(x); ax.set_xticklabels(t["구간"], fontsize=8.5, rotation=20)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("RVOL (당일 거래대금 / 20일 평균)")
    ax.set_ylabel("오버나이트 수익률 (%)")
    ax.set_title("주말 갭만 RVOL과 함께 커진다\n평일 갭은 오히려 줄어든다", fontsize=10.5)
    ax.legend(fontsize=8.5); ax.grid(alpha=.25, axis="y")

    # (2)(3) 당일 상승폭별 — 한국 / 미국
    for ax, f, lab in ((axes[1], "puzzle_kr_move.csv", "한국"),
                       (axes[2], "puzzle_us_move.csv", "미국")):
        t = pd.read_csv(os.path.join(RESULTS, f))
        x = np.arange(len(t)); w = 0.38
        ax.bar(x - w/2, t["평일"]*100, w, color=C["bm2"], alpha=.9, label="평일")
        ax.bar(x + w/2, t["주말"]*100, w, color=C["good"], alpha=.9, label="주말")
        ax.plot(x, t["차이"]*100, marker="o", ms=5, lw=1.8, color=C["bad"],
                label="차이 (주말 - 평일)")
        ax.set_xticks(x); ax.set_xticklabels(t["bin"], fontsize=8, rotation=25)
        ax.axhline(0, color="k", lw=1)
        ax.set_xlabel("당일 등락률")
        ax.set_ylabel("오버나이트 수익률 (%)")
        ax.set_title(f"{lab} — 크게 오를수록 주말 프리미엄이 커진다\n"
                     f"{'교차항 +2.17%p (t=7.4)' if lab=='한국' else '교차항 +1.17%p (t=4.4)'}",
                     fontsize=10.5)
        ax.legend(fontsize=8); ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig13_puzzle.png")); plt.close(fig)


def fig14_attention():
    """주목도 가설의 정제 — 휴장은 '의외성'이 아니라 '기존 추세'를 증폭한다."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    d = pd.read_csv(os.path.join(RESULTS, "attention_2d.csv"))
    p = d.pivot(index="today", columns="prior", values="프리미엄") * 100
    p = p.reindex(["+5~10%", "+10~20%", "+20%↑"])[["직전 하락", "조용", "직전 상승"]]
    ax = axes[0]
    im = ax.imshow(p.values, cmap="RdYlGn", vmin=-1.3, vmax=1.3, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(p.columns, fontsize=9.5)
    ax.set_yticks(range(3)); ax.set_yticklabels(p.index, fontsize=9.5)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{p.values[i, j]:+.2f}%p", ha="center", va="center",
                    fontsize=10, color="black")
    ax.set_xlabel("직전 4일 추세"); ax.set_ylabel("당일 상승폭")
    ax.set_title("주말 프리미엄 = 당일 상승 × 직전 추세\n직전에 빠지던 종목은 오히려 음수",
                 fontsize=10.5)

    f = pd.read_csv(os.path.join(RESULTS, "attention_freshness.csv"))
    ax = axes[1]
    col = [C["good"] if v > 0 else C["bad"] for v in f["프리미엄"]]
    ax.bar(range(len(f)), f["프리미엄"]*100, color=col, alpha=.9)
    ax.set_xticks(range(len(f))); ax.set_xticklabels(f["상승시점"], fontsize=9)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("+10% 상승이 있었던 시점")
    ax.set_ylabel("주말 프리미엄 (%p)")
    ax.set_title("당일 상승에서만 프리미엄이 나온다\n(단, 당일 등락과 교란 — §4.18 참조)",
                 fontsize=10.5)
    ax.grid(alpha=.25, axis="y")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig14_attention.png")); plt.close(fig)
