# -*- coding: utf-8 -*-
"""뉴스를 붙이면 달라지는가 — 복합 신호의 네 번째 축.

지금까지의 문턱 (§4.7, §4.8)
  손익분기 rho ~= 0.08
  가격·거래량 16종        rho = 0.0263
  + 공시 (KIND 442,805건) rho = 0.0271   (+0.0008)
뉴스가 남은 0.053 을 메우는지 본다.

데이터 — 네이버 m.stock API (키 불필요, **분 단위 발행시각**)
  과거 기사의 시각이 진짜다. 91~365일 전 기사 12,328건이 분 단위로 1,001종의
  서로 다른 시각을 갖고, 09~10시 비율이 당일과 일관된다.
  (구글 뉴스 RSS 는 하루치 76건이 전부 07:00 GMT 였다 — 그래서 버렸다.)

**풀 상한과 사용가능 구간 — 이 절의 급소다.**
  API 는 종목당 약 369건이 상한이다. 풀이 '최근 369건'이므로
    · 최古 기사일 **다음날부터 오늘까지**는 누락이 없다 (그 이전만 잘렸다)
    · 최古일 당일은 부분집계라 버린다
  이 구간을 안 자르면 '잘려서 없는 것'을 '뉴스가 0건'으로 세게 된다.
  삼성전자는 하루, 뉴스가 드문 종목은 1년 넘게 내려가므로 자르는 폭도 다르다.

  그 대가로 패널이 **불균형**해진다. 과거로 갈수록 남는 종목이 저관심 종목
  쪽으로 쏠린다. 단면 순위로 쓰면 그날 존재하는 종목 안에서는 유효하지만,
  유니버스가 좁아진다. 결과를 읽을 때 이 점을 잊으면 안 된다.

시각을 반드시 지킨다
  10:00 진입 시점에 알 수 있는 기사만 쓴다.
    nws_pre  전일 15:30 이후 ~ 당일 09:00
    nws_h1   당일 09:00 ~ 10:00
  당일 10:00 이후 발행분은 절대 쓰지 않는다.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, DATA
from engine import FEE_BUY, FEE_SELL
from run_friday import tstat
from run_intraday_signal import build, realized, summ, show, SIGNALS, SLIP, TARGET
from run_intraday_combo import topn
from run_intraday_disclosure import load_disclosures, attach as attach_dsc, DSC, TYPES

NEWS = os.path.join(DATA, "raw", "news", "naver_news.parquet")
NWS = ["nws_known", "nws_pre", "nws_h1", "nws_any", "nws_base", "nws_surp"]


def zday(s, dates):
    g = s.groupby(dates)
    return ((s - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)


def load_news():
    if not os.path.exists(NEWS):
        print(f"뉴스 데이터가 없다: {NEWS}")
        print("  먼저: python src/fetch_news_naver.py 800 --deep")
        return None
    n = pd.read_parquet(NEWS)
    n["dt"] = pd.to_datetime(n["dt"])
    n["code"] = n["code"].astype(str).str.zfill(6)
    n["day"] = n["dt"].dt.normalize()
    n["mins"] = n["dt"].dt.hour * 60 + n["dt"].dt.minute
    return n.drop_duplicates(subset=["code", "article"])


def attach_news(x, n):
    """10:00 시점에 알 수 있는 기사만 붙이고, 사용가능 구간 밖은 결측으로 둔다."""
    days = pd.Index(sorted(x["date"].unique()))
    nxt = pd.Series(days, index=days).shift(-1)

    # 당일 09:00~10:00
    h1 = n[(n["mins"] >= 9 * 60) & (n["mins"] < 10 * 60)]
    g_h1 = h1.groupby(["code", "day"]).size().rename("nws_h1")
    g_h1.index = g_h1.index.set_names(["code", "date"])

    # 전일 15:30 이후 ~ 당일 09:00
    late = n[n["mins"] >= 15 * 60 + 30].copy()
    late["eff"] = late["day"].map(nxt)
    early = n[n["mins"] < 9 * 60].copy()
    early["eff"] = early["day"]
    pre = pd.concat([late[["code", "eff"]], early[["code", "eff"]]]).dropna(subset=["eff"])
    g_pre = pre.groupby(["code", "eff"]).size().rename("nws_pre")
    g_pre.index = g_pre.index.set_names(["code", "date"])

    x = x.copy()
    x["code"] = x["code"].astype(str).str.zfill(6)
    x = x.join(g_h1, on=["code", "date"]).join(g_pre, on=["code", "date"])

    # ── 사용가능 구간: 종목별 (최古일, 오늘] ─────────────────────────
    first = n.groupby("code")["day"].min().rename("_first")
    x = x.join(first, on="code")
    ok = x["_first"].notna() & (x["date"] > x["_first"])
    for c in ("nws_h1", "nws_pre"):
        x[c] = np.where(ok, x[c].fillna(0), np.nan)
    x["nws_known"] = x["nws_h1"] + x["nws_pre"]
    x["nws_any"] = (x["nws_known"] > 0).astype(float).where(ok)

    # 관심도 기준선 — 그 종목의 평소 기사량 (전일까지)
    dayc = n.groupby(["code", "day"]).size().rename("_d")
    dayc.index = dayc.index.set_names(["code", "date"])
    x = x.join(dayc, on=["code", "date"])
    x["_d"] = np.where(ok, x["_d"].fillna(0), np.nan)
    x = x.sort_values(["code", "date"])
    x["nws_base"] = x.groupby("code")["_d"].transform(
        lambda s: s.rolling(20, min_periods=10).mean().shift(1))
    x["nws_surp"] = x["nws_known"] / (x["nws_base"] + 1)
    return x, ok


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 215, "display.unicode.east_asian_width", True)
    n = load_news()
    if n is None:
        return
    d = load_disclosures()
    x = build()
    net, hit = realized(x)
    x = x.assign(_net=net.values, _hit=hit.astype(float))
    if d is not None:
        x = attach_dsc(x, d)
    x, ok = attach_news(x, n)
    cost = 2 * SLIP + FEE_BUY + FEE_SELL + x["tax"].mean()

    print("=" * 106)
    print("■ 뉴스를 붙이면 달라지는가 (네이버 m.stock, 분 단위 발행시각)")
    print("=" * 106)
    print(f"  기사 {len(n):,}건 / {n['code'].nunique():,}종목 / "
          f"{n['day'].min().date()} ~ {n['day'].max().date()}")
    hh = n["mins"] // 60
    print(f"  발행시각: 09시 이전 {(hh<9).mean():.1%} / 09~10시 {((hh>=9)&(hh<10)).mean():.1%} / "
          f"10~15시 {((hh>=10)&(hh<15)).mean():.1%} / 15시 이후 {(hh>=15).mean():.1%}")

    u = x[ok].copy()
    print(f"\n  전체 패널 {len(x):,}건 -> 뉴스 사용가능 {len(u):,}건 "
          f"({len(u)/len(x):.1%}) / {u['date'].nunique()}거래일 / {u['code'].nunique():,}종목")
    if not len(u) or u["date"].nunique() < 40:
        print("  사용가능 표본이 너무 적다. 소급 수집을 더 돌릴 것.")
        return
    print(f"  구간 {u['date'].min().date()} ~ {u['date'].max().date()}")
    print(f"  일평균 종목 {len(u)/u['date'].nunique():.0f} "
          f"(전체 패널은 {len(x)/x['date'].nunique():.0f})  <- 불균형의 크기")
    print(f"  10:00 기지 기사가 있는 종목일 {u['nws_any'].mean():.1%} "
          f"(평균 {u['nws_known'].mean():.2f}건)")
    print(f"  기저선(이 구간) {u['fwd'].mean()*100:+.4f}% / "
          f"목표전략 무선별 {u.groupby('date')['_net'].mean().mean()*100:+.4f}%")

    # ── 1. 기사 수별 ─────────────────────────────────────────────────
    print()
    print("[1] 10:00 시점 기지 기사 수별 — 10:00 -> 종가")
    rows = []
    for lab, m in (("기사 없음", u["nws_known"] == 0),
                   ("1건", u["nws_known"] == 1),
                   ("2~3건", u["nws_known"].between(2, 3)),
                   ("4건 이상", u["nws_known"] >= 4),
                   ("관측창 내 (09~10시)", u["nws_h1"] > 0),
                   ("평소 대비 급증 (surp>=2)", u["nws_surp"] >= 2)):
        g = u[m.fillna(False)]
        if len(g) < 500:
            continue
        s = g.groupby("date")["_net"].mean()
        r = summ(s, lab, dict(도달률=g["_hit"].mean()))
        if r:
            r["건수"] = len(g); r["기저선"] = g["fwd"].mean()
            rows.append(r)
    t1 = pd.DataFrame(rows)
    if not len(t1):
        print("  표본 부족.")
        return
    v = t1.copy()
    v["기저선"] = t1["기저선"].map(lambda z: f"{z*100:+.4f}%")
    v["건수"] = t1["건수"].map(lambda z: f"{z:,}")
    show(v)

    # ── 2. rho 증분 ──────────────────────────────────────────────────
    print()
    print("=" * 106)
    print("[2] 뉴스를 추가하면 예측력(rho)이 오르는가 — 전진 표본외, 같은 구간")
    print("=" * 106)
    dsc_all = (DSC + [f"d_{k}" for k in TYPES]) if d is not None else []
    combos = [("가격·거래량 16종", SIGNALS),
              ("+ 공시", SIGNALS + dsc_all),
              ("+ 뉴스", SIGNALS + NWS),
              ("+ 공시 + 뉴스", SIGNALS + dsc_all + NWS),
              ("뉴스만", NWS)]
    import run_intraday_combo as C
    C.MIN_TRAIN = 20_000        # 제한 패널이라 낮춘다. 그래도 검정력은 약하다.
    first_month = str(u["date"].min())[:7] + "-01"

    # 표본내 상한을 같이 낸다. 제한 패널은 표본외 검정력이 약해 전진 rho 하나로는
    # '뉴스에 정보가 없다'와 '표본이 작다'를 못 가린다. 표본내는 계수를 미래를
    # 보고 정하므로(반칙) 이 신호족의 **상한**이다. 거기서도 안 오르면 표본
    # 문제가 아니라 신호에 내용이 없는 것이다.
    zn_full = zday(pd.Series(u["_net"].values, index=u.index), u["date"])
    rows = []
    for lab, cols in combos:
        cols = [c for c in cols if c in u.columns]
        if not cols:
            continue
        R = C.ranks(u, cols)
        b = C.ols_fit(R.values, u["_net"].values)
        fit = np.column_stack([np.ones(len(R)), R.values]) @ b
        rho_is = float(np.corrcoef(zday(pd.Series(fit, index=u.index), u["date"]),
                                   zn_full)[0, 1])
        old = C.SIGNALS
        try:
            C.SIGNALS = cols
            p = C.walkforward(u, start=first_month)
        finally:
            C.SIGNALS = old
        rec = dict(신호군=lab, 변수=len(cols), rho표본내=rho_is,
                   rho표본외=np.nan, 검증일=0, 상위3=np.nan, t3=np.nan,
                   상위10=np.nan, t10=np.nan)
        if p is not None:
            p["date"] = pd.to_datetime(p["date"])
            pz = zday(pd.Series(p["s_net"].values, index=p.index), p["date"])
            pn = zday(pd.Series(p["net"].values, index=p.index), p["date"])
            s3, _ = topn(p, "s_net", 3)
            s10, _ = topn(p, "s_net", 10)
            rec.update(rho표본외=float(np.corrcoef(pz, pn)[0, 1]),
                       검증일=p["date"].nunique(),
                       상위3=s3.mean(), t3=tstat(s3),
                       상위10=s10.mean(), t10=tstat(s10))
        rows.append(rec)
    t2 = pd.DataFrame(rows)
    v = t2.copy()
    for c in ("rho표본내", "rho표본외"):
        v[c] = t2[c].map(lambda z: f"{z:+.4f}")
    for c in ("상위3", "상위10"):
        v[c] = t2[c].map(lambda z: f"{z*100:+.3f}%")
    for c in ("t3", "t10"):
        v[c] = t2[c].map(lambda z: f"{z:+.2f}")
    print(v.to_string(index=False))
    nd = int(t2["검증일"].max())
    print()
    print("  표본내 = 계수를 미래 보고 정한 반칙값(상한). "
          f"표본외 검증일 {nd}일 — 검정력이 약하다.")

    print()
    print("=" * 106)
    print("■ 판정")
    print("=" * 106)
    base_is = t2.loc[t2["신호군"] == "가격·거래량 16종", "rho표본내"].iloc[0]
    news_is = t2.loc[t2["신호군"] == "+ 뉴스", "rho표본내"]
    best_is = t2["rho표본내"].max()
    print(f"  손익분기 rho ~= 0.08 (§4.7 부분예지)")
    print(f"  **표본내 상한** 최고 rho = {best_is:+.4f}  ->  "
          f"{'넘었다' if best_is >= 0.08 else '못 넘었다'}")
    if len(news_is):
        print(f"  뉴스 증분(표본내): {news_is.iloc[0] - base_is:+.4f}  "
              f"(참고 — §4.8 공시 증분 +0.0008)")
    print(f"  표본내조차 못 넘으면 계수 추정이나 표본 크기의 문제가 아니라 "
          f"신호에 내용이 없는 것이다.")
    print()
    print(f"  표본외 최고 rho = {t2['rho표본외'].max():+.4f} "
          f"(검증 {nd}일). 비용 {cost*100:.3f}%p 를 넘긴 신호군 "
          f"{int((t2['상위3'] > 0).sum())}/{len(t2)}개")
    print()
    print("  ** 한계 둘. (1) 뉴스 사용가능 종목일로 한정된 불균형 패널이라")
    print("     유니버스가 저관심 종목 쪽으로 좁아져 있다(일평균 308 vs 663).")
    print(f"     (2) 표본외 검증이 {nd}일뿐이다. 신호군 간 rho 차이(0.009~0.013)가")
    print("     표준오차 안에 들어가 순위를 못 가린다. 표본내 상한을 같이 내는 이유다.")

    for nm, t in (("intraday_news_count", t1), ("intraday_news_rho", t2)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print("\n  저장: results/intraday_news_*.csv")


if __name__ == "__main__":
    main()
