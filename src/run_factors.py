# -*- coding: utf-8 -*-
"""장기 팩터 — 단타를 버리고 월 단위로 가면 달라지는가.

왜 이쪽을 보는가
  단타가 진 핵심 이유는 비용이다. 왕복 0.4%를 연 250회 내면 마찰로만
  연 100%를 지불한다. **월 1회 재조정이면 같은 비용이 연 5% 아래로 떨어진다.**
  기간을 늘리는 것만으로 비용 부담이 20배 줄어든다. 그래서 단타에서
  죽었던 신호가 월 단위에서는 살아날 수 있다.

검정 대상 — 학술적 근거가 있는 것들만
  가격·거래량·외국인지분으로 계산 가능한 것에 한정한다. 재무제표가 없어
  밸류(PBR/PER)·퀄리티(ROE)는 못 한다.

  mom12_1   12개월 모멘텀(직전 1개월 제외)  Jegadeesh-Titman(1993)
  mom6_1    6개월 모멘텀                    같은 계열
  strev     1개월 단기반전                  Jegadeesh(1990)
  ltrev     3년 장기반전                    De Bondt-Thaler(1985)
  lowvol    60일 변동성 (낮을수록 매수)     Ang et al.(2006)
  ivol      시장 대비 잔차변동성            같은 계열
  beta      시장 베타 (낮을수록 매수, BAB)  Frazzini-Pedersen(2014)
  near52    52주 고가 근접도                George-Hwang(2004)
  maxret    최근 1개월 최대 일수익 (역방향) Bali et al.(2011) 복권효과
  illiq     Amihud 비유동성                 Amihud(2002)
  turnover  회전율 (낮을수록 매수)          Datar et al.(1998)
  frgn_chg  외국인 지분율 3개월 변화        한국 특유

**생존편향이 이 연구의 급소다.**
  상장폐지 보정이 2024~2026 분(84종목)만 되어 있다. 2015~2023 은 상폐 종목이
  빠져 있어 수익률이 부풀려진다. 특히 **떨어진 주식을 사는 전략**(장기반전,
  비유동성, 고변동성)이 크게 왜곡된다 — 그 중 일부는 상장폐지로 -100% 가
  됐는데 표본에 없다.

  그래서 전체기간과 **2024~2026(보정분)** 을 따로 낸다. 둘의 부호가 갈리면
  전체기간 쪽을 믿지 않는다.

재조정
  매월 마지막 거래일 종가(동시호가)에 재조정한다. 비용은 실제 회전율로
  계산한다 — 종목이 안 바뀌면 비용도 안 든다.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, RAW_D
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import load_clean, MIN_PRICE, MIN_VALMA
from run_friday import tstat
from benchmarks import index_series

SLIP = 0.0010          # 편도. 월 1회 동시호가라 단타보다 유리하지만 보수적으로.
CLEAN_FROM = "2024-01-01"   # 상장폐지 보정이 된 구간


def load_with_delisted(include=True):
    """상장폐지 종목을 합친다. 빠뜨리면 생존편향이 그대로 남는다.

    daily_long 은 2024~2026 상폐 84종목만 담고 있었다. 2015~2023 에 상폐된
    종목은 유니버스 목록 자체에 없어 받지도 못했고, 그래서 §5.8 초판은
    그 구간에 생존편향이 남은 채로 돌았다.

    `fetch_delisted_full.py` 가 KIND 차집합(1,853종목)에서 일봉이 있는
    **609종목**을 받아 왔다. 그중 525종목이 기존 패널에 없던 것이다.

    include=False 면 합치지 않는다 — **편향의 크기를 재기 위해** 같은 코드로
    두 번 돌릴 수 있어야 한다.
    """
    d = load_clean()
    p = os.path.join(RAW_D, "delisted_full.parquet")
    if not include:
        print("  [생존편향 비교용] 상폐 종목을 **넣지 않고** 돌린다")
        return d.sort_values(["code", "date"]).reset_index(drop=True)
    if os.path.exists(p):
        x = pd.read_parquet(p)
        x["date"] = pd.to_datetime(x["date"])
        new = set(x["code"].astype(str)) - set(d["code"].astype(str))
        add = x[x["code"].isin(new)][d.columns]
        d = pd.concat([d, add], ignore_index=True)
        print(f"  상장폐지 {len(new)}종목 / {len(add):,}행 추가 "
              f"(전체 {x['code'].nunique()}종목 중 기존 패널에 없던 것)")
    else:
        print(f"  !! {p} 가 없다 — 생존편향이 남은 채로 돌아간다.")
        print(f"     먼저: python src/fetch_delisted_full.py")
    return d.sort_values(["code", "date"]).reset_index(drop=True)


def monthly_panel(include_delisted=True):
    d = load_with_delisted(include_delisted)
    d["ym"] = d["date"].dt.to_period("M")
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["ret1"] = g["close"].pct_change()

    # 시장 수익률 (동일가중) — 베타·잔차변동성용
    mkt = d.groupby("date")["ret1"].mean().rename("mkt")
    d = d.join(mkt, on="date")

    # ── 일별로 계산되는 원재료 ───────────────────────────────────────
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(20, min_periods=20).mean())
    d["vol60"] = g["ret1"].transform(lambda s: s.rolling(60, min_periods=40).std())
    d["hi52"] = g["close"].transform(lambda s: s.rolling(252, min_periods=120).max())
    d["amihud"] = (d["ret1"].abs() / d["val"].replace(0, np.nan))
    # g 는 amihud 가 생기기 전에 만들어졌다. 새 컬럼은 다시 묶어야 한다.
    d["amihud"] = d.groupby("code", sort=False)["amihud"].transform(
        lambda s: s.rolling(60, min_periods=40).mean())

    # 월말 스냅샷
    last = d.groupby(["code", "ym"]).tail(1).copy()
    last = last.sort_values(["code", "ym"])
    gl = last.groupby("code", sort=False)

    last["px"] = last["close"]
    last["mret"] = gl["px"].pct_change()                  # 당월 수익률
    last["fwd"] = gl["mret"].shift(-1)                    # **익월** 수익률 = 결과

    # ── 팩터 (전부 월말 시점에 알 수 있는 것) ────────────────────────
    lp = np.log(last["px"])
    last["mom12_1"] = gl.apply(
        lambda t: np.log(t["px"]).shift(1) - np.log(t["px"]).shift(12),
        include_groups=False).reset_index(level=0, drop=True)
    last["mom6_1"] = gl.apply(
        lambda t: np.log(t["px"]).shift(1) - np.log(t["px"]).shift(6),
        include_groups=False).reset_index(level=0, drop=True)
    last["strev"] = last["mret"]
    last["ltrev"] = gl.apply(
        lambda t: np.log(t["px"]).shift(12) - np.log(t["px"]).shift(36),
        include_groups=False).reset_index(level=0, drop=True)
    last["lowvol"] = -last["vol60"]
    last["near52"] = last["px"] / last["hi52"]
    last["illiq"] = last["amihud"]
    last["turnover"] = -np.log(last["val_ma"].replace(0, np.nan))
    if "frgn" in last:
        last["frgn_chg"] = gl["frgn"].diff(3)

    # 월별 max 일수익 · 베타 · 잔차변동성
    mx = d.groupby(["code", "ym"])["ret1"].max().rename("maxret")
    last = last.join(mx, on=["code", "ym"])
    last["maxret"] = -last["maxret"]                      # 역방향(복권효과 회피)

    # 베타는 월말 60일 창으로 근사한다 (cov/var)
    d["_xy"] = d["ret1"] * d["mkt"]
    d["_xx"] = d["mkt"] ** 2
    for c in ("_xy", "_xx"):
        d[c] = d.groupby("code", sort=False)[c].transform(
            lambda s: s.rolling(60, min_periods=40).mean())
    b = d.groupby(["code", "ym"]).tail(1)[["code", "ym", "_xy", "_xx"]]
    b["beta"] = -(b["_xy"] / b["_xx"].replace(0, np.nan))  # 낮을수록 매수(BAB)
    last = last.merge(b[["code", "ym", "beta"]], on=["code", "ym"], how="left")

    res = d.copy()
    res["resid"] = res["ret1"] - res["mkt"]
    iv = res.groupby("code", sort=False)["resid"].transform(
        lambda s: s.rolling(60, min_periods=40).std())
    res["_iv"] = iv
    iv2 = res.groupby(["code", "ym"]).tail(1)[["code", "ym", "_iv"]]
    last = last.merge(iv2, on=["code", "ym"], how="left")
    last["ivol"] = -last["_iv"]

    # 유동성 필터 — 살 수 있는 종목만
    last = last[(last["px"] >= MIN_PRICE) & (last["val_ma"] >= MIN_VALMA)]
    last = last[last["val_ma"] >= last.groupby("ym")["val_ma"].transform("median")]
    last["tax"] = last["date"].dt.year.map(TAX).fillna(0.0020)
    return last[last["fwd"].notna()].copy()


FACTORS = ["mom12_1", "mom6_1", "strev", "ltrev", "lowvol", "ivol", "beta",
           "near52", "maxret", "illiq", "turnover", "frgn_chg"]

LABEL = {
    "mom12_1": "12개월 모멘텀", "mom6_1": "6개월 모멘텀",
    "strev": "1개월 단기반전(역)", "ltrev": "3년 장기반전",
    "lowvol": "저변동성", "ivol": "저잔차변동성", "beta": "저베타(BAB)",
    "near52": "52주 고가근접", "maxret": "복권효과 회피",
    "illiq": "비유동성 프리미엄", "turnover": "저회전율",
    "frgn_chg": "외국인 지분 증가",
}


def backtest(p, col, n=20, cost=True):
    """상위 n종목 동일가중, 월 재조정. 실제 회전율로 비용을 매긴다."""
    x = p.dropna(subset=[col, "fwd"]).copy()
    x["rk"] = x.groupby("ym")[col].rank(ascending=False, method="first")
    sel = x[x["rk"] <= n]
    if sel["ym"].nunique() < 24:
        return None
    rows, prev = [], set()
    for ym, g in sel.groupby("ym"):
        cur = set(g["code"])
        gross = g["fwd"].mean()
        # 회전율 = 교체된 비중. 안 바뀐 종목은 비용이 안 든다.
        turn = len(cur - prev) / max(len(cur), 1) if prev else 1.0
        c = turn * (2 * SLIP + FEE_BUY + FEE_SELL + g["tax"].mean()) if cost else 0.0
        rows.append(dict(ym=ym, gross=gross, net=gross - c, turn=turn))
        prev = cur
    r = pd.DataFrame(rows).set_index("ym")
    return r


def summarize(r, label, extra=None):
    if r is None or len(r) < 24:
        return None
    s = r["net"]
    yrs = len(s) / 12
    eq = (1 + s).cumprod()
    out = dict(전략=label, 개월=len(s), 월평균=s.mean(), t값=tstat(s),
               승률=(s > 0).mean(), 연환산=eq.iloc[-1] ** (1 / yrs) - 1,
               MDD=(eq / eq.cummax() - 1).min(),
               샤프=s.mean() / s.std() * math.sqrt(12) if s.std() else np.nan,
               회전율=r["turn"].mean())
    if extra:
        out.update(extra)
    return out


def show(t):
    v = t.copy()
    for c in ("월평균",):
        v[c] = t[c].map(lambda z: f"{z*100:+.3f}%")
    for c in ("승률", "연환산", "MDD", "회전율"):
        if c in v:
            v[c] = t[c].map(lambda z: f"{z*100:.1f}%")
    for c in ("t값", "샤프"):
        if c in v:
            v[c] = t[c].map(lambda z: f"{z:+.2f}")
    print(v.to_string(index=False))


def bench(lo, hi):
    out = {}
    for nm in ("KOSPI", "KOSDAQ"):
        s = index_series(nm, start=str(lo).replace("-", ""))
        s = s[(s.index >= str(lo)) & (s.index <= str(hi))]
        if len(s) > 1:
            yrs = (s.index[-1] - s.index[0]).days / 365.25
            m = s.resample("ME").last().pct_change().dropna()
            eq = s.iloc[-1] / s.iloc[0]
            out[nm] = dict(연환산=eq ** (1 / yrs) - 1, 월평균=m.mean(),
                           t값=tstat(m), MDD=(s / s.cummax() - 1).min(),
                           샤프=m.mean() / m.std() * math.sqrt(12))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 220, "display.unicode.east_asian_width", True)
    inc = "--no-delisted" not in sys.argv
    p = monthly_panel(inc)
    lo, hi = p["date"].min().date(), p["date"].max().date()
    print(f"■ 장기 팩터 검정  월 재조정 / {lo} ~ {hi} / "
          f"{p['ym'].nunique()}개월 / 월평균 {len(p)/p['ym'].nunique():.0f}종목")
    print(f"  비용: 회전율 x (왕복마찰 {2*SLIP*100:.2f}% + 수수료 "
          f"{(FEE_BUY+FEE_SELL)*100:.3f}% + 세금 {p['tax'].mean()*100:.3f}%)")

    b = bench(lo, hi)
    print()
    print("  [벤치마크]")
    for nm, v in b.items():
        print(f"    {nm}: 연환산 {v['연환산']*100:+.1f}%  월평균 "
              f"{v['월평균']*100:+.3f}%  샤프 {v['샤프']:+.2f}  MDD {v['MDD']*100:.1f}%")

    rows = []
    for f in FACTORS:
        if f not in p:
            continue
        r = backtest(p, f, 20)
        s = summarize(r, LABEL.get(f, f))
        if s:
            s["팩터"] = f
            rows.append(s)
    t = pd.DataFrame(rows).sort_values("월평균", ascending=False)
    thr = math.sqrt(2 * math.log(max(len(t), 2)))
    print()
    print("=" * 118)
    print(f"■ 1. 전체기간 — 상위20종목 동일가중, 월 재조정  "
          f"(다중검정 문턱 t >= {thr:.2f})")
    print("=" * 118)
    if inc:
        print("  ** 상장폐지 609종목 포함. 다만 KIND 목록에 상폐 **사유**가 없어")
        print("     부실 상폐와 합병이 섞여 있고, 마지막 종가까지의 수익률을 쓰므로")
        print("     부실 상폐에는 여전히 낙관적이다(잔여 편향 방향 = 수익률 과대). **")
    else:
        print("  ** [--no-delisted] 상폐 종목을 뺀 결과다. 생존편향이 그대로 있다. **")
    show(t.drop(columns=["팩터"]))

    # ── 상장폐지 보정 구간 ───────────────────────────────────────────
    pc = p[p["date"] >= CLEAN_FROM]
    rows2 = []
    for f in FACTORS:
        if f not in p:
            continue
        r = backtest(pc, f, 20)
        s = summarize(r, LABEL.get(f, f))
        if s:
            s["팩터"] = f
            rows2.append(s)
    t2 = pd.DataFrame(rows2).sort_values("월평균", ascending=False)
    print()
    print("=" * 118)
    print(f"■ 2. {CLEAN_FROM}~ 구간만 — 최근 구간과 전체기간이 갈리는지")
    print("=" * 118)
    if len(t2):
        show(t2.drop(columns=["팩터"]))
        j = t.set_index("팩터")[["월평균", "t값"]].join(
            t2.set_index("팩터")[["월평균", "t값"]], rsuffix="_보정")
        j["부호일치"] = np.sign(j["월평균"]) == np.sign(j["월평균_보정"])
        print(f"  부호 일치 {int(j['부호일치'].sum())}/{len(j)}종.")
        print("  ** 양쪽 다 상폐 종목을 포함하므로 이 불일치는 생존편향이 아니라")
        print("     기간 효과다 (2024~는 강세장 32개월뿐). 편향만 보려면")
        print("     --no-delisted 로 돌려 비교할 것. **")
        bad = j[~j["부호일치"]]
        for f, r in bad.iterrows():
            print(f"    [X] {LABEL.get(f,f)}: 전체 {r['월평균']*100:+.3f}% vs "
                  f"보정 {r['월평균_보정']*100:+.3f}%")
    else:
        print("  보정 구간 표본 부족")

    # ── 종목수 민감도 ────────────────────────────────────────────────
    print()
    print("=" * 118)
    print("■ 3. 종목수 민감도 (상위 팩터 3종)")
    print("=" * 118)
    rows3 = []
    for f in list(t["팩터"])[:3]:
        for n in (5, 10, 20, 50):
            r = backtest(p, f, n)
            s = summarize(r, f"{LABEL.get(f,f)} 상위{n}")
            if s:
                rows3.append(s)
    if rows3:
        show(pd.DataFrame(rows3))

    suf = "" if inc else "_nodelist"
    for nm, tt in ((f"factors_full{suf}", t), (f"factors_clean{suf}", t2)):
        if len(tt):
            tt.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False,
                      encoding="utf-8-sig")
    print()
    print("  저장: results/factors_*.csv")


if __name__ == "__main__":
    main()
