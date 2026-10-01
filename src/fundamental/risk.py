# -*- coding: utf-8 -*-
"""리스크 관리·포트폴리오 구성 — 일별 시뮬레이션.

종목 선별(study.py)이 '무엇을 살까'라면 여기는 '얼마나, 언제까지 들고 있을까'.
같은 월별 후보 명단에 서로 다른 구성 규칙을 얹어 비교한다.

  기본        상위 N 동일가중, 월말 종가 재조정
  업종 상한   한 업종(KSIC 2자리) 최대 20% — 집중 위험 분산
  역변동성    60일 변동성의 역수 비중 — 위험 기여를 고르게
  시장 국면   코스피 < 200일선이면 주식 50%, 나머지 현금
  변동성 목표 직전 60일 포트폴리오 변동성이 연 15% 넘으면 비중 축소
  손절        진입가 대비 -20%(종가 기준)면 다음 재조정까지 현금
  1일 지연    신호는 월말, 체결은 다음 거래일 종가(실행 지연 내성)

현금 수익은 0으로 둔다(보수적). 거래비용: 매수 수수료+슬리피지, 매도 수수료+슬리피지+거래세.
산출: results/fundamental/risk_overlays.csv, risk_curves.csv
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import INTERIM, RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from panel import load_daily, market_calendar
import study

OUT = os.path.join(RESULTS, "fundamental")
SLIP = study.SLIP


def daily_matrix():
    d = load_daily()
    cal = market_calendar(d)
    px = d.pivot_table(index="date", columns="code", values="close").reindex(cal)
    last_valid = px.apply(lambda s: s.last_valid_index())
    px = px.ffill()
    # 상장폐지 이후로는 가격을 들고 가지 않는다(마지막 가격으로 청산 = 현금화)
    for c, lv in last_valid.items():
        if lv is not None and lv < cal[-1]:
            px.loc[px.index > lv, c] = np.nan
    return px.astype(float), cal


def kospi_daily(cal):
    from benchmarks import index_series
    p = os.path.join(INTERIM, "kospi_daily.parquet")
    if os.path.exists(p):
        s = pd.read_parquet(p)["close"]
    else:
        s = index_series("KOSPI", start="20150101")
        s.to_frame("close").to_parquet(p)
    return s.reindex(cal).ffill()


def simulate(picks, sectors, px, cal, kospi, *, sector_cap=None, invvol=False,
             regime=False, vol_target=None, stop=None, delay=0, start=None, end=None, div=None):
    """picks: {Period ym: [codes 순위순]} → 일별 순자산 Series.
    div: 일별 배당수익률 DataFrame(배당락일에 값) — 주면 총수익(가격+배당)으로 계산 (MIX.md §배당)."""
    rets = px.pct_change()
    if div is not None:
        rets = rets + div.reindex_like(rets).fillna(0)      # 가격이 없는 날(NaN)은 그대로 NaN
    vol60 = rets.rolling(60, min_periods=40).std()
    ma200 = kospi.rolling(200, min_periods=150).mean()
    ym_last = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max()
    reb = {}
    for ym, codes in picks.items():
        if ym not in ym_last.index:
            continue
        i = cal.get_loc(ym_last[ym]) + delay
        if i < len(cal):
            reb[cal[i]] = (ym, codes)
    days = [t for t in cal if (start is None or t >= start) and (end is None or t <= end)]
    nav, cash, pos, entry = 1.0, 1.0, {}, {}     # pos: code → 평가금액
    out, port_hist = [], []
    for t in days:
        # 1) 오늘 수익 반영
        if pos:
            r = rets.loc[t, list(pos)]
            for c in list(pos):
                rc = r.get(c)
                if pd.isna(rc):
                    if pd.isna(px.at[t, c]):              # 상장폐지 → 마지막 가격으로 현금화
                        cash += pos.pop(c)
                        entry.pop(c, None)
                    continue
                pos[c] *= 1 + rc
        nav = cash + sum(pos.values())
        tax = TAX.get(t.year, 0.002)
        # 2) 손절 (종가 기준, 그 종가에 매도)
        if stop is not None:
            for c in list(pos):
                if px.at[t, c] <= entry[c] * (1 - stop):
                    v = pos.pop(c)
                    entry.pop(c)
                    cash += v * (1 - FEE_SELL - SLIP - tax)
            nav = cash + sum(pos.values())
        # 3) 재조정
        if t in reb:
            ym, codes = reb[t]
            codes = [c for c in codes if c in px.columns and pd.notna(px.at[t, c])]
            if sector_cap:
                # 상한은 '보유 종목수' 기준 (예비 후보 2N 기준으로 잡으면 상한이 두 배가 된다)
                cap_n = max(1, int(np.floor(sector_cap * study.N_HOLD_RISK)))
                kept, cnt = [], {}
                # 순위순으로 넣되 업종이 꽉 차면 다음 후보 — 후보 명단은 N 의 2배를 받는다
                for c in codes:
                    s = sectors.get((ym, c), "?")
                    if cnt.get(s, 0) < cap_n:
                        kept.append(c)
                        cnt[s] = cnt.get(s, 0) + 1
                codes = kept
            codes = codes[: study.N_HOLD_RISK]
            if codes:
                if invvol:
                    v = vol60.loc[t, codes].fillna(vol60.loc[t, codes].median())
                    w = (1 / v) / (1 / v).sum()
                else:
                    w = pd.Series(1 / len(codes), index=codes)
                expo = 1.0
                if regime and kospi[t] < ma200[t]:
                    expo *= 0.5
                if vol_target and len(port_hist) >= 40:
                    rv = np.std(port_hist[-60:]) * np.sqrt(252)
                    if rv > vol_target:
                        expo *= vol_target / rv
                target = (w * expo * nav).to_dict()
            else:
                target = {}
            buy = sell = 0.0
            for c in set(pos) | set(target):
                diff = target.get(c, 0.0) - pos.get(c, 0.0)
                if diff > 0:
                    buy += diff
                else:
                    sell += -diff
            cost = buy * (FEE_BUY + SLIP) + sell * (FEE_SELL + SLIP + tax)
            nav -= cost
            for c in list(entry):
                if c not in target:
                    entry.pop(c)
            for c in target:
                if c not in entry:
                    entry[c] = px.at[t, c]
            pos = {c: v for c, v in target.items()}
            cash = nav - sum(pos.values())
        prev = out[-1][1] if out else 1.0
        out.append((t, nav))
        port_hist.append(nav / prev - 1)
    return pd.Series(dict(out))


def dstats(nav, kospi=None):
    r = nav.pct_change().dropna()
    yrs = len(r) / 252
    cagr = nav.iloc[-1] / nav.iloc[0]
    cagr = cagr ** (1 / yrs) - 1
    dd = nav / nav.cummax() - 1
    m = nav.groupby(nav.index.to_period("M")).last().pct_change().dropna()
    o = dict(연환산=cagr, 변동성=r.std() * np.sqrt(252), 샤프=r.mean() / r.std() * np.sqrt(252),
             MDD=dd.min(), 칼마=cagr / -dd.min() if dd.min() < 0 else np.nan,
             최악월=m.min(), 월승률=(m > 0).mean())
    if kospi is not None:
        k = kospi.reindex(nav.index).pct_change().dropna()
        o["베타"] = np.cov(r.reindex(k.index).fillna(0), k)[0, 1] / k.var()
    return o


def main(score="BCD", cool=False, n=50):
    os.makedirs(OUT, exist_ok=True)
    p = study.load()
    p["CD"] = p[["LC", "LD"]].mean(axis=1)
    p["BCD"] = p[["LB", "LC", "LD"]].mean(axis=1)
    mask = pd.Series(True, index=p.index)
    if cool:
        mask &= ~(p.groupby("ym")["LA"].rank(pct=True) > 0.8)
    study.N_HOLD_RISK = n
    picks = study.top(p, mask, score, n * 2)          # 업종 상한용 예비 후보까지
    sectors = p.set_index(["ym", "code"])["sector"].to_dict()
    px, cal = daily_matrix()
    kospi = kospi_daily(cal)
    first = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max()[min(picks)]
    last = cal[cal <= pd.Timestamp("2026-08-31")][-1]
    cfg = {
        "기본(동일가중)": {},
        "업종 상한 20%": dict(sector_cap=0.2),
        "역변동성 비중": dict(invvol=True),
        "시장 국면(200일선 아래 50%)": dict(regime=True),
        "변동성 목표 15%": dict(vol_target=0.15),
        "손절 -20%": dict(stop=0.2),
        "1일 지연 체결": dict(delay=1),
        "업종상한+역변동성+국면": dict(sector_cap=0.2, invvol=True, regime=True),
        "업종상한+역변동성+변동성목표": dict(sector_cap=0.2, invvol=True, vol_target=0.15),
    }
    rows, curves = [], {}
    for name, kw in cfg.items():
        nav = simulate(picks, sectors, px, cal, kospi, start=first, end=last, **kw)
        curves[name] = nav
        for h, (a, b) in (("전체", (None, None)), ("설계 2017-21", (None, "2021-12-31")),
                          ("검증 2022-26", ("2021-12-30", None))):
            x = nav.loc[a:b]
            rows.append(dict(구성=name, 구간=h, **dstats(x / x.iloc[0], kospi)))
        print(f"  {name}: 연 {rows[-3]['연환산']:.3f}  MDD {rows[-3]['MDD']:.3f}  샤프 {rows[-3]['샤프']:.2f}")
    k = kospi.loc[first:last]
    curves["KOSPI"] = k / k.iloc[0]
    for h, (a, b) in (("전체", (None, None)), ("설계 2017-21", (None, "2021-12-31")),
                      ("검증 2022-26", ("2021-12-30", None))):
        x = k.loc[a:b]
        rows.append(dict(구성="KOSPI 지수", 구간=h, **dstats(x / x.iloc[0], kospi)))
    t = pd.DataFrame(rows)
    tag = f"{score}{'_cool' if cool else ''}_{n}"
    t.to_csv(os.path.join(OUT, f"risk_overlays_{tag}.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(curves).to_csv(os.path.join(OUT, f"risk_curves_{tag}.csv"), encoding="utf-8-sig")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    # 최종 모델: 설계구간 샤프 1위 조합(BCD), 보유 수는 샤프 차 0.05 이내라 더 분산된 50.
    main("BCD", False, 50)
    if "--all" in sys.argv:
        main("BCD", False, 20)      # 설계 샤프 1위 그대로
        main("CD", True, 50)        # 검증구간 최고였던 후보(참고 — 고를 때 쓰면 안 되는 정보)
