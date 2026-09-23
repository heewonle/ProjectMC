# -*- coding: utf-8 -*-
"""천장 검정 — 신호를 더 모을 가치가 있는가.

가격·거래량 16종은 전멸했다. 그럼 공시·뉴스를 붙이면 되는가? 이건 수집하기
전에 **답을 좁힐 수 있는 물음**이다. 필요한 예측력의 하한을 먼저 계산하면,
새 데이터가 그걸 넘을 가망이 있는지 판단할 수 있다.

세 가지를 잰다.
  1. 표본내 최대적합 — 계수를 미래를 보고 정한다(반칙). 이 신호족의 상한이다.
     여기서도 비용을 못 넘으면 계수 추정 문제가 아니라 신호 자체가 없는 것이다.
  2. 완전예지 — 실제 결과로 정렬한다. 상금이 얼마나 큰지 보여준다.
  3. **부분예지** — 결과와 상관계수 rho 인 가상 신호를 만들어 rho 를 올려가며
     언제 비용을 넘는지 본다. 이게 '공시·뉴스가 얼마나 잘 맞혀야 하는가'의 답이다.

부분예지 신호
    score = rho * z(실제순수익) + sqrt(1-rho^2) * 잡음
당일 단면에서 표준화한다. rho 는 그 신호가 결과와 갖는 단면 상관계수다.
비교 기준으로, 가격·거래량 복합신호가 실제로 달성한 rho 를 같이 낸다.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import FEE_BUY, FEE_SELL
from run_friday import tstat
from run_intraday_signal import build, realized, summ, show, SIGNALS, SLIP, TARGET
from run_intraday_combo import ranks, ols_fit, topn, walkforward

SEED = 20260923


def zday(s, dates):
    g = s.groupby(dates)
    return ((s - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 210, "display.unicode.east_asian_width", True)
    rng = np.random.default_rng(SEED)
    x = build()
    net, hit = realized(x)
    x = x.assign(_net=net.values, _hit=hit.astype(float))
    cost = 2 * SLIP + FEE_BUY + FEE_SELL + x["tax"].mean()

    print("=" * 104)
    print("■ 천장 검정 — 신호를 더 모을 가치가 있는가")
    print("=" * 104)
    print(f"  패널 {len(x):,}건 / {x['date'].nunique()}거래일 / 비용 {cost*100:.3f}%p")

    # ── 1. 표본내 최대적합 ───────────────────────────────────────────
    R = ranks(x, SIGNALS)
    b = ols_fit(R.values, x["_net"].values)
    x["_is"] = np.column_stack([np.ones(len(R)), R.values]) @ b
    rows = []
    for n in (3, 10, 20):
        y = x.sort_values(["date", "_is"], ascending=[True, False]).groupby("date").head(n)
        s = y.groupby("date")["_net"].mean()
        r = summ(s, f"표본내 최대적합 상위{n}", dict(도달률=y["_hit"].mean()))
        if r:
            rows.append(r)
    # 전진(표본외) 비교
    p = walkforward(x)
    p["date"] = pd.to_datetime(p["date"])
    for n in (3, 10, 20):
        s, y = topn(p, "s_net", n)
        r = summ(s, f"전진 표본외 상위{n}", dict(도달률=y["hit"].mean()))
        if r:
            rows.append(r)
    # 완전예지
    for n in (3, 10, 20):
        y = x.sort_values(["date", "_net"], ascending=[True, False]).groupby("date").head(n)
        s = y.groupby("date")["_net"].mean()
        r = summ(s, f"완전예지 상위{n}", dict(도달률=y["_hit"].mean()))
        if r:
            rows.append(r)
    t1 = pd.DataFrame(rows)
    print()
    print("[1] 상한과 실제 — 같은 패널, 정렬 기준만 다르다")
    show(t1)

    zc = zday(pd.Series(x["_is"].values, index=x.index), x["date"])
    zn = zday(pd.Series(x["_net"].values, index=x.index), x["date"])
    rho_is = float(np.corrcoef(zc, zn)[0, 1])
    pz = zday(pd.Series(p["s_net"].values, index=p.index), p["date"])
    pn = zday(pd.Series(p["net"].values, index=p.index), p["date"])
    rho_oos = float(np.corrcoef(pz, pn)[0, 1])
    print(f"\n  가격·거래량 16종의 결과 상관계수: 표본내 rho={rho_is:.4f}  "
          f"표본외 rho={rho_oos:+.4f}")
    print(f"  (표본외가 0 이하면 이 신호족은 미래에 대해 정보가 없다는 뜻이다)")

    # ── 2. 부분예지 ──────────────────────────────────────────────────
    print()
    print("=" * 104)
    print("■ 2. 부분예지 — 새 신호가 결과와 얼마나 상관돼야 비용을 넘는가")
    print("=" * 104)
    rows = []
    noise = pd.Series(rng.standard_normal(len(x)), index=x.index)
    zeps = zday(noise, x["date"])
    for rho in (0.0, 0.02, 0.026, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50, 1.0):
        sc = rho * zn + math.sqrt(max(1 - rho ** 2, 0)) * zeps
        xx = x.assign(_sc=sc.values)
        for n in (3, 10):
            y = xx.sort_values(["date", "_sc"], ascending=[True, False]).groupby("date").head(n)
            s = y.groupby("date")["_net"].mean()
            rows.append(dict(rho=rho, 종목수=n, 회당=s.mean(), t값=tstat(s),
                             승률=(s > 0).mean(), 도달률=y["_hit"].mean(),
                             총수익=s.mean() + cost))
    t2 = pd.DataFrame(rows)
    v = t2.copy()
    v["rho"] = t2["rho"].map(lambda z: f"{z:.3f}")
    for c in ("회당", "총수익"):
        v[c] = t2[c].map(lambda z: f"{z*100:+.3f}%")
    v["t값"] = t2["t값"].map(lambda z: f"{z:+.2f}")
    for c in ("승률", "도달률"):
        v[c] = t2[c].map(lambda z: f"{z*100:.1f}%")
    print(v.to_string(index=False))

    for n in (3, 10):
        sub = t2[t2["종목수"] == n].sort_values("rho")
        pos = sub[sub["회당"] > 0]
        if len(pos):
            lo = sub[sub["회당"] <= 0]["rho"].max()
            hi = pos["rho"].min()
            print(f"\n  상위{n}: rho {lo:.2f} 에서 음수, {hi:.2f} 에서 양수 "
                  f"-> 손익분기 rho 는 그 사이다.")
        else:
            print(f"\n  상위{n}: 검정한 rho 범위에서 전부 음수.")
    # +3% 달성에 필요한 rho
    tgt = t2[(t2["종목수"] == 3)]
    ok = tgt[tgt["회당"] >= 0.03]
    print(f"  회당 +3.0% 를 내려면: "
          f"{'rho >= ' + format(ok['rho'].min(), '.2f') if len(ok) else 'rho=1.00(완전예지)로도 불가' }"
          f"  (완전예지 상위3 = {tgt[tgt['rho']==1.0]['회당'].iloc[0]*100:+.2f}%)")

    print()
    print("=" * 104)
    print("■ 3. 판정")
    print("=" * 104)
    br3 = t2[(t2["종목수"] == 3) & (t2["회당"] > 0)]["rho"].min() if \
        len(t2[(t2["종목수"] == 3) & (t2["회당"] > 0)]) else np.nan
    print(f"  · 가격·거래량 16종 표본외 rho = {rho_oos:+.4f}")
    print(f"  · 비용을 넘기려면 필요한 rho ≈ {br3:.2f}")
    if not np.isnan(br3) and br3 > 0:
        print(f"  · 배율 {br3/max(abs(rho_oos),1e-9):,.0f}배. 공시·뉴스가 이만큼을 "
              f"혼자 메워야 한다.")
    print(f"  · 참고 — 완전예지 상위3조차 회당 "
          f"{t2[(t2['종목수']==3)&(t2['rho']==1.0)]['회당'].iloc[0]*100:+.2f}%로, "
          f"목표 3%를 내려면 도달 종목을 100% 맞혀야 한다.")

    for nm, t in (("intraday_ceiling_sort", t1), ("intraday_ceiling_rho", t2)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print("\n  저장: results/intraday_ceiling_*.csv")


if __name__ == "__main__":
    main()
