# -*- coding: utf-8 -*-
"""생존편향의 크기 — 전략마다 다르다 (§7-6, §8-4).

§7-6 은 "생존편향은 이 유니버스에서 무시할 수준(0.01%p 미만)"이라고 적었다.
그런데 그 값은 상폐 **84종목**으로 잰 것이었다. §5.8 에서 KIND 차집합으로
**609종목**을 확보했으니 다시 재야 한다.

그리고 §5.8 에서 월간 팩터는 평균 **-0.061%p**, 6개월 모멘텀은 **-0.438%p**
이동했다. 같은 편향이 전략마다 크기가 다르다는 뜻이다. 왜 그런지도 이 절이
답한다 — **보유 기간과 유동성 노출**이 다르기 때문이다.

  휴장 프리미엄  유동성 상위 절반 × RVOL 상위10 × **하루 보유**
  월간 팩터      상위20 종목을 **한 달 보유** (상폐로 가는 종목을 오래 든다)

같은 코드로 상폐 포함/제외를 두 번 돌려 차이만 뽑는다.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, RAW_D
import run_regime as RR
from run_friday import tstat

_ORIG = RR.load_clean
DL = os.path.join(RAW_D, "delisted_full.parquet")


def _with_delisted():
    d = _ORIG()
    if not os.path.exists(DL):
        print("  !! delisted_full.parquet 없음 — 먼저 fetch_delisted_full.py")
        return d
    x = pd.read_parquet(DL)
    x["date"] = pd.to_datetime(x["date"])
    new = set(x["code"].astype(str)) - set(d["code"].astype(str))
    add = x[x["code"].isin(new)][d.columns]
    return pd.concat([d, add], ignore_index=True).sort_values(
        ["code", "date"]).reset_index(drop=True)


def closure_stats():
    """휴장 프리미엄 — 현재 load_clean 설정 그대로 돌린다."""
    import importlib, run_combine
    importlib.reload(run_combine)
    c = run_combine.panel()
    x = c[c["mkt_days"] >= 2].copy()
    x["net"] = run_combine.net(x)
    r = x.groupby("date")["rvol"].rank(ascending=False, method="first")
    out = {}
    for n in (3, 10, 20):
        s = x[r <= n].groupby("date")["net"].mean()
        yrs = (s.index.max() - s.index.min()).days / 365.25
        out[n] = dict(회당=s.mean(), t값=tstat(s),
                      연환산=(1 + s).prod() ** (1 / yrs) - 1, 매매=len(s))
    return out, len(x), x["date"].nunique()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 200, "display.unicode.east_asian_width", True)
    print("=" * 92)
    print("■ 생존편향의 크기 — 상폐 609종목 포함 여부")
    print("=" * 92)

    RR.load_clean = _ORIG
    a, na, da = closure_stats()
    print(f"  [제외] 후보 {na:,}건 / 매매일 {da}회")
    RR.load_clean = _with_delisted
    b, nb, db = closure_stats()
    print(f"  [포함] 후보 {nb:,}건 / 매매일 {db}회  (+{nb-na:,}건)")
    RR.load_clean = _ORIG

    rows = []
    for n in (3, 10, 20):
        rows.append(dict(선별=f"휴장 프리미엄 상위{n}",
                         제외=a[n]["회당"], 포함=b[n]["회당"],
                         차이=b[n]["회당"] - a[n]["회당"],
                         t제외=a[n]["t값"], t포함=b[n]["t값"]))
    t = pd.DataFrame(rows)
    v = t.copy()
    for c in ("제외", "포함", "차이"):
        v[c] = t[c].map(lambda z: f"{z*100:+.4f}%")
    for c in ("t제외", "t포함"):
        v[c] = t[c].map(lambda z: f"{z:+.2f}")
    print()
    print(v.to_string(index=False))
    mx = t["차이"].abs().max()
    print(f"\n  최대 |차이| = {mx*100:.4f}%p  "
          f"-> §7-6 의 '0.01%p 미만' {'성립' if mx < 0.0001 else '**불성립**'}")

    # 월간 팩터와 대조 (§5.8 에서 이미 계산된 CSV 를 읽는다)
    fa = os.path.join(RESULTS, "factors_full.csv")
    fb = os.path.join(RESULTS, "factors_full_nodelist.csv")
    if os.path.exists(fa) and os.path.exists(fb):
        A = pd.read_csv(fa).set_index("팩터")["월평균"]
        B = pd.read_csv(fb).set_index("팩터")["월평균"]
        d = (A - B).dropna()
        print()
        print("  [대조] 월간 팩터 (§5.8)")
        print(f"    평균 차이 {d.mean()*100:+.4f}%p  / 최대 |차이| "
              f"{d.abs().max()*100:.4f}%p  / 나빠진 것 {int((d<0).sum())}/{len(d)}종")
        print(f"    -> 같은 편향이 팩터에서는 {d.abs().max()/max(mx,1e-12):.0f}배 크다")
        print("    보유 기간이 길수록(하루 vs 한 달) 상폐로 가는 종목을 오래 든다.")

    t.to_csv(os.path.join(RESULTS, "survivorship_closure.csv"), index=False,
             encoding="utf-8-sig")
    print()
    print("  저장: results/survivorship_closure.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
