# -*- coding: utf-8 -*-
"""휴장 프리미엄 — 재개일 시초에 누가 사는가 (§9-2).

§6.2 는 '휴장이 기존 추세를 증폭한다'까지 밝혔다. 그런데 **누가 사서 갭을
만드는가**는 답하지 못했다. ProjectXM 의 개인 비중 가설도 시장 간 비교로만
검정했고 종목 수준에서는 못 봤다. 이 절이 그 구멍을 메운다.

데이터 — 네이버 m.stock, 키 불필요 (§9-2 의 '유료 필요'는 틀렸다)
  개인·기관·외국인 **순매수 수량**을 거래일별로 준다.
  bizdate 커서로 과거를 잇는다(삼성전자 12회 호출에 600거래일).

**두 쓰임을 엄격히 가른다.**
  (A) 설명 — 재개일의 수급. 갭이 생길 때 누가 샀는지 본다.
      **예측이 아니다.** 재개일 수급은 매매 시점(전날 15:20)에 모른다.
      이걸 신호로 쓰면 룩어헤드다.
  (B) 신호 — 매매일 **이전까지**의 수급. 이것만 선별에 쓸 수 있다.
      §5.9 가 못 박은 문턱과 대조한다 (RVOL 을 넘으려면 rho≈0.05,
      의미 있으려면 0.10).

**순매수는 금액이 아니라 수량이다.** 종목 간 비교에는 거래량으로
정규화해야 한다. 그냥 더하면 저가 대량주가 지배한다.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, DATA
from run_friday import tstat
from run_closure_ceiling import base_panel, zday, pick_stats

FLOWS = os.path.join(DATA, "raw", "flows", "flows.parquet")
SLOTS = 10


def load_flows():
    if not os.path.exists(FLOWS):
        print(f"수급 데이터가 없다: {FLOWS}")
        print("  먼저: python src/fetch_flows.py 2024-01-01")
        return None
    f = pd.read_parquet(FLOWS)
    f["code"] = f["code"].astype(str).str.zfill(6)
    f["date"] = pd.to_datetime(f["date"])
    v = f["accumulatedTradingVolume"].replace(0, np.nan)
    # **거래량으로 정규화한다.** 수량 그대로 쓰면 저가 대량주가 지배한다.
    f["ind"] = f["individualPureBuyQuant"] / v
    f["org"] = f["organPureBuyQuant"] / v
    f["frg"] = f["foreignerPureBuyQuant"] / v
    return f.sort_values(["code", "date"])


def attach(x, f):
    """(A) 재개일 수급 = 설명용,  (B) 매매일 이전 수급 = 신호용."""
    x = x.copy()
    x["code"] = x["code"].astype(str).str.zfill(6)
    x["date"] = pd.to_datetime(x["date"])
    x["n_date"] = pd.to_datetime(x["n_date"])

    # (A) 재개일 — 결과를 설명하는 데만 쓴다
    a = f[["code", "date", "ind", "org", "frg"]].rename(
        columns={"date": "n_date", "ind": "r_ind", "org": "r_org", "frg": "r_frg"})
    x = x.merge(a, on=["code", "n_date"], how="left")

    # (B) 매매일 **당일** 수급은 15:20 에 확정되지 않는다(장 끝나야 나온다).
    #     그래서 **전일까지**의 5일 평균만 신호로 쓴다.
    g = f.groupby("code", sort=False)
    for c in ("ind", "org", "frg"):
        f[f"{c}5"] = g[c].transform(
            lambda s: s.rolling(5, min_periods=3).mean().shift(1))
    b = f[["code", "date", "ind5", "org5", "frg5"]]
    x = x.merge(b, on=["code", "date"], how="left")
    return x


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 205, "display.unicode.east_asian_width", True)
    f = load_flows()
    if f is None:
        return 1
    x = base_panel()
    x = attach(x, f)
    cov = x["r_ind"].notna()
    xc = x[cov].copy()
    print("=" * 100)
    print("■ 재개일 시초에 누가 사는가")
    print("=" * 100)
    print(f"  수급 {len(f):,}행 / {f['code'].nunique():,}종목 / "
          f"{f['date'].min().date()}~{f['date'].max().date()}")
    print(f"  휴장 후보 {len(x):,}건 중 수급이 붙는 것 {len(xc):,}건 "
          f"({cov.mean():.1%}) / 매매일 {xc['date'].nunique()}회")
    if xc["date"].nunique() < 30:
        print("  매매일 표본 부족 — 수집 범위를 넓힐 것")
        return 1

    # ── 1. 선택분 vs 나머지: 재개일 수급 구성 ────────────────────────
    print()
    print("[1] 재개일 순매수 구성 (거래량 대비) — 설명용, 예측 아님")
    xc["선택"] = xc["rk_rvol"] <= SLOTS
    rows = []
    for lab, m in (("RVOL 상위10 (매수분)", xc["선택"]),
                   ("나머지 후보", ~xc["선택"])):
        g = xc[m]
        rows.append(dict(집단=lab, n=len(g),
                         개인=g["r_ind"].mean(), 기관=g["r_org"].mean(),
                         외국인=g["r_frg"].mean()))
    t1 = pd.DataFrame(rows)
    v = t1.copy()
    for c in ("개인", "기관", "외국인"):
        v[c] = t1[c].map(lambda z: f"{z*100:+.2f}%")
    v["n"] = t1["n"].map(lambda z: f"{z:,}")
    print(v.to_string(index=False))
    d_ind = t1.loc[0, "개인"] - t1.loc[1, "개인"]
    print(f"  선택분의 개인 순매수가 나머지보다 {d_ind*100:+.2f}%p")

    # ── 2. 재개일 수급과 갭의 관계 ───────────────────────────────────
    print()
    print("[2] 재개일 수급이 갭(=수익)을 설명하는가")
    y = xc[xc["선택"]].dropna(subset=["r_ind", "r_org", "r_frg", "net"])
    rows = []
    for c, lab in (("r_ind", "개인 순매수"), ("r_org", "기관 순매수"),
                   ("r_frg", "외국인 순매수")):
        q = y.groupby("date")[c].rank(pct=True)
        hi = y[q >= 0.7]; lo = y[q <= 0.3]
        rho = float(np.corrcoef(zday(y[c], y["date"]),
                                zday(y["net"], y["date"]))[0, 1])
        rows.append(dict(주체=lab, rho=rho,
                         상위30=hi["net"].mean(), 하위30=lo["net"].mean(),
                         차이=hi["net"].mean() - lo["net"].mean()))
    t2 = pd.DataFrame(rows).sort_values("rho", ascending=False)
    v = t2.copy()
    v["rho"] = t2["rho"].map(lambda z: f"{z:+.4f}")
    for c in ("상위30", "하위30", "차이"):
        v[c] = t2[c].map(lambda z: f"{z*100:+.3f}%")
    print(v.to_string(index=False))
    print("  ** 이건 동시성이다. '많이 산 날 많이 올랐다'는 예측이 아니다. **")

    # ── 3. 신호로 쓸 수 있는가 (매매일 이전 수급만) ──────────────────
    print()
    print("=" * 100)
    print("[3] **예측** — 매매일 이전 수급이 선별을 개선하는가")
    print("=" * 100)
    xs = xc.dropna(subset=["ind5", "org5", "frg5"])
    base = xs[xs["rk_rvol"] <= SLOTS].groupby("date")["net"].mean()
    print(f"  같은 구간 RVOL 상위10 = {base.mean()*100:+.4f}% "
          f"(t={tstat(base):+.2f}, {len(base)}회)")
    rows = []
    for c, lab in (("ind5", "개인 5일평균"), ("org5", "기관 5일평균"),
                   ("frg5", "외국인 5일평균")):
        rho = float(np.corrcoef(zday(xs[c], xs["date"]),
                                zday(xs["net"], xs["date"]))[0, 1])
        # RVOL 과 반반 결합
        zc = zday(xs[c], xs["date"])
        zr = -zday(xs["rk_rvol"], xs["date"])
        for w, wl in ((1.0, "단독"), (0.5, "RVOL과 반반")):
            sc = (1 - w) * zr + w * zc
            r = pick_stats(xs.assign(_s=sc.values), "_s", n=SLOTS)
            rows.append(dict(신호=f"{lab} {wl}", rho=rho, **r))
    t3 = pd.DataFrame(rows)
    v = t3.copy()
    v["rho"] = t3["rho"].map(lambda z: f"{z:+.4f}")
    v["회당"] = t3["회당"].map(lambda z: f"{z*100:+.4f}%")
    for c in ("승률", "연환산", "MDD"):
        v[c] = t3[c].map(lambda z: f"{z*100:.1f}%")
    v["t값"] = t3["t값"].map(lambda z: f"{z:+.2f}")
    print(v.to_string(index=False))
    thr = math.sqrt(2 * math.log(max(len(t3), 2)))
    print(f"\n  §5.9 문턱: RVOL 을 넘으려면 rho≈0.05, 의미 있으려면 0.10")
    print(f"  최고 |rho| = {t3['rho'].abs().max():.4f}  "
          f"-> {'넘는다' if t3['rho'].abs().max() >= 0.05 else '못 넘는다'}")
    print(f"  RVOL({base.mean()*100:+.4f}%) 을 넘는 조합 "
          f"{int((t3['회당'] > base.mean()).sum())}/{len(t3)}종")

    for nm, t in (("flows_composition", t1), ("flows_explain", t2),
                  ("flows_predict", t3)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False,
                 encoding="utf-8-sig")
    print()
    print("  저장: results/flows_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
