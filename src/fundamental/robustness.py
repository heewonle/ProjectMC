# -*- coding: utf-8 -*-
"""최종 모델(BCD 합산 상위 50, 월 재조정) 강건성.

  1. 연도별 — 모델 vs 유니버스 동일가중 vs KOSPI
  2. 비용 — 슬리피지 편도 0.1% → 0.3%, 0.5%
  3. 상장폐지 — 폐지 직전 달 보유분에 -50%, -100% 추가 손실
  4. 유니버스 — 시총 3,000억 이상 / 1조 이상(대형주만)에서도 통하는가
  5. 재조정 주기 — 분기(보고서 반영 월: 4·5·8·11월)만
  6. 부트스트랩 — 유니버스 대비 월 초과수익의 블록 부트스트랩 (P(초과>0))
  7. 시행 횟수 보정 — 24개 후보를 시험했다. Deflated Sharpe (Bailey & López de Prado 2014)

산출: results/fundamental/robust_*.csv
"""
import os, sys, math
import numpy as np, pandas as pd
from statistics import NormalDist

_N = NormalDist()


def _skew(x):
    x = np.asarray(x); m = x.mean(); s = x.std()
    return ((x - m) ** 3).mean() / s ** 3


def _kurt(x):
    x = np.asarray(x); m = x.mean(); s = x.std()
    return ((x - m) ** 4).mean() / s ** 4

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RESULTS
import study

OUT = os.path.join(RESULTS, "fundamental")
N = 50


def model_picks(p, n=N, months=None):
    p = p.assign(BCD=p[["LB", "LC", "LD"]].mean(axis=1))
    picks = study.top(p, pd.Series(True, index=p.index), "BCD", n)
    if months:
        # 분기 재조정: 지정 월에만 새 명단, 나머지 달은 직전 명단 유지
        keep, cur = {}, []
        for ym in sorted(picks):
            if ym.month in months or not cur:
                cur = picks[ym]
            keep[ym] = [c for c in cur if c in set(p.loc[p["ym"] == ym, "code"])]
        picks = keep
    return picks


def ew_picks(p):
    return {ym: g["code"].tolist() for ym, g in p.groupby("ym")}


def yearly(m, ew, k):
    df = pd.DataFrame({"모델": m, "유니버스EW": ew, "KOSPI": k}).dropna()
    df.index = df.index + 1          # 행 ym 은 '구성월', 수익은 그 다음 달 → 결과월로 옮겨 연도를 센다
    y = (1 + df).groupby(df.index.year).prod() - 1
    y["모델-EW"] = y["모델"] - y["유니버스EW"]
    y["모델-KOSPI"] = y["모델"] - y["KOSPI"]
    return y


def block_boot(x, n_boot=10000, block=6, seed=1):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    n = len(x)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = []
        while len(idx) < n:
            s = rng.integers(0, n)
            idx.extend(range(s, s + block))
        idx = np.array(idx[:n]) % n
        means[b] = x[idx].mean()
    return means


def deflated_sharpe(sr, n_obs, sr_trials, skew, kurt):
    """월 단위 SR. sr_trials: 시행한 후보들의 SR. 반환: 기대 최대 SR 보다 클 확률."""
    k = len(sr_trials)
    v = np.var(sr_trials, ddof=1)
    em = 0.5772156649
    sr0 = math.sqrt(v) * ((1 - em) * _N.inv_cdf(1 - 1 / k) + em * _N.inv_cdf(1 - 1 / (k * math.e)))
    z = (sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return _N.cdf(z), sr0


def main():
    os.makedirs(OUT, exist_ok=True)
    p = study.load()
    idx = study.index_monthly()
    kospi = idx["KOSPI"]
    base = study.run(p, model_picks(p))
    ew = study.run(p, ew_picks(p))

    # 1 연도별
    y = yearly(base["net"], ew["net"], kospi.reindex(base.index))
    y.to_csv(os.path.join(OUT, "robust_yearly.csv"), encoding="utf-8-sig")
    print("[1] 연도별 (결과월 기준 연도)")
    print(y.round(3).to_string())

    rows = []

    def add(name, r, bench=ew["net"]):
        s = study.stats(r, kospi)
        e = r["net"] - bench.reindex(r.index)
        rows.append(dict(시험=name, 연환산=s["연환산"], 샤프=s["샤프"], MDD=s["MDD"],
                         EW초과_연=e.mean() * 12, EW초과_t=e.mean() / e.std() * np.sqrt(len(e)),
                         월회전율=s["월회전율"]))

    add("기본 (슬리피지 0.1%)", base)
    # 2 비용
    for sl in (0.003, 0.005):
        add(f"슬리피지 {sl*100:.1f}%", study.run(p, model_picks(p), slip=sl),
            study.run(p, ew_picks(p), slip=sl)["net"])
    # 3 상장폐지
    for pen in (0.5, 1.0):
        add(f"상폐 직전 보유 -{int(pen*100)}%", study.run(p, model_picks(p), delist_pen=pen),
            study.run(p, ew_picks(p), delist_pen=pen)["net"])
    n_dl = sum(p.set_index(["ym", "code"])["delist_next"].reindex(
        [(ym, c) for ym, cs in model_picks(p).items() for c in cs]).fillna(False))
    # 4 대형주 유니버스
    for mc in (3e11, 1e12):
        q = p[p["mcap"] >= mc].copy()
        for k in ("LA", "LB", "LC", "LD"):        # 렌즈 순위를 새 유니버스 안에서 다시
            q[k] = q.groupby("ym")[k].rank(pct=True)
        nn = 30 if mc >= 1e12 else N
        add(f"시총 {mc/1e12:g}조 이상 유니버스(상위 {nn})", study.run(q, model_picks(q, nn)),
            study.run(q, ew_picks(q))["net"])
    # 5 분기 재조정
    add("분기 재조정(4·5·8·11월)", study.run(p, model_picks(p, months={4, 5, 8, 11})))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, "robust_tests.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[2-5] 강건성 (상폐 직전 보유 관측 {int(n_dl)}건)")
    print(t.round(3).to_string(index=False))

    # 6 부트스트랩
    e = (base["net"] - ew["net"]).dropna()
    rows = []
    for h, sl in (("전체", slice(None)), ("설계 2017-21", slice(None, study.SPLIT)),
                  ("검증 2022-26", slice(study.SPLIT + 1, None))):
        x = e.loc[sl]
        bm = block_boot(x.values)
        ek = (base["net"] - kospi.reindex(base.index)).loc[sl].dropna()
        bk = block_boot(ek.values)
        rows.append(dict(구간=h, 개월=len(x), EW초과_월=x.mean(), P_EW초과양수=(bm > 0).mean(),
                         EW초과_90구간=f"[{np.percentile(bm,5)*12:+.3f}, {np.percentile(bm,95)*12:+.3f}]",
                         KOSPI초과_월=ek.mean(), P_KOSPI초과양수=(bk > 0).mean()))
    b = pd.DataFrame(rows)
    b.to_csv(os.path.join(OUT, "robust_bootstrap.csv"), index=False, encoding="utf-8-sig")
    print("\n[6] 블록 부트스트랩 (6개월 블록, 1만회)")
    print(b.round(4).to_string(index=False))

    # 7 Deflated Sharpe — 24개 후보의 설계구간 월 SR 분산으로 '운으로 기대되는 최대 SR'
    g = pd.read_csv(os.path.join(OUT, "candidate_grid.csv"))
    sr_trials = (g["설계_샤프"] / np.sqrt(12)).values
    x = base["net"].loc[:study.SPLIT]
    sr = x.mean() / x.std()
    dsr, sr0 = deflated_sharpe(sr, len(x), sr_trials, _skew(x), _kurt(x))
    xe = e.loc[:study.SPLIT]
    sre = xe.mean() / xe.std()
    print(f"\n[7] Deflated Sharpe (설계구간, 시행 24회)")
    print(f"  모델 월 SR {sr:.3f} (연 {sr*np.sqrt(12):.2f}), 운으로 기대되는 최대 월 SR {sr0:.3f}")
    print(f"  DSR = P(진짜 SR > 0 | 24회 중 최고를 골랐음) = {dsr:.3f}")
    print(f"  참고: 유니버스 대비 초과수익의 월 SR {sre:.3f} (연 {sre*np.sqrt(12):.2f})")
    pd.DataFrame([dict(월SR=sr, 기대최대SR=sr0, DSR=dsr, 초과월SR=sre)]).to_csv(
        os.path.join(OUT, "robust_dsr.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
