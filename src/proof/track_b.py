# -*- coding: utf-8 -*-
"""트랙 B 무주문 기록 — 재무 신호가 실시간으로도 다음 달 수익을 맞히는가 (RESEARCH_PLAN.md).

매월 마지막 거래일 저녁 (auto.py track 이 부른다)
  1) 재무 데이터 갱신 (src/fundamental/refresh.py --now : DART 최근 2년 → 실제종가 → 재무 패널)
  2) snapshot: 그 달 말 '그때 알 수 있던 정보'로 전 종목 점수를 고정 저장
       results/proof/trackB/scores_YYYYMM.csv  (code, LA·LB·LC·LD, BCD, top50, a_hot, 기준가)
  3) evaluate: 다음 달 말이 지난 스냅샷마다 실현 수익으로
       · 렌즈별·BCD 단면 순위상관(IC)
       · BCD 상위 50 동일가중 − 유니버스 동일가중   (FUNDAMENTAL.md 최종 모델의 핵심 주장)
       · '시장 관심' 상위 20% − 유니버스            (역방향 주장)
     → results/proof/trackB/eval_YYYYMM.json + 증명 장부
수익은 daily_long(KRX 종가 보정됨) 의 월말→월말 종가. 상장폐지는 마지막 종가로 청산.
판정 기준·시점은 results/proof/prereg_B.json (결과를 보기 전에 고정, 해시 잠금).

    python src/proof/track_b.py snapshot [--ym 2026-09 --source late]
    python src/proof/track_b.py evaluate
    python src/proof/track_b.py auto          # 월말이면 갱신·스냅샷, 그리고 평가
"""
import os, sys, json, subprocess, datetime as _dt
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, os.path.join(ROOT, "src"), os.path.join(ROOT, "src", "fundamental"), os.path.join(ROOT, "src", "live")):
    if p not in sys.path:
        sys.path.insert(0, p)
import ledger as L                       # noqa: E402
from common import INTERIM, RAW_D        # noqa: E402

DIR = os.path.join(L.DIR, "trackB")
LENSES = ["LA", "LB", "LC", "LD", "BCD"]
TOPN = 50
KST = _dt.timezone(_dt.timedelta(hours=9))


def scores(ym=None):
    """ym 월말 기준 유니버스 점수 (FUNDAMENTAL.md 와 같은 study.load 규칙, live 모드)."""
    import study
    df = pd.read_parquet(os.path.join(INTERIM, "fund_panel.parquet"))
    if ym is not None:
        df = df[df["ym"] <= pd.Period(ym, "M")]
    p = study.load(live=True, panel=df)
    p["BCD"] = p[["LB", "LC", "LD"]].mean(axis=1)
    p["bcd_rank"] = p["BCD"].rank(ascending=False, method="first")
    p["top50"] = p["bcd_rank"] <= TOPN
    p["a_hot"] = p["LA"].rank(pct=True) > 0.8
    cols = ["code", "name", "market", "sector", "date", "px", "LA", "LB", "LC", "LD", "BCD", "top50", "a_hot"]
    return p[cols].sort_values("BCD", ascending=False).reset_index(drop=True)


def snapshot(ym=None, source="realtime"):
    os.makedirs(DIR, exist_ok=True)
    s = scores(ym)
    asof = pd.Timestamp(s["date"].max())
    tag = asof.strftime("%Y%m")
    path = os.path.join(DIR, f"scores_{tag}.csv")
    if os.path.exists(path):
        print(f"스냅샷 {tag} 이미 있음 — 덮어쓰지 않는다")
        return path
    s.to_csv(path, index=False, encoding="utf-8-sig")
    meta = dict(ym=asof.strftime("%Y-%m"), formation_date=str(asof.date()), n=len(s),
                made_at=_dt.datetime.now(KST).isoformat(timespec="seconds"), source=source,
                top50=s.loc[s["top50"], "code"].tolist(), file=os.path.basename(path),
                file_digest=L.digest(json.loads(s.to_json(orient="records", force_ascii=False))))
    json.dump(meta, open(path[:-4] + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L.append([dict(track="B", system="research", kind="snapshot", key=f"B:research:snapshot:{tag}",
                   mode="paper", source=source, payload=meta)])
    print(f"트랙 B 스냅샷 {meta['ym']} (기준일 {meta['formation_date']}): {len(s)}종목, 상위 50 고정, 출처 {source}")
    return path


def _month_end_close(d, codes, end_date):
    x = d[d["code"].isin(codes) & (d["date"] <= end_date)]
    return x.groupby("code")["close"].last()


def evaluate():
    import krx_calendar as cal
    if not os.path.isdir(DIR):
        return []
    done = []
    long = None
    for f in sorted(os.listdir(DIR)):
        if not (f.startswith("scores_") and f.endswith(".csv")):
            continue
        tag = f[7:13]
        out = os.path.join(DIR, f"eval_{tag}.json")
        if os.path.exists(out):
            continue
        meta = json.load(open(os.path.join(DIR, f"scores_{tag}.json"), encoding="utf-8"))
        d0 = pd.Timestamp(meta["formation_date"])
        # 다음 달 마지막 거래일
        nm = (d0 + pd.offsets.MonthBegin(1))
        x = (nm + pd.offsets.MonthEnd(0)).date()
        while not cal.is_trading_day(x):
            x -= _dt.timedelta(days=1)
        d1 = pd.Timestamp(x)
        if long is None:
            long = pd.read_parquet(os.path.join(RAW_D, "daily_long.parquet"), columns=["code", "date", "close"])
            long = long[long["close"] > 0]
        if long["date"].max() < d1:
            continue                                   # 아직 다음 달 말 종가가 없다
        s = pd.read_csv(os.path.join(DIR, f), dtype={"code": str})
        s["code"] = s["code"].str.zfill(6)
        c0 = _month_end_close(long, s["code"], d0)
        c1 = _month_end_close(long, s["code"], d1)
        s["ret"] = (c1.reindex(s["code"]).values / c0.reindex(s["code"]).values) - 1
        s = s[np.isfinite(s["ret"])]
        uni = s["ret"].mean()
        res = dict(ym=meta["ym"], formation_date=str(d0.date()), outcome_date=str(d1.date()),
                   n=int(len(s)), source=meta.get("source"), universe_ret=float(uni),
                   top50_ret=float(s.loc[s["top50"], "ret"].mean()),
                   a_hot_ret=float(s.loc[s["a_hot"], "ret"].mean()))
        res["top50_minus_uni"] = res["top50_ret"] - uni
        res["a_hot_minus_uni"] = res["a_hot_ret"] - uni
        for k in LENSES:
            v = s[[k, "ret"]].dropna()
            res[f"ic_{k}"] = float(v[k].rank().corr(v["ret"].rank()))
        json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        L.append([dict(track="B", system="research", kind="evaluation", key=f"B:research:eval:{tag}",
                       mode="paper", source=meta.get("source"), payload=res)])
        done.append(res)
        print(f"트랙 B 평가 {meta['ym']} → {res['outcome_date']}: 상위50−유니버스 {res['top50_minus_uni']:+.2%}, "
              f"IC 성장 {res['ic_LC']:+.3f} 저평가 {res['ic_LD']:+.3f} 시장관심 {res['ic_LA']:+.3f}")
    return done


def history():
    """사전등록용 과거 월별 값 (2017-05 ~ 2026-08, study.load 의 fwd = 같은 월말→월말 정의)."""
    import study
    p = study.load()
    p["BCD"] = p[["LB", "LC", "LD"]].mean(axis=1)
    rows = []
    for ym, g in p.groupby("ym"):
        r = dict(ym=str(ym))
        for k in LENSES:
            r[f"ic_{k}"] = g[k].rank().corr(g["fwd"].rank())
        top = g.nlargest(TOPN, "BCD")
        hot = g[g["LA"].rank(pct=True) > 0.8]
        uni = g["fwd"].mean()
        r["top50_minus_uni"] = top["fwd"].mean() - uni
        r["a_hot_minus_uni"] = hot["fwd"].mean() - uni
        rows.append(r)
    return pd.DataFrame(rows)


def is_last_trading_day(d):
    import krx_calendar as cal
    return cal.is_trading_day(d) and cal.next_trading_day(d).month != d.month


def auto():
    today = _dt.datetime.now(KST).date()
    if is_last_trading_day(today):
        print("월말 거래일 — 재무 데이터 갱신 후 스냅샷")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "src", "fundamental", "refresh.py"), "--now", "--skip-daily"],
                           cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if r.returncode != 0:
            print(f"!! 재무 갱신 실패(code {r.returncode}) — 스냅샷 건너뜀(낡은 재무로 고정하지 않는다)")
        else:
            snapshot()
    evaluate()
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    cmd = a[0] if a else "auto"
    if cmd == "snapshot":
        ym = a[a.index("--ym") + 1] if "--ym" in a else None
        src = a[a.index("--source") + 1] if "--source" in a else "realtime"
        snapshot(ym, src)
    elif cmd == "evaluate":
        evaluate()
    else:
        sys.exit(auto())
