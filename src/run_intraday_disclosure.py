# -*- coding: utf-8 -*-
"""공시를 붙이면 달라지는가 — 복합 신호의 세 번째 축.

§4.7 에서 가격·거래량 16종이 전멸했다. 그때 계산한 문턱은 이랬다.
  손익분기 rho ~= 0.08,  가격·거래량이 실제 달성한 표본외 rho = 0.026.
공시가 그 격차를 메우는지 **실제 데이터로** 검정한다.

데이터 — KIND (키 불필요, 과거 열림, **분 단위 접수시각**)
  DART OpenAPI 의 list.json 은 접수일자만 주어 장중/장후 구분이 안 된다.
  KIND 는 접수시각을 분 단위로 준다. 이 연구에 필요한 것이 정확히 이것이다.

시각을 반드시 지킨다
  10:00 진입 시점에 알 수 있는 공시만 쓴다.
    dsc_pre  전일 15:00 이후 ~ 당일 09:00   (개장 전 이미 공표)
    dsc_h1   당일 09:00 ~ 10:00             (관측창 안)
  당일 10:00 이후 접수분은 **절대 쓰지 않는다.** 그게 룩어헤드다.
  공시의 68%가 15시 이후에 몰려 있어, 이 규칙을 어기면 결과가 크게 부풀려진다.

내는 것
  1. 공시 유무·건수별 10:00->종가 (공시가 장중 상승을 예고하는가)
  2. 유형별 (호재/악재로 갈리는가)
  3. 가격·거래량 16종에 공시를 **추가**했을 때 rho 가 오르는가
     — 이게 '공시를 붙이면 되는가'의 직접적인 답이다.
"""
import os, sys, math, re
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, DATA
from engine import FEE_BUY, FEE_SELL
from run_friday import tstat
from run_intraday_signal import build, realized, daily, summ, show, SIGNALS, SLIP, TARGET
from run_intraday_combo import ranks, ols_fit, topn, walkforward

KIND = os.path.join(DATA, "raw", "kind", "disclosures.parquet")

# 제목 키워드 -> 유형. 완전하지 않지만 큰 덩어리는 잡는다.
TYPES = {
    "유상증자": ["유상증자"],
    "무상증자": ["무상증자"],
    "전환사채": ["전환사채", "신주인수권부사채", "교환사채"],
    "공급계약": ["공급계약", "단일판매", "수주"],
    "실적": ["영업(잠정)실적", "매출액또는손익구조", "결산실적"],
    "최대주주변경": ["최대주주", "경영권"],
    "감자": ["감자"],
    "거래정지·관리": ["관리종목", "상장폐지", "거래정지", "투자주의환기"],
    "자기주식": ["자기주식"],
    "소송·횡령": ["소송", "횡령", "배임"],
}


def load_disclosures():
    if not os.path.exists(KIND):
        print(f"공시 데이터가 없다: {KIND}")
        print("  먼저: python src/fetch_kind.py 2023-09-01 2026-09-23")
        return None
    d = pd.read_parquet(KIND)
    d = d[d["code"].notna()].copy()
    d["code"] = d["code"].astype(str).str.zfill(6)
    d["date"] = pd.to_datetime(d["date"])
    hm = d["time"].str.split(":", expand=True).astype(int)
    d["mins"] = hm[0] * 60 + hm[1]
    d["title"] = d["title"].fillna("")
    for nm, kws in TYPES.items():
        # 제목에 괄호가 있다("영업(잠정)실적"). 이스케이프하지 않으면 정규식 그룹이 된다.
        d[f"t_{nm}"] = d["title"].str.contains(
            "|".join(re.escape(k) for k in kws), regex=True)
    return d


def attach(x, d):
    """10:00 시점에 알 수 있는 공시만 붙인다."""
    days = pd.Index(sorted(x["date"].unique()))

    # 당일 09:00~10:00 접수분
    h1 = d[(d["mins"] >= 9 * 60) & (d["mins"] < 10 * 60)]
    g_h1 = h1.groupby(["code", "date"]).size().rename("dsc_h1")

    # 전일 15:00 이후 ~ 당일 09:00 (전일 장마감 후 + 당일 개장 전)
    # 전일 15시 이후 공시는 '다음 거래일' 개장 전에 알려진 것이다
    nxt = pd.Series(days, index=days).shift(-1)
    late = d[d["mins"] >= 15 * 60].copy()
    late["eff"] = late["date"].map(nxt)
    early = d[d["mins"] < 9 * 60].copy()
    early["eff"] = early["date"]
    pre = pd.concat([late[["code", "eff"]], early[["code", "eff"]]])
    pre = pre.dropna(subset=["eff"])
    g_pre = pre.groupby(["code", "eff"]).size().rename("dsc_pre")
    g_pre.index = g_pre.index.set_names(["code", "date"])

    x = x.copy()
    x["code"] = x["code"].astype(str).str.zfill(6)
    x = x.join(g_h1, on=["code", "date"]).join(g_pre, on=["code", "date"])
    x["dsc_h1"] = x["dsc_h1"].fillna(0)
    x["dsc_pre"] = x["dsc_pre"].fillna(0)
    x["dsc_known"] = x["dsc_h1"] + x["dsc_pre"]
    x["dsc_any"] = (x["dsc_known"] > 0).astype(float)

    # 유형별 플래그 (알 수 있는 구간만)
    for nm in TYPES:
        m = d[d[f"t_{nm}"]]
        m_late = m[m["mins"] >= 15 * 60].copy(); m_late["eff"] = m_late["date"].map(nxt)
        m_early = m[m["mins"] < 9 * 60].copy(); m_early["eff"] = m_early["date"]
        m_h1 = m[(m["mins"] >= 9 * 60) & (m["mins"] < 10 * 60)].copy()
        m_h1["eff"] = m_h1["date"]
        mm = pd.concat([m_late[["code", "eff"]], m_early[["code", "eff"]],
                        m_h1[["code", "eff"]]]).dropna(subset=["eff"])
        gg = mm.groupby(["code", "eff"]).size().rename(f"d_{nm}")
        gg.index = gg.index.set_names(["code", "date"])
        x = x.join(gg, on=["code", "date"])
        x[f"d_{nm}"] = x[f"d_{nm}"].fillna(0)
    return x


DSC = ["dsc_known", "dsc_pre", "dsc_h1", "dsc_any"]


def zday(s, dates):
    g = s.groupby(dates)
    return ((s - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 215, "display.unicode.east_asian_width", True)
    d = load_disclosures()
    if d is None:
        return
    x = build()
    net, hit = realized(x)
    x = x.assign(_net=net.values, _hit=hit.astype(float))
    cover = (d["date"].min(), d["date"].max())
    x = x[(x["date"] >= cover[0]) & (x["date"] <= cover[1])]
    x = attach(x, d)
    cost = 2 * SLIP + FEE_BUY + FEE_SELL + x["tax"].mean()

    print("=" * 106)
    print("■ 공시를 붙이면 달라지는가 (KIND, 분 단위 접수시각)")
    print("=" * 106)
    print(f"  공시 {len(d):,}건 / {d['date'].nunique()}일 / {d['code'].nunique():,}종목")
    hh = d["mins"] // 60
    print(f"  접수시각 분포: 09시 이전 {(hh<9).mean():.1%} / "
          f"09~10시 {((hh>=9)&(hh<10)).mean():.1%} / "
          f"10~15시 {((hh>=10)&(hh<15)).mean():.1%} / 15시 이후 {(hh>=15).mean():.1%}")
    print(f"  패널 {len(x):,}건 / {x['date'].nunique()}거래일")
    print(f"  10:00 시점에 알 수 있는 공시가 있는 종목일 "
          f"{x['dsc_any'].mean():.2%} (평균 {x['dsc_known'].mean():.3f}건)")

    # ── 1. 건수별 ────────────────────────────────────────────────────
    print()
    print("[1] 10:00 시점 기지(旣知) 공시 건수별 — 10:00 -> 종가")
    rows = []
    for lab, m in (("공시 없음", x["dsc_known"] == 0),
                   ("1건", x["dsc_known"] == 1),
                   ("2건", x["dsc_known"] == 2),
                   ("3건 이상", x["dsc_known"] >= 3),
                   ("개장 전만 (dsc_pre>0)", x["dsc_pre"] > 0),
                   ("관측창 내 (dsc_h1>0)", x["dsc_h1"] > 0)):
        g = x[m]
        if len(g) < 500:
            continue
        s = g.groupby("date")["_net"].mean()
        r = summ(s, lab, dict(도달률=g["_hit"].mean()))
        if r:
            r["건수"] = len(g)
            r["기저선"] = g["fwd"].mean()
            rows.append(r)
    t1 = pd.DataFrame(rows)
    if not len(t1):
        print("  표본 부족 — 매매일 40일 이상인 구간이 없다. 수집 범위를 넓힐 것.")
        return
    v = t1.copy()
    v["기저선"] = t1["기저선"].map(lambda z: f"{z*100:+.4f}%")
    v["건수"] = t1["건수"].map(lambda z: f"{z:,}")
    show(v)

    # ── 2. 유형별 ────────────────────────────────────────────────────
    print()
    print("[2] 공시 유형별 (10:00 시점 기지분만)")
    rows = []
    for nm in TYPES:
        g = x[x[f"d_{nm}"] > 0]
        if len(g) < 300:
            continue
        s = g.groupby("date")["_net"].mean()
        r = summ(s, nm, dict(도달률=g["_hit"].mean()))
        if r:
            r["건수"] = len(g)
            r["기저선"] = g["fwd"].mean()
            rows.append(r)
    t2 = pd.DataFrame(rows)
    if not len(t2):
        print("  유형별 표본 부족.")
        t2 = pd.DataFrame(columns=["신호", "회당", "t값", "도달률", "건수", "기저선"])
    else:
        t2 = t2.sort_values("회당", ascending=False)
    v = t2.copy()
    v["기저선"] = t2["기저선"].map(lambda z: f"{z*100:+.4f}%")
    v["건수"] = t2["건수"].map(lambda z: f"{z:,}")
    show(v)
    thr = math.sqrt(2 * math.log(max(len(t2), 2))) if len(t2) else float("nan")
    print(f"  다중검정 문턱 t >= {thr:.2f} ({len(t2)}유형) -> "
          f"넘는 것 {int((t2['t값']>=thr).sum())}개")

    # ── 3. rho 가 오르는가 ───────────────────────────────────────────
    print()
    print("=" * 106)
    print("[3] 공시를 추가하면 예측력(rho)이 오르는가 — 전진 표본외")
    print("=" * 106)
    extra = DSC + [f"d_{n}" for n in TYPES]
    rows = []
    for lab, cols in (("가격·거래량 16종", SIGNALS),
                      ("+ 공시 건수 4종", SIGNALS + DSC),
                      ("+ 공시 건수·유형 전체", SIGNALS + extra),
                      ("공시만", extra)):
        import run_intraday_combo as C
        old = C.SIGNALS
        try:
            C.SIGNALS = cols
            p = C.walkforward(x)
            if p is None:
                continue
            p["date"] = pd.to_datetime(p["date"])
            pz = zday(pd.Series(p["s_net"].values, index=p.index), p["date"])
            pn = zday(pd.Series(p["net"].values, index=p.index), p["date"])
            rho = float(np.corrcoef(pz, pn)[0, 1])
            s3, y3 = topn(p, "s_net", 3)
            s10, y10 = topn(p, "s_net", 10)
            rows.append(dict(신호군=lab, 변수=len(cols), rho표본외=rho,
                             상위3=s3.mean(), t3=tstat(s3),
                             상위10=s10.mean(), t10=tstat(s10)))
        finally:
            C.SIGNALS = old
    t3 = pd.DataFrame(rows)
    v = t3.copy()
    v["rho표본외"] = t3["rho표본외"].map(lambda z: f"{z:+.4f}")
    for c in ("상위3", "상위10"):
        v[c] = t3[c].map(lambda z: f"{z*100:+.3f}%")
    for c in ("t3", "t10"):
        v[c] = t3[c].map(lambda z: f"{z:+.2f}")
    print(v.to_string(index=False))
    print()
    print(f"  손익분기 rho ~= 0.08 (§4.7 부분예지 검정). "
          f"최고 달성 rho = {t3['rho표본외'].max():+.4f}")
    print(f"  판정: {'넘었다' if t3['rho표본외'].max() >= 0.08 else '못 넘었다'}. "
          f"비용 {cost*100:.3f}%p 를 넘긴 신호군 "
          f"{int((t3['상위3']>0).sum())}/{len(t3)}개")

    for nm, t in (("intraday_dsc_count", t1), ("intraday_dsc_type", t2),
                  ("intraday_dsc_rho", t3)):
        t.to_csv(os.path.join(RESULTS, f"{nm}.csv"), index=False, encoding="utf-8-sig")
    print("\n  저장: results/intraday_dsc_*.csv")


if __name__ == "__main__":
    main()
