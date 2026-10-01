# -*- coding: utf-8 -*-
"""종목별 배당수익률 (배당락 월 기준) — DART 현금흐름표 '배당금 지급'으로 복원.

왜 필요한가
  네이버 일봉은 분할·무상증자만 수정하고 **배당은 수정하지 않는다**(KT&G 는 해마다 ~5%를
  주는데 실제/수정 종가 비율이 2015~2026 내내 1.0). 그래서 지금까지의 수익률은 배당이 빠진
  가격수익이었다. 반대로 ETF(069500) 일봉은 분배금이 반영돼 있어 KODEX 200TR 과 같다.

방법
  · 배당금 지급(현금흐름표, 별도재무제표 우선 — 연결은 자회사의 비지배주주 배당이 섞인다)
    누적값을 분기별로 차분 → 분기 지급액 D
  · 지급 분기 → 배당락 월 (한국 12월 결산의 관행)
        4~6월 지급 → 전년 12월 (결산배당; 4월 지급)
        7~9월 지급 → 6월 (중간배당)
        10~12월 지급 → 9월 (분기배당)
        1~3월 지급 → 전년 12월 (드묾)
    2023년 배당절차 개선 이후 일부 회사는 기준일이 2~3월로 옮겨졌다 → 그 회사들은
    배당락을 2~3개월 일찍 잡는다(보유가 이어지는 포트폴리오에선 영향 작음, 한계에 적는다).
  · 배당수익률 = D / 배당락 월말 시가총액(패널).  15% 넘는 값은 오류로 보고 버린다.

산출: data/interim/div_yield.parquet  (ym × code)
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from streams import INTERIM, OUT     # noqa: E402

CACHE = os.path.join(INTERIM, "div_yield.parquet")
EX_MONTH = {1: (-1, 12), 2: (-1, 12), 3: (0, 6), 4: (0, 9)}     # 지급 분기 → (연도 이동, 배당락 월)


def parse_cf():
    """현금흐름표 원자료에서 '배당금 지급' 줄을 **항목명으로** 찾는다.

    표준 태그(DividendsPaidClassifiedAsFinancingActivities)만 보면 회사 고유(entity) 태그를 쓴
    회사가 빠진다 — SK텔레콤·기아는 2022년까지 고유 태그라 첫 판에서 배당 0 으로 나왔다.
    """
    import glob, zipfile, re
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fundamental"))
    from build_fundamentals import pick_cols, num, RAW, FIN_FORMS, QEND
    bad = ("미지급", "수취", "수령", "수입", "비지배", "자회사", "증가", "감소", "환입")
    out = []
    for f in sorted(glob.glob(os.path.join(RAW, "*_CF_*.zip"))):
        year, q = os.path.basename(f).split("_")[:2]
        z = zipfile.ZipFile(f)
        for n in z.namelist():
            nm = n.encode("cp437").decode("cp949", "replace")
            if any(x in nm for x in FIN_FORMS):
                continue
            cons = "연결" in nm
            txt = z.read(n).decode("cp949", "replace").splitlines()
            cur, _ = pick_cols(txt[0].rstrip("\r\n").split("\t")[12:], "CF", q)
            for line in txt[1:]:
                x = line.split("\t")
                if len(x) < 13 or x[6].strip() != "12" or x[7].strip()[5:] != QEND[q]:
                    continue
                lab = re.sub(r"[\s\d.()]", "", x[11])
                tag = x[10]
                std = "DividendsPaid" in tag
                if not (std or ("배당" in lab and any(k in lab for k in ("지급", "유출", "지불")))):
                    continue
                if any(k in lab for k in bad):
                    continue
                v = num(x[12 + cur]) if 12 + cur < len(x) else np.nan
                out.append((x[1].strip("[] "), int(year), q, cons, std, abs(v) if np.isfinite(v) else np.nan))
    d = pd.DataFrame(out, columns=["code", "year", "q", "cons", "std", "v"]).dropna()
    # 한 보고서에 여러 줄이면(보통주/우선주로 나눔 등) 표준 태그가 있으면 그것, 없으면 합계
    std = d[d["std"]].groupby(["code", "year", "q", "cons"])["v"].first()
    oth = d[~d["std"]].groupby(["code", "year", "q", "cons"])["v"].sum()
    return std.combine_first(oth).rename("v").reset_index()


def build():
    if os.path.exists(CACHE):
        return pd.read_parquet(CACHE)
    L = parse_cf()
    sep = L[~L["cons"]].drop_duplicates(["code", "year", "q"]).set_index(["code", "year", "q"])["v"]
    con = L[L["cons"]].drop_duplicates(["code", "year", "q"]).set_index(["code", "year", "q"])["v"]
    ytd = sep.combine_first(con).rename("ytd")
    # 보고서는 냈는데 배당 줄이 없는 분기 = 그때까지 지급 0. 1분기에 배당이 없는 회사는
    # 1분기 현금흐름표에 줄 자체가 없어서, 이걸 결측으로 두면 4월 결산배당이 통째로 빠진다
    # (첫 판에서 KT&G 2017~2022 가 0 으로 나왔다).
    filed = pd.read_parquet(os.path.join(INTERIM, "fund_q.parquet"), columns=["code", "year", "q"])
    filed = pd.MultiIndex.from_frame(filed.drop_duplicates())
    ytd = ytd.reindex(ytd.index.union(filed)).fillna(0).rename("ytd").reset_index()
    ytd.columns = ["code", "year", "q", "ytd"]
    ytd["qn"] = ytd["q"].str[0].astype(int)
    ytd = ytd.sort_values(["code", "year", "qn"])
    prev = ytd.groupby(["code", "year"])["ytd"].shift(1)
    # 직전 분기 보고서 자체가 없으면 차분할 수 없다 → 버린다
    has_prev = ytd.groupby(["code", "year"])["qn"].shift(1) == ytd["qn"] - 1
    ytd["D"] = np.where(ytd["qn"] == 1, ytd["ytd"], np.where(has_prev, ytd["ytd"] - prev, np.nan))
    d = ytd[ytd["D"] > 0].copy()
    sh = d["qn"].map(lambda q: EX_MONTH[q][0])
    mo = d["qn"].map(lambda q: EX_MONTH[q][1])
    d["ym"] = pd.PeriodIndex.from_fields(year=d["year"] + sh, month=mo, freq="M")

    p = pd.read_parquet(os.path.join(INTERIM, "fund_panel.parquet"), columns=["code", "ym", "px", "shares_q"])
    p = p.sort_values(["code", "ym"])
    # 패널 주식수는 EPS 가 불안정하면 결측이 된다(KT&G 2023-08~) → 배당수익률 계산에는 직전 값을 이어 쓴다
    p["shares_f"] = p.groupby("code")["shares_q"].ffill()
    p["mcap_f"] = p["px"] * p["shares_f"]
    d = d.merge(p[["code", "ym", "mcap_f"]], on=["code", "ym"], how="left")
    d["dy"] = d["D"] / d["mcap_f"]
    n0, n_na = len(d), int(d["dy"].isna().sum())
    bad = d["dy"] > 0.15
    d = d[d["dy"].notna() & ~bad]
    print(f"배당 사건 {n0:,} → 사용 {len(d):,} (시총 없음 {n_na}, 15% 초과 버림 {int(bad.sum())})")
    m = d.groupby(["ym", "code"])["dy"].sum().unstack()
    m.index = m.index.astype(str)
    m.to_parquet(CACHE)
    return m


def load():
    m = build()
    m.index = pd.PeriodIndex(m.index, freq="M")
    return m


def check():
    """알려진 고배당·우량주로 연간 배당수익률을 눈으로 대조."""
    m = load()
    p = pd.read_parquet(os.path.join(INTERIM, "fund_panel.parquet"), columns=["code", "ym", "name"])
    names = p.drop_duplicates("code").set_index("code")["name"]
    y = m.groupby(m.index.year).sum()
    for c in ("033780", "005930", "030200", "017670", "000270", "086790"):
        if c in y:
            print(c, names.get(c, ""), (y[c] * 100).round(2).to_dict())
    # 전체 분포: 유니버스 평균 연 배당수익률
    tot = m.groupby(m.index.year).sum()
    print("배당 준 종목의 연 배당수익률 중앙값(%):", (tot.where(tot > 0).median(axis=1) * 100).round(2).to_dict())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    check()
