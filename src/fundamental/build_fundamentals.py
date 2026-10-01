# -*- coding: utf-8 -*-
"""DART 일괄 zip → 기업·분기별 재무 패널 (point-in-time 용).

산출
  data/interim/fund_long.parquet   필요한 계정만 뽑은 긴 표
  data/interim/fund_q.parquet      기업×분기 넓은 표 + TTM·성장률·주식수

규칙
  · 12월 결산법인만 (결산월=12, 상장사의 97%). 분기 정렬이 단순해진다.
  · 금융업(은행·증권·보험·금융기타 서식)은 뺀다 — 부채비율·유동비율이 무의미.
  · 연결재무제표가 있으면 연결, 없으면 별도.
  · 손익·현금흐름은 **누적(YTD)** 값을 읽어 TTM 을 만든다.
      TTM(q) = YTD(q, y) + 연간(y-1) - YTD(q, y-1)
  · 손익계산서는 02(손익계산서)와 03(포괄손익계산서) 두 파일에 나뉜다.
    한 회사는 둘 중 하나 또는 둘 다에 낸다 → 계정별로 먼저 나온 값.

**언제 알 수 있었나** (접수일이 없어서 법정기한 + 여유)
  1분기(3/31) → 5/15 기한 → **5월 말** 재조정부터 사용
  반기(6/30)  → 8/14 기한 → **8월 말**
  3분기(9/30) → 11/14 기한 → **11월 말**
  사업(12/31) → 3/31 기한 → **4월 말**
  기한을 넘겨 낸 회사(관리종목 후보)는 조금 일찍 쓰게 된다 — 상폐 쪽 편향이라
  보고서에서 따로 잰다.

**주식수** — 일괄자료에 발행주식수가 없다.
  S = 지배주주순이익(누적) / 기본주당이익(누적)  (가중평균 유통주식수)
  일봉은 **수정주가**다(삼성전자 2018 액면분할이 이음매 없이 이어진다,
  거래량은 비수정). 그래서 시가총액 = 수정주가 × '오늘 기준' 주식수 여야 한다.
  분할·무상증자는 IAS 33 에 따라 **전기 비교 EPS 가 소급 수정**된다.
    A = (이번 보고서의 전기 NI / 전기 EPS) / (작년 보고서의 당기 NI / 당기 EPS)
  A≈1 이면 그 1년 사이 사건이 없고, A=k 면 k배 분할·무상증자가 있었다.
  사건을 넘어 과거로 갈수록 주식수에 k 를 곱해 오늘 단위로 맞춘다.
"""
import os, sys, io, re, glob, zipfile
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DATA, INTERIM

RAW = os.path.join(DATA, "raw", "dart_bulk")
FIN_FORMS = ("금융", "보험", "은행", "증권")

TAGS = {
    # BS
    "Assets": "assets", "CurrentAssets": "cur_assets", "Liabilities": "liab",
    "CurrentLiabilities": "cur_liab", "Equity": "equity",
    "EquityAttributableToOwnersOfParent": "equity_own",
    "CashAndCashEquivalents": "cash", "IssuedCapital": "capital",
    "RetainedEarnings": "retained", "ShorttermBorrowings": "st_debt",
    "LongTermBorrowingsGross": "lt_debt", "BondsIssued": "bonds",
    "Inventories": "inventory",
    # PL
    "Revenue": "revenue", "OperatingIncomeLoss": "op", "ProfitLoss": "ni",
    "ProfitLossAttributableToOwnersOfParent": "ni_own",
    "BasicEarningsLossPerShare": "eps", "FinanceCosts": "fin_cost",
    "GrossProfit": "gross", "CostOfSales": "cogs",
    # CF
    "CashFlowsFromUsedInOperatingActivities": "cfo",
    "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities": "capex",
    "PurchaseOfPropertyPlantAndEquipment": "capex",
    "DividendsPaidClassifiedAsFinancingActivities": "div_paid",
    "DividendsPaid": "div_paid",
}
# 표준 태그를 안 쓴 회사(자체 entity 태그)용 — 항목명으로 보충
NAME_ALT = {
    "revenue": {"매출액", "수익(매출액)", "영업수익", "매출", "매출액(수익)", "수익"},
    "op": {"영업이익", "영업이익(손실)", "영업손익"},
}
FLOW = {"revenue", "op", "ni", "ni_own", "eps", "fin_cost", "gross", "cogs",
        "cfo", "capex", "div_paid"}
QEND = {"1Q": "03-31", "2Q": "06-30", "3Q": "09-30", "4Q": "12-31"}


def num(s):
    s = s.strip().replace(",", "")
    if not s or s == "-":
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


_EPS_BAD = ("희석", "우선주", "중단", "계속", "기타포괄", "총포괄")


def is_eps_label(label):
    """회사 고유 태그로 낸 기본주당이익 줄 — 항목명으로 찾는다.

    KT&G 는 2022~2024 EPS 를 entity 태그로 냈다. 표준 태그만 보면 주식수(NI/EPS)가 비어
    시가총액이 없어지고, 유동성 필터를 통과한 종목-월의 3.7% 가 유니버스에서 조용히 빠졌다.
    '기본및희석주당이익' 처럼 기본이 함께 적힌 줄은 받는다.
    """
    lab = re.sub(r"[\s\d.()\[\]·:,]", "", label)
    if "주당" not in lab or not any(k in lab for k in ("이익", "손익", "손실")):
        return False
    if "기본" in lab:
        return not any(k in lab for k in ("우선주", "중단", "계속"))
    return not any(k in lab for k in _EPS_BAD)


def pick_cols(head, kind, q):
    """현재값·전년동기값 열 위치."""
    h = [x.strip() for x in head]
    if q == "4Q":
        cur = h.index("당기")
        prev = h.index("전기") if "전기" in h else None
        return cur, prev
    if kind == "PL":
        cur = next(i for i, x in enumerate(h) if x.startswith("당기") and "누적" in x)
        prev = next(i for i, x in enumerate(h) if x.startswith("전기") and "누적" in x)
        return cur, prev
    cur = next(i for i, x in enumerate(h) if x.startswith("당기"))
    if kind == "CF":
        prev = next(i for i, x in enumerate(h) if x.startswith("전기") and x != "전기")
        return cur, prev
    return cur, None


def parse_zip(path):
    base = os.path.basename(path)
    year, q, kind = base.split("_")[:3]
    z = zipfile.ZipFile(path)
    out = []
    for n in z.namelist():
        nm = n.encode("cp437").decode("cp949", "replace")
        if any(f in nm for f in FIN_FORMS):
            continue
        cons = "연결" in nm
        txt = z.read(n).decode("cp949", "replace").splitlines()
        head = txt[0].rstrip("\r\n").split("\t")
        cur, prev = pick_cols(head[12:], kind, q)
        for line in txt[1:]:
            f = line.split("\t")
            if len(f) < 13 or f[6].strip() != "12":
                continue
            tag = f[10].strip()
            short = tag.split("_", 1)[1] if "_" in tag else tag
            item = TAGS.get(short) if tag.startswith(("ifrs", "dart")) else None
            label = f[11].strip()
            if item is None:
                for k, names in NAME_ALT.items():
                    if label in names:
                        item = k + "_nm"
                        break
            if item is None and kind == "PL" and is_eps_label(label):
                item = "eps_nm"
            if item is None:
                continue
            v = f[12:]
            cv = num(v[cur]) if cur < len(v) else np.nan
            pv = num(v[prev]) if prev is not None and prev < len(v) else np.nan
            out.append((f[1].strip("[] "), f[2].strip(), f[3].strip(), f[4].strip(),
                        f[5].strip(), f[7].strip(), int(year), q, kind, cons, item, cv, pv))
    cols = ["code", "name", "market", "ind", "ind_name", "pend", "year", "q", "kind",
            "cons", "item", "cur", "prev"]
    return pd.DataFrame(out, columns=cols)


def build_long():
    files = sorted(glob.glob(os.path.join(RAW, "*.zip")))
    parts = []
    for i, p in enumerate(files):
        d = parse_zip(p)
        parts.append(d)
        print(f"  [{i+1}/{len(files)}] {os.path.basename(p)} {len(d):,}행")
    d = pd.concat(parts, ignore_index=True)
    d = d[d["market"].isin(["유가증권시장상장법인", "코스닥시장상장법인"])]
    d["market"] = d["market"].map({"유가증권시장상장법인": "KOSPI", "코스닥시장상장법인": "KOSDAQ"})
    d.to_parquet(os.path.join(INTERIM, "fund_long.parquet"), index=False)
    return d


def to_wide(d):
    # 결산기준일이 분기말과 어긋나는 행(결산월 변경 등)은 버린다
    d = d[d["pend"].str[5:] == d["q"].map(QEND)]
    # 항목명 대체 EPS: 표준 태그가 없을 때만 쓰이도록 뒤에 붙인다(별도 NI·EPS 피벗보다 먼저)
    alt = d[d["item"] == "eps_nm"].copy()
    alt["item"] = "eps"
    d = pd.concat([d[d["item"] != "eps_nm"], alt], ignore_index=True)
    # 주식수용: 별도재무제표의 NI·EPS. 연결 EPS 는 중단영업·지배지분 처리 때문에
    # 연결 NI 와 어긋나는 일이 잦다(풀무원 2026 연결 NI/EPS = 6,486만주, 별도 = 3,953만주(정답)).
    sep = d[~d["cons"] & d["item"].isin(["eps", "ni"])].drop_duplicates(["code", "year", "q", "item"])
    sep = sep.pivot_table(index=["code", "year", "q"], columns="item", values="cur", aggfunc="first")
    sep.columns = [c + "_sep" for c in sep.columns]
    # 회사·분기마다 연결 BS 가 있으면 연결만
    has_c = d[(d["kind"] == "BS") & d["cons"]].groupby(["code", "year", "q"]).size()
    key = pd.MultiIndex.from_frame(d[["code", "year", "q"]])
    d = d[d["cons"] == key.isin(has_c.index)]
    # 항목명 대체값은 표준 태그가 없을 때만
    for k in NAME_ALT:
        alt = d[d["item"] == k + "_nm"].copy()
        alt["item"] = k
        # 대체값을 뒤에 붙인다 → drop_duplicates(keep=first) 가 표준 태그를 고른다
        d = pd.concat([d[d["item"] != k + "_nm"], alt], ignore_index=True)
    d = d.drop_duplicates(["code", "year", "q", "item"], keep="first")
    meta = d.groupby(["code", "year", "q"])[["name", "market", "ind", "ind_name"]].first()
    cur = d.pivot_table(index=["code", "year", "q"], columns="item", values="cur", aggfunc="first")
    prev = d.pivot_table(index=["code", "year", "q"], columns="item", values="prev", aggfunc="first")
    prev = prev[[c for c in ("ni_own", "ni", "eps", "revenue", "op", "cfo") if c in prev]]
    prev.columns = [c + "_py" for c in prev.columns]
    w = meta.join(cur).join(prev).join(sep).reset_index()
    # 별도재무제표만 내는 회사는 '지배주주' 계정이 없다 → 전체 값이 곧 지배주주 몫
    w["ni_own"] = w["ni_own"].fillna(w["ni"])
    w["ni_own_py"] = w["ni_own_py"].fillna(w["ni_py"])
    w["equity_own"] = w["equity_own"].fillna(w["equity"])
    w["qn"] = w["q"].str[0].astype(int)
    w["t"] = w["year"] * 4 + w["qn"] - 1          # 분기 일련번호
    return w.sort_values(["code", "t"]).reset_index(drop=True)


def add_ttm(w):
    idx = w.set_index(["code", "t"])
    out = {}
    for c in FLOW - {"eps"}:
        if c not in w:
            continue
        s = idx[c]
        ly = s.rename(index=lambda t: t + 4, level=1)          # t 에 1년 전 같은 분기 값
        ann_prev = idx.loc[idx["qn"] == 4, c]                  # 연간
        # t 의 직전 사업연도 연간 = year-1 의 4Q → 일련번호 (year-1)*4+3
        yr = idx["year"]
        key = pd.MultiIndex.from_arrays([idx.index.get_level_values(0), (yr - 1) * 4 + 3])
        a = ann_prev.reindex(key).values
        l = ly.reindex(idx.index).values
        ttm = np.where(idx["qn"] == 4, s.values, s.values + a - l)
        out[c + "_ttm"] = ttm
    for k, v in out.items():
        idx[k] = v
    return idx.reset_index()


def add_shares(w):
    """가중평균 주식수 S = NI_own / EPS, 그리고 분할·무상증자 소급계수."""
    w = w.copy()
    ni = w["ni_own"].fillna(w["ni"])
    ni_py = w["ni_own_py"].fillna(w["ni_py"])
    # EPS 는 원 단위 정수라 작으면 반올림 오차가 크다(EPS 25원이면 ±2%)
    ok_s = (w["eps_sep"].abs() >= 25) & (w["ni_sep"].abs() > 0)
    ok_c = (w["eps"].abs() >= 25) & (ni.abs() > 0)
    w["shares_raw"] = np.where(ok_s, w["ni_sep"] / w["eps_sep"],
                               np.where(ok_c, ni / w["eps"], np.nan))
    w["shares_src"] = np.where(ok_s, "sep", np.where(ok_c, "cons", ""))
    ok = (w["eps"].abs() >= 5) & (ni.abs() > 0)
    w["shares_cons"] = np.where(ok, ni / w["eps"], np.nan)
    okp = (w["eps_py"].abs() >= 5) & (ni_py.abs() > 0)
    w["shares_py_restated"] = np.where(okp, ni_py / w["eps_py"], np.nan)
    w.loc[w["shares_raw"] <= 0, "shares_raw"] = np.nan
    w.loc[w["shares_py_restated"] <= 0, "shares_py_restated"] = np.nan
    # 1년 전 같은 분기의 원래 S
    s0 = w.set_index(["code", "t"])["shares_raw"]
    key = pd.MultiIndex.from_arrays([w["code"], w["t"] - 4])
    w["shares_py_orig"] = s0.reindex(key).values
    w["A"] = w["shares_py_restated"] / w["shares_py_orig"]
    return w


def adjust_factor(w):
    """사건(A 가 1 에서 크게 벗어남)을 찾아 '오늘 단위' 계수 C 를 만든다.

    A 는 (t-4, t] 구간의 분할·무상증자 배수. 정확한 분기는 그 사이 shares_raw 가
    가장 크게 뛴 곳으로 잡는다. C(t) = t 보다 뒤에 일어난 사건 배수의 곱.
    """
    rows = []
    for code, g in w.groupby("code", sort=False):
        g = g.sort_values("t")
        t = g["t"].values
        S = g["shares_raw"].values
        A = g["A"].values
        ev = {}                                     # 사건 분기 → 배수
        for i in range(len(g)):
            a = A[i]
            if not np.isfinite(a) or abs(np.log(a)) < np.log(1.25):
                continue
            # 반올림: 흔한 비율(2,2.5,5,10,0.1...)로 스냅하지는 않는다 — 무상증자 1.3 등도 있다
            win = [j for j in range(len(g)) if t[i] - 4 < t[j] <= t[i]]
            best, bj = 0, None
            for j in win:
                if j == 0 or not np.isfinite(S[j]):
                    continue
                pj = j - 1
                while pj >= 0 and not np.isfinite(S[pj]):
                    pj -= 1
                if pj < 0:
                    continue
                jump = abs(np.log(S[j] / S[pj]))
                if jump > best:
                    best, bj = jump, j
            if bj is None:
                continue
            # 확인: 원래 보고서들의 주식수 점프가 소급계수와 맞아야 사건으로 인정.
            # EPS 가 작은 적자 기업은 A 가 잡음으로 흔들린다(대유플러스 0.47~1.66).
            pj = bj - 1
            while not np.isfinite(S[pj]):
                pj -= 1
            if abs(np.log(S[bj] / S[pj]) - np.log(a)) > 0.15:
                continue
            # 같은 사건이 이후 4개 분기 보고서에서 반복 검출된다 → 한 번만
            if any(abs(t[bj] - k) <= 0 for k in ev):
                continue
            if any(t[bj] - 4 < k <= t[bj] + 4 and abs(np.log(v / a)) < 0.2 for k, v in ev.items()):
                continue
            ev[t[bj]] = a
        C = np.ones(len(g))
        for k, v in ev.items():
            C[t < k] *= v
        rows.append(pd.DataFrame({"code": code, "t": t, "C": C,
                                  "n_events": len(ev)}))
    c = pd.concat(rows)
    return w.merge(c, on=["code", "t"], how="left")


def main():
    p = os.path.join(INTERIM, "fund_long.parquet")
    if os.path.exists(p) and "--reparse" not in sys.argv:
        d = pd.read_parquet(p)
        print(f"fund_long 재사용 {len(d):,}행")
    else:
        d = build_long()
    w = to_wide(d)
    w = add_ttm(w)
    w = add_shares(w)
    w = adjust_factor(w)
    # 주식수는 결측이면 직전 값을 이어 쓴다(적자 분기는 EPS 가 작아 불안정)
    w = w.sort_values(["code", "t"])
    w["shares_adj"] = (w["shares_raw"] * w["C"])
    w["shares_adj"] = w.groupby("code")["shares_adj"].ffill(limit=4)
    w.to_parquet(os.path.join(INTERIM, "fund_q.parquet"), index=False)
    print(f"fund_q {len(w):,}행 / {w['code'].nunique()}사 / 분기 {w['t'].min()//4}~{w['t'].max()//4}")
    print("분할·무상증자 사건 검출 회사:", (w.groupby("code")["n_events"].first() > 0).sum())
    print(w[["revenue_ttm", "op_ttm", "ni_own_ttm", "cfo_ttm", "equity", "shares_adj"]].notna().mean().round(3))


if __name__ == "__main__":
    main()
