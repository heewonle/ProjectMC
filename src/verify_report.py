# -*- coding: utf-8 -*-
"""REPORT.md 인용 수치 자동 대조.

보고서 표에서 숫자를 뽑아 results/*.csv 의 실제 값과 맞춰본다.
허용 오차 밖이면 [X]로 표시한다.
"""
import os, sys, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = open(os.path.join(ROOT, "REPORT.md"), encoding="utf-8").read()
OK, BAD = [], []


def chk(label, reported, actual, tol=0.02, pct=False):
    """reported/actual 비교. tol은 상대오차(절대값이 작으면 절대오차)."""
    if actual is None or (isinstance(actual, float) and not np.isfinite(actual)):
        BAD.append((label, reported, "계산불가"))
        return
    d = abs(reported - actual)
    rel = d / max(abs(actual), 1e-9)
    good = (rel <= tol) or (d <= (0.02 if pct else 0.005))
    (OK if good else BAD).append((label, reported, actual))


def csv(f):
    return pd.read_csv(os.path.join(RESULTS, f))


def sect(head):
    """REPORT.md 에서 한 절만 잘라낸다.

    §4.8 과 §4.9 는 행 이름이 겹친다('없음', '1건', '관측창 내 ...').
    전체에서 정규식을 돌리면 먼저 나오는 절의 표를 잡아 엉뚱한 값과 대조한다.
    실제로 그렇게 6건이 불일치로 떴다. 절 단위로 자른 뒤에 찾는다.
    """
    i = REP.find(head)
    if i < 0:
        return ""
    nl = chr(10)
    j = REP.find(nl + "### ", i + len(head))
    k = REP.find(nl + "## ", i + len(head))
    ends = [e for e in (j, k) if e > 0]
    return REP[i:min(ends)] if ends else REP[i:]


def main():
    # ── §4.1 10만원 표 ───────────────────────────────────────────────
    a = csv("answer_RVOL급증.csv").set_index("기법")
    rows = re.findall(
        r"\|\s*(?:\*\*)?(?:\[벤치\]\s*)?([A-Z]?\d?\.?\s*[^|]*?)(?:\*\*)?\s*\|\s*"
        r"([\d,]+)\s*\|\s*(?:\*\*)?([\d,]+)(?:\*\*)?\s*\|\s*(?:\*\*)?([\d,]+)(?:\*\*)?\s*\|",
        REP)
    name_map = {
        "KOSPI 지수 그냥 보유": "[벤치] KOSPI 지수 보유",
        "KOSDAQ 지수 그냥 보유": "[벤치] KOSDAQ 지수 보유",
        "D3. 급등주 종가베팅 (오버나이트)": "D3.급등주 종가베팅",
        "D2. 종가베팅 (오버나이트)": "D2.종가베팅(오버나이트)",
        "C3. 전일 급락주 반등": "C3.전일 급락주 반등(-10%↓)",
        "B3. 갭하락 반등": "B3.갭하락 반등(-3%↓)",
        "H5. VWAP 눌림목": "H5.VWAP 눌림목",
        "B2. 갭상승 추격 + 손절3%": "B2.갭상승 추격+손절3%",
        "H3. ORB + ATR손절 + 10R (논문 재현)": "H3.ORB+ATR손절+10R(논문식)",
        "C1. 전일 급등주 추격": "C1.전일 급등주 추격(+15%↑)",
        "D1. 시가매수-종가매도 (순수 장중)": "D1.시가매수-종가매도(장중)",
        "A1. 변동성 돌파 K=0.5": "A1.변동성돌파 K=0.5",
        "A4. 전일고가 돌파": "A4.전일고가 돌파",
        "H1. ORB 개장60분 돌파": "H1.ORB 개장60분 돌파",
    }
    n = 0
    for nm, y24, y25, y26 in rows:
        key = name_map.get(nm.strip())
        if not key or key not in a.index:
            continue
        n += 1
        for col, v in (("2024년", y24), ("2025년", y25), ("2026년(9월까지)", y26)):
            chk(f"§4.1 {key} {col}", float(v.replace(",", "")), float(a.loc[key, col]), tol=0.01)
    print(f"§4.1 10만원 표: {n}개 기법 × 3개년 대조")

    # ── §5.2 휴장 전략 ───────────────────────────────────────────────
    cs = csv("closure_strategies.csv").set_index("전략")
    for lab, key in (("금요일만", "금요일만 (기존)"), ("휴장 2일 이상", "휴장 2일 이상"),
                     ("휴장 3일 이상", "휴장 3일 이상")):
        m = re.search(r"\|\s*(?:\*\*)?" + re.escape(lab) +
                      r"(?:\*\*)?\s*\|\s*([\d.]+)회\s*\|\s*\+([\d.]+)%\s*\|\s*"
                      r"(?:\*\*)?\+([\d.]+)(?:\*\*)?\s*\|\s*([\d.]+)%\s*\|\s*"
                      r"(?:\*\*)?\+([\d.]+)%(?:\*\*)?\s*\|\s*-([\d.]+)%", REP)
        if not m:
            BAD.append((f"§5.2 {lab}", "표 파싱 실패", "-")); continue
        cnt, avg, t, wr, ann, mdd = map(float, m.groups())
        r = cs.loc[key]
        chk(f"§5.2 {lab} 연매매", cnt, r["연평균횟수"], tol=0.01)
        chk(f"§5.2 {lab} 평균", avg / 100, r["평균"], tol=0.03)
        chk(f"§5.2 {lab} t값", t, r["t값"], tol=0.01)
        chk(f"§5.2 {lab} 승률", wr / 100, r["승률"], tol=0.01)
        chk(f"§5.2 {lab} 연환산", ann / 100, r["연환산"], tol=0.02)
        chk(f"§5.2 {lab} MDD", -mdd / 100, r["MDD"], tol=0.02)

    # ── §5.3(1) 위약검정 ─────────────────────────────────────────────
    pl = csv("friday_final_placebo.csv").set_index("매수요일")
    m = re.search(r"\| 1회 평균 \| ([-+][\d.]+)% \| ([-+][\d.]+)% \| ([-+][\d.]+)% \| "
                  r"([-+][\d.]+)% \| \*\*([-+][\d.]+)%\*\* \|", REP)
    if m:
        for k, v in zip(["월", "화", "수", "목", "금"], map(float, m.groups())):
            chk(f"§5.3(1) {k} 평균", v / 100, pl.loc[k, "평균"], tol=0.03)
    m = re.search(r"\| t값 \| ([-+][\d.]+) \| ([-+][\d.]+) \| ([-+][\d.]+) \| "
                  r"([-+][\d.]+) \| \*\*([-+][\d.]+)\*\* \|", REP)
    if m:
        for k, v in zip(["월", "화", "수", "목", "금"], map(float, m.groups())):
            chk(f"§5.3(1) {k} t값", v, pl.loc[k, "t값"], tol=0.02)

    # ── §5.3(4) 전진분석 ─────────────────────────────────────────────
    pk = csv("walkforward_picks.csv").set_index("연도")
    for y, n_, t, r in re.findall(r"\| (20\d\d) \| 금 · 상위(\d+) \| \+([\d.]+) \| "
                                  r"\*?\*?\+([\d.]+)%\*?\*? \|", REP):
        row = pk.loc[int(y)]
        chk(f"§5.3(4) {y} 종목수", float(n_), float(row["선택종목수"]), tol=0)
        chk(f"§5.3(4) {y} 학습t", float(t), row["학습t"], tol=0.01)
        chk(f"§5.3(4) {y} 표본외", float(r) / 100, row["표본외_연수익"], tol=0.02)
    sm = csv("walkforward_summary.csv")
    for lab, key in (("WF-0 고정규칙 (사후 지식 사용)", "WF-0"),
                     ("WF-B 요일까지 실시간 재적합", "WF-B")):
        m = re.search(r"\|\s*(?:\*\*)?" + re.escape(lab) +
                      r"(?:\*\*)?\s*\|\s*(?:\*\*)?\+([\d.]+)%(?:\*\*)?\s*\|\s*"
                      r"(?:\*\*)?\+([\d.]+)(?:\*\*)?\s*\|\s*(?:\*\*)?\+([\d.]+)%(?:\*\*)?"
                      r"\s*\|\s*-([\d.]+)%", REP)
        if not m:
            BAD.append((f"§5.3(4) {key}", "표 파싱 실패", "-")); continue
        avg, t, ann, mdd = map(float, m.groups())
        r = sm[sm["방식"].str.startswith(key)].iloc[0]
        chk(f"§5.3(4) {key} 평균", avg / 100, r["평균"], tol=0.03)
        chk(f"§5.3(4) {key} t값", t, r["t값"], tol=0.01)
        chk(f"§5.3(4) {key} 연환산", ann / 100, r["연환산"], tol=0.02)

    # ── §5.3(5) 격자 ─────────────────────────────────────────────────
    g1 = csv("friday_grid_rvolwin.csv").set_index("RVOL윈도")
    for win, *vals in re.findall(r"\| (\d+)일 \| \+([\d.]+) \| \+([\d.]+) \| \+([\d.]+) "
                                 r"\| \+([\d.]+) \| \+([\d.]+) \|", REP):
        key = f"{win}일"
        if key not in g1.index:
            continue
        for col, v in zip(["상위3", "상위5", "상위10", "상위15", "상위20"], vals):
            chk(f"§5.3(5) RVOL{key} {col}", float(v), g1.loc[key, col], tol=0.02)

    # ── §6.3 한미 비교 ───────────────────────────────────────────────
    cm = csv("crossmarket_compare.csv").set_index("시장")
    m = re.search(r"\| 월~목 평균 \| \+([\d.]+)% \| -([\d.]+)% \|", REP)
    if m:
        chk("§6.3 한국 나머지평균", float(m.group(1)) / 100, cm.loc["한국", "나머지평균"], tol=0.03)
        chk("§6.3 미국 나머지평균", -float(m.group(2)) / 100, cm.loc["미국", "나머지평균"], tol=0.03)
    m = re.search(r"\| \*\*금요일 프리미엄\*\* \| \*\*\+([\d.]+)%p\*\* \| \*\*\+([\d.]+)%p\*\* \|", REP)
    if m:
        chk("§6.3 한국 프리미엄", float(m.group(1)) / 100, cm.loc["한국", "차이"], tol=0.05)
        chk("§6.3 미국 프리미엄", float(m.group(2)) / 100, cm.loc["미국", "차이"], tol=0.05)

    # ── §6.2(3) 통합회귀 ─────────────────────────────────────────────
    pu = csv("puzzle_unified.csv").set_index("시장")
    for mk, tag in (("한국", r"한국 \(n=[\d,]+\)"), ("미국", r"미국 \(n=[\d,]+\)")):
        m = re.search(r"\| " + tag + r" \| ([-+][\d.]+)%p \(t=([-+][\d.]+)\) \| "
                      r"\*\*\+([\d.]+)%p \(t=\+([\d.]+)\)\*\* \| "
                      r"\+([\d.]+)%p \(t=\+([\d.]+)\) \|", REP)
        if not m:
            BAD.append((f"§6.2(3) {mk}", "표 파싱 실패", "-")); continue
        b2, t2, b3, t3, b5, t5 = map(float, m.groups())
        r = pu.loc[mk]
        chk(f"§6.2(3) {mk} b2", b2 / 100, r["주말"], tol=0.05)
        chk(f"§6.2(3) {mk} t2", t2, r["t2"], tol=0.03)
        chk(f"§6.2(3) {mk} b3", b3 / 100, r["당일등락×주말"], tol=0.05)
        chk(f"§6.2(3) {mk} t3", t3, r["t3"], tol=0.03)
        chk(f"§6.2(3) {mk} b5", b5 / 100, r["logRVOL×주말"], tol=0.05)
        chk(f"§6.2(3) {mk} t5", t5, r["t5"], tol=0.03)

    # ── §6.2(4) 의외성 ───────────────────────────────────────────────
    su = csv("attention_surprise.csv").set_index("직전4일")
    for lab, key in (("직전 하락", "직전 하락"), ("조용 \\(의외성 최대\\)", "조용 (의외성↑)"),
                     ("완만 상승", "완만 상승"), ("이미 급등 중", "이미 급등 중")):
        m = re.search(r"\|\s*(?:\*\*)?" + lab + r"(?:\*\*)?\s*\|\s*(?:\*\*)?([-+][\d.]+)%p",
                      REP)
        if m and key in su.index:
            chk(f"§6.2(4) {key}", float(m.group(1)) / 100, su.loc[key, "프리미엄"], tol=0.05)

    # ── §5.6 순위 × 휴장일수 ─────────────────────────────────────────
    rp = csv("rank_closure_profile.csv").set_index("조건")
    for lab, key in ((r"휴장 3일 \(표준 주말\)", "휴장 3일"), ("휴장 4일", "휴장 4일"),
                     ("휴장 5일", "휴장 5일")):
        m = re.search(r"\|\s*" + lab + r"\s*\|\s*(\d+)\s*\|\s*(?:\*\*)?([-+][\d.]+)%"
                      r"(?:\*\*)?\s*\|\s*(?:\*\*)?([-+][\d.]+)%(?:\*\*)?\s*\|"
                      r"\s*(?:\*\*)?([-+][\d.]+)%(?:\*\*)?\s*\|", REP)
        if m and key in rp.index:
            r = rp.loc[key]
            chk(f"§5.6 {key} 매매일", float(m.group(1)), r["매매일"], tol=0.001)
            for i, cc in enumerate(("상위1~3", "상위4~10", "상위11~20"), start=2):
                chk(f"§5.6 {key} {cc}", float(m.group(i)) / 100, r[cc], tol=0.05)

    rs = csv("rank_closure_slots.csv").set_index("조건")
    for lab, key in (("휴장 3일", "휴장 3일"), ("휴장 4일 이상", "휴장 4일 이상")):
        m = re.search(r"\|\s*" + lab + r"\s*\|\s*(\d+)\s*\|\s*(?:\*\*)?([-+][\d.]+)%"
                      r"\s*\(t=(?:\*\*)?([\d.]+)(?:\*\*)?\)(?:\*\*)?\s*\|"
                      r"\s*(?:\*\*)?([-+][\d.]+)%\s*\(t=([\d.]+)\)(?:\*\*)?\s*\|"
                      r"\s*(?:\*\*)?([-+][\d.]+)%\s*\(t=([\d.]+)\)(?:\*\*)?\s*\|", REP)
        if m and key in rs.index:
            r = rs.loc[key]
            chk(f"§5.6 {key} 매매일수", float(m.group(1)), r["매매일"], tol=0.001)
            for gi, k in ((2, 3), (4, 10), (6, 20)):
                chk(f"§5.6 {key} {k}종목", float(m.group(gi)) / 100, r[f"{k}종목_평균"], tol=0.05)
                chk(f"§5.6 {key} {k}종목 t", float(m.group(gi + 1)), r[f"{k}종목_t"], tol=0.03)

    # ── §4.5 지표 15종 ───────────────────────────────────────────────
    for fn, key in (("kr_indicators.csv", "전략"), ("kr_anomalies.csv", "전략")):
        tt = csv(fn).set_index(key)
        for nm in tt.index:
            short = nm.split(" ", 1)[1].strip() if " " in nm else nm
            pat = re.escape(short).replace(r"\ ", r"\s*")
            m = re.search(r"\|\s*(?:\*\*)?" + pat + r"(?:\*\*)?\s*\|\s*[\d,]+\s*\|\s*"
                          r"(?:\*\*)?([-+][\d.]+)%(?:\*\*)?\s*\|\s*(?:\*\*)?([-+][\d.]+)"
                          r"(?:\*\*)?\s*\|\s*(?:\*\*)?([-+][\d.]+)%(?:\*\*)?\s*\|\s*"
                          r"(?:\*\*)?([-+][\d.]+)(?:\*\*)?\s*\|", REP)
            if not m:
                continue
            r = tt.loc[nm]
            chk(f"§4.5 {short[:18]} 비용전", float(m.group(1)) / 100, r["비용전"], tol=0.05)
            chk(f"§4.5 {short[:18]} 비용전t", float(m.group(2)), r["비용전t"], tol=0.03)
            chk(f"§4.5 {short[:18]} 비용후", float(m.group(3)) / 100, r["회당"], tol=0.05)
            chk(f"§4.5 {short[:18]} t값", float(m.group(4)), r["t값"], tol=0.03)

    cs = csv("kr_cost_steps.csv").set_index("단계")
    for lab in cs.index:
        m = re.search(r"\|\s*(?:\*\*)?" + re.escape(lab).replace(r"\ ", r"\s*")
                      + r"(?:\*\*)?\s*\|\s*(?:\*\*)?([-+][\d.]+)%(?:\*\*)?\s*\|"
                      r"\s*(?:\*\*)?([-+][\d.]+)(?:\*\*)?\s*\|", REP)
        if m:
            chk(f"§4.5 비용단계 {lab}", float(m.group(1)) / 100, cs.loc[lab, "회당"], tol=0.05)
            chk(f"§4.5 비용단계 {lab} t", float(m.group(2)), cs.loc[lab, "t값"], tol=0.03)

    # ── §4.7 장중 복합신호 ───────────────────────────────────────────
    # 전진 복합 표 (선별 / 회당 / t / 도달률)
    wf = csv("intraday_combo_wf.csv").set_index("신호")
    alias = {"목표전략 적합 상위20": "목표전략 순수익 적합 상위20",
             "종가수익률 적합 상위10": "종가수익률 적합 상위10",
             "선별 없음": "선별 없음 (전체 평균)",
             "+3% 도달확률 적합 상위3": "+3% 도달확률 적합 상위3"}
    for shown, key in alias.items():
        if key not in wf.index:
            BAD.append((f"§4.7 {shown}", "행없음", key)); continue
        pat = re.escape(shown).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*(?:\*\*)?" + pat + r"(?:\*\*)?\s*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)%(?:\*\*)?\s*\|\s*(?:\*\*)?([-+][\d.]+)(?:\*\*)?"
                      r"\s*\|\s*(?:\*\*)?([\d.]+)%(?:\*\*)?\s*\|", REP)
        if not m:
            BAD.append((f"§4.7 {shown}", "표없음", "REPORT")); continue
        r = wf.loc[key]
        chk(f"§4.7 {shown} 회당", float(m.group(1)) / 100, r["회당"], tol=0.05)
        chk(f"§4.7 {shown} t", float(m.group(2)), r["t값"], tol=0.03)
        chk(f"§4.7 {shown} 도달률", float(m.group(3)) / 100, r["도달률"], tol=0.05)

    # 부분예지 rho 표 (rho / 상위3 회당)
    # 리포트의 rho 표를 줄 단위로 읽어 CSV 와 맞춘다. 표에 쓴 rho 가 CSV 격자에
    # 없으면 대조 자체가 불가능하므로 조용히 넘기지 않고 BAD 로 남긴다.
    rh = csv("intraday_ceiling_rho.csv")
    rh = rh[rh["종목수"] == 3].set_index("rho")
    line = re.compile(r"^\|\s*(?:\*\*)?(\d\.\d+)(?:\*\*)?\s*(?:\*\([^)]*\)\*)?\s*\|"
                      r"\s*(?:\*\*)?([-+][\d.]+)%(?:\*\*)?\s*\|")
    n_rho = 0
    for ln in REP.split("\n"):
        m = line.match(ln.strip())
        if not m:
            continue
        rho = float(m.group(1))
        idx = [r for r in rh.index if abs(r - rho) < 1e-9]
        if not idx:
            BAD.append((f"§4.7 rho={rho:g} 격자없음", rho, "CSV에 없음"))
            continue
        chk(f"§4.7 rho={rho:g} 상위3", float(m.group(2)) / 100,
            rh.loc[idx[0], "회당"], tol=0.05)
        n_rho += 1
    if n_rho < 5:
        BAD.append(("§4.7 rho 표 대조 건수", n_rho, ">=5"))

    # 진입시각별 기저선·도달률
    wb = csv("intraday_window_base.csv").set_index("진입")
    for h in ("10:00", "12:00", "14:00"):
        if h not in wb.index:
            continue
        m = re.search(r"\|\s*" + h.replace(":", r"\:") + r"\s*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)%(?:\*\*)?\s*\|\s*(?:\*\*)?([\d.]+)%(?:\*\*)?\s*\|", REP)
        if m:
            chk(f"§4.7 진입{h} 기저선", float(m.group(1)) / 100,
                wb.loc[h, "기저선"], tol=0.05)
            chk(f"§4.7 진입{h} 도달률", float(m.group(2)) / 100,
                wb.loc[h, "도달률"], tol=0.05)

    # ── §4.8 공시 축 ─────────────────────────────────────────────────
    S48 = sect("### 4.8")
    # 건수별 표 (건수 / 기저선 / 회당 / t / 도달률)
    dc = csv("intraday_dsc_count.csv").set_index("신호")
    for shown, key in (("없음", "공시 없음"), ("1건", "1건"), ("2건", "2건"),
                       ("3건 이상", "3건 이상"),
                       ("관측창 내 (09~10시)", "관측창 내 (dsc_h1>0)")):
        if key not in dc.index:
            BAD.append((f"§4.8 {shown}", "행없음", key)); continue
        pat = re.escape(shown).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*(?:\*\*)?" + pat + r"(?:\*\*)?\s*\|\s*[\d,]+\s*\|\s*"
                      r"([-+][\d.]+)%\s*\|\s*(?:\*\*)?([-+][\d.]+)%(?:\*\*)?\s*\|\s*"
                      r"(?:\*\*)?([-+][\d.]+)(?:\*\*)?\s*\|\s*(?:\*\*)?([\d.]+)%", S48)
        if not m:
            BAD.append((f"§4.8 {shown}", "표없음", "REPORT")); continue
        r = dc.loc[key]
        chk(f"§4.8 {shown} 기저선", float(m.group(1)) / 100, r["기저선"], tol=0.05)
        chk(f"§4.8 {shown} 회당", float(m.group(2)) / 100, r["회당"], tol=0.05)
        chk(f"§4.8 {shown} t", float(m.group(3)), r["t값"], tol=0.03)
        chk(f"§4.8 {shown} 도달률", float(m.group(4)) / 100, r["도달률"], tol=0.05)

    # 유형별 표
    dt = csv("intraday_dsc_type.csv").set_index("신호")
    n_ty = 0
    for key in dt.index:
        shown = {"공급계약": "공급계약·수주"}.get(key, key)
        pat = re.escape(shown).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*" + pat + r"\s*\|\s*[\d,]+\s*\|\s*([-+][\d.]+)%\s*\|"
                      r"\s*([-+][\d.]+)%\s*\|\s*([-+][\d.]+)\s*\|", S48)
        if not m:
            continue
        chk(f"§4.8 {key} 회당", float(m.group(2)) / 100, dt.loc[key, "회당"], tol=0.05)
        chk(f"§4.8 {key} t", float(m.group(3)), dt.loc[key, "t값"], tol=0.03)
        n_ty += 1
    if n_ty < 6:
        BAD.append(("§4.8 유형 대조 건수", n_ty, ">=6"))

    # rho 표 — 공시를 넣어도 문턱을 못 넘는다는 핵심 수치
    dr = csv("intraday_dsc_rho.csv").set_index("신호군")
    n_rh = 0
    for key in dr.index:
        pat = re.escape(key).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*" + pat + r"\s*\|\s*\d+\s*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)(?:\*\*)?\s*\|\s*([-+][\d.]+)%\s*\|", S48)
        if not m:
            continue
        chk(f"§4.8 {key} rho", float(m.group(1)), dr.loc[key, "rho표본외"], tol=0.05)
        chk(f"§4.8 {key} 상위3", float(m.group(2)) / 100, dr.loc[key, "상위3"], tol=0.05)
        n_rh += 1
    if n_rh < 4:
        BAD.append(("§4.8 rho 대조 건수", n_rh, ">=4"))

    # ── §4.9 뉴스 축 ─────────────────────────────────────────────────
    S49 = sect("### 4.9")
    nc = csv("intraday_news_count.csv").set_index("신호")
    for shown, key in (("없음", "기사 없음"), ("1건", "1건"), ("2~3건", "2~3건"),
                       ("4건 이상", "4건 이상"),
                       ("관측창 내 (09~10시)", "관측창 내 (09~10시)"),
                       ("평소 대비 급증 (≥2배)", "평소 대비 급증 (surp>=2)")):
        if key not in nc.index:
            BAD.append((f"§4.9 {shown}", "행없음", key)); continue
        pat = re.escape(shown).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*(?:\*\*)?" + pat + r"(?:\*\*)?\s*\|\s*[\d,]+\s*\|\s*"
                      r"([-+][\d.]+)%\s*\|\s*([-+][\d.]+)%\s*\|\s*([-+][\d.]+)\s*\|"
                      r"\s*(?:\*\*)?([\d.]+)%", S49)
        if not m:
            BAD.append((f"§4.9 {shown}", "표없음", "REPORT")); continue
        r = nc.loc[key]
        chk(f"§4.9 {shown} 기저선", float(m.group(1)) / 100, r["기저선"], tol=0.05)
        chk(f"§4.9 {shown} 회당", float(m.group(2)) / 100, r["회당"], tol=0.05)
        chk(f"§4.9 {shown} t", float(m.group(3)), r["t값"], tol=0.03)
        chk(f"§4.9 {shown} 도달률", float(m.group(4)) / 100, r["도달률"], tol=0.05)

    # rho 표 — 표본내 상한이 판정 근거다
    nr = csv("intraday_news_rho.csv").set_index("신호군")
    n_nr = 0
    for key in nr.index:
        pat = re.escape(key).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*(?:\*\*)?" + pat + r"(?:\*\*)?\s*\|\s*\d+\s*\|\s*"
                      r"(?:\*\*)?([-+][\d.]+)(?:\*\*)?\s*\|\s*([-+][\d.]+)\s*\|"
                      r"\s*([-+][\d.]+)%\s*\|", S49)
        if not m:
            continue
        chk(f"§4.9 {key} rho표본내", float(m.group(1)), nr.loc[key, "rho표본내"], tol=0.05)
        chk(f"§4.9 {key} rho표본외", float(m.group(2)), nr.loc[key, "rho표본외"], tol=0.05)
        chk(f"§4.9 {key} 상위3", float(m.group(3)) / 100, nr.loc[key, "상위3"], tol=0.05)
        n_nr += 1
    if n_nr < 5:
        BAD.append(("§4.9 rho 대조 건수", n_nr, ">=5"))

    # ── §5.8 대안 탐색 ───────────────────────────────────────────────
    S58 = sect("### 5.8")
    ff = csv("factors_full.csv").set_index("전략")
    n_f = 0
    for key in ff.index:
        pat = re.escape(key).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*(?:\*\*)?" + pat + r"(?:\*\*)?\s*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)%(?:\*\*)?\s*\|\s*([-+][\d.]+)\s*\|\s*"
                      r"([-+][\d.]+)%\s*\|", S58)
        if not m:
            continue
        chk(f"§5.8 {key} 월평균", float(m.group(1)) / 100, ff.loc[key, "월평균"], tol=0.05)
        chk(f"§5.8 {key} t", float(m.group(2)), ff.loc[key, "t값"], tol=0.03)
        chk(f"§5.8 {key} 연환산", float(m.group(3)) / 100, ff.loc[key, "연환산"], tol=0.06)
        n_f += 1
    if n_f < 6:
        BAD.append(("§5.8 팩터 대조 건수", n_f, ">=6"))

    pc = csv("portfolio_combo.csv").set_index("전략")
    n_p = 0
    for key in pc.index:
        short = key.split(". ", 1)[-1].split(" (")[0]
        pat = re.escape(short).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*(?:\*\*)?[A-D]\.\s*" + pat + r"[^|]*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)%(?:\*\*)?\s*\|\s*([\d.]+)%\s*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)(?:\*\*)?\s*\|", S58)
        if not m:
            continue
        chk(f"§5.8 {short} 연환산", float(m.group(1)) / 100, pc.loc[key, "연환산"], tol=0.05)
        chk(f"§5.8 {short} 연변동성", float(m.group(2)) / 100,
            pc.loc[key, "연변동성"], tol=0.05)
        chk(f"§5.8 {short} 샤프", float(m.group(3)), pc.loc[key, "샤프"], tol=0.05)
        n_p += 1
    if n_p < 3:
        BAD.append(("§5.8 조합 대조 건수", n_p, ">=3"))

    # ── §5.9 선별 천장·필터 ──────────────────────────────────────────
    S59 = sect("### 5.9")
    cp_ = csv("closure_ceiling_pick.csv").set_index("선별")
    n_c = 0
    for key in cp_.index:
        short = key.replace("**", "")
        pat = re.escape(short).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*(?:\*\*)?" + pat + r"(?:\*\*)?\s*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)%(?:\*\*)?\s*\|", S59)
        if not m:
            continue
        chk(f"§5.9 {short} 회당", float(m.group(1)) / 100, cp_.loc[key, "회당"], tol=0.05)
        n_c += 1
    if n_c < 3:
        BAD.append(("§5.9 천장 대조 건수", n_c, ">=3"))

    cf = csv("closure_filter_grid.csv").set_index("전략")
    n_g = 0
    for key in cf.index:
        pat = re.escape(key).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*" + pat + r"\s*\|\s*([-+][\d.]+)%\s*\|\s*"
                      r"([-+][\d.]+)%p\s*\|\s*([-+][\d.]+)\s*\|", S59)
        if not m:
            continue
        chk(f"§5.9 {key} 회당", float(m.group(1)) / 100, cf.loc[key, "회당"], tol=0.05)
        chk(f"§5.9 {key} 개선", float(m.group(2)) / 100, cf.loc[key, "개선"], tol=0.10)
        chk(f"§5.9 {key} 개선t", float(m.group(3)), cf.loc[key, "개선t"], tol=0.05)
        n_g += 1
    if n_g < 3:
        BAD.append(("§5.9 필터 대조 건수", n_g, ">=3"))

    # ── §5.6 순위 역전 ───────────────────────────────────────────────
    S56 = sect("### 5.6")
    rs = csv("reversal_slope.csv").set_index("조건")
    n_r = 0
    for key in rs.index:
        pat = re.escape(key).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*" + pat + r"\s*\|\s*\d+\s*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)%(?:\*\*)?\s*\|\s*([-+][\d.]+)\s*\|", S56)
        if not m:
            continue
        chk(f"§5.6 {key} 기울기", float(m.group(1)) / 100, rs.loc[key, "기울기"], tol=0.05)
        chk(f"§5.6 {key} t", float(m.group(2)), rs.loc[key, "t값"], tol=0.03)
        n_r += 1
    if n_r < 2:
        BAD.append(("§5.6 기울기 대조 건수", n_r, ">=2"))
    ry = csv("reversal_yearly.csv")
    neg = int((ry["기울기"] < 0).sum())
    m = re.search(r"12년 중 \*\*(\d+)년\*\*", S56)
    if m:
        chk("§5.6 역전 연도 수", float(m.group(1)), float(neg), tol=0)
    rj = csv("reversal_jackknife.csv")
    m = re.search(r"범위가 \+([\d.]+) ~ \+([\d.]+)%p", S56)
    if m:
        chk("§5.6 잭나이프 최소", float(m.group(1)) / 100, rj["차이"].min(), tol=0.02)
        chk("§5.6 잭나이프 최대", float(m.group(2)) / 100, rj["차이"].max(), tol=0.02)

    # ── §6.5 투자자 수급 ─────────────────────────────────────────────
    S65 = sect("### 6.5")
    fe = csv("flows_explain.csv").set_index("주체")
    n_f = 0
    for key in fe.index:
        pat = re.escape(key).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*(?:\*\*)?" + pat + r"(?:\*\*)?\s*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)(?:\*\*)?\s*\|\s*([-+][\d.]+)%\s*\|"
                      r"\s*([-+][\d.]+)%\s*\|", S65)
        if not m:
            continue
        chk(f"§6.5 {key} rho", float(m.group(1)), fe.loc[key, "rho"], tol=0.03)
        chk(f"§6.5 {key} 상위30", float(m.group(2)) / 100, fe.loc[key, "상위30"], tol=0.05)
        chk(f"§6.5 {key} 하위30", float(m.group(3)) / 100, fe.loc[key, "하위30"], tol=0.05)
        n_f += 1
    if n_f < 3:
        BAD.append(("§6.5 설명 대조 건수", n_f, ">=3"))

    fp = csv("flows_predict.csv").set_index("신호")
    n_p2 = 0
    for key in fp.index:
        pat = re.escape(key).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*" + pat + r"\s*\|\s*([-+][\d.]+)\s*\|\s*"
                      r"([-+][\d.]+)%\s*\|", S65)
        if not m:
            continue
        chk(f"§6.5 {key} rho", float(m.group(1)), fp.loc[key, "rho"], tol=0.05)
        chk(f"§6.5 {key} 회당", float(m.group(2)) / 100, fp.loc[key, "회당"], tol=0.05)
        n_p2 += 1
    if n_p2 < 3:
        BAD.append(("§6.5 예측 대조 건수", n_p2, ">=3"))

    fc = csv("flows_composition.csv").set_index("집단")
    for key in fc.index:
        short = key.split(" (")[0]
        pat = re.escape(short).replace(r"\ ", r"\s*")
        m = re.search(r"\|\s*(?:\*\*)?" + pat + r"[^|]*\|\s*(?:\*\*)?"
                      r"([-+][\d.]+)%(?:\*\*)?\s*\|\s*([-+][\d.]+)%\s*\|"
                      r"\s*([-+][\d.]+)%\s*\|", S65)
        if m:
            chk(f"§6.5 {short} 개인", float(m.group(1)) / 100, fc.loc[key, "개인"], tol=0.06)
            chk(f"§6.5 {short} 기관", float(m.group(2)) / 100, fc.loc[key, "기관"], tol=0.06)

    # ── §7-6 생존편향 크기 ───────────────────────────────────────────
    sv = csv("survivorship_closure.csv").set_index("선별")
    for key in sv.index:
        n = key.replace("휴장 프리미엄 상위", "")
        m = re.search(r"상위" + n + r"\s*([-+][\d.]+)%p", REP)
        if m:
            chk(f"§7-6 상위{n} 차이", float(m.group(1)) / 100,
                sv.loc[key, "차이"], tol=0.10)

    # ── 결과 출력 ────────────────────────────────────────────────────
    print()
    print("=" * 78)
    print(f"■ 대조 결과 — 일치 {len(OK)}건 / 불일치 {len(BAD)}건")
    print("=" * 78)
    if BAD:
        for lab, rep, act in BAD:
            a_ = f"{act:.4f}" if isinstance(act, float) else act
            r_ = f"{rep:.4f}" if isinstance(rep, float) else rep
            print(f"  [X] {lab:38s} 보고서 {r_:>12s}  실제 {a_:>12s}")
    else:
        print("  전부 일치")
    return OK, BAD


if __name__ == "__main__":
    main()
