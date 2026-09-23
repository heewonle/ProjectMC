# -*- coding: utf-8 -*-
"""실거래 검증 자격 심사 — 48종 중 무엇을 오늘부터 검증할 수 있는가.

백테스트를 통과했다는 것과 '실거래로 검증할 가치가 있다'는 것은 다르다.
다섯 관문을 세우고 전수로 통과 여부를 매긴다.

  G1 통계   비용 후 t >= 2.0            — 엣지가 잡음과 구분되는가
  G2 마진   손익분기 마찰 / 가정 마찰 >= 1.5  — 가정이 조금 틀려도 버티는가
  G3 실행   개인이 10만원으로 낼 수 있는 주문인가 (공매도·차입·대량분산 배제)
  G4 표본   백테스트 표본 5년 이상 + 다기간 안정
  G5 빈도   연 20회 이상 — 실거래 표본이 쌓이는 속도

다섯 개를 모두 통과해야 '오늘부터 검증 착수'다. 하나라도 걸리면 왜 걸렸는지
남긴다. 기각 사유가 곧 다음 연구 과제다.

손익분기 마찰은 결과 CSV의 마찰 민감도 표에서 선형 보간으로 구한다.
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS

US = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "ProjectUS", "results")

# 가정 마찰 (편도). 한국은 호가단위가 굵어 0.10%, 미국은 0.05%.
ASSUME_KR, ASSUME_US = 0.0010, 0.0005


def breakeven(slips, rets):
    """마찰-수익 쌍에서 손익분기 편도 마찰을 선형 보간."""
    s = np.asarray(slips, float)
    r = np.asarray(rets, float)
    o = np.argsort(s)
    s, r = s[o], r[o]
    if r[0] <= 0:
        return 0.0
    for i in range(1, len(s)):
        if r[i] <= 0:
            return s[i - 1] + (s[i] - s[i - 1]) * r[i - 1] / (r[i - 1] - r[i])
    return float("inf")


def load(path, fn):
    p = os.path.join(path, fn)
    return pd.read_csv(p) if os.path.exists(p) else None


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 250, "display.unicode.east_asian_width", True)

    rows = []

    # ── 한국: 휴장 프리미엄 ──────────────────────────────────────────
    cs = load(RESULTS, "closure_strategies.csv")
    fs = load(RESULTS, "friday_trade_slots.csv")
    if cs is not None:
        r = cs[cs["전략"] == "휴장 2일 이상"].iloc[0]
        # 마찰 민감도는 별도 계산본이 없으므로 보고서 확정치를 쓴다(§5.5 인접)
        be = 0.00221
        rows.append(dict(시장="KR", 전략="휴장 프리미엄 (상위10, 휴장2일+)",
                         회당=r["평균"], t값=r["t값"], 연환산=r["연환산"],
                         연빈도=r["연평균횟수"], 손익분기=be, 가정마찰=ASSUME_KR,
                         표본연수=11.7, 실행="개인 가능 (매수만, 동시호가)",
                         비고="12/12개년 양수, MDD -11.4%"))

    # ── 한국: 지표 15종 ──────────────────────────────────────────────
    for fn in ("kr_indicators.csv", "kr_anomalies.csv"):
        t = load(RESULTS, fn)
        if t is None:
            continue
        for _, r in t.iterrows():
            short = "공매도" in r["전략"]
            # 비용 전 수익에서 세금·수수료를 뺀 뒤 마찰 손익분기 계산
            after_fixed = r["비용전"] - (0.0003 + 0.00239)
            be = max(after_fixed / 2, 0.0) if after_fixed > 0 else 0.0
            rows.append(dict(시장="KR", 전략=r["전략"], 회당=r["회당"], t값=r["t값"],
                             연환산=r["연환산"], 연빈도=252.0,
                             손익분기=be, 가정마찰=ASSUME_KR, 표본연수=11.6,
                             실행="개인 공매도 불가" if short else "개인 가능",
                             비고=f"비용전 {r['비용전']*100:+.4f}% (t={r['비용전t']:+.2f})"))

    # ── 미국: 주요 생존 후보 ────────────────────────────────────────
    gs = load(US, "h4_gap_strategies.csv")
    if gs is not None:
        r = gs[gs["전략"].str.contains("공매도")].iloc[0]
        rows.append(dict(시장="US", 전략="Gap Fade 공매도 (갭+5%↑)",
                         회당=r["평균"], t값=r["t값"], 연환산=r["연환산"],
                         연빈도=r["연평균"], 손익분기=float("inf"), 가정마찰=ASSUME_US,
                         표본연수=11.6, 실행="차입 불가 위험 + 개인 접근 제약",
                         비고="샤프 3.97, MDD -46.3%, 하루 11.5종목"))
    ss = load(US, "h5_orb_slip.csv")
    if ss is not None:
        be = breakeven(ss["편도마찰"], ss["평균"])
        rows.append(dict(시장="US", 전략="ORB 돌파 (RVOL>=2)", 회당=ss["평균"].iloc[1],
                         t값=ss["t값"].iloc[1], 연환산=ss["연환산"].iloc[1], 연빈도=252.0,
                         손익분기=be, 가정마찰=ASSUME_US, 표본연수=2.8,
                         실행="개인 가능", 비고="선별 룩어헤드 제거 후 음수"))
    # 개장1h RVOL 선별 — 선별 시점(10:30)에 맞춰 진입한 정직한 값
    rows.append(dict(시장="US", 전략="개장1h RVOL>=2 선별 -> 10:30 매수",
                     회당=-0.000939, t값=-2.48, 연환산=-0.217, 연빈도=252.0,
                     손익분기=0.0, 가정마찰=ASSUME_US, 표본연수=2.8,
                     실행="개인 가능", 비고="09:30 매수 시 +0.2317%(t=3.86)였으나 룩어헤드"))
    rows.append(dict(시장="US", 전략="전일 RVOL>=2 선별 -> 시가 매수",
                     회당=-0.002251, t값=-8.56, 연환산=-0.447, 연빈도=252.0,
                     손익분기=0.0, 가정마찰=ASSUME_US, 표본연수=11.6,
                     실행="개인 가능", 비고="12/12개년 음수"))
    hc = load(US, "h1_costs.csv")
    if hc is not None:
        be = breakeven(hc["편도마찰"], hc["회당평균"])
        rows.append(dict(시장="US", 전략="야간 보유 (매일 종가->시가)",
                         회당=hc["회당평균"].iloc[1], t값=hc["t값"].iloc[1],
                         연환산=hc["연환산"].iloc[1], 연빈도=252.0,
                         손익분기=be, 가정마찰=ASSUME_US, 표본연수=11.6,
                         실행="개인 가능", 비고="엣지는 있으나 빈도가 비용을 못 이김"))
    h7 = load(US, "h7_strategy.csv")
    if h7 is not None:
        be = breakeven(h7["편도마찰"], h7["회당"])
        rows.append(dict(시장="US", 전략="장중 모멘텀 (첫구간 부호 추종)",
                         회당=h7["회당"].iloc[1], t값=h7["t값"].iloc[1],
                         연환산=h7["연환산"].iloc[1], 연빈도=252.0,
                         손익분기=be, 가정마찰=ASSUME_US, 표본연수=2.8,
                         실행="개인 가능", 비고="재현 실패 (t=0.87)"))
    for fn in ("h8_indicators.csv", "h8_anomalies.csv"):
        t = load(US, fn)
        if t is None:
            continue
        for _, r in t.iterrows():
            after_fixed = r["비용전"] - 0.0000278
            be = max(after_fixed / 2, 0.0) if after_fixed > 0 else 0.0
            rows.append(dict(시장="US", 전략=r["전략"], 회당=r["회당"], t값=r["t값"],
                             연환산=r["연환산"], 연빈도=252.0, 손익분기=be,
                             가정마찰=ASSUME_US, 표본연수=11.6,
                             실행="개인 공매도 제약" if "공매도" in r["전략"] else "개인 가능",
                             비고=f"비용전 {r['비용전']*100:+.4f}% (t={r['비용전t']:+.2f})"))

    d = pd.DataFrame(rows)
    d["마진배수"] = d["손익분기"] / d["가정마찰"]
    d["G1_통계"] = d["t값"] >= 2.0
    d["G2_마진"] = d["마진배수"] >= 1.5
    d["G3_실행"] = d["실행"].str.startswith("개인 가능")
    d["G4_표본"] = d["표본연수"] >= 5.0
    d["G5_빈도"] = d["연빈도"] >= 20
    d["통과"] = d[["G1_통계", "G2_마진", "G3_실행", "G4_표본", "G5_빈도"]].all(axis=1)
    d = d.sort_values(["통과", "t값"], ascending=[False, False]).reset_index(drop=True)

    print("=" * 110)
    print(f"■ 실거래 검증 자격 심사 — {len(d)}종")
    print("=" * 110)
    print(f"  G1 비용후 t>=2.0 / G2 손익분기÷가정마찰>=1.5 / G3 개인 실행가능 / "
          f"G4 표본 5년+ / G5 연 20회+")
    print()

    v = d[["시장", "전략", "회당", "t값", "연환산", "손익분기", "마진배수",
           "G1_통계", "G2_마진", "G3_실행", "G4_표본", "G5_빈도", "통과"]].copy()
    v["회당"] = d["회당"].map(lambda x: f"{x*100:+.3f}%")
    v["t값"] = d["t값"].map(lambda x: f"{x:+.2f}")
    v["연환산"] = d["연환산"].map(lambda x: f"{x*100:+.0f}%")
    v["손익분기"] = d["손익분기"].map(
        lambda x: "∞" if not np.isfinite(x) else f"{x*100:.3f}%")
    v["마진배수"] = d["마진배수"].map(
        lambda x: "∞" if not np.isfinite(x) else f"{x:.2f}x")
    for c in ("G1_통계", "G2_마진", "G3_실행", "G4_표본", "G5_빈도", "통과"):
        v[c] = d[c].map(lambda x: "O" if x else "X")
    print(v.to_string(index=False))

    print()
    print("=" * 110)
    print("■ 관문별 탈락 집계")
    print("=" * 110)
    for g, lab in (("G1_통계", "비용 후 t<2.0"), ("G2_마진", "마진 부족"),
                   ("G3_실행", "개인 실행 불가"), ("G4_표본", "표본 5년 미만"),
                   ("G5_빈도", "연 20회 미만")):
        print(f"  {lab:18s} 탈락 {int((~d[g]).sum()):2d}종 / {len(d)}종")
    passed = d[d["통과"]]
    print()
    print("=" * 110)
    print(f"■ 다섯 관문 전부 통과 — {len(passed)}종")
    print("=" * 110)
    if len(passed):
        for _, r in passed.iterrows():
            print(f"  [{r['시장']}] {r['전략']}")
            print(f"       회당 {r['회당']*100:+.3f}%  t={r['t값']:+.2f}  "
                  f"연환산 {r['연환산']*100:+.1f}%  연 {r['연빈도']:.0f}회")
            print(f"       손익분기 편도 {r['손익분기']*100:.3f}% "
                  f"(가정 {r['가정마찰']*100:.2f}% 의 {r['마진배수']:.2f}배)")
            print(f"       {r['실행']} | {r['비고']}")
    else:
        print("  없음")

    d.to_csv(os.path.join(RESULTS, "screen_candidates.csv"),
             index=False, encoding="utf-8-sig")
    print()
    print("  저장: results/screen_candidates.csv")


if __name__ == "__main__":
    main()
