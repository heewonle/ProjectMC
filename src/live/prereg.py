# -*- coding: utf-8 -*-
"""사전등록 — 매매 전에 예측을 못 박는다.

결과를 본 뒤에 "맞았다/틀렸다"를 정하면 전진검증은 일화가 된다. 매매 전에
(a) 무엇을 예측하는지 (b) 무엇이 관측되면 틀린 것인지를 고정해야 증거가 된다.

  python src/live/prereg.py 2026-09-23

백테스트 패널(2015~2026, 고정)에서 해당 매매일과 같은 조건의 과거 분포를 뽑고,
단일 미래 관측에 대한 예측구간과 T1~T3의 사전 임계값을 문서로 남긴다.
"""
import os, sys, json, hashlib, datetime as _dt
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS
from engine import TAX, FEE_BUY, FEE_SELL
from run_friday_final import panel
from run_regime import load_clean
from run_closure import net, SLIP
import krx_calendar as cal
import source

LIVE = source.LIVE
SLOTS, CASH = 3, 100_000
# 단일 관측 예측구간의 t (자유도 충분 가정). 사전 고정값.
T80, T95 = 1.282, 1.960


def by_trade(c, mask, slots=SLOTS):
    """매매일 단위 수익률 (상위 slots 종목 균등)."""
    x = c[mask].sort_values(["date", "rk"]).groupby("date").head(slots)
    return x.assign(net=net(x)).groupby("date")["net"].mean()


def cash_path(c, mask, slots=SLOTS, cash=CASH):
    """10만원 정수주 기준 매매일별 손익률 (백테스트 cash_sim과 동일 배분)."""
    x = c[mask].sort_values(["date", "rk"])
    out = {}
    for dt_, g in x.groupby("date"):
        per, used, pnl, spent = cash / slots, 0, 0.0, 0.0
        for _, r in g.iterrows():
            if used >= slots:
                break
            bp = r["close"] * (1 + SLIP) * (1 + FEE_BUY)
            q = int(per // bp)
            if q < 1:
                continue
            sp = r["n_open"] * (1 - SLIP) * (1 - FEE_SELL - TAX.get(dt_.year, 0.0020))
            pnl += q * (sp - bp); spent += q * bp; used += 1
        out[dt_] = pnl / cash if cash else np.nan
    return pd.Series(out).sort_index()


def describe(s, lab):
    n = len(s)
    sd = s.std(ddof=1)
    # 단일 새 관측의 예측구간: mean ± t·sd·sqrt(1+1/n)
    w = sd * np.sqrt(1 + 1 / n) if n > 1 else np.nan
    return dict(조건=lab, n=n, 평균=s.mean(), 중앙=s.median(), 표준편차=sd,
                승률=(s > 0).mean(), 최소=s.min(), 최대=s.max(),
                하위10p=s.quantile(.10), 상위10p=s.quantile(.90),
                예측80_하=s.mean() - T80 * w, 예측80_상=s.mean() + T80 * w,
                예측95_하=s.mean() - T95 * w, 예측95_상=s.mean() + T95 * w)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    day = _dt.date.fromisoformat(args[0]) if args else None
    if day is None:
        d = _dt.date.today()
        for _ in range(60):
            if cal.is_trading_day(d) and cal.signal(d)[0]:
                day = d; break
            d += _dt.timedelta(days=1)
    hit, ndays, resume = cal.signal(day)
    if not hit:
        print(f"{day}는 매매일이 아니다 (휴장 {ndays}일).")
        return

    c = panel(load_clean())
    pd.set_option("display.width", 210, "display.unicode.east_asian_width", True)
    print("=" * 78)
    print(f"■ 사전등록  매매일 {day} ({'월화수목금'[day.weekday()]})  "
          f"휴장 {ndays}일 → 재개 {resume}")
    print(f"  백테스트 표본: {c['date'].min().date()} ~ {c['date'].max().date()}  "
          f"({c['date'].nunique():,}거래일)")
    print("=" * 78)

    conds = [(f"휴장 {ndays}일 (동일 조건)", c["mkt_days"] == ndays),
             ("휴장 4일 이상", c["mkt_days"] >= 4),
             ("휴장 3일 (주말 표준)", c["mkt_days"] == 3),
             ("휴장 2일 이상 (전략 전체)", c["mkt_days"] >= 2)]
    rows, rows_cash = [], []
    for lab, m in conds:
        s = by_trade(c, m)
        if len(s) < 2:
            continue
        rows.append(describe(s, lab))
        rows_cash.append(describe(cash_path(c, m), lab))
    t = pd.DataFrame(rows)
    pct = lambda v: f"{v*100:+.2f}"
    show = ["조건", "n", "평균", "중앙", "표준편차", "승률", "예측80_하", "예측80_상",
            "예측95_하", "예측95_상"]
    v = t[show].copy()
    for cc in show[2:]:
        v[cc] = t[cc].map(lambda x: f"{x*100:+.2f}%")
    print("\n[비율 기준 — 3종목 균등]")
    print(v.to_string(index=False))

    tc = pd.DataFrame(rows_cash)
    vc = tc[show].copy()
    for cc in show[2:]:
        vc[cc] = tc[cc].map(lambda x: f"{x*100:+.2f}%")
    print("\n[10만원 정수주 기준 — 실제 계좌 손익률]")
    print(vc.to_string(index=False))

    base = t.iloc[0]
    basec = tc.iloc[0]
    print("\n" + "=" * 78)
    print("■ 사전 고정 예측 (매매 전 확정)")
    print("=" * 78)
    print(f"  P1. {day:%m/%d} {SLOTS}종목 평균 수익률 점추정 {base['평균']*100:+.2f}%")
    print(f"      80% 예측구간 [{base['예측80_하']*100:+.2f}%, {base['예측80_상']*100:+.2f}%]")
    print(f"      95% 예측구간 [{base['예측95_하']*100:+.2f}%, {base['예측95_상']*100:+.2f}%]")
    print(f"      → 95% 구간을 벗어나면 모델이 이 조건을 설명 못 한다는 신호다.")
    print(f"  P2. 10만원 계좌 손익 점추정 {basec['평균']*CASH:+,.0f}원  "
          f"80% [{basec['예측80_하']*CASH:+,.0f}, {basec['예측80_상']*CASH:+,.0f}]원")
    print(f"  P3. 양수로 끝날 확률 {base['승률']*100:.1f}% (과거 {int(base['n'])}회 중)")
    print(f"      → 단일 매매의 부호는 전략의 증거가 아니다. {(1-base['승률'])*100:.1f}%는 정상적으로 음수다.")
    print()
    print(f"  T1 체결충실도: 매수 체결가 = {day:%m/%d} 종가, "
          f"매도 체결가 = {resume:%m/%d} 시가여야 한다.")
    print("      왕복 |이탈| 합계가 0.10%(백테스트 가정)를 넘으면 §5.5 가정이 낙관적이었던 것.")
    print("  T2 선정재현성: 15:20 상위3이 사후 전일종가기준 상위3과 2/3 이상 겹쳐야 한다.")
    print("      1/3 이하면 15:20 시점 정보만으로는 백테스트 선정을 재현 못 한다는 뜻.")
    print("  T3 추적오차 : 1회로는 판정 불가. 9회 누적 후 |평균| > 0.2%p면 체계적 이탈.")

    meta = dict(prereg_at=_dt.datetime.now().isoformat(timespec="seconds"),
                trade_date=str(day), closure_days=ndays, resume=str(resume),
                slots=SLOTS, cash=CASH, slip=SLIP,
                backtest_end=str(c["date"].max().date()),
                point=float(base["평균"]), pi80=[float(base["예측80_하"]), float(base["예측80_상"])],
                pi95=[float(base["예측95_하"]), float(base["예측95_상"])],
                cash_point=float(basec["평균"] * CASH), winrate=float(base["승률"]),
                n_hist=int(base["n"]),
                thresholds=dict(T1_roundtrip_slip=0.0010, T2_top3_overlap_min=2 / 3,
                                T3_abs_track_err=0.0020, T3_min_trades=9))
    # 해시는 '예측 내용'만 덮는다. 생성 시각을 넣으면 매 실행마다 바뀌어
    # "예측이 바뀌었나"를 해시로 판별할 수 없게 된다.
    payload = {k: v for k, v in meta.items() if k != "prereg_at"}
    meta["hash"] = hashlib.sha256(json.dumps(payload, sort_keys=True,
                                             default=str).encode()).hexdigest()[:16]
    tag = str(day).replace("-", "")
    jp = os.path.join(LIVE, f"prereg_{tag}.json")

    # 이미 등록돼 있으면 덮어쓰지 않는다. 결과를 본 뒤 다시 쓰면 '사전'등록이 아니다.
    if os.path.exists(jp):
        prev = json.load(open(jp, encoding="utf-8"))
        same = prev.get("hash") == meta["hash"]
        print()
        print("=" * 78)
        print(f"■ 기존 사전등록과 대조  ({prev.get('prereg_at')} 등록)")
        print("=" * 78)
        if same:
            print(f"  일치 — 예측 내용이 그대로다. (hash {meta['hash']})")
        else:
            print(f"  !! 불일치: 저장 {prev.get('hash')} vs 재계산 {meta['hash']}")
            for k in sorted(set(prev) | set(meta)):
                if k in ("prereg_at", "hash") or prev.get(k) == meta.get(k):
                    continue
                print(f"     {k}: {prev.get(k)}  ->  {meta.get(k)}")
            print("     데이터나 코드가 바뀐 것이다. 원인을 확인할 것.")
        if "--force" not in sys.argv:
            print("  (덮어쓰지 않았다. 의도적으로 재등록하려면 --force)")
            return
        print("  --force: 재등록한다.")

    t.to_csv(os.path.join(LIVE, f"prereg_{tag}_ratio.csv"), index=False, encoding="utf-8-sig")
    tc.to_csv(os.path.join(LIVE, f"prereg_{tag}_cash.csv"), index=False, encoding="utf-8-sig")
    json.dump(meta, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print()
    print(f"  사전등록 저장: {jp}  (hash {meta['hash']})")


if __name__ == "__main__":
    main()
