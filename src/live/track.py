# -*- coding: utf-8 -*-
"""전략 전진 추적 — 두 기법을 매일 기록하고, 기준을 넘으면 알린다.

목적
  "언제쯤 실제로 써도 되는가"를 사람이 눈대중으로 정하지 않게 한다.
  **기준을 먼저 못 박고**, 데이터가 그 기준을 넘으면 그때 알린다.

  기준을 나중에 정하면 그건 다중검정이다. 쌓인 데이터를 보고 "이 정도면
  되겠다"고 하는 순간 이 프로젝트가 §4 내내 피해온 함정에 빠진다.

추적 대상
  closure    휴장 프리미엄        — 실전 검증 중 (T1~T3)
  intraday3  장중 복합신호 +3%    — **이미 기각됨.** 전진 반증 추적.

intraday3 을 왜 계속 추적하는가
  §4.7~4.9 에서 기각됐다(표본내 상한 rho 0.0371 < 손익분기 0.08).
  그래도 추적하는 이유는 둘이다.
    · 기각이 표본외에서도 유지되는지 보는 것이 사전등록된 검정이다
    · 되살아나면 그건 진짜 발견이다 — 단, 문턱이 높아야 한다
  **사전 확률은 낮다.** 되살아날 것을 기대하고 돌리는 게 아니다.

계수를 얼린다
  전진 회귀를 매일 재적합하면 '계속 고치는 모델'이라 무엇을 검정하는지
  흐려진다. 그래서 `freeze` 로 오늘까지의 데이터로 한 번 적합하고 계수를
  해시와 함께 저장한 뒤, 그 뒤로는 **고정된 계수**로만 평가한다.
  prereg.py 가 휴장 프리미엄에 하는 것과 같다.

  python src/live/track.py freeze      # 계수 동결 (한 번만)
  python src/live/track.py append      # 새 거래일 기록 추가 (매일)
  python src/live/track.py evaluate    # 기준 대조 + 알림
"""
import os, sys, json, math, hashlib, datetime as _dt
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import source
from run_friday import tstat

LIVE = source.LIVE
KST = _dt.timezone(_dt.timedelta(hours=9))
FROZEN = os.path.join(LIVE, "track_frozen.json")
ALERT = os.path.join(LIVE, "ALERT.md")


# ────────────────────────────────────────────────────────────────────────
# 사전등록 기준 — **여기를 나중에 고치면 검정이 무효다**
# ────────────────────────────────────────────────────────────────────────
# 판정 시점을 **미리 정한다**. 매일 평가하면서 '처음 넘는 순간' 알리면
# 그건 시간축 다중검정이다 — 21일간 매일 재면 우연히 한 번은 넘는다.
# 그래서 표본이 이 값에 **도달했을 때만** 판정한다.
MILESTONES = [21, 60, 120]          # 약 1개월 / 3개월 / 6개월

CRITERIA = {
    "closure": dict(
        name="휴장 프리미엄",
        status="실전 검증 중",
        backtest="회당 +0.34%, t=5.93, 연 55회 (2015~2026)",
        # T1~T3 은 수익률이 아니라 체결가 이탈·순위 중첩을 잰다. 분산이 작아
        # 적은 표본으로도 판정된다 — 표적을 T1~T3 로 바꾼 이유가 이것이다.
        gate=[
            ("T1 체결충실도", "실전 5회 이상 & 왕복 체결이탈 <= 0.10%p"),
            ("T2 선정재현성", "realtime 5회 이상 & 상위3 중첩 >= 2/3"),
            ("T3 추적오차",   "매매 9회 이상 & |누적 추적오차| <= 0.20%p"),
        ],
        milestones=[(5, "T1·T2 판정 (10/2 시작 시 10/30, 약 4주)"),
                    (9, "T3 판정 (약 12월 중순)")],
        pass_msg="백테스트 가정이 실거래에서 성립했다. 자금 증액을 검토할 수 있다.",
    ),
    "index": dict(
        name="KOSPI 매수보유 (기준선)",
        status="비교 기준 — 아무것도 안 했을 때",
        backtest="연 +11.4%, 샤프 +0.56, MDD -43.9% (2015~2026, 배당 제외)",
        # 지수는 검증할 전략이 아니라 **기준선**이다. 항상 살 수 있으므로
        # 통과/탈락 게이트가 없다. 대신 휴장 프리미엄이 이걸 못 이기면
        # 굳이 매매할 이유가 없다 — 그 비교가 이 항목의 존재 이유다.
        gate=[("기준선", "게이트 없음. 휴장 프리미엄이 이걸 넘는지가 판단 기준")],
        milestones=[],
        note=("배당 제외 가격지수라 실제 총수익은 연 2%p 가량 높다. "
              "휴장 프리미엄과 비교할 때 이 차이를 감안할 것."),
    ),
    "intraday3": dict(
        name="장중 복합신호 당일 +3%",
        status="기각됨 — 전진 반증 추적",
        backtest="전진 표본외 상위3 회당 -0.457% (t=-2.66), 표본내 상한 rho 0.0371",
        n_min=MILESTONES[0],
        t_revive=math.sqrt(2 * math.log(60)),     # = 2.86
        t_kill=-math.sqrt(2 * math.log(60)),
        gate=[
            ("부활", "표본이 판정시점에 도달 & 일별 평균 > 0 & t >= +2.86"),
            ("사망", "표본이 판정시점에 도달 & 일별 평균 < 0 & t <= -2.86"),
        ],
        milestones=[(n, f"{n}일 판정") for n in MILESTONES],
        pass_msg="기각을 뒤집는 표본외 증거다. 재검토할 것.",
        kill_msg="전진 표본에서도 확정적으로 음수다. 추적을 끝내도 된다.",
        # 1개월로는 수익률 판정이 불가능하다. 숨기지 말고 같이 낸다.
        note=("일별 표준편차가 1.65% 라 1개월(21일)에 t>=2.86 을 넘으려면 "
              "일별 +1.03%(연 +1,223%)가 필요하다. 그런 전략은 없다. "
              "1개월 수치는 **참고용**이고 판정이 아니다."),
    ),
}


# ────────────────────────────────────────────────────────────────────────
# 계수 동결
# ────────────────────────────────────────────────────────────────────────
def freeze(force=False):
    if os.path.exists(FROZEN) and not force:
        j = json.load(open(FROZEN, encoding="utf-8"))
        print(f"이미 동결돼 있다 ({j['frozen_at']}, hash {j['hash']}).")
        print("  다시 얼리려면 --force. **그러면 그 전까지의 추적 기록은 무효다.**")
        return j

    from run_intraday_signal import build, realized, SIGNALS
    from run_intraday_combo import ranks, ols_fit
    x = build()
    net, _ = realized(x)
    R = ranks(x, SIGNALS)
    b = ols_fit(R.values, net.values)
    payload = dict(model="intraday3", signals=list(SIGNALS),
                   coef=[float(v) for v in b],
                   fit_rows=int(len(x)),
                   fit_end=str(x["date"].max().date()),
                   slots=3)
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
    j = dict(payload, hash=h,
             frozen_at=_dt.datetime.now(KST).isoformat(timespec="seconds"))
    json.dump(j, open(FROZEN, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"동결: {FROZEN}")
    print(f"  적합 {len(x):,}행 / ~{j['fit_end']} / 신호 {len(SIGNALS)}종 / hash {h}")
    print("  이제부터 이 계수로만 평가한다. 재적합하지 않는다.")
    return j


# ────────────────────────────────────────────────────────────────────────
# 원장 적재
# ────────────────────────────────────────────────────────────────────────
def ledger_path(key):
    return os.path.join(LIVE, f"track_{key}.csv")


def append_closure():
    """휴장 프리미엄 — settle_*.json 에서 실현 수익을 가져온다."""
    import glob
    rows = []
    for p in sorted(glob.glob(os.path.join(LIVE, "settle_*.json"))):
        try:
            j = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        tag = os.path.basename(p)[7:15]
        d = f"{tag[:4]}-{tag[4:6]}-{tag[6:8]}"
        sel = os.path.join(LIVE, f"select_{tag}.json")
        mode, src = "?", "?"
        if os.path.exists(sel):
            s = json.load(open(sel, encoding="utf-8"))
            mode, src = s.get("mode", "?"), s.get("source", "?")
        # settle_*.json 의 키를 정확히 읽는다.
        #   model_mean : 모델이 예측한 수익 (모의·재구성 기록에도 있다)
        #   real_mean  : **실제 체결가로 계산한 수익.** fills_*.csv 가 있어야 생긴다.
        # 둘을 섞으면 안 된다. 모의 기록을 실현 수익처럼 세면 성과가 지어진다.
        rows.append(dict(date=d, mode=mode, source=src,
                         model=j.get("model_mean", np.nan),
                         real=j.get("real_mean", np.nan),
                         closure_days=j.get("closure_days", np.nan)))
    t = pd.DataFrame(rows)
    if len(t):
        # 실현이 있으면 실현, 없으면 결측. 모델값으로 메우지 않는다.
        t["net"] = t["real"]
    return t


def append_intraday3(frozen):
    """장중 복합신호 — 동결 계수로 매 거래일 상위3 의 순수익을 계산한다.

    신호는 09:00~10:00 안에서만 계산되고 진입은 10:00 봉 시가다. 관측과 진입이
    겹치지 않는다(§4.7). 다만 이 기록은 **체결 검증이 없는 지면 성과**다 —
    실제로 10:00 에 그 가격으로 살 수 있는지는 T1 처럼 따로 재야 한다.
    """
    from run_intraday_signal import build, realized, SIGNALS
    from run_intraday_combo import ranks
    x = build()
    net, hit = realized(x)
    x = x.assign(_net=net.values, _hit=hit.astype(float))
    if list(frozen["signals"]) != list(SIGNALS):
        print("!! 신호 목록이 동결 시점과 다르다 — 평가를 중단한다.")
        print(f"   동결 {len(frozen['signals'])}종 vs 현재 {len(SIGNALS)}종")
        return None
    R = ranks(x, SIGNALS)
    b = np.asarray(frozen["coef"], dtype=float)
    x["_s"] = np.column_stack([np.ones(len(R)), R.values]) @ b
    k = int(frozen.get("slots", 3))
    y = x.sort_values(["date", "_s"], ascending=[True, False]).groupby("date").head(k)
    g = y.groupby("date").agg(net=("_net", "mean"), n=("_net", "size"),
                              hit=("_hit", "mean"))
    g = g.reset_index()
    g["date"] = g["date"].astype(str).str[:10]
    g["mode"] = "paper"
    g["source"] = "frozen"
    return g[["date", "mode", "source", "net", "n", "hit"]]


def append_index(start="2026-09-01"):
    """KOSPI 일별 수익률. 기준선이라 계산이랄 것이 없다."""
    from benchmarks import index_series
    s = index_series("KOSPI", start=start.replace("-", ""))
    s = s[s.index >= start]
    if len(s) < 2:
        return None
    r = s.pct_change().dropna()
    return pd.DataFrame(dict(date=[str(x.date()) for x in r.index],
                             mode="index", source="kospi",
                             net=r.values, n=1, close=s.reindex(r.index).values))


def cmd_append():
    frozen = None
    if os.path.exists(FROZEN):
        frozen = json.load(open(FROZEN, encoding="utf-8"))
    out = {}
    a = append_closure()
    if a is not None and len(a):
        a.to_csv(ledger_path("closure"), index=False, encoding="utf-8-sig")
        out["closure"] = len(a)
    if frozen is None:
        print("intraday3: 계수 미동결 — 'track.py freeze' 를 먼저 돌릴 것")
    else:
        b = append_intraday3(frozen)
        if b is not None and len(b):
            b["frozen_hash"] = frozen["hash"]
            # **덮어쓰지 않고 합친다.** 시간봉이 Yahoo range=730d 의 구르는
            # 창이라 오래된 날이 패널에서 빠진다. 그대로 덮으면 사전등록된
            # 표본외 기록이 조용히 사라진다. 어느 날 수집이 실패해도 마찬가지다.
            p = ledger_path("intraday3")
            if os.path.exists(p):
                try:
                    old = pd.read_csv(p)
                    keep = old[~old["date"].isin(set(b["date"]))]
                    b = pd.concat([keep, b], ignore_index=True)
                except Exception as e:
                    print(f"intraday3: 기존 원장 병합 실패 ({e}) — 덮어쓴다")
            b = b.sort_values("date").drop_duplicates(subset=["date"], keep="last")
            b.to_csv(p, index=False, encoding="utf-8-sig")
            out["intraday3"] = len(b)
    try:
        c = append_index()
        if c is not None and len(c):
            c.to_csv(ledger_path("index"), index=False, encoding="utf-8-sig")
            out["index"] = len(c)
    except Exception as e:
        print(f"index: 수집 실패 {type(e).__name__} {e}")
    for k, n in out.items():
        print(f"원장 갱신 {k}: {n}행 -> {ledger_path(k)}")
    return out


# ────────────────────────────────────────────────────────────────────────
# 기준 대조 + 알림
# ────────────────────────────────────────────────────────────────────────
def eval_closure():
    """T1~T3 은 report.py 가 계산한다. 여기서는 충족 여부만 본다."""
    p = ledger_path("closure")
    if not os.path.exists(p):
        return dict(key="closure", n=0, msg="기록 없음", alert=None)
    d = pd.read_csv(p)
    live = d[d["mode"] == "live"]
    rt = d[d["source"] == "realtime"]
    c = CRITERIA["closure"]
    lines = [f"실전 {len(live)}회 / realtime {len(rt)}회 / 전체 {len(d)}회"]
    # 게이트는 report.py 의 T1~T3 산출이 있어야 판정된다.
    ok = len(live) >= 5 and len(rt) >= 5 and len(d) >= 9
    lines.append("T1~T3 판정에 필요한 표본: "
                 + ("확보" if ok else f"부족 (실전 5, realtime 5, 전체 9 필요)"))

    # **모의 곡선과 실전 곡선을 따로 낸다.** 합치면 안 된다 — 모의 손익은
    # 실제 돈이 아니다(report.py 와 같은 원칙). model 은 실제 시장가
    # (매매일 종가 -> 재개일 시가)로 계산한 값이라 '예측'이 아니라
    # '그 날 시장이 준 값'이다. 다만 체결 검증이 없다.
    out = dict(key="closure", n=len(d), alert=None, ready=ok)
    for nm, col in (("모의", "model"), ("실전", "real")):
        if col not in d:
            continue
        s = d[col].dropna()
        if not len(s):
            continue
        cum = float((1 + s).prod() - 1)
        lines.append(f"{nm} {len(s)}회 누적 {cum*100:+.2f}% "
                     f"(회당 평균 {s.mean()*100:+.3f}%)")
        out[f"cum_{col}"] = cum
        out[f"n_{col}"] = len(s)
    out["msg"] = " | ".join(lines)
    return out


def eval_intraday3():
    p = ledger_path("intraday3")
    c = CRITERIA["intraday3"]
    if not os.path.exists(p):
        return dict(key="intraday3", n=0, msg="기록 없음", alert=None)
    d = pd.read_csv(p)
    fr = json.load(open(FROZEN, encoding="utf-8")) if os.path.exists(FROZEN) else {}
    # **동결 이후**만 표본외다
    cut = fr.get("fit_end")
    oos = d[d["date"] > cut] if cut else d.iloc[0:0]
    n = len(oos)
    if n < 2:
        return dict(key="intraday3", n=n, alert=None,
                    msg=f"표본외 {n}일 (동결 {cut} 이후). 판정까지 {c['n_min']}일 필요")
    s = oos["net"]
    m, t, sd = s.mean(), tstat(s), s.std()
    hit = float(oos["hit"].mean()) if "hit" in oos else float("nan")
    nxt = next((x for x in MILESTONES if x > n), None)
    msg = (f"표본외 {n}일 / 회당 {m*100:+.4f}% / t {t:+.2f} / "
           f"+3% 도달률 {hit*100:.1f}%")

    # **판정은 미리 정한 시점에서만** 한다. 매일 재면서 '처음 넘는 순간'
    # 알리면 시간축 다중검정이다 — 21일간 매일 재면 우연히 넘는 날이 생긴다.
    alert, decided = None, (n in MILESTONES)
    if decided:
        if m > 0 and t >= c["t_revive"]:
            alert = ("부활", c["pass_msg"])
        elif m < 0 and t <= c["t_kill"]:
            alert = ("사망", c["kill_msg"])
        else:
            msg += f"  -> {n}일 판정: 어느 쪽도 아님 (계속 추적)"
    else:
        msg += (f"  (판정 시점 아님. 다음 {nxt}일)" if nxt
                else "  (판정 시점 모두 지남)")
    need = c["t_revive"] * sd / math.sqrt(max(n, 1)) if sd else float("nan")
    return dict(key="intraday3", n=n, msg=msg, alert=alert, mean=float(m),
                t=float(t), sd=float(sd), need=float(need),
                decided=decided, next_milestone=nxt)


def eval_index():
    p = ledger_path("index")
    if not os.path.exists(p):
        return dict(key="index", n=0, msg="기록 없음", alert=None)
    d = pd.read_csv(p)
    if len(d) < 2:
        return dict(key="index", n=len(d), msg="표본 부족", alert=None)
    s = d["net"]
    eq = (1 + s).cumprod()
    ann = eq.iloc[-1] ** (252 / len(s)) - 1
    mdd = (eq / eq.cummax() - 1).min()
    return dict(key="index", n=len(s), alert=None,
                msg=(f"{d['date'].iloc[0]}~{d['date'].iloc[-1]} {len(s)}거래일 / "
                     f"누적 {(eq.iloc[-1]-1)*100:+.2f}% / 연환산 {ann*100:+.1f}% / "
                     f"MDD {mdd*100:.1f}%"),
                cum=float(eq.iloc[-1] - 1), ann=float(ann), mdd=float(mdd))


def compare(which="real"):
    """휴장 프리미엄 vs 지수 — **같은 기간, 같은 계좌 관점**으로 잰다.

    휴장 프리미엄은 22% 의 날만 시장에 있고 나머지는 현금이다. 그러니
    '매매일 수익률'끼리 비교하면 안 되고, **계좌 잔고가 어떻게 움직였는가**로
    비교해야 한다. 안 그러면 노출이 낮은 쪽이 부당하게 좋아 보인다.

    which="real"  실제 체결가 기준 (fills_*.csv 필요)
    which="model" 실제 시장가 기준 (매매일 종가 -> 재개일 시가).
                  모의 기록에도 있다. **체결 검증은 없다** — 그 가격에
                  실제로 체결됐는지는 T1 이 따로 잰다.
    """
    pc, pi = ledger_path("closure"), ledger_path("index")
    if not (os.path.exists(pc) and os.path.exists(pi)):
        return None
    c = pd.read_csv(pc)
    i = pd.read_csv(pi)
    if not len(c) or not len(i):
        return None
    col = which if which in c else None
    cr = c[c[col].notna()] if col else c.iloc[0:0]
    if not len(cr):
        why = ("휴장 프리미엄의 **실현** 수익 기록이 아직 없다 "
               "(fills_*.csv 미기록). 실전 매매 후에 비교할 수 있다."
               if which == "real" else
               "정산된 기록이 아직 없다.")
        return dict(none=True, n_rec=len(c), which=which, why=why)
    # 구간은 첫 실현 기록부터 지수의 마지막 날까지. 매매일에만 수익이 나고
    # 나머지 날은 현금이므로 0 을 채운다 — 그게 실제 계좌의 움직임이다.
    lo = cr["date"].min()
    hi = i["date"].max()
    i2 = i[(i["date"] >= lo) & (i["date"] <= hi)]
    c2 = cr[(cr["date"] >= lo) & (cr["date"] <= hi)]
    if not len(i2) or not len(c2):
        return None
    acct = pd.Series(0.0, index=i2["date"].values)
    for _, r in c2.iterrows():
        if r["date"] in acct.index:
            acct[r["date"]] = r[col]
    eq_c = float((1 + acct).prod() - 1)
    eq_i = float((1 + i2["net"]).prod() - 1)
    return dict(lo=lo, hi=hi, days=len(i2), trades=len(c2), which=which,
                closure=eq_c, index=eq_i, diff=eq_c - eq_i)


def outlook():
    """언제 무엇을 알 수 있는가.

    기간이 짧을 때 '무엇이 가능하고 무엇이 불가능한지'를 숫자로 못 박는다.
    희망적으로 기다리다 아무것도 못 얻는 일을 막는다.
    """
    sd = None
    p = ledger_path("intraday3")
    if os.path.exists(p):
        d = pd.read_csv(p)
        if len(d) > 5:
            sd = float(d["net"].std())
    out = [("휴장 프리미엄", [
        ("5회차 — 10/2 시작 시 10/30, 약 4주", "T1 체결충실도 · T2 선정재현성"),
        ("9회차 — 약 12월 중순", "T3 추적오차"),
    ])]
    rows = []
    if sd:
        for lab, n in (("1개월", 21), ("3개월", 60), ("6개월", 120)):
            need = CRITERIA["intraday3"]["t_revive"] * sd / math.sqrt(n)
            rows.append((f"{lab} ({n}일)",
                         f"일별 {need*100:+.3f}% 이상이어야 판정 "
                         f"(연 {((1 + need) ** 252 - 1) * 100:+,.0f}%)"))
    out.append(("장중 복합신호 — 수익률 판정에 필요한 효과 크기", rows))
    return out, sd


def notify(title, body):
    """Windows 토스트. 실패해도 조용히 넘어간다(알림은 보조 수단이다)."""
    try:
        import subprocess
        ps = (
            '[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications,'
            ' ContentType=WindowsRuntime] > $null;'
            '$t=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(2);'
            '$x=$t.GetElementsByTagName("text");'
            f'$x.Item(0).AppendChild($t.CreateTextNode("{title}")) > $null;'
            f'$x.Item(1).AppendChild($t.CreateTextNode("{body}")) > $null;'
            '$n=[Windows.UI.Notifications.ToastNotification]::new($t);'
            '[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier'
            '("ProjectMC").Show($n)')
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, timeout=30)
    except Exception:
        pass


def cmd_evaluate(quiet=False):
    res = [eval_closure(), eval_index(), eval_intraday3()]
    alerts = [(r["key"], r["alert"], r) for r in res if r.get("alert")]
    if not quiet:
        print("=" * 76)
        print("■ 전략 전진 추적")
        print("=" * 76)
        for r in res:
            c = CRITERIA[r["key"]]
            print(f"\n[{c['name']}]  {c['status']}")
            print(f"  백테스트: {c['backtest']}")
            print(f"  현재: {r['msg']}")
            for g, cond in c["gate"]:
                print(f"    - {g}: {cond}")
            if c.get("note"):
                print(f"  * {c['note']}")

        print()
        print("=" * 76)
        print("■ 휴장 프리미엄 vs 지수 — 같은 기간, 계좌 관점")
        print("=" * 76)
        print("  ** 휴장 프리미엄은 22%의 날만 시장에 있다. 매매일 수익률끼리가")
        print("     아니라 계좌 잔고로 비교해야 공정하다.")
        for which, nm in (("model", "모의 (실제 시장가, 체결 미검증)"),
                          ("real", "실전 (실제 체결가)")):
            cp = compare(which)
            print()
            print(f"  [{nm}]")
            if not cp or cp.get("none"):
                print(f"    {cp['why'] if cp else '비교 불가'}")
                continue
            print(f"    구간 {cp['lo']} ~ {cp['hi']} "
                  f"({cp['days']}거래일, 휴장 매매 {cp['trades']}회)")
            print(f"    휴장 프리미엄 계좌  {cp['closure']*100:+.2f}%")
            print(f"    KOSPI 매수보유      {cp['index']*100:+.2f}%")
            print(f"    차이                {cp['diff']*100:+.2f}%p  "
                  f"-> {'프리미엄 우위' if cp['diff'] > 0 else '지수 우위'}")
            # 표본이 적으면 우열은 그 구간에 지수가 어땠느냐에 좌우된다.
            # 판정으로 읽히지 않게 못 박는다.
            if cp["trades"] < 5:
                print(f"    ** 매매 {cp['trades']}회뿐이다. 이 우열은 "
                      f"그 며칠간 지수가 어땠는지에 좌우된다 — **판정이 아니다.**")
                print(f"       5회(10/30)부터 의미가 생긴다.")

        ol, sd = outlook()
        print()
        print("=" * 76)
        print("■ 언제 무엇을 알 수 있는가")
        print("=" * 76)
        for nm, rows in ol:
            print()
            print(f"[{nm}]")
            for when, what in rows:
                print(f"  {when:42s} {what}")
        if sd:
            print()
            print(f"  장중 전략 일별 표준편차 {sd*100:.3f}% — 이게 크면 "
                  f"짧은 기간으로는 아무것도 못 가린다.")
        print()
        print(f"  판정 시점: {MILESTONES}일. 그 사이에는 재기만 하고 판정하지")
        print(f"  않는다 — 매일 재면서 처음 넘는 순간 알리면 시간축 다중검정이다.")
    if alerts:
        lines = [f"# 알림  {_dt.datetime.now(KST):%Y-%m-%d %H:%M} KST", ""]
        for key, (kind, msg), r in alerts:
            c = CRITERIA[key]
            lines += [f"## {c['name']} — {kind}", "",
                      f"- {r['msg']}", f"- **{msg}**", ""]
        lines += ["", "이 판정은 **사전등록된 기준**에 따른 것이다 "
                  "(src/live/track.py CRITERIA).", "",
                  "수치가 기준을 넘었다는 뜻이지, 투자 권유가 아니다. "
                  "자금을 넣을지는 사람이 정한다."]
        open(ALERT, "w", encoding="utf-8").write(chr(10).join(lines))
        if not quiet:
            print(f"\n!! 알림 {len(alerts)}건 -> {ALERT}")
        notify("ProjectMC 전략 알림",
               "; ".join(f"{CRITERIA[k]['name']} {a[0]}" for k, a, _ in alerts))
    elif os.path.exists(ALERT):
        os.remove(ALERT)      # 조건이 풀렸으면 알림도 거둔다
    return res, alerts


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = (sys.argv[1] if len(sys.argv) > 1 else "evaluate").lower()
    if cmd == "freeze":
        freeze("--force" in sys.argv)
    elif cmd == "append":
        cmd_append()
    elif cmd == "evaluate":
        cmd_evaluate()
    elif cmd == "daily":
        cmd_append()
        print()
        cmd_evaluate()
    else:
        print("사용법: python src/live/track.py [freeze|append|evaluate|daily]")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
