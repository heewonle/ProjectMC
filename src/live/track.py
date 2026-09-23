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
CRITERIA = {
    "closure": dict(
        name="휴장 프리미엄",
        status="실전 검증 중",
        backtest="회당 +0.34%, t=5.93, 연 55회 (2015~2026)",
        # T1~T3 은 prereg.py 가 매 매매일 같은 값으로 박는다.
        gate=[
            ("T1 체결충실도", "실전 5회 이상 & 왕복 체결이탈 <= 0.10%p"),
            ("T2 선정재현성", "realtime 5회 이상 & 상위3 중첩 >= 2/3"),
            ("T3 추적오차",   "매매 9회 이상 & |누적 추적오차| <= 0.20%p"),
        ],
        pass_msg="백테스트 가정이 실거래에서 성립했다. 자금 증액을 검토할 수 있다.",
    ),
    "intraday3": dict(
        name="장중 복합신호 당일 +3%",
        status="기각됨 — 전진 반증 추적",
        backtest="전진 표본외 상위3 회당 -0.457% (t=-2.66), 표본내 상한 rho 0.0371",
        # 되살리려면 넘어야 하는 문턱. 60여 변형을 뒤졌으므로 t 문턱도 그만큼.
        n_min=60,
        t_revive=math.sqrt(2 * math.log(60)),     # = 2.86
        t_kill=-math.sqrt(2 * math.log(60)),
        gate=[
            ("부활", f"매매 60일 이상 & 일별 평균 > 0 & t >= 2.86"),
            ("사망", f"매매 60일 이상 & 일별 평균 < 0 & t <= -2.86"),
        ],
        pass_msg="기각을 뒤집는 표본외 증거다. 재검토할 것.",
        kill_msg="전진 표본에서도 확정적으로 음수다. 추적을 끝내도 된다.",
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
        rows.append(dict(date=d, mode=mode, source=src,
                         net=j.get("net_mean", j.get("net", np.nan)),
                         n=j.get("n_picks", j.get("n", np.nan))))
    return pd.DataFrame(rows)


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
            b.to_csv(ledger_path("intraday3"), index=False, encoding="utf-8-sig")
            out["intraday3"] = len(b)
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
    return dict(key="closure", n=len(d), msg=" | ".join(lines),
                alert=None, ready=ok)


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
    m, t = s.mean(), tstat(s)
    msg = (f"표본외 {n}일 / 회당 {m*100:+.4f}% / t {t:+.2f} "
           f"(부활 t>=+{c['t_revive']:.2f}, 사망 t<={c['t_kill']:.2f})")
    alert = None
    if n >= c["n_min"]:
        if m > 0 and t >= c["t_revive"]:
            alert = ("부활", c["pass_msg"])
        elif m < 0 and t <= c["t_kill"]:
            alert = ("사망", c["kill_msg"])
    return dict(key="intraday3", n=n, msg=msg, alert=alert,
                mean=float(m), t=float(t))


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
    res = [eval_closure(), eval_intraday3()]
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
