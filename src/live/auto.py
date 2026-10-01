# -*- coding: utf-8 -*-
"""무인 실행 진입점 — Windows 작업 스케줄러가 부른다.

Claude 예약 작업은 첫 Bash 호출에서 권한 승인을 기다리다 멈춘다(2026-09-22 실제
발생). OS 스케줄러가 파이썬을 직접 부르면 그 과정이 없다.

  python src/live/auto.py refresh          # 일봉 갱신 + 자체검정   (평일 17:10)
  python src/live/auto.py pick             # 매매일이면 선정        (평일 15:10)
  python src/live/auto.py settle           # 미정산 기록 정산       (평일 09:15)
  python src/live/auto.py status           # 상태 요약
  python src/live/auto.py live 2026-10-02  # 그 날을 실전으로 지정
  python src/live/auto.py order            # 주문지 + 체결 기록 템플릿
  python src/live/auto.py guard            # 선정이 됐는지 감시     (평일 15:25)
  python src/live/auto.py track            # 전략 전진 추적 + 알림  (평일 18:00)

매매일 판정·정산 대상 판정을 **스크립트가 스스로** 한다. 그래서 평일마다
같은 시각에 돌려도 되고, 할 일이 없으면 조용히 끝난다.

실전/모의는 results/live/live_dates.txt 로 가른다. 거기 적힌 날만 --live 로
돌고 주문지가 나온다. 적지 않으면 모의다. **주문은 사람이 낸다** — 자동 주문은
하지 않는다. 체결가 기록도 사람이 한다. T1(체결 충실도)의 유일한 입력이라
정확해야 하기 때문이다.

모든 실행은 results/live/auto.log 에 남는다. 실패해도 예외를 밖으로 던지지
않는다 — 스케줄러가 오류 창을 띄우면 다음 실행이 막히기 때문이다.
"""
import os, sys, glob, json, subprocess, datetime as _dt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)

import krx_calendar as cal
import source

LOG = os.path.join(source.LIVE, "auto.log")
LIVE_DATES = os.path.join(source.LIVE, "live_dates.txt")
PY = sys.executable
KST = _dt.timezone(_dt.timedelta(hours=9))
AUCTION = (15, 20)          # 종가 동시호가 시작
NL = chr(10)


def live_dates():
    """실전으로 돌릴 매매일 목록. 파일에 한 줄씩 YYYY-MM-DD."""
    if not os.path.exists(LIVE_DATES):
        return set()
    out = set()
    for ln in open(LIVE_DATES, encoding="utf-8"):
        ln = ln.split("#")[0].strip()
        if ln:
            out.add(ln)
    return out


def log(msg):
    ts = _dt.datetime.now(KST).strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + NL)
    except Exception:
        pass


def run(args, label):
    """하위 스크립트 실행. 예외를 밖으로 던지지 않는다."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        r = subprocess.run([PY] + args, cwd=ROOT, env=env, capture_output=True,
                           text=True, encoding="utf-8", timeout=1800)
    except Exception as e:
        log(f"{label} 실행 실패: {type(e).__name__} {e}")
        return None
    out = (r.stdout or "") + (r.stderr or "")
    for ln in out.strip().split(NL):
        if ln.strip():
            log("  | " + ln.rstrip())
    if r.returncode != 0:
        log(f"{label} 비정상 종료 (code {r.returncode})")
    return out


def cmd_refresh():
    today = _dt.datetime.now(KST).date()
    if not cal.is_trading_day(today):
        log("refresh: 휴장일 — 건너뜀")
        return
    if _dt.datetime.now(KST).hour < 16:
        log("refresh: 16시 전이라 당일 봉이 미완성 — 건너뜀")
        return
    log("refresh: 일봉 증분 갱신 시작")
    run([os.path.join(HERE, "refresh.py"), "45"], "refresh")
    log("refresh: 자체검정")
    out = run([os.path.join(HERE, "selftest.py")], "selftest") or ""
    if "실패 0건" not in out:
        log("!! 자체검정 실패 — 다음 매매를 보류할 것")


def cmd_pick():
    now = _dt.datetime.now(KST)
    today = now.date()
    hit, ndays, nxt = cal.signal(today)
    if not hit:
        log(f"pick: 오늘({today})은 매매일이 아님 (휴장 {ndays}일) — 건너뜀")
        return
    if (now.hour, now.minute) >= AUCTION:
        log(f"pick: 이미 {now:%H:%M} — 동시호가({AUCTION[0]}:{AUCTION[1]:02d}) "
            f"이후라 표본으로 쓸 수 없다. 그래도 기록은 남긴다.")
    tag = str(today).replace("-", "")
    jp = os.path.join(source.LIVE, f"select_{tag}.json")
    if os.path.exists(jp):
        try:
            prev = json.load(open(jp, encoding="utf-8"))
            if prev.get("source") == "realtime":
                log("pick: 오늘 이미 realtime 기록이 있다 — 건너뜀")
                return
        except Exception:
            pass
    is_live = str(today) in live_dates()
    log(f"pick: 매매일 — 휴장 {ndays}일, 재개 {nxt}  "
        f"[{'실전' if is_live else '모의'}]")
    run([os.path.join(HERE, "prereg.py"), str(today)], "prereg")
    args = [os.path.join(HERE, "pick.py")] + (["--live"] if is_live else [])
    run(args, "pick")
    if is_live:
        cmd_order()


def cmd_track():
    """전략 전진 추적 — 시간봉 갱신 -> 패널 재구축 -> 원장 적재 -> 기준 대조.

    장중 전략(intraday3)은 시간봉이 있어야 평가된다. 그런데 시간봉은
    refresh(일봉)와 별개라서 자동 갱신에 걸려 있지 않았다 — 실제로
    2026-09-21 에서 멈춰 있었다. 여기서 같이 돌린다.

    패널 캐시(intraday_panel.parquet)는 시간봉이 바뀌면 낡는다. 지워서
    다시 만들게 한다. 안 그러면 **새 데이터가 들어왔는데도 옛 결과가 나온다** —
    조용한 실패의 전형이다.
    """
    today = _dt.datetime.now(KST).date()
    if not cal.is_trading_day(today):
        log("track: 휴장일 — 건너뜀")
        return 0
    if _dt.datetime.now(KST).hour < 16:
        log("track: 16시 전이라 당일 봉이 미완성 — 건너뜀")
        return 0

    log("track: 시간봉 갱신")
    run([os.path.join(ROOT, "src", "fetch_hourly.py")], "fetch_hourly")

    cache = os.path.join(ROOT, "data", "raw", "hourly", "intraday_panel.parquet")
    if os.path.exists(cache):
        try:
            os.remove(cache)
            log("track: 패널 캐시 무효화")
        except Exception as e:
            log(f"track: 캐시 삭제 실패 {e} — 옛 결과가 나올 수 있다")

    log("track: 원장 적재 + 기준 대조")
    run([os.path.join(HERE, "track.py"), "daily"], "track")
    if os.path.exists(os.path.join(source.LIVE, "ALERT.md")):
        log("track: !! 사전등록 기준 충족 — results/live/ALERT.md 확인")
    # 증명 연구(RESEARCH_PLAN.md): 트랙 B 월말 스냅샷·평가, 트랙 C 대조군, 장부 수집, 현황, 주간 커밋
    proof = os.path.join(ROOT, "src", "proof")
    log("track: 트랙 B (월말이면 재무 갱신·스냅샷, 그리고 평가)")
    run([os.path.join(proof, "track_b.py"), "auto"], "proof_track_b")
    log("track: 트랙 C 대조군")
    run([os.path.join(proof, "controls.py")], "proof_controls")
    log("track: 증명 장부 수집 + 현황")
    run([os.path.join(proof, "collect.py")], "proof_collect")
    run([os.path.join(proof, "status.py")], "proof_status")
    run([os.path.join(proof, "publish.py")], "proof_publish")
    return 0


def guard_check(now):
    """검사만 한다. 반환 [(종류, 메시지)]. 종류는 '실패' 또는 '경고'.

    `guard`(스케줄러용, 종료코드로 알림)와 `status`(사람용, 화면으로 알림)가
    **같은 검사를 써야** 둘이 어긋나지 않는다. 그래서 검사를 여기 한 벌만 둔다.

    검사
      1. 오늘이 매매일인데 realtime 선정 기록이 없다  -> 실패
      2. 다가오는 실전일에 사전등록이 없다            -> 실패
      3. 재개일이 지났는데 정산이 안 됐다              -> 실패
      4. 일봉이 최신이 아니다                         -> 경고

    3번이 있어 '정산이 잘 돌았는지'를 사람이 기억해서 볼 필요가 없다.
    Settle(09:15)이 실패하면 같은 날 Guard(15:25)가 비정상 종료로 남긴다.
    """
    today = now.date()
    out = []

    hit, ndays, nxt = cal.signal(today)
    if hit:
        tag = str(today).replace("-", "")
        jp = os.path.join(source.LIVE, f"select_{tag}.json")
        if not os.path.exists(jp):
            out.append(("실패", f"매매일인데 선정 기록이 없다 ({jp})"))
        else:
            try:
                d = json.load(open(jp, encoding="utf-8"))
            except Exception as e:
                out.append(("실패", f"선정 기록을 읽을 수 없다: {e}"))
                d = None
            if d is not None and d.get("source") != "realtime":
                out.append(("실패",
                            f"선정 기록이 '{d.get('source')}' — 동시호가 전에 "
                            f"못 돌았다 (run_at {d.get('run_at')})"))

    for ds in sorted(live_dates()):
        try:
            dd = _dt.date.fromisoformat(ds)
        except ValueError:
            continue
        if dd < today or (dd - today).days > 14:
            continue
        pp = os.path.join(source.LIVE, f"prereg_{ds.replace('-', '')}.json")
        if not os.path.exists(pp):
            out.append(("실패", f"실전일 {ds} 사전등록이 없다 ({pp})"))

    pend = [t for t in settle_todo(source.LIVE, now)]
    if pend:
        out.append(("실패", f"정산 누락 {len(pend)}건 — {', '.join(pend)} "
                            f"(재개일이 지났는데 settle_*.json 이 없다)"))

    try:
        dl = str(source.last_date())[:10]
        need = today
        if not (cal.is_trading_day(today) and now.hour >= 16):
            need -= _dt.timedelta(days=1)
        while not cal.is_trading_day(need):
            need -= _dt.timedelta(days=1)
        if dl < str(need):
            out.append(("경고", f"일봉 최신 {dl} < 필요 {need}"))
    except Exception as e:
        out.append(("경고", f"일봉 확인 실패: {type(e).__name__} {e}"))
    return out


def cmd_guard():
    """감시 — 매매일에 선정·정산이 제대로 됐는지 **사후에** 확인한다.

    왜 필요한가. 2026-09-23(휴장 5일)에 실제로 당했다. 스케줄러를 16:06 에
    등록해 그날 15:10 트리거가 애초에 없었고, 선정은 16:05 에 수동으로 돌아
    'late' 로 기록됐다. 표본 하나를 잃었는데 **아무것도 경고하지 않았다.**
    auto.py 는 예외를 밖으로 안 던지도록 설계돼 있어(스케줄러 오류창 방지)
    조용한 실패가 더 잘 숨는다.

    문제가 있으면 **0이 아닌 코드로 끝낸다.** 스케줄러 기록에 빨간 줄이 남는다.
    """
    now = _dt.datetime.now(KST)
    today = now.date()
    hit, ndays, _ = cal.signal(today)
    # 무엇을 검사했는지 남긴다. 조용히 통과하면 돌았는지도 알 수 없다.
    if hit:
        log(f"guard: 오늘({today})은 매매일 — 휴장 {ndays}일. 선정 기록을 확인한다")
    else:
        log(f"guard: 오늘({today})은 매매일이 아님 (휴장 {ndays}일) — 선정 검사 건너뜀")
    issues = guard_check(now)
    bad = [m for k, m in issues if k == "실패"]
    for k, m in issues:
        if k == "경고":
            log(f"guard: [경고] {m}")
    if not bad:
        log("guard: 이상 없음")
        return 0
    for m in bad:
        log(f"guard: !! {m}")
    log(f"guard: 실패 {len(bad)}건 — 스케줄러에 비정상 종료로 남긴다")
    return 1


def settle_todo(live_dir, now):
    """정산 대상 태그 목록. **시각을 인자로 받아** 검정할 수 있게 한다.

    재개일 당일 09시 이후부터 정산한다. 시초가로 파는 전략이라 09:00 이전에는
    매도 체결가가 아직 없다. `cmd_settle` 안에 시각을 박아두면 '9/28에 정말
    집어가는가'를 그날이 오기 전에는 확인할 수 없다 — 그래서 분리했다.
    """
    today = now.date()
    done = {os.path.basename(p)[7:15]
            for p in glob.glob(os.path.join(live_dir, "settle_*.json"))}
    todo = []
    for p in sorted(glob.glob(os.path.join(live_dir, "select_*.json"))):
        tag = os.path.basename(p)[7:15]
        if tag in done:
            continue
        try:
            j = json.load(open(p, encoding="utf-8"))
            if not j.get("is_signal"):
                continue
            res = j.get("resume")
            if not res:
                continue
            rd = _dt.date.fromisoformat(res)
            if rd < today or (rd == today and now.hour >= 9):
                todo.append(tag)
        except Exception:
            continue
    return todo


def cmd_settle():
    """재개일이 지난 select 기록을 찾아 정산한다."""
    todo = settle_todo(source.LIVE, _dt.datetime.now(KST))
    if not todo:
        log("settle: 정산할 기록 없음")
        return
    for tag in todo:
        log(f"settle: {tag} 정산")
        run([os.path.join(HERE, "settle.py"), tag], "settle")
    log("settle: 누적 리포트")
    run([os.path.join(HERE, "report.py")], "report")


def cmd_live():
    """날짜를 실전 목록에 넣거나 뺀다.  auto.py live 2026-10-02 [--off]"""
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    off = "--off" in sys.argv
    cur = live_dates()
    if not args:
        print("실전 지정일:", ", ".join(sorted(cur)) if cur else "(없음)")
        return
    d = _dt.date.fromisoformat(args[0])
    if off:
        cur.discard(str(d))
    else:
        hit, nd, nxt = cal.signal(d)
        if not hit:
            print(f"{d}는 매매일이 아니다 (휴장 {nd}일).")
            return
        cur.add(str(d))
    with open(LIVE_DATES, "w", encoding="utf-8") as f:
        f.write("# 실전으로 돌릴 매매일. 여기 없는 날은 모의로 돈다." + NL)
        for x in sorted(cur):
            f.write(x + NL)
    print(("제거: " if off else "실전 지정: ") + str(d))
    print("현재 목록:", ", ".join(sorted(cur)) if cur else "(없음)")


def cmd_order():
    """선정 결과를 주문지로 출력하고 체결가 기록 템플릿을 만든다."""
    import pandas as pd
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    today = _dt.date.fromisoformat(args[0]) if args else _dt.datetime.now(KST).date()
    tag = str(today).replace("-", "")
    cp = os.path.join(source.LIVE, f"select_{tag}.csv")
    if not os.path.exists(cp):
        print(f"{today} 선정 기록이 없다. 먼저 pick 을 돌릴 것.")
        return
    pool = pd.read_csv(cp, dtype={"code": str})
    pool["code"] = pool["code"].str.zfill(6)
    buy = pool[pool["qty"] > 0].sort_values("rank")
    meta = json.load(open(os.path.join(source.LIVE, f"select_{tag}.json"),
                          encoding="utf-8"))
    hit, nd, nxt = cal.signal(today)

    print()
    print("=" * 66)
    print(f"■ 주문지  {today}  (휴장 {nd}일 → 재개 {nxt})")
    print("=" * 66)
    print("  매수: 15:20~15:30 동시호가에 **시장가(MOC)**")
    print("  매도: 재개일 시초가에 **시장가(MOO)** 로 전량")
    print()
    print(f"  {'종목':<16s}{'코드':<9s}{'수량':>5s}{'현재가':>10s}{'개략금액':>11s}")
    print("  " + "-" * 54)
    tot = 0
    for _, r in buy.iterrows():
        amt = int(r["qty"] * r["price"])
        tot += amt
        print(f"  {str(r['name'])[:15]:<16s}{r['code']:<9s}"
              f"{int(r['qty']):>5d}{r['price']:>10,.0f}{amt:>11,d}")
    print("  " + "-" * 54)
    print(f"  {'합계':<16s}{'':<9s}{'':>5s}{'':>10s}{tot:>11,d}")
    print(f"  (가용 100,000원 / 기록 출처 {meta.get('source')})")

    fp = os.path.join(source.LIVE, f"fills_{tag}.csv")
    if os.path.exists(fp):
        print()
        print(f"  체결 기록 파일이 이미 있다: {fp}")
    else:
        with open(fp, "w", encoding="utf-8-sig") as f:
            f.write("code,buy_fill,sell_fill,qty" + NL)
            for _, r in buy.iterrows():
                f.write(f"{r['code']},,,{int(r['qty'])}" + NL)
        print()
        print(f"  체결 기록 템플릿: {fp}")
    print("  → 매수 후 buy_fill, 재개일 매도 후 sell_fill 을 채울 것.")
    print("     이 두 값이 T1(체결 충실도)의 유일한 입력이다.")


def cmd_status():
    now = _dt.datetime.now(KST)
    print(f"현재 KST {now:%Y-%m-%d %H:%M} ({'월화수목금토일'[now.weekday()]})")
    print(f"로컬 일봉 최신: {source.last_date()}")
    lv = live_dates()
    print("실전 지정일:", ", ".join(sorted(lv)) if lv else "(없음 — 전부 모의)")
    print()
    print("향후 매매일 (휴장 2일 이상 직전):")
    d, n = now.date(), 0
    while n < 6:
        if d.year not in cal.COVERED:
            print(f"  (… {d.year}년 달력 미등록)")
            break
        if cal.is_trading_day(d):
            hit, nd, nxt = cal.signal(d)
            if hit:
                mark = "  <- 오늘" if d == now.date() else ""
                kind = " [실전]" if str(d) in lv else ""
                print(f"  {d} ({'월화수목금'[d.weekday()]})  휴장 {nd}일 "
                      f"→ 재개 {nxt}{kind}{mark}")
                n += 1
        d += _dt.timedelta(days=1)
    print()
    sel = sorted(glob.glob(os.path.join(source.LIVE, "select_*.json")))
    st = {os.path.basename(p)[7:15]
          for p in glob.glob(os.path.join(source.LIVE, "settle_*.json"))}
    print(f"선정 기록 {len(sel)}건 / 정산 {len(st)}건")
    for p in sel[-5:]:
        j = json.load(open(p, encoding="utf-8"))
        tag = os.path.basename(p)[7:15]
        print(f"  {j.get('today')}  [{j.get('mode')}/{j.get('source')}]  "
              f"{'정산됨' if tag in st else '미정산'}")

    # ── 건강 상태 ────────────────────────────────────────────────────
    # status 하나로 '지금 어떤 상태인가'와 '문제가 있는가'를 같이 본다.
    # guard 는 스케줄러 종료코드로만 알리므로, 사람이 들여다볼 때는
    # 여기서 같은 검사를 다시 보여줘야 한다.
    # 알림이 있으면 **맨 먼저** 보여준다. 묻히면 알림이 아니다.
    ap = os.path.join(source.LIVE, "ALERT.md")
    if os.path.exists(ap):
        print()
        print("!" * 66)
        print("!! 사전등록 기준 충족 — 알림")
        print("!" * 66)
        for ln in open(ap, encoding="utf-8").read().strip().split(NL):
            print("  " + ln)
        print("!" * 66)

    print()
    print("건강 상태:")
    issues = guard_check(now)
    if not issues:
        print("  이상 없음")
    else:
        for kind, msg in issues:
            print(f"  [{kind}] {msg}")

    # 사람이 해야 할 일
    todo = human_todo(now)
    if todo:
        print()
        print("** 사람이 해야 할 일 (자동으로 안 되는 부분) **")
        for t in todo:
            print(f"  - {t}")


def human_todo(now):
    """자동화가 대신 못 하는 일. 주문과 체결가 기록은 사람 몫이다(§9.1)."""
    out = []
    today = now.date()
    for ds in sorted(live_dates()):
        try:
            dd = _dt.date.fromisoformat(ds)
        except ValueError:
            continue
        if dd < today or (dd - today).days > 21:
            continue
        tag = ds.replace("-", "")
        sp = os.path.join(source.LIVE, f"select_{tag}.json")
        fp = os.path.join(source.LIVE, f"fills_{tag}.csv")
        if dd == today and os.path.exists(sp) and not os.path.exists(fp):
            out.append(f"{ds} 실전 — 15:20 동시호가에 **직접 매수 주문**. "
                       f"주문지: {os.path.join(source.LIVE, f'select_{tag}.csv')}")
        elif dd > today:
            out.append(f"{ds} 실전 예정 — 그날 15:20 에 직접 주문해야 한다 "
                       f"(자동 주문 없음)")
    # 체결가 미기록
    for p in sorted(glob.glob(os.path.join(source.LIVE, "select_*.json"))):
        j = json.load(open(p, encoding="utf-8"))
        if j.get("mode") != "live":
            continue
        tag = os.path.basename(p)[7:15]
        if not os.path.exists(os.path.join(source.LIVE, f"fills_{tag}.csv")):
            out.append(f"{j.get('today')} 체결가 미기록 — "
                       f"{os.path.join(source.LIVE, f'fills_{tag}.csv')} 를 "
                       f"채워야 T1 이 계산된다")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = (sys.argv[1] if len(sys.argv) > 1 else "status").lower()
    fns = dict(refresh=cmd_refresh, pick=cmd_pick, settle=cmd_settle,
               status=cmd_status, live=cmd_live, order=cmd_order,
               guard=cmd_guard, track=cmd_track)
    if cmd not in fns:
        print("사용법: python src/live/auto.py "
              "[refresh|pick|settle|status|live|order|guard|track]")
        return 1
    quiet = cmd in ("status", "live", "order")
    if not quiet:
        log(f"=== {cmd} 시작 ===")
    rc = 0
    try:
        rc = fns[cmd]() or 0
    except Exception as e:
        log(f"!! {cmd} 예외: {type(e).__name__} {e}")
        import traceback
        for ln in traceback.format_exc().strip().split(NL):
            log("  | " + ln)
    if not quiet:
        log(f"=== {cmd} 끝 ===")
    return rc


if __name__ == "__main__":
    sys.exit(main())
