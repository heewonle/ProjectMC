# -*- coding: utf-8 -*-
"""증명 기록 주간 커밋 — 커밋 시각이 '그때 이렇게 기록했다'는 증거다 (RESEARCH_PLAN.md 원칙).

· 그 주의 마지막 거래일(다음 거래일이 다음 주)에만 커밋한다. --force 로 언제든.
· **results/proof, results/live 만** 커밋한다(`git commit -- 경로`). 다른 작업 중인 변경은 섞이지 않는다.
· 증명 장부 해시 사슬이 깨져 있으면 커밋하지 않는다.
· results/proof/NOPUSH 파일이 있으면 커밋만 하고 GitHub 에 올리지 않는다.

    python src/proof/publish.py [--force]
"""
import os, sys, subprocess, datetime as _dt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, os.path.join(ROOT, "src", "live")):
    sys.path.insert(0, p)
import ledger as L          # noqa: E402

PATHS = ["results/proof", "results/live"]
KST = _dt.timezone(_dt.timedelta(hours=9))


def git(*a):
    r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def week_end(d):
    import krx_calendar as cal
    if not cal.is_trading_day(d):
        return False
    return cal.next_trading_day(d).isocalendar()[1] != d.isocalendar()[1]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    today = _dt.datetime.now(KST).date()
    if "--force" not in sys.argv and not week_end(today):
        print(f"publish: {today} 는 주 마지막 거래일이 아니다 — 건너뜀")
        return 0
    ok, bad, n = L.verify()
    if not ok:
        print(f"publish: 증명 장부 해시 사슬이 seq {bad} 에서 깨졌다 — 커밋하지 않는다")
        return 1
    rc, br = git("rev-parse", "--abbrev-ref", "HEAD")
    if br.strip() != "main":
        print(f"publish: 현재 브랜치 {br.strip()} — main 에서만 커밋한다")
        return 1
    git("add", "--", *PATHS)
    rc, st = git("diff", "--cached", "--name-only", "--", *PATHS)
    if not st.strip():
        print("publish: 바뀐 기록 없음")
        return 0
    msg = (f"증명 기록 {today} (주간 자동 커밋)\n\n장부 {n}건, 해시 사슬 정상. 파일 {len(st.split())}개.\n"
           f"src/proof/publish.py 가 results/proof·results/live 만 커밋한다.")
    rc, out = git("commit", "-m", msg, "--", *PATHS)
    if rc != 0:
        print(f"publish: 커밋 실패\n{out[-500:]}")
        return 1
    print(f"publish: 커밋 — {out.splitlines()[0] if out else ''}")
    if os.path.exists(os.path.join(L.DIR, "NOPUSH")):
        print("publish: NOPUSH 파일이 있어 GitHub 에는 올리지 않는다")
        return 0
    rc, out = git("push", "origin", "main")
    print("publish: push " + ("완료" if rc == 0 else f"실패 — 다음 주에 함께 올라간다\n{out[-400:]}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
