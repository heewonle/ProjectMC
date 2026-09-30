# -*- coding: utf-8 -*-
"""설정 — 비밀값은 루트의 .env 에서만 읽는다(.gitignore 대상). 로그에 비밀값을 남기지 않는다."""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
STATE_DIR = os.path.join(ROOT, "results", "autotrade")
os.makedirs(STATE_DIR, exist_ok=True)
KILL_FILE = os.path.join(STATE_DIR, "STOP")             # 이 파일이 있으면 모든 주문 작업을 멈춘다
TOKEN_PATH = os.path.join(STATE_DIR, ".token.json")     # .gitignore 대상


def _load_env():
    p = os.path.join(ROOT, ".env")
    if not os.path.exists(p):
        return
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

CLIENT_ID = os.environ.get("TOSS_CLIENT_ID", "")
CLIENT_SECRET = os.environ.get("TOSS_CLIENT_SECRET", "")
ACCOUNT_SEQ = os.environ.get("TOSS_ACCOUNT_SEQ") or None

# 모드: dry(주문을 내지 않고 기록만) → small(모든 주문 1주) → live(전액)
MODE = os.environ.get("TRADE_MODE", "dry").lower()
assert MODE in ("dry", "small", "live"), f"TRADE_MODE 는 dry/small/live 중 하나: {MODE}"

CAPITAL_CAP = int(os.environ.get("CAPITAL_CAP", "1000000"))      # 봇이 쓸 수 있는 최대 금액(원)
MAX_ORDER_KRW = int(os.environ.get("MAX_ORDER_KRW", "1100000"))  # 1회 주문 금액 상한(착오 방지)
CORE_SLOTS = int(os.environ.get("CORE_SLOTS", "5"))               # 코어 종목 수 (10만원=3, 30만원 이상=5)
SAT_SYMBOL = os.environ.get("SAT_SYMBOL", "278530")               # KODEX 200TR
SAT_THRESHOLD = float(os.environ.get("SAT_THRESHOLD", "-0.02"))   # 미국 S&P500 누적 수익 문턱
SAT_REGIME_FILTER = os.environ.get("SAT_REGIME_FILTER", "1") == "1"   # 코스피 200일선 아래일 때만 실매매 (개선 후보)
OFFLINE_CAPITAL = int(os.environ.get("OFFLINE_CAPITAL", "1000000"))   # API 키 없이 dry 로 돌릴 때 가정 자금
FEE = 0.00015


def has_credentials():
    return bool(CLIENT_ID and CLIENT_SECRET)
