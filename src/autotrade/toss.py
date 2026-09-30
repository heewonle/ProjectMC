# -*- coding: utf-8 -*-
"""토스증권 Open API 클라이언트 (명세 v1.2.19, openapi.tossinvest.com/openapi-docs/latest/openapi.json 기준).

  인증   : POST /oauth2/token (client_credentials, form-urlencoded). refresh 없음, client 당 유효 토큰 1개
           → 토큰을 파일에 캐시해 여러 작업이 같은 토큰을 쓴다(재발급하면 이전 토큰 즉시 무효).
  계좌   : 사용자 API는 헤더 X-Tossinvest-Account = accountSeq
  응답   : 성공 {"result": ...} / 실패 {"error": {"code", "message", "requestId"}}
  한도   : 그룹별 초당 요청 수. 429면 Retry-After(또는 X-RateLimit-Reset)만큼 쉬고 재시도
  주문   : 국내는 통합(SOR) 모드만. timeInForce OPG = 국내 시가단일가. 국내 CLS(장마감) 없음
           → 종가 단일가는 15:20~15:30에 DAY 주문을 넣어 참여한다(실계좌 소액 확인 대상).
  멱등성 : clientOrderId 를 주면 10분간 같은 주문을 다시 만들지 않는다.

비밀값은 환경변수(.env)에서만 읽고 로그에 남기지 않는다.
"""
import os, json, time, datetime as _dt
import requests

BASE = "https://openapi.tossinvest.com"
KST = _dt.timezone(_dt.timedelta(hours=9))


class TossError(RuntimeError):
    def __init__(self, status, code, message, request_id=None):
        super().__init__(f"{status} {code}: {message} (requestId={request_id})")
        self.status, self.code, self.message, self.request_id = status, code, message, request_id


class Toss:
    def __init__(self, client_id, client_secret, account_seq=None, token_path=None, timeout=15):
        if not client_id or not client_secret:
            raise ValueError("TOSS_CLIENT_ID / TOSS_CLIENT_SECRET 이 없다 (.env 확인)")
        self._cid, self._sec = client_id, client_secret
        self.account_seq = account_seq
        self.token_path = token_path
        self.timeout = timeout
        self._tok, self._exp = None, 0.0
        self.s = requests.Session()
        self._load_token()

    # ── 인증 ───────────────────────────────────────────────────────
    def _load_token(self):
        if self.token_path and os.path.exists(self.token_path):
            try:
                d = json.load(open(self.token_path, encoding="utf-8"))
                if d.get("cid") == self._cid[:6] and d["exp"] > time.time() + 60:
                    self._tok, self._exp = d["token"], d["exp"]
            except Exception:
                pass

    def _token(self):
        if self._tok and self._exp > time.time() + 60:
            return self._tok
        r = self.s.post(BASE + "/oauth2/token", timeout=self.timeout,
                        data={"grant_type": "client_credentials", "client_id": self._cid,
                              "client_secret": self._sec})
        if r.status_code != 200:
            raise TossError(r.status_code, "auth-failed", r.text[:200])
        j = r.json()
        self._tok, self._exp = j["access_token"], time.time() + int(j.get("expires_in", 0))
        if self.token_path:
            os.makedirs(os.path.dirname(self.token_path), exist_ok=True)
            json.dump({"cid": self._cid[:6], "token": self._tok, "exp": self._exp},
                      open(self.token_path, "w", encoding="utf-8"))
        return self._tok

    # ── 공통 요청 ───────────────────────────────────────────────────
    def _req(self, method, path, params=None, body=None, account=False, tries=4):
        for i in range(tries):
            h = {"Authorization": f"Bearer {self._token()}"}
            if account:
                if self.account_seq is None:
                    raise ValueError("account_seq 가 없다 — accounts() 로 먼저 찾거나 TOSS_ACCOUNT_SEQ 를 설정")
                h["X-Tossinvest-Account"] = str(self.account_seq)
            r = self.s.request(method, BASE + path, params=params, json=body, headers=h, timeout=self.timeout)
            if r.status_code == 429:
                wait = float(r.headers.get("Retry-After") or r.headers.get("X-RateLimit-Reset") or 1)
                time.sleep(min(max(wait, 0.5), 5))
                continue
            if r.status_code == 401 and i == 0:                 # 다른 곳에서 재발급해 무효화됐을 수 있다
                self._tok, self._exp = None, 0.0
                continue
            if 500 <= r.status_code < 600 and method == "GET" and i < tries - 1:
                time.sleep(1 + i)
                continue
            try:
                j = r.json()
            except ValueError:
                raise TossError(r.status_code, "non-json", r.text[:200])
            if r.status_code >= 400 or "error" in j:
                e = j.get("error") or {}
                raise TossError(r.status_code, e.get("code"), e.get("message"), e.get("requestId"))
            return j.get("result")
        raise TossError(429, "rate-limit-exceeded", "재시도 한도 초과")

    # ── 조회 ───────────────────────────────────────────────────────
    def accounts(self):
        return self._req("GET", "/api/v1/accounts")

    def buying_power_krw(self):
        return int(float(self._req("GET", "/api/v1/buying-power", {"currency": "KRW"}, account=True)["cashBuyingPower"]))

    def holdings(self):
        return self._req("GET", "/api/v1/holdings", account=True).get("items", [])

    def sellable(self, symbol):
        return int(float(self._req("GET", "/api/v1/sellable-quantity", {"symbol": symbol}, account=True)["sellableQuantity"]))

    def prices(self, symbols):
        out = {}
        for k in range(0, len(symbols), 200):
            for x in self._req("GET", "/api/v1/prices", {"symbols": ",".join(symbols[k:k + 200])}) or []:
                out[x["symbol"]] = float(x["lastPrice"])
        return out

    def price_limits(self, symbol):
        r = self._req("GET", "/api/v1/price-limits", {"symbol": symbol})
        f = lambda v: float(v) if v not in (None, "") else None
        return f(r.get("upperLimitPrice")), f(r.get("lowerLimitPrice"))

    def calendar_kr(self, date=None):
        return self._req("GET", "/api/v1/market-calendar/KR", {"date": date} if date else None)

    def order(self, order_id):
        return self._req("GET", f"/api/v1/orders/{order_id}", account=True)

    def orders(self, status, frm=None, to=None, symbol=None):
        p = {"status": status}
        if frm: p["from"] = frm
        if to: p["to"] = to
        if symbol: p["symbol"] = symbol
        out, cur = [], None
        while True:
            if cur: p["cursor"] = cur
            r = self._req("GET", "/api/v1/orders", p, account=True)
            out += r.get("orders", [])
            if status == "OPEN" or not r.get("hasNext"):
                return out
            cur = r.get("nextCursor")

    # ── 주문 ───────────────────────────────────────────────────────
    def place(self, symbol, side, qty, order_type="MARKET", tif="DAY", price=None, client_order_id=None):
        body = {"symbol": symbol, "side": side, "orderType": order_type, "timeInForce": tif,
                "quantity": str(int(qty))}
        if order_type == "LIMIT":
            body["price"] = str(int(price))
        if client_order_id:
            body["clientOrderId"] = client_order_id[:36]
        return self._req("POST", "/api/v1/orders", body=body, account=True, tries=2)

    def cancel(self, order_id):
        return self._req("POST", f"/api/v1/orders/{order_id}/cancel", body={}, account=True, tries=2)
