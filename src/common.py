# -*- coding: utf-8 -*-
"""공통 설정/유틸: HTTP 세션, 경로, 재시도."""
import os, time, random, threading
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RAW_D = os.path.join(DATA, "raw", "daily")
RAW_H = os.path.join(DATA, "raw", "hourly")
INTERIM = os.path.join(DATA, "interim")
RESULTS = os.path.join(ROOT, "results")
for _p in (RAW_D, RAW_H, INTERIM, RESULTS):
    os.makedirs(_p, exist_ok=True)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36")

_local = threading.local()

def session():
    s = getattr(_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": UA, "Accept-Language": "ko-KR,ko;q=0.9"})
        _local.s = s
    return s

def get(url, params=None, headers=None, tries=4, timeout=25):
    last = None
    for i in range(tries):
        try:
            r = session().get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:
            last = e
        time.sleep(0.6 * (2 ** i) + random.random() * 0.4)
    raise last
