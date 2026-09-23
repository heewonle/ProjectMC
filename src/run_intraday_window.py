# -*- coding: utf-8 -*-
"""관측창·진입시각을 바꾸면 달라지는가.

09:00~10:00 관측 / 10:00 진입에서 복합 신호가 전멸했다. 그런데 이건 창 하나만
본 결과다. 두 가지 반론이 가능하다.

  (A) 창이 너무 길다 — 10시면 이미 움직임이 끝났다.
  (B) 창이 너무 짧다 — 추세는 오후에 자리잡는다.

시간봉으로 진입시각을 10/11/12/13/14시로 밀면서 같은 검정을 반복한다.
관측창은 항상 '진입 직전까지 전부'다. 관측과 진입이 겹치지 않는 것만 지킨다.

부산물로 하나 더 나온다 — 진입이 늦을수록 남은 시간이 짧아 +3% 도달률이
떨어진다. 도달률과 기저선이 시각에 따라 어떻게 갈리는지가 곧
'당일 +3%'라는 목표가 시간 구조상 가능한가에 대한 답이다.
"""
import os, sys, math
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, RAW_H
from engine import TAX, FEE_BUY, FEE_SELL
from run_regime import load_clean, RVOL_WIN, MIN_PRICE, MIN_VALMA
from run_friday import tstat
from run_intraday_signal import SLIP, TARGET, SCALE_TOL


def panel_at(entry_h):
    """진입시각 entry_h. 관측창 = 09:00 ~ entry_h."""
    b = pd.read_parquet(os.path.join(RAW_H, "hourly.parquet"))
    b["dt"] = pd.to_datetime(b["dt"])
    b["date"] = b["dt"].dt.tz_localize(None).dt.normalize()
    b["h"] = b["dt"].dt.hour
    b = b[b["h"].between(9, 14)].sort_values(["code", "date", "dt"])
    b = b[b.groupby(["code", "date"])["close"].transform("size") == 6]

    o = b[b["h"] < entry_h].groupby(["code", "date"], as_index=False).agg(
        o_open=("open", "first"), o_high=("high", "max"), o_low=("low", "min"),
        o_close=("close", "last"), o_vol=("volume", "sum"))
    e = b[b["h"] >= entry_h].groupby(["code", "date"], as_index=False).agg(
        e_open=("open", "first"), e_high=("high", "max"))
    x = o.merge(e, on=["code", "date"], how="inner")

    d = load_clean().sort_values(["code", "date"])
    g = d.groupby("code", sort=False)
    d["val"] = d["close"] * d["volume"]
    d["val_ma"] = g["val"].transform(
        lambda s: s.rolling(RVOL_WIN, min_periods=RVOL_WIN).mean().shift(1))
    d["p_close"] = g["close"].shift(1)
    x = x.merge(d[["code", "date", "open", "close", "p_close", "val_ma"]],
                on=["code", "date"], how="inner")
    x = x[(x["o_open"] / x["open"] - 1).abs() < SCALE_TOL]
    x = x[(x["p_close"] >= MIN_PRICE) & (x["val_ma"] >= MIN_VALMA) &
          x["val_ma"].notna() & (x["e_open"] > 0) & (x["o_open"] > 0)]
    x = x[x["val_ma"] >= x.groupby("date")["val_ma"].transform("median")]

    x["obs"] = x["o_close"] / x["o_open"] - 1              # 관측창 수익률
    x["obs_tot"] = x["o_close"] / x["p_close"] - 1
    x["obs_val"] = x["o_close"] * x["o_vol"]
    x["obs_share"] = x["obs_val"] / x["val_ma"]
    x = x.sort_values(["code", "date"])
    x["obs_rvol"] = x["obs_val"] / x.groupby("code", sort=False)["obs_val"].transform(
        lambda s: s.rolling(20, min_periods=10).mean().shift(1))
    rng = (x["o_high"] - x["o_low"]).replace(0, np.nan)
    x["obs_pos"] = (x["o_close"] - x["o_low"]) / rng
    x["obs_rng"] = rng / x["o_open"]

    x["fwd"] = x["close"] / x["e_open"] - 1
    x["up"] = x["e_high"] / x["e_open"] - 1
    x["tax"] = x["date"].dt.year.map(TAX).fillna(0.0020)
    return x[x["fwd"].abs() < 0.45].copy()


COLS = ["obs", "obs_tot", "obs_rvol", "obs_share", "obs_pos", "obs_rng"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pd.set_option("display.width", 210, "display.unicode.east_asian_width", True)
    print("=" * 104)
    print("■ 관측창·진입시각 민감도 — '타이밍이 문제였나'")
    print("=" * 104)

    rows, grid = [], []
    for h in (10, 11, 12, 13, 14):
        x = panel_at(h)
        cost = 2 * SLIP + FEE_BUY + FEE_SELL + x["tax"].values
        hit = x["up"].values >= TARGET
        net = pd.Series(np.where(hit, TARGET, x["fwd"].values) - cost, index=x.index)
        s = net.groupby(x["date"]).mean()
        f = x["fwd"].groupby(x["date"]).mean()
        rows.append(dict(진입=f"{h}:00", 관측창=f"09:00~{h}:00", 건수=len(x),
                         기저선=f.mean(), 도달률=hit.mean(),
                         무선별순수익=s.mean(), t값=tstat(s)))
        # 이 시각에서 각 신호 상위10% 의 성과
        for c in COLS:
            v = x[[c, "fwd", "up", "date", "tax"]].dropna()
            if len(v) < 20_000:
                continue
            q = v.groupby("date")[c].rank(pct=True)
            for lo, lab in ((0.9, "상위10%"), (None, "하위10%")):
                gsel = v[q >= 0.9] if lo else v[q <= 0.1]
                if len(gsel) < 5_000:
                    continue
                ct = 2 * SLIP + FEE_BUY + FEE_SELL + gsel["tax"].values
                hh = gsel["up"].values >= TARGET
                nn = pd.Series(np.where(hh, TARGET, gsel["fwd"].values) - ct,
                               index=gsel.index).groupby(gsel["date"]).mean()
                grid.append(dict(진입=f"{h}:00", 신호=c, 분위=lab,
                                 회당=nn.mean(), t값=tstat(nn), 도달률=hh.mean()))

    t = pd.DataFrame(rows)
    v = t.copy()
    v["건수"] = t["건수"].map(lambda z: f"{z:,}")
    for c in ("기저선", "무선별순수익"):
        v[c] = t[c].map(lambda z: f"{z*100:+.4f}%")
    v["도달률"] = t["도달률"].map(lambda z: f"{z*100:.1f}%")
    v["t값"] = t["t값"].map(lambda z: f"{z:+.2f}")
    print("\n[1] 진입시각별 기저선 — 선별 없이 그냥 사서 종가에 팔면")
    print(v.to_string(index=False))

    g = pd.DataFrame(grid)
    g = g.sort_values("회당", ascending=False)
    print(f"\n[2] 시각 × 신호 × 분위 = {len(g)}종 전수. 상위 12종만.")
    vg = g.head(12).copy()
    vg["회당"] = g.head(12)["회당"].map(lambda z: f"{z*100:+.4f}%")
    vg["t값"] = g.head(12)["t값"].map(lambda z: f"{z:+.2f}")
    vg["도달률"] = g.head(12)["도달률"].map(lambda z: f"{z*100:.1f}%")
    print(vg.to_string(index=False))
    thr = math.sqrt(2 * math.log(max(len(g), 2)))
    n_pos = int((g["회당"] > 0).sum())
    print(f"\n  양수 {n_pos}/{len(g)}종.  다중검정 문턱 t >= {thr:.2f}  "
          f"-> 넘는 것 {int((g['t값'] >= thr).sum())}종")
    print(f"  최고값 {g.iloc[0]['회당']*100:+.4f}% (t={g.iloc[0]['t값']:+.2f}) — "
          f"{len(g)}종을 뒤져서 고른 값이다.")

    t.to_csv(os.path.join(RESULTS, "intraday_window_base.csv"),
             index=False, encoding="utf-8-sig")
    g.to_csv(os.path.join(RESULTS, "intraday_window_signals.csv"),
             index=False, encoding="utf-8-sig")
    print("\n  저장: results/intraday_window_*.csv")


if __name__ == "__main__":
    main()
