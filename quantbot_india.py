#!/usr/bin/env python3
"""
QuantBot v6 - Binance USDT-M Futures: scan -> backtest -> rank -> PAPER trade
ONE bot, TWO independent lanes (own scan, own results, own paper account, own files):
  LIGHT    : relaxed rules  -> many simple trades (like v1)
  ADVANCED : strict rules   -> walk-forward + confluence + combo indicators + ML filter -> accuracy first
Run:  pip install flask requests   (and numpy)  ->  python quantbot.py  -> http://localhost:5000
No API key needed (public market data + simulated paper account).
"""
import os, time, json, threading, glob, math
import numpy as np
import requests
from flask import Flask, jsonify, request

DATA = "https://fapi.binance.com"
CACHE = "cache"
os.makedirs(CACHE, exist_ok=True)
TF_MS = {k: v * 60000 for k, v in {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240, "1d": 1440}.items()}
FEE = 0.0008  # round-trip fee + slippage estimate
H = 48  # max bars to hold (time-exit, same in backtest and paper bot)
S = requests.Session()
_last, _gl = [0.0], threading.Lock()


# ================================================================== data
def get(path, params=None, base=DATA, gap=0.3):
    for i in range(4):
        with _gl:  # global throttle shared by both lanes (klines weight 10 -> stay under Binance limits)
            w = gap - (time.time() - _last[0])
            if w > 0:
                time.sleep(w)
            _last[0] = time.time()
        try:
            r = S.get(base + path, params=params, timeout=20)
        except Exception:
            time.sleep(2)
            continue
        if r.status_code == 200:
            if int(r.headers.get("x-mbx-used-weight-1m", 0)) > 1800:
                time.sleep(20)
            return r.json()
        if r.status_code in (418, 429):
            time.sleep(10 * (i + 1))
        else:
            time.sleep(1)
    return None


STABLES = {"USDCUSDT", "BUSDUSDT", "TUSDUSDT", "FDUSDUSDT", "USDPUSDT", "EURUSDT"}


def top_symbols(n, min_vol=1e6):  # n <= 0 -> ALL liquid USDT perpetuals, best volume first
    d = get("/fapi/v1/ticker/24hr")
    if not d:
        return []
    d = [x for x in d if x["symbol"].endswith("USDT") and "_" not in x["symbol"]
         and x["symbol"] not in STABLES and float(x["quoteVolume"]) >= min_vol]
    d.sort(key=lambda x: -float(x["quoteVolume"]))
    return [x["symbol"] for x in (d if n <= 0 else d[:n])]


def klines(sym, tf, days, max_age=6 * 3600):
    f = f"{CACHE}/{sym}_{tf}_{days}.npy"
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < max_age:
        try:
            return np.load(f)
        except Exception:
            pass
    end = int(time.time() * 1000)
    cur = end - days * 86400000
    rows = []
    while cur < end:
        d = get("/fapi/v1/klines", {"symbol": sym, "interval": tf, "startTime": cur, "limit": 1500})
        if not d:
            break
        rows += d
        cur = d[-1][0] + 1
        if len(d) < 1500:
            break
    if len(rows) < 50:
        return None
    a = np.array([r[:6] for r in rows], dtype=float)
    tmp = f[:-4] + ".tmp.npy"
    np.save(tmp, a)
    os.replace(tmp, f)
    return a


def oi_hist(sym, tf):
    if tf not in ("5m", "15m", "30m", "1h", "2h", "4h", "1d"):
        return None
    end, rows = int(time.time() * 1000), []
    for _ in range(8):
        d = get("/futures/data/openInterestHist", {"symbol": sym, "period": tf, "limit": 500, "endTime": end}, gap=0.4)
        if not d:
            break
        rows = d + rows
        end = int(d[0]["timestamp"]) - 1
        if len(d) < 500:
            break
    if len(rows) < 30:
        return None
    return np.array([[float(r["timestamp"]), float(r["sumOpenInterestValue"])] for r in rows])


def align_oi(t, oi, tf):
    out = np.full(len(t), np.nan)
    if oi is None:
        return out
    j = np.searchsorted(oi[:, 0], t, side="right") - 1
    ok = (j >= 0) & (t - oi[np.clip(j, 0, None), 0] < 2 * TF_MS[tf])
    out[ok] = oi[j[ok], 1]
    return out


# ================================================================== indicators
def ema(x, n):
    a = 2.0 / (n + 1)
    o = np.empty_like(x)
    o[0] = x[0]
    for i in range(1, len(x)):
        o[i] = a * x[i] + (1 - a) * o[i - 1]
    return o


def sma(x, n):
    o = np.full(len(x), np.nan)
    if len(x) < n:
        return o
    cs = np.cumsum(np.insert(x, 0, 0.0))
    o[n - 1:] = (cs[n:] - cs[:-n]) / n
    return o


def rstd(x, n):
    return np.sqrt(np.maximum(sma(x * x, n) - sma(x, n) ** 2, 0))


def rmax(x, n):
    o = np.full(len(x), np.nan)
    o[n - 1:] = np.lib.stride_tricks.sliding_window_view(x, n).max(1)
    return o


def rmin(x, n):
    o = np.full(len(x), np.nan)
    o[n - 1:] = np.lib.stride_tricks.sliding_window_view(x, n).min(1)
    return o


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    g, l = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    return 100 - 100 / (1 + ema(g, 2 * n - 1) / np.maximum(ema(l, 2 * n - 1), 1e-12))


def xup(a, b):
    o = np.zeros(len(a), bool)
    o[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    return o


def xdn(a, b):
    return xup(b, a)


def mm(x, key, fn):  # per-symbol memo so heavy indicators are computed once
    if key not in x._m:
        x._m[key] = fn()
    return x._m[key]


class Ctx:
    def __init__(s, t, o, h, l, c, v, oi=None, htf=None, btc=None):
        s.t, s.o, s.h, s.l, s.c, s.v, s.oi = t, o, h, l, c, v, oi
        pc = np.roll(c, 1)
        pc[0] = c[0]
        tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
        s.atr = sma(tr, 14)
        s.tr, s._m = tr, {}
        s.htf = htf if htf is not None else np.zeros(len(c))
        s.btc = btc if btc is not None else np.zeros(len(c))
        s.hh, s.hb = htf is not None, btc is not None
        s.vr = v / np.nan_to_num(sma(v, 20), nan=1e18)
        s._e, s._f = {}, None

    def ema(s, n):
        if n not in s._e:
            s._e[n] = ema(s.c, n)
        return s._e[n]

    def atrn(s, n):
        return mm(s, ("atr", n), lambda: sma(s.tr, n))

    def filt(s, sig, trend):
        if trend:
            e = s.ema(200)
            sig[(sig > 0) & (s.c < e)] = 0
            sig[(sig < 0) & (s.c > e)] = 0
        return sig

    def cf(s, sig, lvl):
        """confluence: 1 = higher-TF trend agrees, 2 = + volume above average + BTC not opposing"""
        sig = sig.copy()
        if lvl >= 1 and s.hh:
            sig[sig * s.htf <= 0] = 0
        if lvl >= 2:
            sig[s.vr < 1.0] = 0
            if s.hb:
                sig[sig * s.btc < 0] = 0
        return sig

    def feats(s):
        if s._f is None:
            c = s.c
            a = np.nan_to_num(s.atr, nan=1.0)
            a = np.where(a <= 0, 1.0, a)
            r14 = rsi(c, 14) / 100 - 0.5
            d50 = np.clip((c - s.ema(50)) / a, -6, 6)
            sl = np.clip((s.ema(20) - s.ema(50)) / a, -6, 6)
            r3 = np.zeros(len(c))
            r3[3:] = np.clip((c[3:] - c[:-3]) / a[3:], -6, 6)
            bb = np.clip(np.nan_to_num((c - sma(c, 20)) / np.maximum(2 * rstd(c, 20), 1e-12)), -3, 3)
            vol = np.clip(a / c * 100, 0, 10)
            vr = np.clip(np.log(np.maximum(s.vr, 1e-3)), -3, 3)
            hr = (s.t / 3600000.0) % 24 / 24 * 2 * np.pi
            s._f = dict(signed=np.c_[r14, d50, sl, r3, bb, s.htf, s.btc], plain=np.c_[vol, vr, np.sin(hr), np.cos(hr)])
        return s._f

    def X(s, ix, sd):  # meta-model features for signal bars ix with side sd (+1/-1)
        f = s.feats()
        sd = np.asarray(sd, dtype=float)
        return np.nan_to_num(np.c_[f["signed"][ix] * sd[:, None], f["plain"][ix], sd])

    def states(s):  # 13 indicator "opinions": +1 bullish / -1 bearish / 0 neutral
        return mm(s, ("states",), lambda: _states(s))


# ---- shared indicator arrays (memoised)
def sup_dir(x, per, m):
    def f():
        atr = x.atrn(per)
        n = len(x.c)
        i0 = int(np.argmax(np.isfinite(atr)))
        hl2 = (x.h + x.l) / 2
        ub, lb = hl2 + m * atr, hl2 - m * atr
        fu, fl = ub.copy(), lb.copy()
        d, dirn = np.zeros(n), 1
        for i in range(i0 + 1, n):
            fu[i] = ub[i] if (ub[i] < fu[i - 1] or x.c[i - 1] > fu[i - 1]) else fu[i - 1]
            fl[i] = lb[i] if (lb[i] > fl[i - 1] or x.c[i - 1] < fl[i - 1]) else fl[i - 1]
            if dirn == 1 and x.c[i] < fl[i]:
                dirn = -1
            elif dirn == -1 and x.c[i] > fu[i]:
                dirn = 1
            d[i] = dirn
        return d, i0
    return mm(x, ("st", per, m), f)


def adx_arrays(x, n):
    def f():
        up, dn = np.diff(x.h, prepend=x.h[0]), -np.diff(x.l, prepend=x.l[0])
        pdm, mdm = np.where((up > dn) & (up > 0), up, 0.0), np.where((dn > up) & (dn > 0), dn, 0.0)
        a = ema(x.tr, 2 * n - 1) + 1e-12
        pdi, mdi = 100 * ema(pdm, 2 * n - 1) / a, 100 * ema(mdm, 2 * n - 1) / a
        return pdi, mdi, ema(100 * abs(pdi - mdi) / (pdi + mdi + 1e-12), 2 * n - 1)
    return mm(x, ("adx", n), f)


def stoch_arrays(x, n):
    def f():
        r = rsi(x.c, n)
        lo, hi = rmin(r, n), rmax(r, n)
        k = np.nan_to_num((r - lo) / np.maximum(hi - lo, 1e-9), nan=0.5)
        k = np.nan_to_num(sma(k, 3), nan=0.5)
        return k, np.nan_to_num(sma(k, 3), nan=0.5)
    return mm(x, ("stoch", n), f)


def cci_arr(x, n):
    def f():
        tp = (x.h + x.l + x.c) / 3
        return np.nan_to_num((tp - sma(tp, n)) / np.maximum(0.012 * rstd(tp, n), 1e-12))
    return mm(x, ("cci", n), f)


def mfi_arr(x, n):
    def f():
        tp = (x.h + x.l + x.c) / 3
        mf, d = tp * x.v, np.diff(tp, prepend=tp[0])
        pos, neg = sma(np.where(d > 0, mf, 0.0), n), sma(np.where(d < 0, mf, 0.0), n)
        return np.nan_to_num(100 - 100 / (1 + pos / np.maximum(neg, 1e-12)), nan=50.0)
    return mm(x, ("mfi", n), f)


def vwap_arr(x, n):
    def f():
        tp = (x.h + x.l + x.c) / 3
        return np.where(np.isfinite(sma(x.v, n)) & (sma(x.v, n) > 0), sma(tp * x.v, n) / np.maximum(sma(x.v, n), 1e-12), x.c)
    return mm(x, ("vwap", n), f)


def obv_arr(x):
    return mm(x, ("obv",), lambda: np.cumsum(np.sign(np.diff(x.c, prepend=x.c[0])) * x.v))


def ichi_arrays(x):  # cloud is shifted 26 bars FORWARD in time -> at bar i we only use data up to i-26 (no lookahead)
    def f():
        ten = (rmax(x.h, 9) + rmin(x.l, 9)) / 2
        kij = (rmax(x.h, 26) + rmin(x.l, 26)) / 2
        sa, sb = (ten + kij) / 2, (rmax(x.h, 52) + rmin(x.l, 52)) / 2
        n = len(x.c)
        sa_s, sb_s = np.full(n, np.nan), np.full(n, np.nan)
        sa_s[26:], sb_s[26:] = sa[:-26], sb[:-26]
        top, bot = np.fmax(sa_s, sb_s), np.fmin(sa_s, sb_s)
        st = np.where(x.c > top, 1.0, np.where(x.c < bot, -1.0, 0.0))
        return ten, kij, st
    return mm(x, ("ichi",), f)


def _states(x):
    c = x.c
    st = {}
    st["ema"] = np.sign(x.ema(9) - x.ema(21))
    st["trend"] = np.sign(c - x.ema(200))
    m = x.ema(12) - x.ema(26)
    st["macd"] = np.sign(m - ema(m, 9))
    r = rsi(c, 14)
    st["rsi"] = np.where(r > 55, 1.0, np.where(r < 45, -1.0, 0.0))
    st["st"] = sup_dir(x, 10, 3.0)[0]
    pdi, mdi, adx = adx_arrays(x, 14)
    st["adx"] = np.where((adx > 20) & (pdi > mdi), 1.0, np.where((adx > 20) & (mdi > pdi), -1.0, 0.0))
    k, d = stoch_arrays(x, 14)
    st["stoch"] = np.sign(k - d)
    cc = cci_arr(x, 20)
    st["cci"] = np.where(cc > 50, 1.0, np.where(cc < -50, -1.0, 0.0))
    mf = mfi_arr(x, 14)
    st["mfi"] = np.where(mf > 55, 1.0, np.where(mf < 45, -1.0, 0.0))
    st["vwap"] = np.sign(c - vwap_arr(x, 48))
    pb = np.nan_to_num((c - sma(c, 20)) / np.maximum(4 * rstd(c, 20), 1e-12) + 0.5, nan=0.5)
    st["bb"] = np.where(pb > 0.6, 1.0, np.where(pb < 0.4, -1.0, 0.0))
    ob = obv_arr(x)
    st["obv"] = np.sign(np.nan_to_num(ob - sma(ob, 20)))
    st["ichi"] = ichi_arrays(x)[2]
    return {k_: np.nan_to_num(v_) for k_, v_ in st.items()}


# ---- higher-timeframe helpers
HTF = {"5m": "1h", "15m": "1h", "30m": "4h", "1h": "4h", "2h": "1d", "4h": "1d", "1d": None}


def htf_trend_arr(a):  # a = CLOSED htf candles -> (open_times, trend -1/0/+1)
    c = a[:, 4]
    e = ema(c, 50)
    tr = np.zeros(len(c))
    tr[(c > e) & (e > np.roll(e, 3))] = 1
    tr[(c < e) & (e < np.roll(e, 3))] = -1
    tr[:55] = 0
    return a[:, 0], tr


def align_htf(t, tf, hk, htf):  # only HTF candles already closed at the LTF bar close (no lookahead)
    out = np.zeros(len(t))
    if hk is None:
        return out
    ht, tr = hk
    j = np.searchsorted(ht + TF_MS[htf], t + TF_MS[tf], side="right") - 1
    ok = j >= 0
    out[ok] = tr[j[ok]]
    return out


# ================================================================== strategies (signal at bar close: +1 long, -1 short)
def s_ema(x, p):
    sg = np.zeros(len(x.c))
    f, sl = x.ema(p["f"]), x.ema(p["s"])
    sg[xup(f, sl)] = 1
    sg[xdn(f, sl)] = -1
    return x.filt(sg, p["tr"])


def s_rsi(x, p):
    r = rsi(x.c, p["n"])
    sg = np.zeros(len(r))
    sg[xup(r, np.full(len(r), float(p["lo"])))] = 1
    sg[xdn(r, np.full(len(r), float(100 - p["lo"])))] = -1
    return x.filt(sg, p["tr"])


def s_macd(x, p):
    m = x.ema(p["f"]) - x.ema(p["s"])
    sig = ema(m, p["g"])
    sg = np.zeros(len(m))
    sg[xup(m, sig)] = 1
    sg[xdn(m, sig)] = -1
    return x.filt(sg, p["tr"])


def s_boll(x, p):
    m, sd = sma(x.c, p["n"]), rstd(x.c, p["n"])
    sg = np.zeros(len(m))
    sg[xup(x.c, m - p["k"] * sd)] = 1
    sg[xdn(x.c, m + p["k"] * sd)] = -1
    return x.filt(sg, p["tr"])


def s_donch(x, p):
    n = p["n"]
    hh, ll = rmax(x.h, n), rmin(x.l, n)
    sg = np.zeros(len(x.c))
    with np.errstate(invalid="ignore"):
        sg[1:][x.c[1:] > hh[:-1]] = 1
        sg[1:][x.c[1:] < ll[:-1]] = -1
    return x.filt(np.nan_to_num(sg), p["tr"])


def s_vol(x, p):
    vm = sma(x.v, p["n"])
    spike = x.v > p["m"] * np.nan_to_num(vm, nan=1e18)
    big = abs(x.c - x.o) > 0.8 * np.nan_to_num(x.atr, nan=1e18)
    sg = np.zeros(len(x.c))
    sg[spike & big & (x.c > x.o)] = 1
    sg[spike & big & (x.c < x.o)] = -1
    return x.filt(sg, p["tr"])


def s_supertrend(x, p):
    d, i0 = sup_dir(x, p["p"], p["m"])
    sg = np.zeros(len(x.c))
    flip = np.zeros(len(x.c), bool)
    flip[1:] = d[1:] != d[:-1]
    flip[: i0 + 2] = False
    sg[flip & (d > 0)] = 1
    sg[flip & (d < 0)] = -1
    return x.filt(sg, p["tr"])


def s_adx(x, p):
    pdi, mdi, adx = adx_arrays(x, p["n"])
    sg, ok = np.zeros(len(x.c)), adx > p["thr"]
    sg[xup(pdi, mdi) & ok] = 1
    sg[xdn(pdi, mdi) & ok] = -1
    return x.filt(sg, p["tr"])


def s_stoch(x, p):
    k, d = stoch_arrays(x, p["n"])
    sg = np.zeros(len(x.c))
    sg[xup(k, d) & (k < p["lo"] + 0.1)] = 1
    sg[xdn(k, d) & (k > 0.9 - p["lo"])] = -1
    return x.filt(sg, p["tr"])


def s_squeeze(x, p):  # Bollinger inside Keltner = squeeze; trade the release in momentum direction
    n = p["n"]
    m = mm(x, ("sma", n), lambda: sma(x.c, n))
    sd, a = mm(x, ("sd", n), lambda: rstd(x.c, n)), x.atrn(n)
    with np.errstate(invalid="ignore"):
        sq = (2 * sd < p["k"] * a)
    rel = np.zeros(len(x.c), bool)
    rel[1:] = sq[:-1] & ~sq[1:]
    sg = np.zeros(len(x.c))
    with np.errstate(invalid="ignore"):
        sg[rel & (x.c > m)] = 1
        sg[rel & (x.c < m)] = -1
    return x.filt(sg, p["tr"])


def s_cci(x, p):
    cci = cci_arr(x, p["n"])
    sg = np.zeros(len(x.c))
    sg[xup(cci, np.full(len(cci), -float(p["lv"])))] = 1
    sg[xdn(cci, np.full(len(cci), float(p["lv"])))] = -1
    return x.filt(sg, p["tr"])


def s_mfi(x, p):
    m = mfi_arr(x, p["n"])
    sg = np.zeros(len(x.c))
    sg[xup(m, np.full(len(m), float(p["lo"])))] = 1
    sg[xdn(m, np.full(len(m), 100.0 - p["lo"]))] = -1
    return x.filt(sg, p["tr"])


def s_ichi(x, p):  # Tenkan/Kijun cross confirmed by price vs cloud
    ten, kij, st = ichi_arrays(x)
    sg = np.zeros(len(x.c))
    sg[xup(ten, kij) & (st > 0)] = 1
    sg[xdn(ten, kij) & (st < 0)] = -1
    return x.filt(sg, p["tr"])


def s_vwap(x, p):  # stretched away from rolling VWAP -> snap-back
    dev = (x.c - vwap_arr(x, p["n"])) / np.maximum(np.nan_to_num(x.atr, nan=1e18), 1e-12)
    sg = np.zeros(len(x.c))
    sg[xup(dev, np.full(len(dev), -p["k"]))] = 1
    sg[xdn(dev, np.full(len(dev), p["k"]))] = -1
    return x.filt(sg, p["tr"])


def s_pullback(x, p):  # strong trend + short dip in RSI that turns back -> join the trend
    e20, e50, e200 = x.ema(20), x.ema(50), x.ema(200)
    std = sup_dir(x, 10, 3.0)[0]
    up, dn = (e20 > e50) & (e50 > e200) & (std > 0), (e20 < e50) & (e50 < e200) & (std < 0)
    if p["g"]:
        adx = adx_arrays(x, 14)[2]
        up, dn = up & (adx > 20), dn & (adx > 20)
    r = rsi(x.c, 14)
    sg = np.zeros(len(x.c))
    sg[xup(r, np.full(len(r), float(p["lv"]))) & up] = 1
    sg[xdn(r, np.full(len(r), float(100 - p["lv"]))) & dn] = -1
    return sg


def _oi_delta(x, n):
    pc = np.full(len(x.c), np.nan)
    oc = np.full(len(x.c), np.nan)
    pc[n:] = x.c[n:] / x.c[:-n] - 1
    if x.oi is not None:
        oc[n:] = x.oi[n:] / x.oi[:-n] - 1
    return pc * 100, oc * 100


def s_oi_follow(x, p):  # price & OI rising together = trend with fresh money
    pc, oc = _oi_delta(x, p["n"])
    sg = np.zeros(len(pc))
    with np.errstate(invalid="ignore"):
        sg[(pc > p["pt"]) & (oc > p["ot"])] = 1
        sg[(pc < -p["pt"]) & (oc > p["ot"])] = -1
    return sg


def s_oi_flush(x, p):  # big move with OI collapse = liquidation flush -> fade it
    pc, oc = _oi_delta(x, p["n"])
    sg = np.zeros(len(pc))
    with np.errstate(invalid="ignore"):
        sg[(pc < -p["pt"]) & (oc < -p["ot"])] = 1
        sg[(pc > p["pt"]) & (oc < -p["ot"])] = -1
    return sg


# ---- COMBINATION strategies: one indicator fires (trigger), the rest of a "committee" must agree (vote)
SETS = {
    "trend": ["st", "adx", "macd", "trend", "ema", "ichi"],
    "momentum": ["macd", "rsi", "stoch", "mfi", "cci", "obv"],
    "all": ["ema", "trend", "macd", "rsi", "st", "adx", "stoch", "cci", "mfi", "vwap", "bb", "obv", "ichi"],
}


def _trigger(x, t):
    sg = np.zeros(len(x.c))
    if t == "ema":
        sg[xup(x.ema(9), x.ema(21))] = 1
        sg[xdn(x.ema(9), x.ema(21))] = -1
    elif t == "macd":
        m = x.ema(12) - x.ema(26)
        sg[xup(m, ema(m, 9))] = 1
        sg[xdn(m, ema(m, 9))] = -1
    elif t == "st":
        d, i0 = sup_dir(x, 10, 3.0)
        flip = np.zeros(len(x.c), bool)
        flip[1:] = d[1:] != d[:-1]
        flip[: i0 + 2] = False
        sg[flip & (d > 0)] = 1
        sg[flip & (d < 0)] = -1
    elif t == "donch":
        hh, ll = rmax(x.h, 20), rmin(x.l, 20)
        with np.errstate(invalid="ignore"):
            sg[1:][x.c[1:] > hh[:-1]] = 1
            sg[1:][x.c[1:] < ll[:-1]] = -1
    elif t == "squeeze":
        m, sd, a = sma(x.c, 20), rstd(x.c, 20), x.atrn(20)
        with np.errstate(invalid="ignore"):
            sq = 2 * sd < 1.5 * a
            rel = np.zeros(len(x.c), bool)
            rel[1:] = sq[:-1] & ~sq[1:]
            sg[rel & (x.c > m)] = 1
            sg[rel & (x.c < m)] = -1
    elif t == "rsi50":
        r = rsi(x.c, 14)
        sg[xup(r, np.full(len(r), 50.0))] = 1
        sg[xdn(r, np.full(len(r), 50.0))] = -1
    return np.nan_to_num(sg)


def s_combo(x, p):
    ev = mm(x, ("trig", p["t"]), lambda: _trigger(x, p["t"]))
    st = x.states()
    score = sum(st[k] for k in SETS[p["set"]])
    sg = np.zeros(len(x.c))
    sg[(ev > 0) & (score >= p["need"])] = 1
    sg[(ev < 0) & (score <= -p["need"])] = -1
    return sg


def G(**kw):
    import itertools
    ks = list(kw)
    return [dict(zip(ks, v)) for v in itertools.product(*kw.values())]


BASE = {
    "EMA Cross": (s_ema, G(f=[9, 12, 20], s=[21, 50], tr=[0, 1])),
    "RSI Reversal": (s_rsi, G(n=[7, 14], lo=[20, 25, 30], tr=[0, 1])),
    "MACD Cross": (s_macd, [dict(f=12, s=26, g=9, tr=t) for t in (0, 1)] + [dict(f=8, s=21, g=5, tr=t) for t in (0, 1)]),
    "Bollinger Reversion": (s_boll, G(n=[20, 30], k=[2.0, 2.5], tr=[0, 1])),
    "Donchian Breakout": (s_donch, G(n=[20, 40, 55], tr=[0, 1])),
    "Volume Spike": (s_vol, G(n=[20], m=[2.0, 3.0, 4.0], tr=[0, 1])),
    "Supertrend": (s_supertrend, G(p=[10, 14], m=[2.0, 3.0], tr=[0, 1])),
    "ADX/DI Trend": (s_adx, G(n=[14], thr=[20, 25], tr=[0, 1])),
    "StochRSI": (s_stoch, G(n=[14], lo=[0.15, 0.2], tr=[0, 1])),
    "Squeeze Breakout": (s_squeeze, G(n=[20], k=[1.5, 2.0], tr=[0, 1])),
    "CCI Reversal": (s_cci, G(n=[20], lv=[100, 150], tr=[0, 1])),
    "MFI Reversal": (s_mfi, G(n=[14], lo=[20, 25], tr=[0, 1])),
    "Ichimoku": (s_ichi, G(tr=[0, 1])),
    "VWAP Reversion": (s_vwap, G(n=[48], k=[2.0, 3.0], tr=[0, 1])),
    "Trend Pullback": (s_pullback, G(lv=[40, 45], g=[0, 1])),
    "OI Trend (30d)": (s_oi_follow, G(n=[4, 8], pt=[0.5, 1.0], ot=[1.0, 2.0])),
    "OI Flush (30d)": (s_oi_flush, G(n=[4, 8], pt=[1.0, 2.0], ot=[1.0, 2.0])),
}
_full = [dict(t=t, set=st, need=nd) for t in ("ema", "macd", "st", "donch", "squeeze", "rsi50")
         for st, nds in (("trend", (3, 4)), ("momentum", (3, 4)), ("all", (4, 6))) for nd in nds]
_lite = [dict(t=t, set=st, need=nd) for t in ("ema", "macd", "st") for st, nd in (("trend", 3), ("momentum", 3), ("all", 5))]
STRATS_FULL = dict(BASE, **{"Combo Vote": (s_combo, _full)})
STRATS_LITE = dict(BASE, **{"Combo Vote": (s_combo, _lite)})
EXITS = [(sl, rr) for sl in (1.0, 1.5, 2.0) for rr in (1.0, 1.5, 2.0)]
EXITS_FAST = [(1.5, 1.0), (1.5, 1.5), (2.0, 1.5)]


# ================================================================== backtest engine
def cooldown(idx, gap):
    out, last = [], -10 ** 9
    for i in idx:
        if i - last >= gap:
            out.append(i)
            last = i
    return np.array(out, dtype=int)


def simulate(x, idx, sg, sl_m, rr):
    ok = (idx + H + 1 < len(x.c)) & np.isfinite(x.atr[idx]) & (x.atr[idx] > 0)
    idx = idx[ok]
    if len(idx) == 0:
        return idx, np.array([])
    sd = sg[idx]
    entry = x.o[idx + 1]
    risk = sl_m * x.atr[idx]
    sl = entry - sd * risk
    tp = entry + sd * risk * rr
    W = np.arange(1, H + 1)
    hi, lo = x.h[idx[:, None] + W], x.l[idx[:, None] + W]
    long = (sd > 0)[:, None]
    slh = np.where(long, lo <= sl[:, None], hi >= sl[:, None])
    tph = np.where(long, hi >= tp[:, None], lo <= tp[:, None])
    big = H + 1
    fs = np.where(slh.any(1), slh.argmax(1), big)
    ft = np.where(tph.any(1), tph.argmax(1), big)
    r_to = (x.c[idx + H] - entry) * sd / risk
    r = np.where(ft < fs, rr, np.where(fs < big, -1.0, r_to))  # tie -> SL first (conservative)
    r = r - FEE * entry / risk
    return idx, r


def wilson(w, n):
    if n == 0:
        return 0.0
    z, p = 1.96, w / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n) * 100


def pf_dd(r):  # profit factor, max drawdown (in R)
    if len(r) == 0:
        return 0.0, 0.0
    r = np.asarray(r, dtype=float)
    gl = -r[r <= 0].sum()
    pf = r[r > 0].sum() / gl if gl > 0 else 9.9
    cs = np.cumsum(r)
    peak = np.maximum.accumulate(np.r_[0.0, cs])[1:]
    return float(min(pf, 9.9)), float((peak - cs).max())


def curve(r, n=40):
    cs = np.cumsum(np.asarray(r, dtype=float))
    if len(cs) > n:
        cs = cs[np.linspace(0, len(cs) - 1, n).astype(int)]
    return [round(float(v), 2) for v in cs]


def _sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_lr(X, y, l2=3.0, it=300, lr=0.2):  # tiny logistic regression (meta-labeling)
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-4)
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(it):
        e = _sig(Z @ w + b) - y
        w -= lr * (Z.T @ e / len(y) + l2 * w / len(y))
        b -= lr * e.mean()
    return dict(w=[round(float(v), 4) for v in w], b=round(float(b), 4),
                mu=[round(float(v), 4) for v in mu], sd=[round(float(v), 4) for v in sd])


def predict(m, X):
    return _sig(((X - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["w"]) + m["b"])


def try_meta(x, ix, r, sd, n):
    cut = int(n * 0.66)
    tr_m, te_m = ix < cut - H, ix >= cut
    if tr_m.sum() < 40 or te_m.sum() < 8:
        return None
    X = x.X(ix, sd)
    y = (r > 0).astype(float)
    m = fit_lr(X[tr_m], y[tr_m])
    thr = float(np.clip(y[tr_m].mean() + 0.05, 0.5, 0.75))
    acc = predict(m, X[te_m]) >= thr
    r2 = r[te_m]
    if acc.sum() < 5:
        return None
    wr_b, wr_m, e_m = (r2 > 0).mean() * 100, (r2[acc] > 0).mean() * 100, float(r2[acc].mean())
    if wr_m <= wr_b + 2 or e_m <= 0:
        return None
    full = ix < n - H
    mm_ = fit_lr(X[full], y[full])
    mm_["thr"] = round(thr, 3)
    return mm_, round(float(wr_m), 1), int(acc.sum()), round(e_m, 3)


def best_combo(combos, cut, need):
    best = None
    for ci, (rec, ix, r, sd) in enumerate(combos):
        rt = r[ix < cut]
        if len(rt) < need:
            continue
        e = float(rt.mean())
        if e <= 0:
            continue
        sc = wilson(int((rt > 0).sum()), len(rt)) + 5 * e
        if best is None or sc > best[0]:
            best = (sc, ci)
    return best


def get_htf(sym, tf, days):
    h = HTF.get(tf)
    if not h:
        return None
    a = klines(sym, h, days)
    if a is None or len(a) < 120:
        return None
    return htf_trend_arr(a[:-1])


def entry(sym, tf, rec, x, ro, rin, folds):
    pf, dd = pf_dd(ro)
    nw, ex, wr = len(ro), float(ro.mean()), float((ro > 0).mean() * 100)
    lb = wilson(int((ro > 0).sum()), nw)
    e = dict(symbol=sym, tf=tf, strat=rec["strat"], params=rec["params"], cf=rec["cf"], sl=rec["sl"], rr=rec["rr"],
             btc=bool(x.hb), n=nw, wr=round(wr, 1), wr_low=round(lb, 1),
             wr_in=round(float((rin > 0).mean() * 100), 1) if len(rin) else 0.0, exp=round(ex, 3), pf=round(pf, 2),
             dd=round(dd, 1), folds=folds, curve=curve(ro), meta=None, wr_meta=None, n_meta=0)
    e["score"] = lb + 3 * min(pf, 3) + 5 * ex - 0.3 * dd
    return e


def add_meta(e, x, ix, r, sd, n, use):
    if use:
        mt = try_meta(x, ix, r, sd, n)
        if mt:
            e["meta"], e["wr_meta"], e["n_meta"] = mt[0], mt[1], mt[2]
            e["score"] += 3
    e["score"] = round(e["score"], 2)


def analyze(strats, sym, tf, days, min_tr, use_oi, fast, mode, min_wr, use_meta):
    a = klines(sym, tf, days)
    if a is None or len(a) < (600 if mode == "strict" else 400):
        return []
    a = a[:-1]
    t, o, h, l, c, v = a.T
    n = len(c)
    hf = HTF.get(tf)
    hk = get_htf(sym, tf, days)
    bk = get_htf("BTCUSDT", tf, days) if (sym != "BTCUSDT" and hk is not None) else None
    htf = align_htf(t, tf, hk, hf) if hk is not None else None
    btc = align_htf(t, tf, bk, hf) if bk is not None else None
    oi = align_oi(t, oi_hist(sym, tf), tf) if use_oi else None
    x = Ctx(t, o, h, l, c, v, oi, htf, btc)
    if htf is None:
        levels = (0,)
    elif mode == "relaxed":
        levels = (0, 1)
    else:
        levels = (1, 2) if fast else (0, 1, 2)
    exits = EXITS_FAST if fast else EXITS
    combos, ocombos = [], []
    for name, (fn, grid) in strats.items():
        isoi = name.startswith("OI")
        if isoi and (not use_oi or oi is None or np.isnan(oi).all()):
            continue
        for p in grid:
            sg0 = fn(x, p)
            for lv in levels:
                sg = x.cf(sg0, lv) if lv else sg0
                idx = cooldown(np.nonzero(sg)[0], 3)
                if len(idx) < (8 if isoi else min_tr):
                    continue
                for sl_m, rr in exits:
                    ix, r = simulate(x, idx, sg, sl_m, rr)
                    if len(r) == 0:
                        continue
                    rec = dict(strat=name, params=p, cf=lv, sl=sl_m, rr=rr)
                    (ocombos if isoi else combos).append((rec, ix.astype(np.int32), r.astype(np.float32), sg[ix].astype(np.int8)))
    out = []
    need = max(10, int(min_tr * 0.3)) if mode == "strict" else max(6, int(min_tr * 0.25))
    if mode == "strict":  # rolling walk-forward: pick on past data, trade the NEXT unseen chunk, repeat
        K = 6
        bnd = [n * k // K for k in range(K + 1)]
        oos, fm = [], []
        for k in range(2, K):
            b = best_combo(combos, bnd[k] - H, need)
            if b is None:
                continue
            _, ix, r, _ = combos[b[1]]
            ro = r[(ix >= bnd[k]) & (ix < bnd[k + 1])]
            if len(ro):
                oos.append(ro)
                fm.append(float(ro.mean()))
        if oos:
            ro = np.concatenate(oos)
            pf, _ = pf_dd(ro)
            fpos = sum(1 for z in fm if z > 0)
            fb = best_combo(combos, n - H, need)
            if (fb and len(ro) >= max(12, int(min_tr * 0.4)) and ro.mean() > 0 and pf >= 1.1
                    and (ro > 0).mean() * 100 > min_wr and fpos >= max(2, len(fm) - 1)):
                rec, ix, r, sd = combos[fb[1]]
                e = entry(sym, tf, rec, x, ro, r[ix < n - H], f"{fpos}/{len(fm)}")
                add_meta(e, x, ix, r, sd, n, use_meta)
                out.append(e)
    else:  # relaxed: 70% train / 30% unseen test, win-rate above min_wr, up to 3 different methods per coin
        split = int(n * 0.7)
        cands = []
        for rec, ix, r, sd in combos:
            rt, ro = r[ix < split - H], r[ix >= split]
            if len(rt) < need or len(ro) < need or rt.mean() <= 0 or ro.mean() <= 0:
                continue
            if (ro > 0).mean() * 100 <= min_wr:
                continue
            pf, dd = pf_dd(ro)
            if pf < 1.05:
                continue
            lb = wilson(int((ro > 0).sum()), len(ro))
            cands.append((lb + 3 * min(pf, 3) + 5 * float(ro.mean()) - 0.3 * dd, rec, ix, r, sd, ro, rt))
        cands.sort(key=lambda z: -z[0])
        used = set()
        for sc, rec, ix, r, sd, ro, rt in cands:
            if rec["strat"] in used:
                continue
            used.add(rec["strat"])
            e = entry(sym, tf, rec, x, ro, rt, "70/30")
            add_meta(e, x, ix, r, sd, n, use_meta)
            out.append(e)
            if len(used) >= 3:
                break
    best = None  # OI methods: only ~30 days of history -> first-half pick / second-half test
    for rec, ix, r, sd in ocombos:
        h_ = len(r) // 2
        if h_ < 5 or len(r) - h_ < 5 or r[:h_].mean() <= 0:
            continue
        sc = wilson(int((r[:h_] > 0).sum()), h_) + 5 * float(r[:h_].mean())
        if best is None or sc > best[0]:
            best = (sc, rec, r, h_)
    if best:
        _, rec, r, h_ = best
        r2 = r[h_:]
        pf, _ = pf_dd(r2)
        if r2.mean() > 0 and pf >= 1.1 and (r2 > 0).mean() * 100 > min_wr:
            e = entry(sym, tf, rec, x, r2, r[:h_], "OI 30d")
            e["score"] = round(e["score"] - 3, 2)
            out.append(e)
    return out


# ================================================================== live signal (same rules as backtest)
_KC = {}


def live_k(sym, itv, limit=500, ttl=20):
    k = (sym, itv, limit)
    e = _KC.get(k)
    if e and time.time() - e[0] < ttl:
        return e[1]
    d = get("/fapi/v1/klines", {"symbol": sym, "interval": itv, "limit": limit})
    if not d:
        return None
    a = np.array([z[:6] for z in d], dtype=float)[:-1]  # drop forming candle
    _KC[k] = (time.time(), a)
    return a


def last_price(sym):
    d = get("/fapi/v1/ticker/price", {"symbol": sym})
    return float(d["price"]) if d else None


def live_signal(r, lane):
    a = live_k(r["symbol"], r["tf"], 500, 20)
    if a is None or len(a) < 300:
        return None
    t, o, h, l, c, v = a.T
    hf = HTF.get(r["tf"])
    htf = btc = None
    if r.get("cf", 0) >= 1 and hf:
        ha = live_k(r["symbol"], hf, 300, 600)
        if ha is None or len(ha) < 120:
            return None
        htf = align_htf(t, r["tf"], htf_trend_arr(ha), hf)
        if r["symbol"] != "BTCUSDT" and r.get("btc"):
            ba = live_k("BTCUSDT", hf, 300, 600)
            if ba is None or len(ba) < 120:
                return None
            btc = align_htf(t, r["tf"], htf_trend_arr(ba), hf)
    oi = align_oi(t, oi_hist(r["symbol"], r["tf"]), r["tf"]) if r["strat"].startswith("OI") else None
    x = Ctx(t, o, h, l, c, v, oi, htf, btc)
    sg = lane.spec["strats"][r["strat"]][0](x, r["params"])
    if r.get("cf"):
        sg = x.cf(sg, r["cf"])
    side = int(sg[-1])
    if side and r.get("meta"):
        pr = float(predict(r["meta"], x.X(np.array([len(c) - 1]), np.array([side])))[0])
        if pr < r["meta"]["thr"]:
            return 0, 0.0, float(t[-1]), float(c[-1])
    return side, float(x.atr[-1]), float(t[-1]), float(c[-1])


def desc(r):
    p = ",".join(f"{k}={v}" for k, v in r["params"].items() if k != "tr")
    f = {0: "", 1: " +HTF", 2: " +HTF+Vol+BTC"}.get(r.get("cf", 0), "")
    return f"{r['strat']} ({p}){f}"


# ================================================================== lanes (each has its own scan, results, paper account, files)
LANES = {
    "light": dict(title="⚡ LIGHT — simple paper trades", strats=STRATS_LITE, mode="relaxed", meta=False,
                  cfg=dict(coins=0, days=90, min_trades=25, min_wr=50, fast=True, use_oi=False, tfs=["15m", "1h"],
                           risk_pct=0.5, max_pos=10, max_same=6, per_coin=3, top_k=0, interval=30,
                           paper_balance=1000, max_loss_pct=20, auto=True)),
    "adv": dict(title="🎯 ADVANCED — strict, accuracy first", strats=STRATS_FULL, mode="strict", meta=True,
                cfg=dict(coins=0, days=365, min_trades=40, min_wr=55, fast=True, use_oi=False, tfs=["15m", "1h", "4h"],
                         risk_pct=1, max_pos=5, max_same=3, per_coin=2, top_k=0, interval=30,
                         paper_balance=1000, max_loss_pct=15, auto=True)),
}


LANES["radar"] = dict(
    title="📡 EVENT RADAR — news + funding + moves + indicator committee", strats=None, mode="radar", meta=False,
    cfg=dict(interval=60, min_score=2, tech_need=3, react_atr=0.3, vol_x=1.2, window=180, max_age=90, risk_pct=0.5,
             max_pos=4, sl=1.5, rr=2.0, hold=12, paper_balance=1000, max_loss_pct=15, move_pct=3.0, fund_thr=0.0007,
             min_vol=5000000, src_bin=True, src_rss=True, src_move=True, src_fund=True, trade_moves=False))


class Lane:
    def __init__(s, key, spec):
        s.key, s.spec = key, spec
        s.lock = threading.RLock()
        s.gen = 0
        s.scan = dict(running=False, stop=False, done=0, total=0, msg="idle", found=0)
        s.results = []
        s.bot = dict(running=False, msg="stopped", balance=0.0, start_balance=0.0, positions=[], closed=[],
                     log=[], seen=[], cfg=None)
        s.f_state, s.f_ckpt, s.f_res = f"state_{key}.json", f"scan_ckpt_{key}.json", f"results_{key}.json"

    # ---------- persistence
    def log(s, m):
        with s.lock:
            s.bot["log"].insert(0, time.strftime("%H:%M:%S ") + str(m))
            del s.bot["log"][200:]
        s.save_state()

    def save_state(s):
        b = s.bot
        with s.lock:
            d = dict(balance=b["balance"], start_balance=b["start_balance"], positions=b["positions"],
                     closed=b["closed"][:300], seen=b["seen"][-300:], cfg=b.get("cfg"), was_running=b["running"])
        try:
            with open(s.f_state + ".tmp", "w") as fh:
                json.dump(d, fh)
            os.replace(s.f_state + ".tmp", s.f_state)
        except Exception:
            pass

    def load(s):
        try:
            with open(s.f_res) as fh:
                s.results = [z for z in json.load(fh) if "curve" in z]
        except Exception:
            pass
        try:
            with open(s.f_state) as fh:
                d = json.load(fh)
        except Exception:
            return None
        with s.lock:
            s.bot.update(balance=d.get("balance", 0.0), start_balance=d.get("start_balance", 0.0),
                         positions=d.get("positions", []), closed=d.get("closed", []), seen=d.get("seen", []),
                         cfg=d.get("cfg"))
        return d

    # ---------- scan
    def scan_worker(s, cfg):
        sc, g = s.scan, s.gen
        sc.update(running=True, stop=False, done=0, found=0, msg="loading coin list")
        if cfg.get("auto") and not s.bot["running"]:
            threading.Thread(target=s.bot_worker, args=(cfg,), daemon=True).start()
        syms = top_symbols(int(cfg["coins"]))
        if not syms:
            sc.update(running=False, msg="coin list nahi mili (internet / Binance check karo)")
            return
        tfs = cfg["tfs"]
        key = f"v6|{cfg.get('min_wr')}|{cfg['coins']}|{cfg['days']}|{cfg['min_trades']}|{cfg['use_oi']}|{cfg.get('fast')}|{','.join(tfs)}"
        done, res = set(), []
        if cfg.get("resume") and os.path.exists(s.f_ckpt):
            try:
                with open(s.f_ckpt) as fh:
                    ck = json.load(fh)
                if ck["key"] == key:
                    done, res = {tuple(z) for z in ck["done"]}, ck["results"]
            except Exception:
                pass
        else:
            with s.lock:
                s.results = []
        sc["total"], sc["done"], n = len(syms) * len(tfs), len(done), 0

        def ckpt():
            try:
                with open(s.f_ckpt, "w") as fh:
                    json.dump(dict(key=key, done=[list(z) for z in done], results=res), fh)
                with open(s.f_res, "w") as fh:
                    json.dump(res, fh)
            except Exception:
                pass
        for sym in syms:
            for tf in tfs:
                if sc["stop"] or s.gen != g:
                    break
                if (sym, tf) in done:
                    continue
                sc["msg"] = f"{sym} {tf}"
                try:
                    res += analyze(s.spec["strats"], sym, tf, int(cfg["days"]), int(cfg["min_trades"]),
                                   bool(cfg["use_oi"]), bool(cfg.get("fast", True)), s.spec["mode"],
                                   float(cfg.get("min_wr", 50)), s.spec["meta"])
                except Exception as e:
                    sc["msg"] = f"err {sym} {tf}: {e}"
                if s.gen != g:
                    return
                done.add((sym, tf))
                res.sort(key=lambda z: -z["score"])
                del res[1500:]
                with s.lock:
                    s.results = list(res)
                sc["done"], sc["found"] = len(done), len(res)
                n += 1
                if n % 10 == 0:
                    ckpt()
            if sc["stop"] or s.gen != g:
                break
        if s.gen != g:
            return
        ckpt()
        sc.update(running=False, msg="stopped (resume possible)" if sc["stop"] else "finished")

    # ---------- paper trading
    def picks(s, cfg):
        out, cnt = [], {}
        mw = float(cfg.get("min_wr", 50))
        for r in list(s.results):  # best first; recomputed every loop so fresh scan results are used automatically
            if r["wr"] < mw or cnt.get(r["symbol"], 0) >= int(cfg.get("per_coin", 2)):
                continue
            cnt[r["symbol"]] = cnt.get(r["symbol"], 0) + 1
            out.append(r)
            if int(cfg.get("top_k", 0)) > 0 and len(out) >= int(cfg["top_k"]):
                break
        return out

    def open_trade(s, r, side, atr, cfg):
        b = s.bot
        px = last_price(r["symbol"])
        risk = r["sl"] * atr
        if not px or risk <= 0:
            return
        risk_usdt = b["balance"] * cfg["risk_pct"] / 100
        qty = min(risk_usdt / risk, b["balance"] * 10 * 0.9 / px)
        if qty <= 0:
            return
        f = lambda v: float(f"{v:.6g}")
        pos = dict(id=int(time.time() * 1000), symbol=r["symbol"], side="LONG" if side > 0 else "SHORT", tf=r["tf"],
                   strat=r["strat"], desc=desc(r), key=f"{r['symbol']}|{r['tf']}|{r['strat']}", qty=f(qty), entry=f(px),
                   sl=f(px - side * risk), tp=f(px + side * risk * r["rr"]), risk_usdt=risk_usdt, rr=r["rr"],
                   wr=r.get("wr"), wr_low=r.get("wr_low"), n=r.get("n"), pf=r.get("pf"), note=r.get("note"), t=time.time(),
                   exit_at=time.time() + (r["hold"] * 3600 if r.get("hold") else H * TF_MS[r["tf"]] / 1000))
        with s.lock:
            b["positions"].append(pos)
        s.log(f"OPEN {pos['side']} {pos['symbol']} entry={pos['entry']} SL={pos['sl']} TP={pos['tp']} "
              f"[{pos['desc']} {r['tf']}] WR={r.get('wr')}% (safe {r.get('wr_low')}%)")

    def close(s, pos, result, pnl):
        pos = dict(pos, result=result, pnl=round(pnl, 3), closed=time.strftime("%H:%M:%S"))
        with s.lock:
            s.bot["positions"] = [p for p in s.bot["positions"] if p["id"] != pos["id"]]
            s.bot["closed"].insert(0, pos)
            s.bot["balance"] += pnl
        s.log(f"CLOSE {pos['symbol']} {result} pnl={pnl:.2f}")

    def check_positions(s):
        for pos in list(s.bot["positions"]):
            lng = pos["side"] == "LONG"
            sd = 1 if lng else -1
            risk = abs(pos["entry"] - pos["sl"]) or 1e-9
            fee = FEE * pos["entry"] / risk
            d = get("/fapi/v1/klines", {"symbol": pos["symbol"], "interval": "1m",
                                        "startTime": int(pos.get("chk", pos["t"] * 1000)), "limit": 1000})
            done = False
            for k in d or []:
                if k[0] / 1000 > pos["exit_at"]:
                    break
                hi, lo = float(k[2]), float(k[3])
                hit_sl = lo <= pos["sl"] if lng else hi >= pos["sl"]
                hit_tp = hi >= pos["tp"] if lng else lo <= pos["tp"]
                if hit_sl or hit_tp:
                    win = hit_tp and not hit_sl
                    s.close(pos, "TP" if win else "SL", ((pos["rr"] if win else -1.0) - fee) * pos["risk_usdt"])
                    done = True
                    break
            if done:
                continue
            if d:
                pos["chk"] = d[-1][0]
            if time.time() >= pos["exit_at"]:
                px = last_price(pos["symbol"])
                if px:
                    s.close(pos, "TIME", ((px - pos["entry"]) * sd / risk - fee) * pos["risk_usdt"])

    def disabled(s, key):  # kill-switch: 4 losses in the last 5 trades of the same method
        last = [z for z in s.bot["closed"] if z.get("key") == key][:5]
        return len(last) == 5 and sum(1 for z in last if z["pnl"] < 0) >= 4

    def bot_worker(s, cfg):
        b = s.bot
        if b["running"]:
            return
        b.update(running=True, msg="running", cfg=cfg)
        if b["balance"] <= 0 and not b["positions"]:
            b["balance"] = b["start_balance"] = float(cfg.get("paper_balance", 1000))
        elif not b["start_balance"]:
            b["start_balance"] = b["balance"]
        s.log(f"BOT START ({s.key}) paper balance={b['balance']:.2f} open={len(b['positions'])}")
        checked, warned = {}, False
        while b["running"]:
            try:
                s.check_positions()
                if b["start_balance"] and b["balance"] < b["start_balance"] * (1 - cfg["max_loss_pct"] / 100):
                    s.log("MAX LOSS reached - bot stopped")
                    break
                picks = s.picks(cfg)
                if not picks and not warned:
                    s.log("abhi koi method nahi (scan chal raha hai ya min WR zyada hai) - intezaar...")
                    warned = True
                if picks:
                    warned = False
                for r in picks:
                    if not b["running"]:
                        break
                    if len(b["positions"]) >= int(cfg["max_pos"]) or any(z["symbol"] == r["symbol"] for z in b["positions"]):
                        continue
                    if s.disabled(f"{r['symbol']}|{r['tf']}|{r['strat']}"):
                        continue
                    ck = f"{r['symbol']}|{r['tf']}|{r['strat']}|{r.get('cf')}"
                    cur = int(time.time() * 1000 // TF_MS[r["tf"]])
                    if checked.get(ck) == cur:  # this candle already evaluated
                        continue
                    s_ = live_signal(r, s)
                    if s_ is None:
                        continue
                    checked[ck] = cur
                    if s_[0] == 0:
                        continue
                    side, atr, t, _ = s_
                    key = f"{ck}|{t}"
                    if key in b["seen"] or time.time() * 1000 - (t + TF_MS[r["tf"]]) > TF_MS[r["tf"]] + 60000:
                        continue
                    same = sum(1 for z in b["positions"] if (z["side"] == "LONG") == (side > 0))
                    if same >= int(cfg.get("max_same", 3)):
                        continue
                    b["seen"].append(key)
                    del b["seen"][:-500]
                    s.open_trade(r, side, atr, cfg)
                s.save_state()
            except Exception as e:
                s.log(f"loop error: {e}")
            for _ in range(int(cfg["interval"])):
                if not b["running"]:
                    break
                time.sleep(1)
        b["running"] = False
        s.log("BOT STOPPED")
        b["msg"] = "stopped"

    # ---------- reset (only this lane's files; shared price cache is untouched)
    def reset(s):
        b, sc = s.bot, s.scan
        was = b["running"]
        b["running"] = False
        sc["stop"] = True
        s.gen += 1
        if was:
            b["msg"] = "stopping"
            for _ in range(100):
                if b["msg"] == "stopped":
                    break
                time.sleep(0.1)
        for f in (s.f_state, s.f_ckpt, s.f_res):
            try:
                os.remove(f)
            except Exception:
                pass
        with s.lock:
            s.results = []
            b.update(running=False, msg="stopped", balance=0.0, start_balance=0.0, positions=[], closed=[], log=[],
                     seen=[], cfg=None)
            sc.update(running=False, stop=False, done=0, total=0, msg="idle", found=0)
        return "Reset ho gaya - ye lane bilkul naya hai."

    def status(s):
        with s.lock:
            return dict(scan=s.scan, results=s.results[:40], n_results=len(s.results),
                        bot={k: v for k, v in s.bot.items() if k not in ("seen", "cfg")})


# ================================================================== EVENT RADAR
# Free public data only (no AI key): Binance announcements, crypto-news RSS, funding, price moves, fear&greed.
# News are scored with a keyword lexicon. A news NEVER trades alone: it must be confirmed by
#   (1) the old bot's 13-indicator committee, (2) real price reaction + volume, (3) funding not crowded.
# Every event is also logged and measured 1h / 4h / 24h later -> the STUDY table shows if news really has an edge.
import re
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from collections import deque

UA = {"User-Agent": "Mozilla/5.0 (QuantBot)"}
RSS_FEEDS = [("Cointelegraph", "https://cointelegraph.com/rss"), ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
             ("Decrypt", "https://decrypt.co/feed"), ("CryptoSlate", "https://cryptoslate.com/feed/"),
             ("BitcoinMagazine", "https://bitcoinmagazine.com/.rss/full/"), ("TheBlock", "https://www.theblock.co/rss.xml")]
BN_CATS = [(48, "binance_listing"), (161, "binance_delist"), (49, "binance_news")]
TRADE_TYPES = {"news", "binance_listing", "binance_delist", "binance_news", "macro"}
POS = [(r"will list", 3), (r"futures will launch|will launch.*perpetual", 2), (r"partner\w*|collaborat\w*", 1),
       (r"adopt\w*|integrat\w*", 1), (r"mainnet|upgrad\w*|launch(es|ed)?", 1), (r"approv\w*", 2), (r"buy ?back|burn\w*", 1),
       (r"record high|all[- ]time high", 2), (r"surg\w*|soar\w*|rall(y|ies|ied)|jump\w*|spik\w*", 1),
       (r"inflows?|accumulat\w*", 1), (r"bullish|breakout", 1), (r"rate cuts?|cuts? rates?", 2),
       (r"airdrop|launchpool", 1), (r"reserve (purchase|buy)\w*", 2), (r"raises? \$", 1)]
NEG = [(r"delist\w*", -3), (r"removal of", -2), (r"hack\w*|exploit\w*|stolen|drain\w*|breach\w*", -3),
       (r"lawsuit|sues?|sued|indict\w*|probe|investigat\w*", -2), (r"\bbans?\b|banned|banning|crackdown|prohibit\w*", -2),
       (r"fraud|scam|rug ?pull|ponzi", -3), (r"bankrupt\w*|insolven\w*|collaps\w*", -3), (r"liquidat\w*", -1),
       (r"crash\w*|plung\w*|tumbl\w*|plummet\w*|sell-?off|dump\w*|slump\w*", -2), (r"outflows?|withdrawals? (suspend|halt)\w*", -1),
       (r"bearish|breakdown", -1), (r"rate hikes?|hikes? rates?", -2), (r"suspend\w*|halt\w*|outage", -2),
       (r"reject\w*|denied|denies|delay\w*", -1), (r"monitoring tag", -1), (r"tariffs?", -1), (r"warns?|warning", -1), (r"arrest\w*", -2)]
LEX = [(re.compile(a, re.I), w) for a, w in POS + NEG]
MACRO = re.compile(r"\b(fed|fomc|cpi|inflation|rate cuts?|rate hikes?|treasury|tariffs?|sec|etf|crypto market|stablecoin bill)\b", re.I)
STOP = {"US", "USA", "SEC", "ETF", "CEO", "AI", "IT", "ALL", "NEW", "ONE", "FED", "CPI", "GDP", "UK", "EU", "API", "NFT", "DAO",
        "TVL", "ATH", "USD", "USDT", "USDC", "DEX", "CEX", "FOMO", "FUD", "SAYS", "BIG", "UP", "AND", "THE", "FOR", "CFTC", "IRS",
        "DOJ", "FBI", "ICO", "IPO", "SPOT", "NOW", "OK", "TV", "PR", "VS", "Q1", "Q2", "Q3", "Q4"}
NAMES = {"bitcoin": "BTC", "ethereum": "ETH", "ether": "ETH", "solana": "SOL", "ripple": "XRP", "dogecoin": "DOGE",
         "cardano": "ADA", "avalanche": "AVAX", "chainlink": "LINK", "polkadot": "DOT", "litecoin": "LTC", "tron": "TRX",
         "toncoin": "TON", "shiba inu": "SHIB", "bnb": "BNB", "binance coin": "BNB", "sui": "SUI", "aptos": "APT",
         "arbitrum": "ARB", "polygon": "POL", "uniswap": "UNI", "aave": "AAVE", "cosmos": "ATOM", "stellar": "XLM",
         "monero": "XMR", "pepe": "PEPE", "hyperliquid": "HYPE", "bitcoin cash": "BCH", "filecoin": "FIL", "injective": "INJ"}


def score_text(t):
    sc = sum(w for rx, w in LEX if rx.search(t))
    return max(-5, min(5, sc))


def find_coins(title, bases):
    out = []
    for m in re.finditer(r"\b([A-Z][A-Z0-9]{1,9})\b", title):
        tk = m.group(1)
        sym = None if tk in STOP else bases.get(tk)
        if sym and sym not in out:
            out.append(sym)
    tl = title.lower()
    for name, tk in NAMES.items():
        if re.search(r"\b" + re.escape(name) + r"\b", tl):
            sym = bases.get(tk)
            if sym and sym not in out:
                out.append(sym)
    return out


def src_binance():
    items = []
    for cat, typ in BN_CATS:
        for url in ("https://www.binance.com/bapi/apex/v1/public/apex/cms/article/list/query",
                    "https://www.binance.com/bapi/composite/v1/public/cms/article/list/query"):
            try:
                r = S.get(url, params=dict(type=1, pageNo=1, pageSize=15, catalogId=cat), headers=UA, timeout=15)
                if r.status_code != 200:
                    continue
                dta = (r.json() or {}).get("data") or {}
                arts = dta.get("articles") or [a for c in dta.get("catalogs", []) for a in c.get("articles", [])]
                for a in arts:
                    t = a.get("releaseDate") or a.get("publishDate")
                    items.append(dict(id=f"bn:{a.get('code') or a.get('id')}", t=(t / 1000 if t else None),
                                      title=a.get("title", ""), src="Binance", typ=typ))
                if arts:
                    break
            except Exception:
                continue
    if not items:
        raise RuntimeError("Binance announcement API ne data nahi diya (unofficial endpoint, kabhi band ho jata hai)")
    return items


def src_rss(name, url):
    r = S.get(url, headers=UA, timeout=15)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    items = []
    for it in root.iter("item"):
        title, link, pd = (it.findtext("title") or "").strip(), (it.findtext("link") or "").strip(), it.findtext("pubDate")
        ts = None
        try:
            ts = parsedate_to_datetime(pd).timestamp() if pd else None
        except Exception:
            pass
        if title:
            items.append(dict(id="rss:" + (link or title)[:200], t=ts, title=title, src=name, typ="news"))
    return items


class RadarLane(Lane):
    def __init__(s, key, spec):
        super().__init__(key, spec)
        s.f_ev = f"events_{key}.json"
        s.events, s.seen, s.pending = [], set(), []
        s.bases, s.prices, s.vol24, s.funding = {}, {}, {}, {}
        s.snaps, s.sym_status, s.last_move, s.last_fund = deque(maxlen=900), {}, {}, {}
        s.fng, s.srcs, s.nxt = None, {}, {}

    # ---------- persistence / status
    def load(s):
        d = super().load()
        try:
            with open(s.f_ev) as fh:
                j = json.load(fh)
            s.events, s.seen = j.get("events", []), set(j.get("seen", []))
        except Exception:
            pass
        return d

    def save_events(s):
        try:
            with open(s.f_ev + ".tmp", "w") as fh:
                json.dump(dict(events=s.events[-2000:], seen=list(s.seen)[-4000:]), fh)
            os.replace(s.f_ev + ".tmp", s.f_ev)
        except Exception:
            pass

    def reset(s):
        msg = super().reset()
        s.events, s.seen, s.pending, s.srcs, s.nxt = [], set(), [], {}, {}
        try:
            os.remove(s.f_ev)
        except Exception:
            pass
        return msg

    def scan_worker(s, cfg):
        s.scan["msg"] = "Radar ko scan nahi chahiye - sirf 'Start radar' dabao"

    def stats(s):
        g = {}
        for e in s.events:
            d = g.setdefault((e["type"], "↑" if e["dir"] > 0 else "↓"), dict(n=0, r1=[], r4=[], r24=[]))
            d["n"] += 1
            for k in ("r1", "r4", "r24"):
                if e.get(k) is not None:
                    d[k].append(e[k])

        def agg(a):
            return [len(a), round(100 * sum(1 for z in a if z > 0) / len(a)), round(sum(a) / len(a), 2)] if a else [0, None, None]
        return [dict(type=k[0], dir=k[1], n=d["n"], h1=agg(d["r1"]), h4=agg(d["r4"]), h24=agg(d["r24"]))
                for k, d in sorted(g.items())]

    def hit(s, typ, d):  # historical 4h hit-rate for this kind of event (shown as "win rate" on the open position)
        a = [e["r4"] for e in s.events if e["type"] == typ and e["dir"] == d and e.get("r4") is not None]
        return (round(100 * sum(1 for z in a if z > 0) / len(a), 1), len(a)) if len(a) >= 10 else (None, len(a))

    def status(s):
        d = super().status()
        with s.lock:
            d.update(events=list(reversed(s.events[-60:])), stats=s.stats(), srcs=s.srcs, fng=s.fng, pending=len(s.pending))
        return d

    # ---------- market data (all from Binance public endpoints)
    def load_bases(s):
        d = get("/fapi/v1/exchangeInfo")
        if not d:
            return
        bases, st = {}, {}
        for x in d.get("symbols", []):
            st[x["symbol"]] = x.get("status")
            if x.get("quoteAsset") == "USDT" and x.get("contractType") == "PERPETUAL" and x.get("status") == "TRADING":
                b = x["baseAsset"]
                bases[b] = x["symbol"]
                for pre in ("1000000", "1000", "1M"):
                    if b.startswith(pre):
                        bases[b[len(pre):]] = x["symbol"]
        if s.sym_status:  # watch for new / changed contracts (official data -> reliable)
            for sym, stt in st.items():
                old = s.sym_status.get(sym)
                if old is None and stt == "TRADING":
                    s.new_event("futures_new", sym, 1, 2, f"New Binance futures contract {sym}", "ExchangeInfo")
                elif old == "TRADING" and stt != "TRADING":
                    s.new_event("futures_delist", sym, -1, 3, f"{sym} contract status -> {stt}", "ExchangeInfo")
        s.bases, s.sym_status = bases, st

    def new_event(s, typ, sym, direction, score, title, src, why=""):
        p0 = s.prices.get(sym)
        if not p0 or direction == 0:
            return None
        ev = dict(id=f"{int(time.time() * 1000)}{len(s.events)}", t=time.time(), type=typ, sym=sym, dir=direction,
                  score=score, title=title[:140], src=src, p0=p0, status="logged", why=why, r1=None, r4=None, r24=None)
        s.events.append(ev)
        del s.events[:-2000]
        return ev

    def refresh_market(s, cfg, now):
        d = get("/fapi/v1/ticker/price")
        if d:
            s.prices = {x["symbol"]: float(x["price"]) for x in d}
            s.snaps.append((now, dict(s.prices)))
        if not s.bases or now >= s.nxt.get("ex", 0):
            s.load_bases()
            s.nxt["ex"] = now + 600
        if now >= s.nxt.get("t24", 0):
            d = get("/fapi/v1/ticker/24hr")
            if d:
                s.vol24 = {x["symbol"]: float(x["quoteVolume"]) for x in d}
            p = get("/fapi/v1/premiumIndex")
            if p:
                s.funding = {x["symbol"]: float(x["lastFundingRate"]) for x in p if x.get("lastFundingRate") not in (None, "")}
            s.nxt["t24"] = now + 300
            if cfg.get("src_fund"):
                for sym, f in s.funding.items():
                    if abs(f) >= 0.001 and s.vol24.get(sym, 0) >= 1e7 and now - s.last_fund.get(sym, 0) > 8 * 3600:
                        s.last_fund[sym] = now  # crowded side -> contrarian hypothesis, only STUDIED (not traded)
                        s.new_event("funding", sym, -1 if f > 0 else 1, round(min(3, abs(f) / 0.0005), 1),
                                    f"{sym} funding {f * 100:.3f}% (crowded {'longs' if f > 0 else 'shorts'})", "Binance")
        if now >= s.nxt.get("fng", 0):
            s.nxt["fng"] = now + 1800
            try:
                j = S.get("https://api.alternative.me/fng/?limit=1", headers=UA, timeout=10).json()["data"][0]
                s.fng = [int(j["value"]), j["value_classification"]]
                s.srcs["FearGreed"] = dict(ok=True, t=now, n=1, err="")
            except Exception as e:
                s.srcs["FearGreed"] = dict(ok=False, t=now, n=0, err=str(e)[:80])
        if cfg.get("src_move") and len(s.snaps) > 5:  # fast movers: price change vs ~15 min ago
            then = next((sn for sn in reversed(s.snaps) if now - sn[0] >= 900), None)
            if then:
                n = 0
                for sym, p1 in s.prices.items():
                    p0 = then[1].get(sym)
                    if not p0 or s.vol24.get(sym, 0) < 1e7 or now - s.last_move.get(sym, 0) < 3600:
                        continue
                    chg = (p1 / p0 - 1) * 100
                    if abs(chg) >= cfg["move_pct"] and n < 5:
                        s.last_move[sym] = now
                        ev = s.new_event("move", sym, 1 if chg > 0 else -1, round(abs(chg), 1),
                                         f"{sym} {chg:+.1f}% in 15 min", "Binance")
                        n += 1
                        if ev and cfg.get("trade_moves") and s.liquid(sym, cfg):
                            s.pending.append(dict(eid=ev["id"], sym=sym, dir=ev["dir"], score=ev["score"], t0=now, type="move"))

    def liquid(s, sym, cfg):
        return s.vol24.get(sym, 0) >= cfg.get("min_vol", 5e6)

    # ---------- news / announcements
    def ingest(s, items, cfg, now, first):
        for it in items:
            if it["id"] in s.seen:
                continue
            s.seen.add(it["id"])
            if (first and it["t"] is None) or (it["t"] and now - it["t"] > cfg["max_age"] * 60):
                continue
            typ, sc = it.get("typ", "news"), score_text(it["title"])
            if typ == "binance_listing" and re.search(r"will list", it["title"], re.I):
                sc = max(sc, 3)
            if typ == "binance_delist":
                sc = min(sc, -3)
            coins, macro = find_coins(it["title"], s.bases), False
            if not coins and MACRO.search(it["title"]):
                coins, macro = ["BTCUSDT"], True
            if sc == 0:
                continue
            for sym in coins[:2]:
                ev = s.new_event("macro" if macro else typ, sym, 1 if sc > 0 else -1, abs(sc), f"[{it['src']}] {it['title']}", it["src"])
                if not ev:
                    continue
                if abs(sc) >= cfg["min_score"] and ev["type"] in TRADE_TYPES and s.liquid(sym, cfg):
                    ev["status"] = "pending"
                    s.pending.append(dict(eid=ev["id"], sym=sym, dir=ev["dir"], score=abs(sc), t0=now, type=ev["type"]))
                else:
                    ev["why"] = "sirf log (score kam / coin illiquid)"
        if len(s.seen) > 6000:
            s.seen = set(list(s.seen)[-4000:])

    def pull_sources(s, cfg, now):
        jobs = []
        if cfg.get("src_bin"):
            jobs.append(("Binance", 60, src_binance))
        if cfg.get("src_rss"):
            jobs += [(n, 120, (lambda n=n, u=u: src_rss(n, u))) for n, u in RSS_FEEDS]
        for name, every, fn in jobs:
            if now < s.nxt.get(name, 0):
                continue
            s.nxt[name] = now + every
            first = name not in s.srcs or not s.srcs[name].get("ok")
            try:
                items = fn()
                s.ingest(items, cfg, now, first)
                s.srcs[name] = dict(ok=True, t=now, n=len(items), err="")
            except Exception as e:
                s.srcs[name] = dict(ok=False, t=now, n=0, err=str(e)[:90])

    # ---------- study: measure what really happened after each event
    def update_study(s, now):
        for e in s.events[-600:]:
            if e["dir"] == 0 or not e.get("p0"):
                continue
            px = s.prices.get(e["sym"])
            for k, secs in (("r1", 3600), ("r4", 14400), ("r24", 86400)):
                if e.get(k) is None and now >= e["t"] + secs and not e.get(k + "x"):
                    if now > e["t"] + secs + 1800 or not px:
                        e[k + "x"] = 1  # bot was off at that time -> do not record a wrong number
                    else:
                        e[k] = round(e["dir"] * (px / e["p0"] - 1) * 100, 3)

    # ---------- confirmation + paper trade
    def process_pending(s, cfg, now):
        b = s.bot
        for pd in list(s.pending):
            ev = next((e for e in reversed(s.events) if e["id"] == pd["eid"]), None)
            if ev is None or now - pd["t0"] > cfg["window"] * 60:
                if ev and ev["status"] == "pending":
                    ev["status"] = "expired"
                s.pending.remove(pd)
                continue
            sym = pd["sym"]
            if any(p["symbol"] == sym for p in b["positions"]) or len(b["positions"]) >= int(cfg["max_pos"]):
                ev["why"] = "slot / coin pe position already hai"
                continue
            a = live_k(sym, "15m", 300, 30)
            if a is None or len(a) < 250:
                continue
            t, o, h, l, c, v = a.T
            x = Ctx(t, o, h, l, c, v)
            atr = float(x.atr[-1])
            px = s.prices.get(sym, float(c[-1]))
            if not atr > 0:
                continue
            st = x.states()
            tech = int(sum(st[k][-1] for k in SETS["all"]) * pd["dir"])  # old bot: 13-indicator committee
            mv = pd["dir"] * (px - ev["p0"]) / atr
            volx = float(x.vr[-1])
            f = s.funding.get(sym, 0.0)
            why = []
            if tech < cfg["tech_need"]:
                why.append(f"indicators {tech}<{int(cfg['tech_need'])}")
            if mv < cfg["react_atr"]:
                why.append(f"price move {mv:.1f}<{cfg['react_atr']} ATR")
            if mv > 4:
                why.append("move already ran (>4 ATR)")
            if volx < cfg["vol_x"]:
                why.append(f"volume {volx:.1f}x<{cfg['vol_x']}x")
            if (pd["dir"] > 0 and f > cfg["fund_thr"]) or (pd["dir"] < 0 and f < -cfg["fund_thr"]):
                why.append("funding crowded")
            if why:
                ev["why"] = "; ".join(why)
                continue
            hr, hn = s.hit(pd["type"], pd["dir"])
            r = dict(symbol=sym, tf="15m", strat=f"Event {pd['type']}", params=dict(news=pd["score"], ind=tech, move=round(mv, 1)),
                     cf=0, sl=cfg["sl"], rr=cfg["rr"], hold=cfg["hold"], note=ev["title"][:110],
                     wr=hr, wr_low=round(wilson(int(round(hr * hn / 100)), hn), 1) if hr is not None else None,
                     n=hn if hr is not None else None, pf=None)
            s.open_trade(r, pd["dir"], atr, cfg)
            if any(p["symbol"] == sym for p in b["positions"]):
                ev["status"], ev["why"] = "traded", f"ind {tech}, move {mv:.1f} ATR, vol {volx:.1f}x"
                s.pending.remove(pd)

    def bot_worker(s, cfg):
        b = s.bot
        if b["running"]:
            return
        b.update(running=True, msg="running", cfg=cfg)
        if b["balance"] <= 0 and not b["positions"]:
            b["balance"] = b["start_balance"] = float(cfg.get("paper_balance", 1000))
        elif not b["start_balance"]:
            b["start_balance"] = b["balance"]
        s.log(f"RADAR START paper balance={b['balance']:.2f} events={len(s.events)}")
        while b["running"]:
            try:
                now = time.time()
                s.refresh_market(cfg, now)
                s.pull_sources(cfg, now)
                s.update_study(now)
                s.check_positions()
                if b["start_balance"] and b["balance"] < b["start_balance"] * (1 - cfg["max_loss_pct"] / 100):
                    s.log("MAX LOSS reached - radar stopped")
                    break
                s.process_pending(cfg, now)
                s.save_events()
                s.save_state()
            except Exception as e:
                s.log(f"loop error: {e}")
            for _ in range(int(cfg["interval"])):
                if not b["running"]:
                    break
                time.sleep(1)
        b["running"] = False
        s.log("RADAR STOPPED")
        b["msg"] = "stopped"


LN = {k: (RadarLane if k == 'radar' else Lane)(k, v) for k, v in LANES.items()}


# ================================================================== web
app = Flask(__name__)


@app.route("/")
def index():
    return HTML


@app.route("/api/status")
def status():
    return jsonify(lanes={k: v.status() for k, v in LN.items()},
                   defaults={k: v["cfg"] for k, v in LANES.items()}, titles={k: v["title"] for k, v in LANES.items()})


@app.route("/api/<lane>/scan", methods=["POST"])
def scan(lane):
    L = LN[lane]
    if L.scan["running"]:
        return jsonify(ok=False, msg="scan already running")
    threading.Thread(target=L.scan_worker, args=(request.json,), daemon=True).start()
    return jsonify(ok=True)


@app.route("/api/<lane>/scan/stop", methods=["POST"])
def scan_stop(lane):
    LN[lane].scan["stop"] = True
    return jsonify(ok=True)


@app.route("/api/<lane>/bot/start", methods=["POST"])
def bot_start(lane):
    L = LN[lane]
    if L.bot["running"]:
        return jsonify(ok=False, msg="already running")
    threading.Thread(target=L.bot_worker, args=(request.json,), daemon=True).start()
    return jsonify(ok=True)


@app.route("/api/<lane>/bot/stop", methods=["POST"])
def bot_stop(lane):
    LN[lane].bot["running"] = False
    return jsonify(ok=True)


@app.route("/api/<lane>/reset", methods=["POST"])
def reset(lane):
    return jsonify(ok=True, msg=LN[lane].reset())


@app.route("/api/cache/clear", methods=["POST"])
def cache_clear():
    n = 0
    for f in glob.glob(CACHE + "/*.npy"):
        try:
            os.remove(f)
            n += 1
        except Exception:
            pass
    return jsonify(ok=True, msg=f"{n} cache files delete ho gayi.")


HTML = """<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>QuantBot v6</title><style>
:root{--bg:#0b0e14;--c:#141a24;--b:#232c3b;--t:#e6edf3;--m:#8b98a9;--g:#22c55e;--r:#ef4444;--a:#3b82f6;--o:#f59e0b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--t);font:14px system-ui,sans-serif;padding:12px;max-width:1500px;margin:auto}
h1{font-size:20px;margin:6px 0 4px}h2{font-size:15px;margin:0 0 10px}h3{font-size:13px;margin:14px 0 8px;color:var(--m);text-transform:uppercase;letter-spacing:.05em}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:12px;align-items:start}
.card{background:var(--c);border:1px solid var(--b);border-radius:12px;padding:14px}.light{border-top:3px solid var(--o)}.adv{border-top:3px solid var(--a)}.radar{border-top:3px solid #a855f7}
.row{display:flex;flex-wrap:wrap;gap:8px;align-items:end}label{display:flex;flex-direction:column;font-size:11.5px;color:var(--m);gap:3px}
input,select{background:#0d121a;border:1px solid var(--b);color:var(--t);border-radius:8px;padding:7px;width:96px}
button{background:var(--a);border:0;color:#fff;padding:9px 13px;border-radius:8px;font-weight:600}button.s{background:#374151}button.d{background:var(--r)}button.o{background:var(--o);color:#000}
.tfs label{flex-direction:row;align-items:center;gap:3px;color:var(--t)}.tfs input{width:auto}
.bar{height:7px;background:#0d121a;border-radius:6px;overflow:hidden;margin:8px 0 3px}.bar i{display:block;height:100%;background:var(--g);width:0}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}th,td{padding:6px 7px;border-bottom:1px solid var(--b);text-align:left}th{color:var(--m)}
.g{color:var(--g)}.r{color:var(--r)}.m{color:var(--m)}pre{margin:0;max-height:180px;overflow:auto;font-size:11.5px;color:var(--m);white-space:pre-wrap}
.warn{background:#3b2a0b;border:1px solid #92620f;color:#fcd34d;border-radius:10px;padding:9px;font-size:12px;margin:8px 0 12px}
.kpi{display:flex;gap:14px;flex-wrap:wrap;margin:10px 0;font-size:13px}.kpi b{font-size:16px}details{margin-top:8px}summary{cursor:pointer;color:var(--m);font-size:12.5px;padding:4px 0}
</style></head><body>
<h1>⚡ QuantBot v6 <span class=m style="font-size:12px">Binance Futures · 2 paper lanes + Event Radar</span></h1>
<div class=warn>Dono lane <b>paper</b> (virtual paisa) hain, alag scan + alag result + alag account + alag files. Win-rate unseen test data pe hai (fees ke baad). Guarantee nahi - pehle kuch din dekho.</div>
<div class=row style="margin-bottom:12px"><button class=o onclick=both('scan')>▶ Scan + auto-trade BOTH</button><button class=d onclick=both('stop')>■ Stop BOTH</button><button class=s onclick=clr()>🧹 Clear price cache</button></div>
<div class=grid id=lanes></div>
<script>
const $=i=>document.getElementById(i),LS=['light','adv'],TFS=['5m','15m','30m','1h','2h','4h'];
const post=(u,b)=>fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
const NUM=[['coins','Coins (0=ALL)'],['days','History days'],['min_trades','Min trades'],['min_wr','Min WR %'],['risk_pct','Risk %/trade'],['max_pos','Max positions'],['max_same','Max same side'],['per_coin','Methods/coin'],['top_k','Max methods (0=all)'],['paper_balance','Paper balance'],['max_loss_pct','Stop at loss %'],['interval','Check every s']];
function panel(L,t,d){return `<div class="card ${L}"><h2>${t}</h2>
<div class=row>${NUM.map(([k,n])=>`<label>${n}<input id=${L}_${k} type=number step=any value=${d[k]}></label>`).join('')}
<label>Speed<select id=${L}_fast><option value=1 ${d.fast?'selected':''}>Fast</option><option value=0 ${d.fast?'':'selected'}>Full (slow)</option></select></label>
<label>OI data<select id=${L}_use_oi><option value=0 ${d.use_oi?'':'selected'}>No</option><option value=1 ${d.use_oi?'selected':''}>Yes (30d)</option></select></label>
<label>Auto trade while scan<select id=${L}_auto><option value=1 ${d.auto?'selected':''}>Yes</option><option value=0 ${d.auto?'':'selected'}>No</option></select></label></div>
<div class="row tfs" style="margin-top:8px">${TFS.map(x=>`<label><input type=checkbox value=${x} ${d.tfs.includes(x)?'checked':''}>${x}</label>`).join('')}<label><input id=${L}_resume type=checkbox>Resume old scan</label></div>
<div class=row style="margin-top:10px"><button onclick="act('${L}','scan')">▶ Scan</button><button class=s onclick="act('${L}','sstop')">■ Stop scan</button><button onclick="act('${L}','bstart')">▶ Bot only</button><button class=d onclick="act('${L}','bstop')">■ Stop bot</button><button class=s onclick="act('${L}','reset')">♻️ Reset</button></div>
<div class=bar><i id=${L}_pb></i></div><div class=m id=${L}_sm>idle</div>
<div class=kpi id=${L}_kpi></div>
<h3>Open positions</h3><div class=tw><table id=${L}_pt></table></div>
<details><summary>Closed trades</summary><div class=tw><table id=${L}_ct></table></div></details>
<details><summary>Best methods (<span id=${L}_nr>0</span>)</summary><div class=tw><table id=${L}_rt></table></div></details>
<details><summary>Log</summary><pre id=${L}_lg></pre></details></div>`}
function cfg(L){const o={};NUM.forEach(([k])=>o[k]=+$(L+'_'+k).value);o.fast=$(L+'_fast').value=='1';o.use_oi=$(L+'_use_oi').value=='1';o.auto=$(L+'_auto').value=='1';
o.resume=$(L+'_resume').checked;o.tfs=[...document.querySelectorAll('#'+L+'_pb')[0].closest('.card').querySelectorAll('.tfs input[type=checkbox]')].filter(x=>!x.id&&x.checked).map(x=>x.value);return o}
async function act(L,a){const c=cfg(L);
if(a=='scan')await post(`/api/${L}/scan`,c);else if(a=='sstop')await post(`/api/${L}/scan/stop`);else if(a=='bstart')await post(`/api/${L}/bot/start`,c);else if(a=='bstop')await post(`/api/${L}/bot/stop`);
else if(a=='reset'){if(!confirm('Is lane ka sab kuch (results, paper account, history) delete hoga. Pakka?'))return;const r=await(await post(`/api/${L}/reset`)).json();alert(r.msg)}}
async function both(w){for(const L of LS){if(w=='scan'){const c=cfg(L);c.auto=true;await post(`/api/${L}/scan`,c)}else{await post(`/api/${L}/scan/stop`);await post(`/api/${L}/bot/stop`)}}}
async function clr(){if(!confirm('Downloaded price data delete karun? (Dobara download hoga)'))return;const r=await(await post('/api/cache/clear')).json();alert(r.msg)}
const col=v=>v>0?'g':'r';
const spark=c=>{if(!c||c.length<2)return'';const mn=Math.min(0,...c),mx=Math.max(0,...c),w=70,h=22,p=c.map((v,i)=>(i*w/(c.length-1)).toFixed(1)+','+(h-(v-mn)/((mx-mn)||1)*h).toFixed(1)).join(' ');return `<svg width=${w} height=${h}><polyline points="${p}" fill=none stroke="${c[c.length-1]>0?'#22c55e':'#ef4444'}" stroke-width=1.5 /></svg>`};
function tbl(h,rows){return '<tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}
const NUMR=[['interval','Check every s'],['min_score','Min news score'],['tech_need','Indicator votes (of 13)'],['react_atr','Move needed (ATR)'],['vol_x','Volume x'],['window','Wait window min'],['max_age','Ignore news older min'],['risk_pct','Risk %/trade'],['max_pos','Max positions'],['sl','SL x ATR'],['rr','R:R'],['hold','Hold hours'],['paper_balance','Paper balance'],['max_loss_pct','Stop at loss %'],['move_pct','Move alert %'],['fund_thr','Funding filter']];
const SRCS=[['src_bin','Binance announcements'],['src_rss','Crypto news RSS'],['src_move','Move detector'],['src_fund','Funding extremes'],['trade_moves','Trade moves too']];
let RD={};
function panelR(t,d){RD=d;return `<div class="card radar"><h2>${t}</h2>
<div class=m style="font-size:12px;margin-bottom:8px">News akela trade nahi karta: pehle 13 indicators + price reaction + volume confirm hona chahiye. Har event ka 1h/4h/24h baad ka result "Study" mein jama hota hai - kuch din baad dekho ki news ka asar sach mein tika ya nahi.</div>
<div class=row>${NUMR.map(([k,n])=>`<label>${n}<input id=radar_${k} type=number step=any value=${d[k]}></label>`).join('')}
${SRCS.map(([k,n])=>`<label style="flex-direction:row;align-items:center;gap:4px;color:var(--t)"><input id=radar_${k} type=checkbox ${d[k]?'checked':''} style="width:auto">${n}</label>`).join('')}</div>
<div class=row style="margin-top:10px"><button class=o onclick="ract('start')">▶ Start radar</button><button class=d onclick="ract('stop')">■ Stop</button><button class=s onclick="ract('reset')">♻️ Reset</button></div>
<div class=m id=radar_sm style="margin-top:8px">idle</div><div id=radar_src class=m style="font-size:11.5px;margin-top:4px"></div><div class=kpi id=radar_kpi></div>
<h3>Open positions</h3><div class=tw><table id=radar_pt></table></div>
<details open><summary>Live event feed (latest 60)</summary><div class=tw><table id=radar_ev></table></div></details>
<details open><summary>📊 Study: kya news ka asar sach mein tika? (direction-adjusted % return)</summary><div class=tw><table id=radar_st></table></div></details>
<details><summary>Closed trades</summary><div class=tw><table id=radar_ct></table></div></details>
<details><summary>Log</summary><pre id=radar_lg></pre></details></div>`}
function cfgR(){const o=Object.assign({},RD);NUMR.forEach(([k])=>o[k]=+$('radar_'+k).value);SRCS.forEach(([k])=>o[k]=$('radar_'+k).checked);return o}
async function ract(a){if(a=='start')await post('/api/radar/bot/start',cfgR());else if(a=='stop')await post('/api/radar/bot/stop');else{if(!confirm('Radar ka sab kuch (events, study, paper account) delete hoga. Pakka?'))return;const r=await(await post('/api/radar/reset')).json();alert(r.msg)}}
const fmt=a=>a[0]?`${a[1]}% / ${a[2]}% <span class=m>(n=${a[0]})</span>`:'-';
const sv=v=>v==null?'-':`<span class=${col(v)}>${v}</span>`;
function radarTick(R){if(!R)return;const b=R.bot;
$('radar_sm').textContent=`radar: ${b.msg} · pending setups: ${R.pending}`+(R.fng?` · Fear&Greed ${R.fng[0]} (${R.fng[1]})`:'');
$('radar_src').innerHTML='Sources: '+Object.entries(R.srcs).map(([k,v])=>`<span class=${v.ok?'g':'r'}>${k}${v.ok?'':' ✗'}</span>`).join(' · ')+(Object.values(R.srcs).some(v=>!v.ok)?' <span class=m>(✗ = abhi data nahi aaya, baaki chalte rahenge)</span>':'');
const w=b.closed.filter(p=>p.pnl>0).length,n=b.closed.length,pnl=b.balance-b.start_balance;
$('radar_kpi').innerHTML=`<span>Balance <b>${(+b.balance).toFixed(2)}</b></span><span>PnL <b class=${col(pnl)}>${pnl.toFixed(2)}</b></span><span>Closed <b>${n}</b></span><span>Live win rate <b>${n?(100*w/n).toFixed(0)+'%':'-'}</b></span><span>Open <b>${b.positions.length}</b></span>`;
$('radar_pt').innerHTML=tbl(['Coin','Side','Entry','SL','TP','Study win rate','Trigger','R:R','Qty'],b.positions.map(p=>[p.symbol,p.side,p.entry,p.sl,p.tp,p.wr!=null?`<b class=g>${p.wr}%</b> <span class=m>(n=${p.n})</span>`:'<span class=m>data jama ho raha hai</span>',p.desc+(p.note?'<br><span class=m>'+p.note+'</span>':''),p.rr,p.qty]));
$('radar_ct').innerHTML=tbl(['Coin','Side','Result','PnL','Trigger','Time'],b.closed.slice(0,40).map(p=>[p.symbol,p.side,p.result,`<span class=${col(p.pnl)}>${p.pnl}</span>`,(p.desc||p.strat)+(p.note?' · '+p.note:''),p.closed]));
$('radar_ev').innerHTML=tbl(['Time','Type','Coin','Dir','Score','Headline / trigger','Status','1h %','4h %','24h %'],R.events.map(e=>[new Date(e.t*1000).toLocaleTimeString(),e.type,e.sym,e.dir>0?'<span class=g>▲</span>':'<span class=r>▼</span>',e.score,e.title+(e.why?'<br><span class=m>'+e.why+'</span>':''),e.status,sv(e.r1),sv(e.r4),sv(e.r24)]));
$('radar_st').innerHTML=tbl(['Event type','Dir','Events','After 1h: hit / avg','After 4h: hit / avg','After 24h: hit / avg'],R.stats.map(s=>[s.type,s.dir,s.n,fmt(s.h1),fmt(s.h4),fmt(s.h24)]));
$('radar_lg').textContent=b.log.join('\\n')}
let built=false;
async function tick(){try{const d=await(await fetch('/api/status')).json();
if(!built){$('lanes').innerHTML=LS.map(L=>panel(L,d.titles[L],d.defaults[L])).join('')+panelR(d.titles.radar,d.defaults.radar);built=true}
for(const L of LS){const l=d.lanes[L],s=l.scan,b=l.bot;
$(L+'_pb').style.width=(s.total?100*s.done/s.total:0)+'%';$(L+'_sm').textContent=`scan: ${s.msg} · ${s.done}/${s.total} · ${l.n_results} methods · bot: ${b.msg}`;
const w=b.closed.filter(p=>p.pnl>0).length,n=b.closed.length,pnl=b.balance-b.start_balance;
$(L+'_kpi').innerHTML=`<span>Balance <b>${(+b.balance).toFixed(2)}</b></span><span>PnL <b class=${col(pnl)}>${pnl.toFixed(2)}</b></span><span>Closed <b>${n}</b></span><span>Live win rate <b>${n?(100*w/n).toFixed(0)+'%':'-'}</b></span><span>Open <b>${b.positions.length}</b></span>`;
$(L+'_pt').innerHTML=tbl(['Coin','Side','Entry','SL','TP','Win rate','Method','R:R','Qty'],b.positions.map(p=>[p.symbol,p.side,p.entry,p.sl,p.tp,p.wr!=null?`<b class=g>${p.wr}%</b> <span class=m>(safe ${p.wr_low??'-'}%, n=${p.n}${p.pf!=null?', PF '+p.pf:''})</span>`:'-',p.desc+' · '+p.tf+(p.note?'<br><span class=m>'+p.note+'</span>':''),p.rr,p.qty]));
$(L+'_ct').innerHTML=tbl(['Coin','Side','Result','PnL','Win rate','Method','Time'],b.closed.slice(0,40).map(p=>[p.symbol,p.side,p.result,`<span class=${col(p.pnl)}>${p.pnl}</span>`,p.wr!=null?p.wr+'%':'-',(p.desc||p.strat)+' · '+p.tf,p.closed]));
$(L+'_nr').textContent=l.n_results;
$(L+'_rt').innerHTML=tbl(['#','Coin','TF','Method','Filter','SL×ATR','R:R','WR','Safe WR','PF','MaxDD(R)','Trades','Folds','Meta WR','Curve'],l.results.map((r,i)=>[i+1,r.symbol,r.tf,r.strat+' '+JSON.stringify(r.params).replace(/[{}"]/g,''),['-','HTF','HTF+Vol+BTC'][r.cf],r.sl,r.rr,`<b class=g>${r.wr}%</b>`,r.wr_low+'%',r.pf,r.dd,r.n,r.folds,r.meta?`<b class=g>${r.wr_meta}%</b> (${r.n_meta})`:'-',spark(r.curve)]));
$(L+'_lg').textContent=b.log.join('\\n')}radarTick(d.lanes.radar)}catch(e){}}
setInterval(tick,2000);tick();
</script></body></html>"""


if __name__ == "__main__":
    for L in LN.values():
        d = L.load()
        if d and d.get("was_running") and d.get("cfg"):  # app was killed -> auto resume that lane's paper bot
            threading.Thread(target=L.bot_worker, args=(d["cfg"],), daemon=True).start()
    for f in glob.glob(CACHE + "/*.npy"):  # drop price data older than 3 days
        try:
            if time.time() - os.path.getmtime(f) > 3 * 86400:
                os.remove(f)
        except Exception:
            pass
    app.run(host="0.0.0.0", port=5000, threaded=True)
