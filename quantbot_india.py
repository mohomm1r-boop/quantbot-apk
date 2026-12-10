#!/usr/bin/env python3
"""
QuantBot INDIA (NSE) - scan -> backtest -> rank -> PAPER trade
Same engine as the Binance version, adapted for Indian stocks:
  * ONE bot, TWO independent lanes (own scan, own results, own paper account, own files)
      LIGHT    : relaxed rules  -> many simple trades
      ADVANCED : strict rules   -> walk-forward + confluence + 13-indicator combo votes + ML filter
  * Data  : Yahoo Finance public chart API (free, no key)  | Stock lists: NSE official CSV files
  * Hours : NSE 09:15-15:30 IST. Intraday trades are auto square-off at 15:15 (like MIS). 1d trades = delivery swing (long only).
Run:  pip install flask requests numpy   ->   python quantbot_india.py   ->   http://localhost:5000
"""
import os, time, json, threading, glob, math, re, csv, io
from urllib.parse import quote
import numpy as np
import requests
from flask import Flask, jsonify, request

CACHE = "cache"
os.makedirs(CACHE, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
      "Accept": "*/*"}
YH = "https://query1.finance.yahoo.com/v8/finance/chart/"
YGAP = 1.6  # Yahoo allows ~2000 requests/hour per IP -> one request every 1.6 s (shared by both lanes)
MKT = "^NSEI"  # Nifty 50 index = market-regime filter (replaces the BTC filter of the crypto version)
IST = 19800  # seconds
TF_MS = {"5m": 300000, "15m": 900000, "30m": 1800000, "1h": 3600000, "1d": 86400000}
BAR_MIN = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}
BPD = {"5m": 75, "15m": 25, "30m": 13, "1h": 7, "1d": 1}  # bars per trading day
SESSION_MS = 22500000  # 6h15m
HOLD = {"5m": 48, "15m": 25, "30m": 13, "1h": 7, "1d": 20}  # max bars to hold (intraday = whole session)
MAXD = {"5m": 58, "15m": 58, "30m": 58, "1h": 720, "1d": 3000}  # Yahoo history limits
LIVE_DAYS = {"5m": 12, "15m": 35, "30m": 55, "1h": 120, "1d": 900}
YINT = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "60m", "1d": "1d"}
FEE_INTRA, FEE_DAILY = 0.0010, 0.0030  # round-trip brokerage+STT+charges+slippage estimate (intraday / delivery)
OPEN_MIN, CLOSE_MIN, SQUARE_MIN, LAST_ENTRY_MIN = 555, 930, 915, 885  # 09:15, 15:30, 15:15, 14:45
S = requests.Session()
_last, _gl = [0.0], threading.Lock()


# ================================================================== time helpers (IST)
def tod_min(ts):
    t = time.gmtime(ts + IST)
    return t.tm_hour * 60 + t.tm_min


def is_weekday(ts):
    return time.gmtime(ts + IST).tm_wday < 5


def market_open(ts=None):
    ts = time.time() if ts is None else ts
    return is_weekday(ts) and OPEN_MIN <= tod_min(ts) < CLOSE_MIN


def day_id(ts):
    return int((ts + IST) // 86400)


def squareoff_epoch(ts):  # today 15:15 IST as epoch seconds
    return day_id(ts) * 86400 - IST + SQUARE_MIN * 60


# ================================================================== data (Yahoo + NSE lists)
def get(url, params=None, gap=0.3, headers=None):
    for i in range(4):
        with _gl:  # global throttle shared by both lanes
            w = gap - (time.time() - _last[0])
            if w > 0:
                time.sleep(w)
            _last[0] = time.time()
        try:
            r = S.get(url, params=params, headers=headers or UA, timeout=25)
        except Exception:
            time.sleep(2)
            continue
        if r.status_code == 200:
            try:
                return r.json()
            except Exception:
                return None
        if r.status_code == 404:
            return None
        if r.status_code in (429, 999):
            time.sleep(20 * (i + 1))
        else:
            time.sleep(2)
    return None


def ysym(sym):
    return sym if sym.startswith("^") else sym + ".NS"


def safe(sym):
    return re.sub(r"[^A-Za-z0-9_-]", "_", sym)


def tf_days(tf, days):  # clamp to what Yahoo really provides
    if tf == "1d":
        return int(min(max(days, 1500), MAXD["1d"]))
    return int(min(days, MAXD[tf]))


def ychart(sym, tf, p1, p2):
    j = get(YH + quote(ysym(sym), safe="^"), {"interval": YINT[tf], "period1": int(p1), "period2": int(p2),
                                             "includePrePost": "false"}, gap=YGAP)
    try:
        r = j["chart"]["result"][0]
        q = r["indicators"]["quote"][0]
        a = np.array([r["timestamp"], q["open"], q["high"], q["low"], q["close"], q["volume"]], dtype=float).T
    except Exception:
        return None
    a = a[np.isfinite(a[:, 1:5]).all(1)]
    if len(a) == 0:
        return None
    a[:, 5] = np.nan_to_num(a[:, 5])
    a[:, 0] *= 1000
    return a


def yquote(sym):
    j = get(YH + quote(ysym(sym), safe="^"), {"interval": "1d", "range": "1d"}, gap=YGAP)
    try:
        return float(j["chart"]["result"][0]["meta"]["regularMarketPrice"])
    except Exception:
        return None


def klines(sym, tf, days, max_age=6 * 3600):
    days = tf_days(tf, days)
    f = f"{CACHE}/{safe(sym)}_{tf}_{days}.npy"
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < max_age:
        try:
            return np.load(f)
        except Exception:
            pass
    now = time.time()
    a = ychart(sym, tf, now - days * 86400, now + 86400)
    if a is None or len(a) < 50:
        return None
    tmp = f[:-4] + ".tmp.npy"
    np.save(tmp, a)
    os.replace(tmp, f)
    return a


NIFTY50_FALLBACK = ("RELIANCE TCS HDFCBANK ICICIBANK INFY BHARTIARTL ITC SBIN LT HINDUNILVR KOTAKBANK AXISBANK BAJFINANCE MARUTI "
                    "SUNPHARMA TITAN ULTRACEMCO ASIANPAINT NTPC ONGC POWERGRID TATAMOTORS TATASTEEL WIPRO HCLTECH M&M ADANIENT "
                    "ADANIPORTS COALINDIA JSWSTEEL NESTLEIND TECHM BAJAJFINSV GRASIM HINDALCO CIPLA DRREDDY EICHERMOT BRITANNIA "
                    "APOLLOHOSP DIVISLAB HEROMOTOCO INDUSINDBK SBILIFE HDFCLIFE TATACONSUM BPCL SHRIRAMFIN TRENT BEL BAJAJ-AUTO").split()
NSE_IDX = "https://nsearchives.nseindia.com/content/indices/"
UNIVERSES = {"nifty50": NSE_IDX + "ind_nifty50list.csv", "nifty100": NSE_IDX + "ind_nifty100list.csv",
             "nifty200": NSE_IDX + "ind_nifty200list.csv", "nifty500": NSE_IDX + "ind_nifty500list.csv",
             "midcap150": NSE_IDX + "ind_niftymidcap150list.csv", "smallcap250": NSE_IDX + "ind_niftysmallcap250list.csv",
             "all": "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"}


def load_universe(name):
    """list of NSE symbols. 'custom' = your own universe.txt (one symbol per line). Cached 7 days."""
    if name == "custom":
        try:
            with open("universe.txt") as fh:
                return [x.strip().upper() for x in fh if x.strip() and not x.startswith("#")]
        except Exception:
            return []
    f = f"{CACHE}/universe_{name}.txt"
    if os.path.exists(f) and time.time() - os.path.getmtime(f) < 7 * 86400:
        with open(f) as fh:
            return fh.read().split()
    syms = []
    try:
        r = S.get(UNIVERSES.get(name, UNIVERSES["nifty500"]), headers=UA, timeout=40)
        r.raise_for_status()
        for row in csv.DictReader(io.StringIO(r.text)):
            row = {(k or "").strip().upper(): (v or "").strip() for k, v in row.items()}
            if row.get("SYMBOL") and row.get("SERIES", "EQ") == "EQ":
                syms.append(row["SYMBOL"])
    except Exception:
        pass
    if syms:
        with open(f, "w") as fh:
            fh.write("\n".join(syms))
        return syms
    if os.path.exists(f):  # stale cache is better than nothing
        with open(f) as fh:
            return fh.read().split()
    return NIFTY50_FALLBACK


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


def mm(x, key, fn):  # per-stock memo so heavy indicators are computed once
    if key not in x._m:
        x._m[key] = fn()
    return x._m[key]


class Ctx:
    def __init__(s, t, o, h, l, c, v, tf, htf=None, mkt=None):
        s.t, s.o, s.h, s.l, s.c, s.v, s.tf = t, o, h, l, c, v, tf
        pc = np.roll(c, 1)
        pc[0] = c[0]
        tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
        s.atr = sma(tr, 14)
        s.tr, s._m = tr, {}
        s.htf = htf if htf is not None else np.zeros(len(c))
        s.mkt = mkt if mkt is not None else np.zeros(len(c))
        s.hh, s.hm = htf is not None, mkt is not None
        s.vr = v / np.nan_to_num(sma(v, 20), nan=1e18)
        s._e, s._f = {}, None
        s.intra = tf != "1d"  # intraday = square-off same day (MIS); 1d = swing, long only
        s.fee = FEE_INTRA if s.intra else FEE_DAILY
        s.H = HOLD[tf]
        s.barmin = BAR_MIN.get(tf, 0)
        ti = (t + IST * 1000).astype(np.int64)
        s.day = ti // 86400000
        s.tod = (ti % 86400000) // 60000
        s.valid = (s.tod + s.barmin <= SQUARE_MIN) if s.intra else np.ones(len(c), bool)

    def entry_ok(s, idx):  # intraday: signal must leave room to enter the SAME day, no entries after 14:45
        if not s.intra or len(idx) == 0:
            return idx
        idx = idx[idx + 1 < len(s.c)]
        return idx[(s.day[idx + 1] == s.day[idx]) & (s.tod[idx] + s.barmin <= LAST_ENTRY_MIN)]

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
        """confluence: 1 = higher-timeframe trend agrees, 2 = + volume above average + Nifty not opposing"""
        sig = sig.copy()
        if lvl >= 1 and s.hh:
            sig[sig * s.htf <= 0] = 0
        if lvl >= 2:
            sig[s.vr < 1.0] = 0
            if s.hm:
                sig[sig * s.mkt < 0] = 0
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
            hr = (s.tod / 60.0) / 24 * 2 * np.pi
            s._f = dict(signed=np.c_[r14, d50, sl, r3, bb, s.htf, s.mkt], plain=np.c_[vol, vr, np.sin(hr), np.cos(hr)])
        return s._f

    def X(s, ix, sd):  # meta-model features for signal bars ix with side sd (+1/-1)
        f = s.feats()
        sd = np.asarray(sd, dtype=float)
        return np.nan_to_num(np.c_[f["signed"][ix] * sd[:, None], f["plain"][ix], sd])

    def states(s):  # 13 indicator "opinions": +1 bullish / -1 bearish / 0 neutral
        return mm(s, ("states",), lambda: _states(s))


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
        sv = sma(x.v, n)
        return np.where(np.isfinite(sv) & (sv > 0), sma(tp * x.v, n) / np.maximum(sv, 1e-12), x.c)
    return mm(x, ("vwap", n), f)


def obv_arr(x):
    return mm(x, ("obv",), lambda: np.cumsum(np.sign(np.diff(x.c, prepend=x.c[0])) * x.v))


def ichi_arrays(x):  # cloud shifted 26 bars forward -> at bar i only data up to i-26 is used (no lookahead)
    def f():
        ten = (rmax(x.h, 9) + rmin(x.l, 9)) / 2
        kij = (rmax(x.h, 26) + rmin(x.l, 26)) / 2
        sa, sb = (ten + kij) / 2, (rmax(x.h, 52) + rmin(x.l, 52)) / 2
        n = len(x.c)
        sa_s, sb_s = np.full(n, np.nan), np.full(n, np.nan)
        sa_s[26:], sb_s[26:] = sa[:-26], sb[:-26]
        top, bot = np.fmax(sa_s, sb_s), np.fmin(sa_s, sb_s)
        return ten, kij, np.where(x.c > top, 1.0, np.where(x.c < bot, -1.0, 0.0))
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


# ---- higher-timeframe trend helpers
HTF = {"5m": "1h", "15m": "1h", "30m": "1h", "1h": "1d", "1d": None}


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


# ---- COMBINATION strategies: one indicator fires (trigger), a committee of other indicators must agree (vote)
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
}
_full = [dict(t=t, set=st, need=nd) for t in ("ema", "macd", "st", "donch", "squeeze", "rsi50")
         for st, nds in (("trend", (3, 4)), ("momentum", (3, 4)), ("all", (4, 6))) for nd in nds]
_lite = [dict(t=t, set=st, need=nd) for t in ("ema", "macd", "st") for st, nd in (("trend", 3), ("momentum", 3), ("all", 5))]
STRATS_FULL = dict(BASE, **{"Combo Vote": (s_combo, _full)})
STRATS_LITE = dict(BASE, **{"Combo Vote": (s_combo, _lite)})
EXITS = [(sl, rr) for sl in (1.0, 1.5, 2.0) for rr in (1.0, 1.5, 2.0)]
EXITS_FAST = [(1.5, 1.0), (1.5, 1.5), (2.0, 1.5)]


def rules(sg, tf, allow_short):  # Indian cash market: swing (1d) = long only; intraday short only if allowed (MIS)
    if tf == "1d" or not allow_short:
        sg = sg.copy()
        sg[sg < 0] = 0
    return sg


# ================================================================== backtest engine
def cooldown(idx, gap):
    out, last = [], -10 ** 9
    for i in idx:
        if i - last >= gap:
            out.append(i)
            last = i
    return np.array(out, dtype=int)


def simulate(x, idx, sg, sl_m, rr):
    H, n = x.H, len(x.c)
    ok = (idx + H + 1 < n) & np.isfinite(x.atr[idx]) & (x.atr[idx] > 0)
    idx = idx[ok]
    if len(idx) == 0:
        return idx, np.array([])
    sd = sg[idx]
    entry = x.o[idx + 1]
    risk = sl_m * x.atr[idx]
    sl = entry - sd * risk
    tp = entry + sd * risk * rr
    pos = idx[:, None] + np.arange(1, H + 1)
    hi, lo = x.h[pos], x.l[pos]
    same = ((x.day[pos] == x.day[idx][:, None]) & x.valid[pos]) if x.intra else np.ones(pos.shape, bool)
    long = (sd > 0)[:, None]
    slh = np.where(long, lo <= sl[:, None], hi >= sl[:, None]) & same
    tph = np.where(long, hi >= tp[:, None], lo <= tp[:, None]) & same
    big = H + 1
    fs = np.where(slh.any(1), slh.argmax(1), big)
    ft = np.where(tph.any(1), tph.argmax(1), big)
    k = np.maximum(same.sum(1), 1)  # intraday: forced exit at the last bar before 15:15
    r_to = (x.c[idx + k] - entry) * sd / risk
    r = np.where(ft < fs, rr, np.where(fs < big, -1.0, r_to))  # tie -> SL first (conservative)
    r = r - x.fee * entry / risk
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
    tr_m, te_m = ix < cut - x.H, ix >= cut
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
    full = ix < n - x.H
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
             mkt=bool(x.hm), n=nw, wr=round(wr, 1), wr_low=round(lb, 1),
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


def analyze(strats, sym, tf, days, min_tr, fast, mode, min_wr, use_meta, min_turn, allow_short):
    """returns (entries, illiquid_flag)"""
    a = klines(sym, tf, days)
    if a is None or len(a) < (600 if mode == "strict" else 400):
        return [], a is None
    a = a[:-1]
    t, o, h, l, c, v = a.T
    n = len(c)
    k20 = 20 * BPD[tf]
    if sym != MKT and min_turn > 0 and len(c) > k20 and float((c[-k20:] * v[-k20:]).sum() / 20) < min_turn:
        return [], True  # too illiquid (avg daily turnover below limit)
    hf = HTF.get(tf)
    hk = get_htf(sym, tf, days)
    mk = get_htf(MKT, tf, days) if (sym != MKT and hk is not None) else None
    htf = align_htf(t, tf, hk, hf) if hk is not None else None
    mkt = align_htf(t, tf, mk, hf) if mk is not None else None
    x = Ctx(t, o, h, l, c, v, tf, htf, mkt)
    if htf is None:
        levels = (0,)
    elif mode == "relaxed":
        levels = (0, 1)
    else:
        levels = (1, 2) if fast else (0, 1, 2)
    exits = EXITS_FAST if fast else EXITS
    combos = []
    for name, (fn, grid) in strats.items():
        for p in grid:
            sg0 = rules(fn(x, p), tf, allow_short)
            for lv in levels:
                sg = x.cf(sg0, lv) if lv else sg0
                idx = x.entry_ok(cooldown(np.nonzero(sg)[0], 3))
                if len(idx) < min_tr:
                    continue
                for sl_m, rr in exits:
                    ix, r = simulate(x, idx, sg, sl_m, rr)
                    if len(r) == 0:
                        continue
                    rec = dict(strat=name, params=p, cf=lv, sl=sl_m, rr=rr)
                    combos.append((rec, ix.astype(np.int32), r.astype(np.float32), sg[ix].astype(np.int8)))
    out = []
    need = max(10, int(min_tr * 0.3)) if mode == "strict" else max(6, int(min_tr * 0.25))
    if mode == "strict":  # rolling walk-forward: pick on past data, trade the NEXT unseen chunk, repeat
        K = 6
        bnd = [n * k // K for k in range(K + 1)]
        oos, fm = [], []
        for k in range(2, K):
            b = best_combo(combos, bnd[k] - x.H, need)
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
            fb = best_combo(combos, n - x.H, need)
            if (fb and len(ro) >= max(12, int(min_tr * 0.4)) and ro.mean() > 0 and pf >= 1.1
                    and (ro > 0).mean() * 100 > min_wr and fpos >= max(2, len(fm) - 1)):
                rec, ix, r, sd = combos[fb[1]]
                e = entry(sym, tf, rec, x, ro, r[ix < n - x.H], f"{fpos}/{len(fm)}")
                add_meta(e, x, ix, r, sd, n, use_meta)
                out.append(e)
    else:  # relaxed: 70% train / 30% unseen test, win-rate above min_wr, up to 3 different methods per stock
        split = int(n * 0.7)
        cands = []
        for rec, ix, r, sd in combos:
            rt, ro = r[ix < split - x.H], r[ix >= split]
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
    return out, False


# ================================================================== live data / signal (same rules as backtest)
_KC = {}


def live_k(sym, tf, ttl=20):
    k = (sym, tf)
    e = _KC.get(k)
    if e and time.time() - e[0] < ttl:
        return e[1]
    now = time.time()
    a = ychart(sym, tf, now - LIVE_DAYS[tf] * 86400, now + 3600)
    if a is None:
        return None
    end = a[-1, 0] + (SESSION_MS if tf == "1d" else TF_MS[tf])
    if now * 1000 < end:  # last bar still forming -> drop it
        a = a[:-1]
    _KC[k] = (time.time(), a)
    return a


def last_price(sym):
    return yquote(sym)


def live_signal(r, lane):
    tf, sym = r["tf"], r["symbol"]
    a = live_k(sym, tf, 20)
    if a is None or len(a) < 300:
        return None
    t, o, h, l, c, v = a.T
    hf = HTF.get(tf)
    htf = mkt = None
    if r.get("cf", 0) >= 1 and hf:
        ttl = 600 if hf == "1h" else 3600
        ha = live_k(sym, hf, ttl)
        if ha is None or len(ha) < 120:
            return None
        htf = align_htf(t, tf, htf_trend_arr(ha), hf)
        if sym != MKT and r.get("mkt"):
            ma = live_k(MKT, hf, ttl)
            if ma is None or len(ma) < 120:
                return None
            mkt = align_htf(t, tf, htf_trend_arr(ma), hf)
    x = Ctx(t, o, h, l, c, v, tf, htf, mkt)
    cfg = lane.bot.get("cfg") or {}
    sg = rules(lane.spec["strats"][r["strat"]][0](x, r["params"]), tf, cfg.get("allow_short", True))
    if r.get("cf"):
        sg = x.cf(sg, r["cf"])
    side = int(sg[-1])
    if side and tf != "1d" and (x.tod[-1] + x.barmin > LAST_ENTRY_MIN or len(sg) < 2):
        side = 0
    if side and r.get("meta"):
        pr = float(predict(r["meta"], x.X(np.array([len(c) - 1]), np.array([side])))[0])
        if pr < r["meta"]["thr"]:
            return 0, 0.0, float(t[-1]), float(c[-1])
    return side, float(x.atr[-1]), float(t[-1]), float(c[-1])


def desc(r):
    p = ",".join(f"{k}={v}" for k, v in r["params"].items() if k != "tr")
    f = {0: "", 1: " +HTF", 2: " +HTF+Vol+Nifty"}.get(r.get("cf", 0), "")
    return f"{r['strat']} ({p}){f}"


# ================================================================== lanes (own scan, results, paper account, files)
LANES = {
    "light": dict(title="⚡ LIGHT — simple paper trades (NSE)", strats=STRATS_LITE, mode="relaxed", meta=False,
                  cfg=dict(universe="nifty500", stocks=0, days=180, min_trades=15, min_wr=50, min_turn=2, fast=True,
                           tfs=["15m", "1h"], risk_pct=0.5, max_pos=10, max_same=6, per_coin=2, top_k=60, interval=60,
                           paper_balance=100000, max_loss_pct=20, leverage=5, allow_short=True, auto=True)),
    "adv": dict(title="🎯 ADVANCED — strict, accuracy first (NSE)", strats=STRATS_FULL, mode="strict", meta=True,
                cfg=dict(universe="all", stocks=0, days=720, min_trades=30, min_wr=55, min_turn=2, fast=True,
                         tfs=["1h", "1d", "15m"], risk_pct=1, max_pos=5, max_same=3, per_coin=2, top_k=40, interval=60,
                         paper_balance=100000, max_loss_pct=15, leverage=5, allow_short=True, auto=True)),
}


class Lane:
    def __init__(s, key, spec):
        s.key, s.spec = key, spec
        s.lock = threading.RLock()
        s.gen = 0
        s.scan = dict(running=False, stop=False, done=0, total=0, msg="idle", found=0)
        s.results, s.illiq = [], set()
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
                s.results = [z for z in json.load(fh) if "curve" in z and "mkt" in z]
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
        sc.update(running=True, stop=False, done=0, found=0, msg="NSE stock list la raha hoon...")
        if cfg.get("auto") and not s.bot["running"]:
            threading.Thread(target=s.bot_worker, args=(cfg,), daemon=True).start()
        syms = load_universe(cfg.get("universe", "nifty500"))
        if int(cfg.get("stocks", 0)) > 0:
            syms = syms[:int(cfg["stocks"])]
        if not syms:
            sc.update(running=False, msg="stock list nahi mili (internet check karo ya universe.txt banao)")
            return
        tfs = cfg["tfs"]
        key = (f"v7|{cfg.get('universe')}|{cfg.get('min_wr')}|{cfg.get('stocks')}|{cfg['days']}|{cfg['min_trades']}|"
               f"{cfg.get('min_turn')}|{cfg.get('fast')}|{cfg.get('allow_short')}|{','.join(tfs)}")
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
        s.illiq = set()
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
                if sym in s.illiq:  # illiquid stock: skip its remaining timeframes
                    done.add((sym, tf))
                    sc["done"] = len(done)
                    continue
                sc["msg"] = f"{sym} {tf}"
                try:
                    out, illiq = analyze(s.spec["strats"], sym, tf, int(cfg["days"]), int(cfg["min_trades"]),
                                         bool(cfg.get("fast", True)), s.spec["mode"], float(cfg.get("min_wr", 50)),
                                         s.spec["meta"], float(cfg.get("min_turn", 2)) * 1e7, bool(cfg.get("allow_short", True)))
                    if illiq:
                        s.illiq.add(sym)
                    res += out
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
        b, tf = s.bot, r["tf"]
        px = last_price(r["symbol"])
        risk = r["sl"] * atr
        if not px or risk <= 0:
            return
        lev = 1.0 if tf == "1d" else float(cfg.get("leverage", 5))
        qty = int(min(b["balance"] * cfg["risk_pct"] / 100 / risk, b["balance"] * lev * 0.9 / px))
        if qty < 1:
            s.log(f"skip {r['symbol']}: 1 share bhi afford nahi (risk/leverage)")
            return
        f = lambda v: round(round(v / 0.05) * 0.05, 2)
        now = time.time()
        pos = dict(id=int(now * 1000), symbol=r["symbol"], side="LONG" if side > 0 else "SHORT", tf=tf,
                   strat=r["strat"], desc=desc(r), key=f"{r['symbol']}|{tf}|{r['strat']}", qty=qty, entry=f(px),
                   sl=f(px - side * risk), tp=f(px + side * risk * r["rr"]), risk_amt=qty * risk, rr=r["rr"],
                   wr=r.get("wr"), wr_low=r.get("wr_low"), n=r.get("n"), pf=r.get("pf"),
                   fee=FEE_DAILY if tf == "1d" else FEE_INTRA, t=now,
                   exit_at=squareoff_epoch(now) if tf != "1d" else now + HOLD["1d"] * 1.45 * 86400)
        with s.lock:
            b["positions"].append(pos)
        s.log(f"OPEN {pos['side']} {pos['symbol']} qty={qty} entry={pos['entry']} SL={pos['sl']} TP={pos['tp']} "
              f"[{pos['desc']} {tf}] WR={r.get('wr')}% (safe {r.get('wr_low')}%)")

    def close(s, pos, result, pnl):
        pos = dict(pos, result=result, pnl=round(pnl, 2), closed=time.strftime("%H:%M:%S"))
        with s.lock:
            s.bot["positions"] = [p for p in s.bot["positions"] if p["id"] != pos["id"]]
            s.bot["closed"].insert(0, pos)
            s.bot["balance"] += pnl
        s.log(f"CLOSE {pos['symbol']} {result} pnl=₹{pnl:.2f}")

    def check_positions(s):
        for pos in list(s.bot["positions"]):
            lng = pos["side"] == "LONG"
            sd = 1 if lng else -1
            risk = abs(pos["entry"] - pos["sl"]) or 1e-9
            fee_r = pos["fee"] * pos["entry"] / risk
            unit = pos["risk_amt"]
            d = ychart(pos["symbol"], "15m" if pos["tf"] == "1d" else "1m", pos.get("chk", pos["t"]), time.time() + 3600)
            if d is None:  # no newer candles (market closed / holiday): still allow the time-exit below
                d = np.empty((0, 6))
            done, lastc = False, None
            for k in d:
                if k[0] / 1000 > pos["exit_at"]:
                    break
                lastc = k[4]
                hit_sl = k[3] <= pos["sl"] if lng else k[2] >= pos["sl"]
                hit_tp = k[2] >= pos["tp"] if lng else k[3] <= pos["tp"]
                if hit_sl or hit_tp:
                    win = hit_tp and not hit_sl
                    s.close(pos, "TP" if win else "SL", ((pos["rr"] if win else -1.0) - fee_r) * unit)
                    done = True
                    break
            if done:
                continue
            if len(d):
                pos["chk"] = d[-1, 0] / 1000
            if time.time() >= pos["exit_at"]:  # intraday square-off 15:15 / swing time-exit
                px = lastc if lastc else last_price(pos["symbol"])
                if px:
                    s.close(pos, "TIME", ((px - pos["entry"]) * sd / risk - fee_r) * unit)

    def disabled(s, key):  # kill-switch: 4 losses in the last 5 trades of the same method
        last = [z for z in s.bot["closed"] if z.get("key") == key][:5]
        return len(last) == 5 and sum(1 for z in last if z["pnl"] < 0) >= 4

    def bot_worker(s, cfg):
        b = s.bot
        if b["running"]:
            return
        b.update(running=True, msg="running", cfg=cfg)
        if b["balance"] <= 0 and not b["positions"]:
            b["balance"] = b["start_balance"] = float(cfg.get("paper_balance", 100000))
        elif not b["start_balance"]:
            b["start_balance"] = b["balance"]
        s.log(f"BOT START ({s.key}) paper balance=₹{b['balance']:.0f} open={len(b['positions'])}")
        checked, warned = {}, False
        while b["running"]:
            sleep_s = int(cfg["interval"])
            try:
                now = time.time()
                tm, wk = tod_min(now), is_weekday(now)
                mo = market_open(now)
                if b["positions"] and wk:
                    s.check_positions()
                if b["start_balance"] and b["balance"] < b["start_balance"] * (1 - cfg["max_loss_pct"] / 100):
                    s.log("MAX LOSS reached - bot stopped")
                    break
                intraday_time = mo and 570 <= tm <= LAST_ENTRY_MIN + 5  # 09:30 - 14:50
                daily_time = wk and tm >= 945  # after 15:45 -> daily bars are final
                if not (intraday_time or daily_time):
                    sleep_s = 300 if not mo else sleep_s
                    picks = []
                else:
                    picks = s.picks(cfg)
                    if not picks and not warned:
                        s.log("abhi koi method nahi (scan chal raha hai ya min WR zyada hai) - intezaar...")
                        warned = True
                    if picks:
                        warned = False
                for r in picks:
                    if not b["running"]:
                        break
                    daily = r["tf"] == "1d"
                    if daily != (daily_time and not intraday_time):
                        continue
                    if len(b["positions"]) >= int(cfg["max_pos"]) or any(z["symbol"] == r["symbol"] for z in b["positions"]):
                        continue
                    if s.disabled(f"{r['symbol']}|{r['tf']}|{r['strat']}"):
                        continue
                    ck = f"{r['symbol']}|{r['tf']}|{r['strat']}|{r.get('cf')}"
                    cur = day_id(now) if daily else int(now * 1000 // TF_MS[r["tf"]])
                    if checked.get(ck) == cur:  # this bar already evaluated
                        continue
                    s_ = live_signal(r, s)
                    if s_ is None:
                        continue
                    checked[ck] = cur
                    if s_[0] == 0:
                        continue
                    side, atr, t, _ = s_
                    bar_end = t + (SESSION_MS if daily else TF_MS[r["tf"]])
                    late = (now * 1000 - bar_end) > (20 * 3600000 if daily else TF_MS[r["tf"]] + 25 * 60000)
                    key = f"{ck}|{t}"
                    if key in b["seen"] or late:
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
            for _ in range(sleep_s):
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


LN = {k: Lane(k, v) for k, v in LANES.items()}


# ================================================================== web
app = Flask(__name__)


@app.route("/")
def index():
    return HTML


@app.route("/api/status")
def status():
    now = time.time()
    ist = time.strftime("%a %H:%M", time.gmtime(now + IST))
    return jsonify(lanes={k: v.status() for k, v in LN.items()}, titles={k: v["title"] for k, v in LANES.items()},
                   defaults={k: v["cfg"] for k, v in LANES.items()}, universes=list(UNIVERSES) + ["custom"],
                   market=dict(open=market_open(now), ist=ist))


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
<title>QuantBot India</title><style>
:root{--bg:#0b0e14;--c:#141a24;--b:#232c3b;--t:#e6edf3;--m:#8b98a9;--g:#22c55e;--r:#ef4444;--a:#3b82f6;--o:#f59e0b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--t);font:14px system-ui,sans-serif;padding:12px;max-width:1500px;margin:auto}
h1{font-size:20px;margin:6px 0 4px}h2{font-size:15px;margin:0 0 10px}h3{font-size:13px;margin:14px 0 8px;color:var(--m);text-transform:uppercase;letter-spacing:.05em}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(440px,1fr));gap:12px;align-items:start}
.card{background:var(--c);border:1px solid var(--b);border-radius:12px;padding:14px}.light{border-top:3px solid var(--o)}.adv{border-top:3px solid var(--a)}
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
<h1>🇮🇳 QuantBot India <span class=m style="font-size:12px">NSE · 2 independent paper lanes</span></h1>
<div class=m id=mkt style="margin-bottom:6px"></div>
<div class=warn>Dono lane <b>paper</b> (virtual ₹) hain: alag scan, alag result, alag account, alag files. Win-rate unseen test data pe hai (charges ke baad). Intraday trade 15:15 pe auto square-off; 1d trade = delivery (sirf long). Yahoo data thoda late ho sakta hai. Guarantee nahi.</div>
<div class=row style="margin-bottom:12px"><button class=o onclick=both('scan')>▶ Scan + auto-trade BOTH</button><button class=d onclick=both('stop')>■ Stop BOTH</button><button class=s onclick=clr()>🧹 Clear price cache</button></div>
<div class=grid id=lanes></div>
<script>
const $=i=>document.getElementById(i),LS=['light','adv'],TFS=['5m','15m','30m','1h','1d'];
const post=(u,b)=>fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b||{})});
const NUM=[['stocks','Stocks (0=all)'],['days','History days'],['min_trades','Min trades'],['min_wr','Min WR %'],['min_turn','Min turnover ₹cr/day'],['risk_pct','Risk %/trade'],['max_pos','Max positions'],['max_same','Max same side'],['per_coin','Methods/stock'],['top_k','Max methods (0=all)'],['paper_balance','Paper balance ₹'],['max_loss_pct','Stop at loss %'],['leverage','Intraday leverage'],['interval','Check every s']];
function sel(id,opts,val){return `<select id=${id}>${opts.map(([v,n])=>`<option value="${v}" ${String(v)==String(val)?'selected':''}>${n}</option>`).join('')}</select>`}
function panel(L,t,d,U){return `<div class="card ${L}"><h2>${t}</h2>
<div class=row><label>Universe${sel(L+'_universe',U.map(u=>[u,u]),d.universe)}</label>
${NUM.map(([k,n])=>`<label>${n}<input id=${L}_${k} type=number step=any value=${d[k]}></label>`).join('')}
<label>Speed${sel(L+'_fast',[[1,'Fast'],[0,'Full (slow)']],d.fast?1:0)}</label>
<label>Intraday short${sel(L+'_allow_short',[[1,'Allowed'],[0,'Long only']],d.allow_short?1:0)}</label>
<label>Auto trade while scan${sel(L+'_auto',[[1,'Yes'],[0,'No']],d.auto?1:0)}</label></div>
<div class="row tfs" style="margin-top:8px">${TFS.map(x=>`<label><input type=checkbox value=${x} ${d.tfs.includes(x)?'checked':''}>${x}</label>`).join('')}<label><input id=${L}_resume type=checkbox>Resume old scan</label></div>
<div class=row style="margin-top:10px"><button onclick="act('${L}','scan')">▶ Scan</button><button class=s onclick="act('${L}','sstop')">■ Stop scan</button><button onclick="act('${L}','bstart')">▶ Bot only</button><button class=d onclick="act('${L}','bstop')">■ Stop bot</button><button class=s onclick="act('${L}','reset')">♻️ Reset</button></div>
<div class=bar><i id=${L}_pb></i></div><div class=m id=${L}_sm>idle</div>
<div class=kpi id=${L}_kpi></div>
<h3>Open positions</h3><div class=tw><table id=${L}_pt></table></div>
<details><summary>Closed trades</summary><div class=tw><table id=${L}_ct></table></div></details>
<details><summary>Best methods (<span id=${L}_nr>0</span>)</summary><div class=tw><table id=${L}_rt></table></div></details>
<details><summary>Log</summary><pre id=${L}_lg></pre></details></div>`}
function cfg(L){const o={};NUM.forEach(([k])=>o[k]=+$(L+'_'+k).value);o.universe=$(L+'_universe').value;o.fast=$(L+'_fast').value=='1';o.allow_short=$(L+'_allow_short').value=='1';o.auto=$(L+'_auto').value=='1';
o.resume=$(L+'_resume').checked;o.tfs=[...$(L+'_pb').closest('.card').querySelectorAll('.tfs input[type=checkbox]')].filter(x=>!x.id&&x.checked).map(x=>x.value);return o}
async function act(L,a){const c=cfg(L);
if(a=='scan')await post(`/api/${L}/scan`,c);else if(a=='sstop')await post(`/api/${L}/scan/stop`);else if(a=='bstart')await post(`/api/${L}/bot/start`,c);else if(a=='bstop')await post(`/api/${L}/bot/stop`);
else if(a=='reset'){if(!confirm('Is lane ka sab kuch (results, paper account, history) delete hoga. Pakka?'))return;const r=await(await post(`/api/${L}/reset`)).json();alert(r.msg)}}
async function both(w){for(const L of LS){if(w=='scan'){const c=cfg(L);c.auto=true;await post(`/api/${L}/scan`,c)}else{await post(`/api/${L}/scan/stop`);await post(`/api/${L}/bot/stop`)}}}
async function clr(){if(!confirm('Downloaded price data delete karun? (Dobara download hoga)'))return;const r=await(await post('/api/cache/clear')).json();alert(r.msg)}
const col=v=>v>0?'g':'r';
const spark=c=>{if(!c||c.length<2)return'';const mn=Math.min(0,...c),mx=Math.max(0,...c),w=70,h=22,p=c.map((v,i)=>(i*w/(c.length-1)).toFixed(1)+','+(h-(v-mn)/((mx-mn)||1)*h).toFixed(1)).join(' ');return `<svg width=${w} height=${h}><polyline points="${p}" fill=none stroke="${c[c.length-1]>0?'#22c55e':'#ef4444'}" stroke-width=1.5 /></svg>`};
function tbl(h,rows){return '<tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}
let built=false;
async function tick(){try{const d=await(await fetch('/api/status')).json();
if(!built){$('lanes').innerHTML=LS.map(L=>panel(L,d.titles[L],d.defaults[L],d.universes)).join('');built=true}
$('mkt').innerHTML=`IST ${d.market.ist} · NSE <b class=${d.market.open?'g':'r'}>${d.market.open?'OPEN':'CLOSED'}</b> <span class=m>(09:15-15:30, Mon-Fri)</span>`;
for(const L of LS){const l=d.lanes[L],s=l.scan,b=l.bot;
$(L+'_pb').style.width=(s.total?100*s.done/s.total:0)+'%';$(L+'_sm').textContent=`scan: ${s.msg} · ${s.done}/${s.total} · ${l.n_results} methods · bot: ${b.msg}`;
const w=b.closed.filter(p=>p.pnl>0).length,n=b.closed.length,pnl=b.balance-b.start_balance;
$(L+'_kpi').innerHTML=`<span>Balance <b>₹${(+b.balance).toFixed(0)}</b></span><span>PnL <b class=${col(pnl)}>₹${pnl.toFixed(0)}</b></span><span>Closed <b>${n}</b></span><span>Live win rate <b>${n?(100*w/n).toFixed(0)+'%':'-'}</b></span><span>Open <b>${b.positions.length}</b></span>`;
$(L+'_pt').innerHTML=tbl(['Stock','Side','Qty','Entry','SL','TP','Win rate','Method','R:R'],b.positions.map(p=>[p.symbol,p.side,p.qty,p.entry,p.sl,p.tp,p.wr!=null?`<b class=g>${p.wr}%</b> <span class=m>(safe ${p.wr_low??'-'}%, n=${p.n}${p.pf!=null?', PF '+p.pf:''})</span>`:'-',p.desc+' · '+p.tf,p.rr]));
$(L+'_ct').innerHTML=tbl(['Stock','Side','Result','PnL ₹','Win rate','Method','Time'],b.closed.slice(0,40).map(p=>[p.symbol,p.side,p.result,`<span class=${col(p.pnl)}>${p.pnl}</span>`,p.wr!=null?p.wr+'%':'-',(p.desc||p.strat)+' · '+p.tf,p.closed]));
$(L+'_nr').textContent=l.n_results;
$(L+'_rt').innerHTML=tbl(['#','Stock','TF','Method','Filter','SL×ATR','R:R','WR','Safe WR','PF','MaxDD(R)','Trades','Folds','Meta WR','Curve'],l.results.map((r,i)=>[i+1,r.symbol,r.tf,r.strat+' '+JSON.stringify(r.params).replace(/[{}"]/g,''),['-','HTF','HTF+Vol+Nifty'][r.cf],r.sl,r.rr,`<b class=g>${r.wr}%</b>`,r.wr_low+'%',r.pf,r.dd,r.n,r.folds,r.meta?`<b class=g>${r.wr_meta}%</b> (${r.n_meta})`:'-',spark(r.curve)]));
$(L+'_lg').textContent=b.log.join('\\n')}}catch(e){}}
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
