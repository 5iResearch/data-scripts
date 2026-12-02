"""Big Active Tracker: daily holdings of transparent active ETFs -> what the big active managers
are buying and selling, in $ and as a share of each company's market cap.

  python tracker.py                 fetch today's files, then build the page
  python tracker.py --build-only    rebuild the page from stored data
  python tracker.py --backfill 45   also pull past days where the issuer allows it (iShares only)
  python tracker.py --no-open       don't open the page at the end

Data: data/holdings.db (one row per fund / as-of date / holding line), data/raw/<date>/ (issuer files),
data/info.json (Yahoo market cap / country / sector cache). Output: Big_Active_Tracker.html
"""
import argparse
import gzip
import json
import math
import os
import re
import sqlite3
import sys
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from funds import FUNDS
from sources import ADAPTERS

HERE = Path(__file__).resolve().parent
# BAT_DATA / BAT_OUT let the GitHub workflow keep data and pages elsewhere; BAT_NO_RAW=1 skips the raw archive
DATA = Path(os.environ.get("BAT_DATA") or HERE / "data")
DB = DATA / "holdings.db"
RAW = DATA / "raw"
INFO = DATA / "info.json"
OUT = Path(os.environ.get("BAT_OUT") or HERE) / "Big_Active_Tracker.html"
TEMPLATE = HERE / "template.html"

KEEP_DAYS = 70          # trading days of trades sent to the page
MIN_TRADE = 25_000      # $ - smaller line changes are dropped from the page (noise)
INFO_MAX_AGE = 7        # days before a Yahoo market-cap entry is refreshed
DATE_SHIFT = {"ark": -1}  # ARK dates its file the next business day; align to the trade date


# ------------------------------------------------------------------ storage
def db():
    DATA.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS holdings(
        asof TEXT, fund TEXT, line TEXT, ticker TEXT, name TEXT, cusip TEXT, isin TEXT, sedol TEXT,
        loc TEXT, asset TEXT, shares REAL, mv REAL, weight REAL,
        PRIMARY KEY(asof, fund, line))""")
    con.execute("""CREATE TABLE IF NOT EXISTS snaps(
        asof TEXT, fund TEXT, file_date TEXT, fetched TEXT, n INTEGER, aum REAL, name TEXT,
        PRIMARY KEY(asof, fund))""")
    con.execute("CREATE TABLE IF NOT EXISTS runs(ts TEXT, fund TEXT, status TEXT, detail TEXT)")
    return con


def cusip_ok(c):
    c = (c or "").upper()
    if not re.fullmatch(r"[0-9A-Z]{8}[0-9]", c):
        return False
    tot = 0
    for i, ch in enumerate(c[:8]):
        v = int(ch) if ch.isdigit() else ord(ch) - 55
        if i % 2:
            v *= 2
        tot += v // 10 + v % 10
    return (10 - tot % 10) % 10 == int(c[8])


def line_id(r):
    for k in ("cusip", "isin", "sedol"):
        if r[k] and r[k] not in ("-", "nan"):
            return f"{k[0]}:{r[k]}"
    return f"t:{r['ticker']}|{r['name'][:30]}"


def store(con, f, snap):
    asof = snap.asof
    if f["src"] in DATE_SHIFT:
        asof = (pd.Timestamp(asof) + pd.offsets.BDay(DATE_SHIFT[f["src"]])).strftime("%Y-%m-%d")
    df = snap.df.copy()
    df["line"] = df.apply(line_id, axis=1)
    # the same line can appear twice (e.g. two lots) -> sum
    agg = df.groupby("line", as_index=False).agg(
        ticker=("ticker", "first"), name=("name", "first"), cusip=("cusip", "first"), isin=("isin", "first"),
        sedol=("sedol", "first"), loc=("loc", "first"), asset=("asset", "first"),
        shares=("shares", "sum"), mv=("mv", "sum"), weight=("weight", "sum"))
    exists = con.execute("SELECT 1 FROM snaps WHERE asof=? AND fund=?", (asof, f["ticker"])).fetchone()
    if exists:
        return asof, False
    con.executemany("INSERT OR REPLACE INTO holdings VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(asof, f["ticker"], r.line, r.ticker, r.name, r.cusip, r.isin, r.sedol, r.loc, r.asset,
                      None if pd.isna(r.shares) else float(r.shares), None if pd.isna(r.mv) else float(r.mv),
                      None if pd.isna(r.weight) else float(r.weight)) for r in agg.itertuples()])
    con.execute("INSERT OR REPLACE INTO snaps VALUES(?,?,?,?,?,?,?)",
                (asof, f["ticker"], snap.asof, datetime.now().isoformat(timespec="seconds"), len(agg),
                 float(np.nansum(agg.mv)), snap.fund_name))
    if not os.environ.get("BAT_NO_RAW"):
        d = RAW / asof
        d.mkdir(parents=True, exist_ok=True)
        with gzip.open(d / f"{f['ticker']}.{snap.raw_ext}.gz", "wb") as fh:
            fh.write(snap.raw)
    con.commit()
    return asof, True


def fetch(con, backfill=0):
    ts = datetime.now().isoformat(timespec="seconds")
    ok = 0
    for f in FUNDS:
        try:
            snap = ADAPTERS[f["src"]](f)
            age = (datetime.now() - datetime.strptime(snap.asof, "%Y-%m-%d")).days
            if age > 10:
                raise RuntimeError(f"stale file dated {snap.asof}")
            asof, new = store(con, f, snap)
            msg = f"{asof} {'new' if new else 'already stored'} ({len(snap.df)} lines)"
            con.execute("INSERT INTO runs VALUES(?,?,?,?)", (ts, f["ticker"], "ok", msg))
            ok += 1
            print(f"  {f['ticker']:5} {msg}")
        except Exception as e:  # keep going; the page shows the failure
            con.execute("INSERT INTO runs VALUES(?,?,?,?)", (ts, f["ticker"], "fail", f"{type(e).__name__}: {e}"[:300]))
            print(f"  {f['ticker']:5} FAILED {type(e).__name__}: {str(e)[:120]}")
        con.commit()
        time.sleep(0.5)
    print(f"fetched {ok}/{len(FUNDS)} funds")
    if backfill:
        for f in FUNDS:
            if f["src"] != "ishares":
                continue
            have = {r[0] for r in con.execute("SELECT asof FROM snaps WHERE fund=?", (f["ticker"],))}
            days = pd.bdate_range(end=pd.Timestamp.today().normalize() - pd.offsets.BDay(1), periods=backfill)
            todo = [d for d in days if d.strftime("%Y-%m-%d") not in have]
            print(f"  backfill {f['ticker']}: {len(todo)} days")
            for d in todo:
                try:
                    snap = ADAPTERS["ishares"](f, date=d.strftime("%Y%m%d"))
                    if snap.asof != d.strftime("%Y-%m-%d") or snap.df.empty:
                        continue  # holiday -> API returns another date
                    store(con, f, snap)
                except Exception as e:
                    print(f"    {d.date()} {type(e).__name__}: {str(e)[:80]}")
                time.sleep(0.4)


# ------------------------------------------------------------------ issuer keys + Yahoo info
def issuer_key(r):
    c = (r["cusip"] or "").upper()
    sed = (r["sedol"] or "").upper()
    pseudo = (sed and c[:6] == sed[:6]) or c.startswith("ACI")
    if cusip_ok(c) and not pseudo:
        return "C:" + c[:6]
    if r["isin"]:
        return "I:" + r["isin"]
    if sed:
        return "S:" + sed
    return "N:" + re.sub(r"[^A-Z0-9]", "", (r["name"] or "").upper())[:20]


def yahoo_symbol(rows):
    """Pick a Yahoo symbol for an issuer from its holding lines (prefer a US listing)."""
    best = None
    for r in rows:
        t = (r["ticker"] or "").strip().upper()
        if not t or re.search(r"\d", t) and not re.fullmatch(r"[A-Z]+\d?", t):
            continue
        c = (r["cusip"] or "").upper()
        us_line = (r["loc"] == "US") or (r["isin"] or "").startswith("US") or \
                  (cusip_ok(c) and c[6:8] in ("10", "20", "30", "40") and not (r["isin"] or "").startswith("CA"))
        sym = re.sub(r"[./ ]+", "-", t).strip("-")
        if us_line:
            return sym
        if (r["isin"] or "").startswith("CA") or r["loc"] == "CA":
            best = best or sym + ".TO"
    return best


def load_info():
    return json.loads(INFO.read_text()) if INFO.exists() else {}


def refresh_info(symbols, info):
    import yfinance as yf
    today = datetime.now()
    def stale(s):
        v = info.get(s)
        if not v:
            return True
        age = (today - datetime.fromisoformat(v.get("ts", "2000-01-01"))).total_seconds() / 86400
        # failed lookups (often Yahoo rate limits) are retried on the next build after an hour
        return age > INFO_MAX_AGE or (v.get("mcap") is None and not v.get("nf") and age > 1 / 24)
    todo = [s for s in symbols if s and stale(s)]
    todo = todo[:1500]
    if not todo:
        return info
    print(f"Yahoo info for {len(todo)} symbols...")

    def one(s):
        for attempt in range(3):
            try:
                i = yf.Ticker(s).info or {}
                if not i.get("quoteType") and not i.get("marketCap"):
                    raise RuntimeError("empty")
                return s, dict(ts=today.isoformat(timespec="seconds"), mcap=i.get("marketCap"),
                               cur=i.get("currency"), country=i.get("country"), sector=i.get("sector"),
                               industry=i.get("industry"), name=i.get("shortName") or i.get("longName"),
                               qt=i.get("quoteType"))
            except Exception as e:
                if "404" in str(e) or "Not Found" in str(e):
                    return s, dict(ts=today.isoformat(timespec="seconds"), mcap=None, nf=1)  # no such symbol
                time.sleep(2 + 3 * attempt)
        return s, dict(ts=today.isoformat(timespec="seconds"), mcap=None)

    with ThreadPoolExecutor(4) as ex:
        for n, (s, v) in enumerate(ex.map(one, todo), 1):
            info[s] = v
            if n % 200 == 0:
                print(f"  {n}/{len(todo)}")
                INFO.write_text(json.dumps(info))
    INFO.write_text(json.dumps(info))
    return info


def cad_usd():
    try:
        import yfinance as yf
        return float(yf.Ticker("CADUSD=X").fast_info["last_price"])
    except Exception:
        return 0.72


# ------------------------------------------------------------------ trades
def compute_trades(h):
    """h: holdings rows for one fund, all dates. Returns per-line changes between consecutive snapshots
    plus the fund's flow factor g per date."""
    out, gs = [], []
    dates = sorted(h["asof"].unique())
    by = {d: g.set_index("line") for d, g in h.groupby("asof")}
    for d0, d1 in zip(dates, dates[1:]):
        a, b = by[d0], by[d1]
        # long positions only: short lines (negative shares, BFLX) are left out entirely
        eqa = a[(a.asset == "Equity") & (a.shares > 0)]
        eqb = b[(b.asset == "Equity") & (b.shares > 0)]
        both = eqa.index.intersection(eqb.index)
        r = (eqb.loc[both, "shares"] / eqa.loc[both, "shares"]).replace([np.inf, -np.inf], np.nan).dropna()
        # creations/redemptions scale every line by the same factor -> the median line change
        g = float(np.clip(r.median() - 1, -0.5, 1.0)) if len(r) >= 5 else 0.0
        if abs(g) < 1e-4:
            g = 0.0
        aum0 = float(np.nansum(a.mv))
        gs.append(dict(date=d1, g=g, flow=g * aum0, aum=float(np.nansum(b.mv)), n_lines=len(eqb)))
        lines = eqa.index.union(eqb.index)
        for ln in lines:
            ra = eqa.loc[ln] if ln in eqa.index else None
            rb = eqb.loc[ln] if ln in eqb.index else None
            s0 = float(ra.shares) if ra is not None and pd.notna(ra.shares) else 0.0
            s1 = float(rb.shares) if rb is not None and pd.notna(rb.shares) else 0.0
            if s0 == s1:
                continue
            p1 = float(rb.mv / rb.shares) if rb is not None and rb.shares else float("nan")
            p0 = float(ra.mv / ra.shares) if ra is not None and ra.shares else float("nan")
            px = p1 if pd.notna(p1) and p1 > 0 else p0
            if not (px > 0):
                continue
            # stock split / consolidation: shares jump while value barely moves -> not a trade
            if s0 > 0 and s1 > 0 and pd.notna(p0) and pd.notna(p1) and p0 > 0:
                rs, rp = s1 / s0, p1 / p0
                if abs(rs - 1) > 0.3 and abs(rs * rp - 1) < 0.15:
                    continue
            net = (s1 - s0) * px
            act = (s1 - s0 * (1 + g)) * px
            ref = rb if rb is not None else ra
            out.append(dict(date=d1, line=ln, net=net, act=act, dsh=s1 - s0,
                            flag="new" if s0 == 0 else ("exit" if s1 == 0 else ""),
                            ticker=ref.ticker, name=ref["name"], cusip=ref.cusip, isin=ref["isin"],
                            sedol=ref.sedol, loc=ref["loc"]))
    return pd.DataFrame(out), pd.DataFrame(gs)


# ------------------------------------------------------------------ build
def build():
    con = db()
    h = pd.read_sql("SELECT * FROM holdings", con)
    snaps = pd.read_sql("SELECT * FROM snaps", con)
    runs = pd.read_sql("SELECT * FROM runs WHERE ts=(SELECT MAX(ts) FROM runs)", con)
    if h.empty:
        sys.exit("no data yet - run without --build-only first")
    fmeta = {f["ticker"]: f for f in FUNDS}
    h = h[h.fund.isin(fmeta)]
    dates = sorted(h["asof"].unique())
    latest = dates[-1]

    trades, flows = [], []
    for fund, g in h.groupby("fund"):
        t, fl = compute_trades(g)
        if not t.empty:
            t["fund"] = fund
            trades.append(t)
        if not fl.empty:
            fl["fund"] = fund
            flows.append(fl)
    trades = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(
        columns=["date", "line", "net", "act", "dsh", "flag", "ticker", "name", "cusip", "isin", "sedol", "loc", "fund"])
    flows = pd.concat(flows, ignore_index=True) if flows else pd.DataFrame(columns=["date", "g", "flow", "aum", "n_lines", "fund"])

    # latest holdings per fund (each fund's own latest snapshot)
    last = h.groupby("fund")["asof"].transform("max") == h["asof"]
    cur = h[last & (h.asset == "Equity") & (h.shares > 0)].copy()

    # issuer keys over every line we know about
    lines = pd.concat([cur[["ticker", "name", "cusip", "isin", "sedol", "loc"]],
                       trades[["ticker", "name", "cusip", "isin", "sedol", "loc"]]], ignore_index=True).fillna("")
    lines["key"] = lines.apply(issuer_key, axis=1)
    cur["key"] = cur.fillna("").apply(issuer_key, axis=1)
    if not trades.empty:
        trades["key"] = trades.fillna("").apply(issuer_key, axis=1)

    # issuer table: display ticker/name, Yahoo symbol, region
    info = load_info()
    issuers = {}
    for key, g in lines.groupby("key"):
        rows = g.drop_duplicates().to_dict("records")
        sym = yahoo_symbol(rows)
        tick = next((r["ticker"] for r in rows if r["ticker"] and (r["loc"] == "US" or (r["isin"] or "").startswith("US"))),
                    rows[0]["ticker"] or "")
        cty = next((r["isin"][:2] for r in rows if r["isin"]), "")
        loc = next((r["loc"] for r in rows if r["loc"] in ("CA",)), "")
        issuers[key] = dict(sym=sym, t=tick, n=rows[0]["name"], cty=cty, loc=loc)

    syms = sorted({v["sym"] for v in issuers.values() if v["sym"]})
    info = refresh_info(syms, info)
    fx = cad_usd()

    def region(v, yi):
        country = (yi or {}).get("country") or ""
        if country == "Canada" or v["cty"] == "CA" or v["loc"] == "CA":
            return "Canada"
        if v["sym"] and not v["sym"].endswith(".TO"):
            return "US-listed"
        return "Intl"

    keys = sorted(issuers)
    kidx = {k: i for i, k in enumerate(keys)}
    stocks = []
    for k in keys:
        v = issuers[k]
        yi = info.get(v["sym"]) if v["sym"] else None
        mcap = (yi or {}).get("mcap")
        if mcap and (yi or {}).get("cur") == "CAD":
            mcap *= fx
        if mcap and (yi or {}).get("qt") not in (None, "EQUITY"):
            mcap = None  # funds / odd listings
        name = (yi or {}).get("name") or v["n"]
        stocks.append(dict(t=v["t"] or (v["sym"] or "").replace(".TO", ""), n=str(name)[:48], r=region(v, yi),
                           m=round(mcap / 1e6) if mcap else None, s=(yi or {}).get("sector") or "",
                           y=v["sym"] or ""))

    # funds table
    fund_rows = []
    fl_last = flows.sort_values("date").groupby("fund").tail(1).set_index("fund") if not flows.empty else pd.DataFrame()
    for f in FUNDS:
        t = f["ticker"]
        s = snaps[snaps.fund == t].sort_values("asof")
        r = runs[runs.fund == t]
        fund_rows.append(dict(
            t=t, iss=f["issuer"], foc=f["focus"], sty=f["style"],
            name=(s["name"].iloc[-1] if len(s) else t), first=(s["asof"].iloc[0] if len(s) else None),
            last=(s["asof"].iloc[-1] if len(s) else None), nd=len(s),
            aum=round(float(s.aum.iloc[-1]) / 1e6) if len(s) else None,
            n=int(s.n.iloc[-1]) if len(s) else None,
            g=round(float(fl_last.loc[t, "g"]) * 100, 3) if t in fl_last.index else None,
            flow=round(float(fl_last.loc[t, "flow"]) / 1e6, 1) if t in fl_last.index else None,
            st=(r.status.iloc[-1] if len(r) else ""), det=(r.detail.iloc[-1] if len(r) else "")))
    fidx = {f["ticker"]: i for i, f in enumerate(FUNDS)}

    # holdings: [stock, fund, $k, weight]
    hold = cur.groupby(["key", "fund"], as_index=False).agg(mv=("mv", "sum"), w=("weight", "sum"))
    hold_rows = [[kidx[r.key], fidx[r.fund], round(r.mv / 1e3), round(r.w, 3)] for r in hold.itertuples()
                 if r.key in kidx and r.fund in fidx and pd.notna(r.mv)]

    # trades: [stock, date, fund, net $k, active $k, flag]  (last KEEP_DAYS dates, small ones dropped)
    keep_dates = dates[-(KEEP_DAYS + 1):]
    didx = {d: i for i, d in enumerate(keep_dates)}
    tr_rows = []
    if not trades.empty:
        tt = trades[trades.date.isin(didx)]
        tt = tt.groupby(["key", "date", "fund"], as_index=False).agg(net=("net", "sum"), act=("act", "sum"),
                                                                     flag=("flag", lambda x: ",".join(sorted(set(v for v in x if v)))))
        tt = tt[(tt.net.abs() >= MIN_TRADE) | (tt.act.abs() >= MIN_TRADE) | (tt.flag != "")]
        fl_code = {"": 0, "new": 1, "exit": 2}
        tr_rows = [[kidx[r.key], didx[r.date], fidx[r.fund], round(r.net / 1e3), round(r.act / 1e3),
                    fl_code.get(r.flag, 0)] for r in tt.itertuples() if r.fund in fidx]

    flow_rows = []
    if not flows.empty:
        ff = flows[flows.date.isin(didx)]
        flow_rows = [[didx[r.date], fidx[r.fund], round(r.flow / 1e6, 2), round(r.g * 100, 3)] for r in ff.itertuples()
                     if r.fund in fidx]

    first_snap = {f: s["asof"].min() for f, s in snaps.groupby("fund")}
    data = dict(
        built=datetime.now().strftime("%Y-%m-%d %H:%M"), latest=latest, dates=keep_dates, cadusd=round(fx, 4),
        funds=fund_rows, stocks=stocks, hold=hold_rows, trades=tr_rows, flows=flow_rows,
        first={fidx[k]: didx.get(v, -1) if v >= keep_dates[0] else -1 for k, v in first_snap.items() if k in fidx},
        min_trade=MIN_TRADE)
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/", "const DATA = " + json.dumps(data, separators=(",", ":")) + ";")
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT.name}: {len(stocks)} issuers, {len(hold_rows)} holdings, {len(tr_rows)} trades, "
          f"{len(keep_dates)} dates ({OUT.stat().st_size/1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--backfill", type=int, default=0)
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    if not a.build_only:
        con = db()
        fetch(con, a.backfill)
        con.close()
    build()
    if not a.no_open and not os.environ.get("CI"):
        webbrowser.open(OUT.as_uri())


if __name__ == "__main__":
    main()
