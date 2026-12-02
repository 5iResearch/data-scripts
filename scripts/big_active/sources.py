"""One adapter per issuer. Each returns a Snapshot: as-of date, fund name, raw bytes (archived)
and a DataFrame with the standard columns below. Only the public endpoints the issuers' own
fund pages call are used; one request per fund per day.

Standard columns: ticker, name, cusip, isin, sedol, loc (ISO-2 country hint or ''), asset
('Equity' / 'Cash' / 'Other'), shares, mv (USD market value), weight (% of fund).
"""
import io
import re
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
      "Accept": "*/*"}
COLS = ["ticker", "name", "cusip", "isin", "sedol", "loc", "asset", "shares", "mv", "weight"]


@dataclass
class Snapshot:
    asof: str           # YYYY-MM-DD
    fund_name: str
    raw: bytes
    raw_ext: str
    df: pd.DataFrame


def _get(url, headers=None, **kw):
    r = requests.get(url, headers=headers or UA, timeout=60, **kw)
    r.raise_for_status()
    return r


def _num(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return float("nan")
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).replace("$", "").replace(",", "").replace("%", "").strip()
    if s in ("", "-", "--", "N/A"):
        return float("nan")
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _date(s, fmts=("%m/%d/%Y", "%Y-%m-%d", "%b %d, %Y", "%d-%b-%Y")):
    s = str(s).strip()
    for f in fmts:
        try:
            return datetime.strptime(s, f).strftime("%Y-%m-%d")
        except ValueError:
            pass
    raise ValueError(f"unparsed date {s!r}")


def _frame(rows):
    df = pd.DataFrame(rows)
    for c in COLS:
        if c not in df:
            df[c] = "" if c not in ("shares", "mv", "weight") else float("nan")
    df = df[COLS]
    for c in ("ticker", "name", "cusip", "isin", "sedol", "loc", "asset"):
        df[c] = df[c].fillna("").astype(str).str.strip()
    return df


# ---------------- Capital Group ----------------
def capgroup(f):
    t = f["ticker"]
    r = _get(f"https://www.capitalgroup.com/api/investments/investment-service/v1/etfs/{t}/holdings"
             "?audience=advisor&redirect=true", headers={**UA, "Accept": "application/json"})
    j = r.json()
    d = j["dailyHoldings"]
    rows = []
    for h in d["holdings"]:
        ac = (h.get("assetClass") or "").lower()
        asset = "Equity" if "equity" in ac else ("Cash" if "cash" in ac else "Other")
        isin = h.get("isin") or ""
        rows.append(dict(ticker=h.get("ticker") or "", name=h.get("securityName") or "",
                         cusip=h.get("cusip") or "", isin=isin, sedol=h.get("sedol") or "",
                         loc=isin[:2] if isin else "", asset=asset,
                         shares=_num(h.get("sharesOrPrincipalAmount")), mv=_num(h.get("marketValue")),
                         weight=_num(h.get("percentageOfNetAssets"))))
    return Snapshot(_date(d["asOfDate"]), j.get("name", t), r.content, "json", _frame(rows))


# ---------------- JPMorgan ----------------
def jpm(f):
    r = _get(f"https://am.jpmorgan.com/FundsMarketingHandler/product-data?cusip={f['id']}"
             "&country=us&role=adv&language=en", headers={**UA, "Accept": "application/json"})
    j = r.json()["fundData"]
    data = (j.get("dailyHoldingsAll") or {}).get("data") or []
    rows, asof = [], None
    for h in data:
        asof = asof or h.get("navDate")
        st = (h.get("securityType") or "").upper()
        if "STOCK" in st or "EQUITY" in st or "ADR" in st or "REIT" in st:
            asset = "Equity"
        elif "MONEY" in st or "CASH" in st:
            asset = "Cash"
        else:
            asset = "Other"
        sid = h.get("securityId") or ""
        dom = "DOMESTIC" in st
        rows.append(dict(ticker=h.get("securityTicker") or "", name=h.get("securityDescription") or "",
                         cusip=sid if len(sid) == 9 else "", sedol=sid if len(sid) == 7 else "",
                         isin=h.get("securityIsin") or "", loc="US" if len(sid) == 9 else "",
                         asset=asset, shares=_num(h.get("shares")), mv=_num(h.get("marketValue")),
                         weight=_num(h.get("netAssetValuePercent"))))
    name = (j.get("shareClass") or {}).get("shareClassName") or f["ticker"]
    return Snapshot(_date(asof), name, r.content, "json", _frame(rows))


# ---------------- iShares (BlackRock) ----------------
ISH = ("https://www.ishares.com/varnish-api/blk-one01-product-data/product-data/api/v2/get-product-data"
       "?appSubType=ISHARES&appType=PRODUCT_PAGE&component=holdings.all&locale=en_US&portfolioId={pid}"
       "&targetSite=us-ishares&userType=individual&excludeContent=true&includeConfig=true")


def ishares(f, date=None):
    """date='YYYYMMDD' pulls a past day (iShares keeps daily history), else the latest."""
    pid = f["id"].split("/")[0]
    url = ISH.format(pid=pid) + (f"&asOfDate={date}" if date else "")
    r = _get(url, headers={**UA, "Accept": "application/json"})
    j = r.json()
    dp = j["componentsByNameMap"]["holdings"]["containersByNameMap"]["all"]["dataPointsByNameMap"]
    asof = dp["asOfDate"].get("value")
    asof = str(asof[0] if isinstance(asof, list) else asof)
    col = lambda k: (dp.get(k) or {}).get("value") or []
    n = len(col("ticker"))
    loc_map = {"United States": "US", "Canada": "CA"}
    rows = []
    for i in range(n):
        g = lambda k: (col(k)[i] if i < len(col(k)) else None)
        ac = str(g("assetClass") or "")
        asset = "Equity" if ac == "Equity" else ("Cash" if ("Cash" in ac or "Money" in ac) else "Other")
        cty = str(g("countryOfRisk") or "")
        rows.append(dict(ticker=g("ticker") or "", name=g("issueName") or "", cusip=g("cusip") or "",
                         isin=g("isin") or "", sedol=g("sedol") or "",
                         loc=loc_map.get(cty, "XX" if cty else ""), asset=asset,
                         shares=_num(g("unitsHeld")), mv=_num(g("marketValue")), weight=_num(g("holdingPercent"))))
    return Snapshot(_date(asof, ("%Y%m%d",)), j.get("fundName", f["ticker"]), r.content, "json", _frame(rows))


# ---------------- ARK ----------------
def ark(f):
    r = _get(f"https://assets.ark-funds.com/fund-documents/funds-etf-csv/{f['id']}.csv")
    txt = r.content.decode("utf-8-sig", errors="replace")
    df = pd.read_csv(io.StringIO(txt), dtype=str)
    df = df[df["fund"].notna() & (df["fund"].str.strip() == f["ticker"])]
    rows = []
    for _, h in df.iterrows():
        cus = str(h.get("cusip", "") or "")
        tk = str(h.get("ticker", "") or "")
        nm = str(h.get("company", "") or "")
        cash = "CASH" in nm.upper() or "MONEY MARKET" in nm.upper() or "TREASURY" in nm.upper()
        rows.append(dict(ticker=tk if tk != "nan" else "", name=nm, cusip=cus,
                         loc="US" if re.fullmatch(r"[0-9]{3}[0-9A-Z]{5}[0-9]", cus) and tk not in ("", "nan") else "",
                         asset="Cash" if cash else ("Equity" if tk not in ("", "nan") else "Other"),
                         shares=_num(h.get("shares")), mv=_num(h.get("market value ($)")),
                         weight=_num(h.get("weight (%)"))))
    asof = _date(df["date"].iloc[0])
    return Snapshot(asof, f"ARK {f['ticker']}", r.content, "csv", _frame(rows))


# ---------------- Janus Henderson ----------------
def janus(f):
    url = f"https://www.janushenderson.com/en-us/advisor/product/{f['id']}/full-holdings/"
    r = _get(url)
    html = r.text
    m = re.search(r"As of\s*(?:<[^>]+>)?\s*(\d{1,2}/\d{1,2}/\d{4})", html)
    asof = _date(m.group(1))
    tb = pd.read_html(io.StringIO(html))[0]
    tb = tb.loc[:, ~tb.columns.astype(str).str.startswith("Unnamed")]
    cols = list(tb.columns)
    name_col = cols[0]
    qty_col = next(c for c in cols if str(c).startswith("Quantity"))
    mv_col = next(c for c in cols if str(c) == "Market Value")
    w_col = next(c for c in cols if str(c).startswith("Weight"))
    rows = []
    for _, h in tb.iterrows():
        raw_tk = str(h.get("Ticker", "") or "").strip()
        parts = raw_tk.split()
        tk = parts[0] if parts and parts[0] not in ("-", "nan") else ""
        exch = parts[1] if len(parts) > 1 else ""
        nm = str(h[name_col])
        cash = any(k in nm.upper() for k in ("CASH", "MONEY MARKET", "TREASURY", "OTHER ASSETS"))
        rows.append(dict(ticker=tk, name=nm, cusip=str(h.get("Cusip", "") or "").replace("nan", ""),
                         loc={"US": "US", "CN": "CA", "CT": "CA"}.get(exch, "XX" if exch else ""),
                         asset="Cash" if cash else ("Equity" if tk else "Other"),
                         shares=_num(h[qty_col]), mv=_num(h[mv_col]), weight=_num(h[w_col])))
    title = re.search(r"<title>([^<|]+)", html)
    return Snapshot(asof, title.group(1).strip() if title else f["ticker"], r.content, "html", _frame(rows))


ADAPTERS = dict(capgroup=capgroup, jpm=jpm, ishares=ishares, ark=ark, janus=janus)
