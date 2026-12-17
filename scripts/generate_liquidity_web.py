"""
Website-ready Global Liquidity Index page (Canada and US), styled like the VIX and Index RSI pages.

For each market, two charts on monthly data from 1995:
  1. The index (top, daily closes, log) with the liquidity composite below it, shaded blue when
     looser than normal (above 0) and orange when tighter (below 0).
  2. A heatmap of the composite's inputs, each scored against its own history.

Model (same as the Ad-Hoc "Global Liquidity Index v2" study, Dec 2026):
  - Every input is a monthly value lagged to the date it was published, signed so + = looser.
  - Each is turned into an expanding z-score (mean/std of its history up to that month, min. 60
    months), capped at +/-3. The composite is the average of the live z-scores.
  - US: 8 inputs, needs 4 live. Canada "blended": 5 Canadian + 4 global inputs, needs 5 live.
  - Completed months only (the current month is added once it ends).

Data: FRED API (needs FRED_API_KEY: a repository secret in the workflow),
Bank of Canada Valet API, Yahoo Finance. Output: outputs/liquidity/Liquidity_Index.html
"""

import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
from plotly.subplots import make_subplots

from generate_index_rsi_web import BLUE, GRID, INK, MUTED, ORANGE, fetch_all, fig_to_div, log_ticks, timeframe_ranges, with_fullscreen
from generate_vix_web import AXIS_STYLE, FIT_AXES_JS, base_layout

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs", "liquidity")
START = "1995-01-01"
PRICE_COLOR = "#4A4A4A"

# ── Data ─────────────────────────────────────────────────────────────────────────


def _get(url, params=None, attempts=4):
    for i in range(attempts):
        try:
            r = requests.get(url, params=params, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            return r
        except Exception as e:
            if i == attempts - 1:
                raise
            print(f"    retry {url.split('?')[0]} ({e.__class__.__name__})")
            time.sleep(3 * (i + 1))


CACHE_DIR = os.path.join(OUTPUT_DIR, "cache")
STALE = []   # series that fell back to the cache this run


def annotate(level: str, msg: str):
    """Print a GitHub Actions annotation: it shows on the run's summary page without opening the log."""
    print(f"::{level}::{msg}" if os.environ.get("GITHUB_ACTIONS") else f"{level.upper()}: {msg}")


def cached(source: str, sid: str, fetch) -> pd.Series:
    """Download a series and save a copy; if the download fails, use the last saved copy so one
    unreachable source doesn't stop the page (the 'data through' month in the header then stops moving)."""
    path = os.path.join(CACHE_DIR, f"{source}_{sid.replace('.', '_')}.csv")
    try:
        s = fetch(sid)
        if s.empty:
            raise ValueError("no observations")
        os.makedirs(CACHE_DIR, exist_ok=True)
        s.rename(sid).to_csv(path)
        return s
    except Exception as e:
        if not os.path.exists(path):
            annotate("error", f"{source} {sid}: download failed and no cached copy ({e.__class__.__name__}: {str(e)[:200]})")
            raise
        STALE.append(f"{source} {sid}")
        print(f"    {source} {sid}: download failed ({e.__class__.__name__}: {str(e)[:120]}), using cached copy")
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        return s.dropna()


def _fred(sid: str) -> pd.Series:
    # fredgraph.csv (no key) times out from here and from GitHub runners, so the API key is required
    key = os.environ.get("FRED_API_KEY")
    if not key:
        raise RuntimeError("FRED_API_KEY is not set (add it as a repository secret: Settings > Secrets and variables > Actions)")
    j = _get("https://api.stlouisfed.org/fred/series/observations",
             dict(series_id=sid, api_key=key, file_type="json", observation_start="1980-01-01")).json()
    s = pd.Series({o["date"]: o["value"] for o in j["observations"]})
    s.index = pd.to_datetime(s.index)
    return pd.to_numeric(s, errors="coerce").dropna().sort_index()


def _valet(sid: str) -> pd.Series:
    j = _get(f"https://www.bankofcanada.ca/valet/observations/{sid}/json", dict(start_date="1980-01-01")).json()
    s = pd.Series({o["d"]: o[sid]["v"] for o in j["observations"] if sid in o and o[sid].get("v") not in (None, "")})
    s.index = pd.to_datetime(s.index)
    return pd.to_numeric(s, errors="coerce").dropna().sort_index()


def fred(sid: str) -> pd.Series:
    return cached("FRED", sid, _fred)


def valet(sid: str) -> pd.Series:
    return cached("BoC", sid, _valet)


def monthly(s: pd.Series, lag_days: int = 0, lag_months: int = 0) -> pd.Series:
    """Month-end value that had been published by month end. lag_days moves daily/weekly observations to
    their release date; lag_months is for monthly data dated the 1st of the month it describes."""
    s = s.copy()
    s.index = s.index + pd.Timedelta(days=lag_days)
    m = s.resample("ME").last()
    # shift by calendar months (not rows) so the latest release lands in the month it was published
    return m.shift(lag_months, freq="ME") if lag_months else m


def yoy(s):
    return s.pct_change(12, fill_method=None) * 100


def expanding_z(s, min_periods=60, cap=3.0):
    mu, sd = s.expanding(min_periods).mean(), s.expanding(min_periods).std()
    return ((s - mu) / sd).clip(-cap, cap)


def build_inputs():
    print("Downloading FRED series...")
    f = {sid: fred(sid) for sid in ["WALCL", "WTREGEN", "RRPONTSYD", "ECBASSETSW", "JPNASSETS", "DEXUSEU", "DEXJPUS",
                                    "M2SL", "NFCI", "BAA10Y", "DRTSCILM", "DFF", "DEXCAUS"]}
    print("Downloading Bank of Canada series...")
    b = {sid: valet(sid) for sid in ["V36610", "V41552801", "STATIC_ATABLE_V39079", "SLOS_BUS_LEND"]}
    print("Downloading prices...")
    px = fetch_all(["DX-Y.NYB", "^GSPC", "^GSPTSE"])
    px = {t: d["Close"].dropna() for t, d in px.items()}

    fed_bs = monthly(f["WALCL"], 1)
    tga = monthly(f["WTREGEN"], 1)
    rrp = monthly(f["RRPONTSYD"] * 1000, 1)
    ecb_usd = monthly(f["ECBASSETSW"], 7) * monthly(f["DEXUSEU"], 3)
    boj_usd = monthly(f["JPNASSETS"], 0, 1) * 100 / monthly(f["DEXJPUS"], 3)
    g3_parts = pd.concat([fed_bs, ecb_usd, boj_usd], axis=1)
    g3_parts.iloc[-1] = g3_parts.iloc[-1].fillna(g3_parts.iloc[-2])   # month in progress only
    g3 = g3_parts.dropna().sum(axis=1)
    net_liq = (fed_bs - tga - rrp.reindex(fed_bs.index).fillna(0)).dropna()
    m2 = monthly(f["M2SL"], 0, 1)
    dxy = px["DX-Y.NYB"].resample("ME").last()
    baa = monthly(f["BAA10Y"], 1)
    nfci = monthly(f["NFCI"], 5)
    sloos = monthly(f["DRTSCILM"], 0, 1)
    dff = f["DFF"].resample("ME").mean()
    dff.iloc[-1] = f["DFF"].iloc[-1]   # month in progress: the rate in force now, not a partial-month average

    boc_bs = monthly(b["V36610"], 1)
    m2pp = monthly(b["V41552801"], 0, 2)
    on_rate = b["STATIC_ATABLE_V39079"].resample("ME").last().ffill()   # rate in force (series only posts on decision days)
    slos_ca = monthly(b["SLOS_BUS_LEND"], 0, 2)
    usdcad = monthly(f["DEXCAUS"], 3)

    us = {
        "G3 central banks": yoy(g3),
        "Fed net liquidity": yoy(net_liq),
        "US M2 growth": yoy(m2) - yoy(m2).rolling(36).mean(),
        "US dollar": -yoy(dxy),
        "Credit spread": -(baa.diff(6) * 100),
        "Financial conditions": -nfci,
        "US bank lending": -sloos,
        "Fed policy rate": -dff.diff(12),
    }
    ca = {
        "BoC balance sheet": yoy(boc_bs),
        "Canada M2++ growth": yoy(m2pp) - yoy(m2pp).rolling(36).mean(),
        "BoC policy rate": -on_rate.diff(12),
        "Canadian dollar": -yoy(usdcad),
        "Canada bank lending": -slos_ca,
    }
    # Through the CURRENT month: the last point is month to date (daily/weekly inputs at their latest
    # values; monthly inputs not yet released for it carry their last published value forward one month).
    now_month = pd.Timestamp.today().normalize() + pd.offsets.MonthEnd(0)
    idx = pd.date_range("1990-01-31", now_month, freq="ME")
    quarterly = {"US bank lending", "Canada bank lending"}

    def zframe(d):
        sig = pd.DataFrame(d).reindex(idx)
        for c in quarterly & set(sig.columns):
            sig[c] = sig[c].ffill(limit=3)
        sig.iloc[-1] = sig.iloc[-1].fillna(sig.iloc[-2])
        return sig.apply(expanding_z)

    z_us, z_ca = zframe(us), zframe(ca)
    comp_us = z_us.mean(1).where(z_us.notna().sum(1) >= 4)
    global_in = z_us[["G3 central banks", "Credit spread", "Financial conditions", "US dollar"]]
    z_ca_all = pd.concat([z_ca, global_in], axis=1)
    comp_ca = z_ca_all.mean(1).where(z_ca_all.notna().sum(1) >= 5)
    return dict(us=(comp_us.dropna(), z_us, px["^GSPC"]), ca=(comp_ca.dropna(), z_ca_all, px["^GSPTSE"]))


# ── Charts ───────────────────────────────────────────────────────────────────────

def L(s):
    return [None if pd.isna(v) else round(float(v), 3) for v in s]


def liquidity_regime(comp: pd.Series, look: int = 6) -> pd.Series:
    """True = blue (supportive), False = orange (draining).
    Turns orange when the composite is falling (6-month change < 0) and sets a new 6-month low;
    stays orange until the 6-month change turns positive, then back to blue."""
    imp = comp.diff(look)
    low = comp <= comp.rolling(look + 1, min_periods=look + 1).min()
    state, out = True, []
    for c, i, lo in zip(comp, imp, low):
        if state and pd.notna(i) and i < 0 and lo:
            state = False
        elif not state and pd.notna(i) and i > 0:
            state = True
        out.append(state)
    return pd.Series(out, index=comp.index)


def plot_composite(comp, price, market: str, index_name: str) -> go.Figure:
    price = price[price.index >= comp.index[0] - pd.offsets.MonthBegin(1)]
    windows = timeframe_ranges(price.index)
    cd = comp.index.strftime("%Y-%m-%d").tolist()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.06)
    # Price line coloured by liquidity momentum (see liquidity_regime): orange while the composite is falling to new
    # 6-month lows, back to blue once its 6-month change turns positive. Each day takes its month's state.
    # Two traces with gaps; each segment keeps the day after a regime change so the line stays continuous.
    reg = liquidity_regime(comp).reindex(price.index, method="bfill").ffill().astype(bool)
    pd_ = price.index.strftime("%Y-%m-%d").tolist()
    loose = price.where(reg | reg.shift(1, fill_value=False))
    tight = price.where(~reg | ~reg.shift(1, fill_value=True))
    for y, col, nm, show in [(loose, BLUE, f"{index_name} (liquidity improving or steady)", True),
                             (tight, ORANGE, f"{index_name} (liquidity draining)", True)]:
        fig.add_trace(go.Scatter(x=pd_, y=L(y), mode="lines", line=dict(color=col, width=1.6), name=nm,
                                 showlegend=show, connectgaps=False,
                                 hovertemplate=f"{index_name}: %{{y:,.0f}}<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=cd, y=L(comp.clip(lower=0)), fill="tozeroy", fillcolor="rgba(31,121,190,0.30)",
                             line=dict(width=0), hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=cd, y=L(comp.clip(upper=0)), fill="tozeroy", fillcolor="rgba(198,122,41,0.35)",
                             line=dict(width=0), hoverinfo="skip"), row=2, col=1)
    fig.add_trace(go.Scatter(x=cd, y=L(comp), mode="lines", line=dict(color=INK, width=1.8), name="Liquidity composite",
                             hovertemplate="Liquidity composite: %{y:+.2f}<extra></extra>"), row=2, col=1)
    imp = comp.diff(6)   # 6-month change ("impulse"): turns before the level
    fig.add_trace(go.Scatter(x=cd, y=L(imp), mode="lines", line=dict(color=BLUE, width=1.4, dash="dot"), name="6-month change",
                             hovertemplate="6-month change: %{y:+.2f}<extra></extra>"), row=2, col=1)
    fig.add_hline(y=0, line_color=MUTED, line_width=1.2, row=2, col=1)
    last = comp.iloc[-1]
    fig.add_trace(go.Scatter(x=[cd[-1]], y=[round(float(last), 3)], mode="markers", showlegend=False,
                             marker=dict(size=9, color="white", line=dict(color=INK, width=2)),
                             hovertemplate=f"{comp.index[-1]:%B} to date: %{{y:+.2f}}<extra></extra>"), row=2, col=1)
    fig.add_annotation(x=cd[-1], y=last, xref="x2", yref="y2", text=f"<b>{last:+.2f}</b>", showarrow=False,
                       xanchor="left", xshift=6, font=dict(size=14, color=ORANGE if last < 0 else BLUE))
    base_layout(fig, f"<b>{market} Liquidity Composite</b>  ·  with the {index_name}", windows,
                fit=[dict(ax="yaxis", tr=[0, 1], log=True), dict(ax="yaxis2", tr=[4, 5], inc=[0], step=0.5)],
                xaxes=["xaxis", "xaxis2"], height=680)
    fig.update_yaxes(title_text=index_name, row=1, col=1, type="log", tickformat=",.0f",
                     tickvals=log_ticks(price.min(), price.max()), **AXIS_STYLE)
    both = pd.concat([comp, imp])
    lo, hi = np.floor(min(both.min(), 0) * 2 - 0.3) / 2, np.ceil(max(both.max(), 0) * 2 + 0.3) / 2
    fig.update_yaxes(title_text="z-score (+ = looser)",
                     row=2, col=1, range=[lo, hi], tickformat="+.1f", **AXIS_STYLE)
    return fig


def plot_heatmap(z: pd.DataFrame, market: str, split_after: int | None = None) -> go.Figure:
    z = z.loc[START:].dropna(how="all")
    windows = timeframe_ranges(z.index)
    rows = list(z.columns)
    fig = go.Figure(go.Heatmap(
        x=z.index.strftime("%Y-%m-%d").tolist(), y=rows, z=[L(z[c]) for c in rows], zmin=-2, zmax=2,
        colorscale=[[0, ORANGE], [0.5, "#F4F4F4"], [1, BLUE]], hoverongaps=False, xgap=0, ygap=2,
        colorbar=dict(title=dict(text="z", font=dict(size=13, color=MUTED)), thickness=10, len=0.85,
                      tickvals=[-2, -1, 0, 1, 2], ticktext=["−2 tight", "−1", "0", "+1", "+2 loose"], tickfont=dict(size=12, color=MUTED)),
        hovertemplate="%{y}<br>%{x|%b %Y}: %{z:+.2f}<extra></extra>"))
    h = 150 + 38 * len(rows)
    base_layout(fig, f"<b>{market} Liquidity Inputs</b>  ·  each scored against its own history", windows,
                fit=[], xaxes=["xaxis"], height=h)
    fig.update_layout(margin=dict(l=185, r=30), hovermode="closest")
    fig.update_xaxes(hoverformat="%b %Y")
    fig.update_yaxes(autorange="reversed", showgrid=False, zeroline=False, ticksuffix="  ", tickfont=dict(size=13, color=INK))
    if split_after:
        fig.add_hline(y=split_after - 0.5, line_color=INK, line_width=1.5)
    return fig


def now_note(comp, z, market):
    """One line: month to date vs last month, and the inputs that moved it most."""
    d = (z.iloc[-1] - z.iloc[-2]).dropna()
    d = d[d.abs() >= 0.05].sort_values(key=abs, ascending=False).head(3)
    moves = ", ".join(f"{k} {v:+.2f}" for k, v in d.items()) or "no input moved by more than 0.05"
    return (f'<p class="now"><b>{comp.index[-1]:%B} so far: {comp.iloc[-1]:+.2f}</b> '
            f'(vs {comp.iloc[-2]:+.2f} at the end of {comp.index[-2]:%B}). Biggest moves this month: {moves}. '
            f'Monthly inputs not yet published for {comp.index[-1]:%B} are carried at their last value.</p>')


def build_report() -> str:
    data = build_inputs()
    comp_ca, z_ca, tsx = data["ca"]
    comp_us, z_us, spx = data["us"]
    for nm, c in (("Canada", comp_ca), ("US", comp_us)):
        print(f"  {nm} composite {c.index[-1]:%b %Y}: {c.iloc[-1]:+.2f}")
    return "\n".join([
        f'<div class="section"><h2>Canada</h2>{now_note(comp_ca, z_ca, "Canada")}</div>',
        fig_to_div(plot_composite(comp_ca, tsx, "Canada", "S&P/TSX Composite")),
        fig_to_div(plot_heatmap(z_ca, "Canada", split_after=5)),
        f'<div class="section"><h2>United States</h2>{now_note(comp_us, z_us, "US")}</div>',
        fig_to_div(plot_composite(comp_us, spx, "US", "S&P 500")),
        fig_to_div(plot_heatmap(z_us, "US")),
    ]), comp_ca.index[-2]


PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Global Liquidity Index</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
{fit_js}
<style>
  body {{ background: #FFFFFF; color: #363636; font-family: Arial, sans-serif; font-size: 16px; line-height: 1.55; margin: 0; padding: 0 0 32px; }}
  header {{ padding: 18px 16px 12px; border-bottom: 1px solid #E6E6E6; }}
  header h1 {{ margin: 0 0 6px; font-size: 28px; color: #363636; }}
  header .meta {{ color: #555555; font-size: 15px; }}
  .intro {{ padding: 12px 16px 0; }}
  .intro p {{ margin: 0 0 8px; }}
  .intro .legend {{ font-size: 15px; color: #555555; margin-top: 16px; }}
  .sw {{ display: inline-block; width: 22px; height: 10px; border-radius: 2px; margin: 0 6px 0 2px; vertical-align: middle; }}
  .section {{ padding: 16px 16px 0; }}
  .section h2 {{ margin: 0; font-size: 23px; color: #363636; border-bottom: 3px solid #C67A29; display: inline-block; padding-bottom: 4px; }}
  .now {{ margin: 10px 0 0; font-size: 15px; color: #363636; }}
  .source {{ color: #555555; font-size: 14px; padding: 20px 16px 0; border-top: 1px solid #E6E6E6; margin-top: 24px; }}
</style>
</head>
<body>
<header>
  <h1>Global Liquidity Index</h1>
  <div class="meta">Updated {date_str} &middot; Monthly data through {data_month}, plus {now_month} to date</div>
</header>
<div class="intro">
  <p>The liquidity composite tracks whether money and credit conditions are looser or tighter than normal. It combines
  central bank balance sheets, money supply growth, policy rate changes, the currency, credit spreads, financial conditions
  and bank lending standards. Each input is scored against its own history (0 = average, +1 = one standard deviation looser
  than average), using only data that had been published at the time, and the composite is their average.</p>
  <p>Above zero, liquidity has been a tailwind for stocks; below zero, a headwind. The Canadian composite adds four global
  inputs to its five domestic ones, because the TSX trades heavily on global money. Historically it has mattered more for
  the TSX than the US version has for the S&amp;P 500: when the Canadian composite first dropped below zero after at least
  six months above it, the TSX fell 10% or more within a year in 6 of 9 cases.</p>
  <p>The dotted line is the composite's 6-month change. It turns before the composite itself, crossing zero when liquidity
  starts improving or fading, and since 2009 it has been the more consistent of the two as a signal for both the TSX and the S&amp;P 500.</p>
  <p class="legend"><span class="sw" style="background:#1F79BE"></span>Looser than normal
  &nbsp;&nbsp;<span class="sw" style="background:#C67A29"></span>Tighter than normal
  &nbsp;&nbsp;<span style="display:inline-block;width:22px;border-top:2px dotted #1F79BE;margin:0 6px 0 2px;vertical-align:middle"></span>6-month change in the composite
  &nbsp;&nbsp;The index line turns orange while the composite is falling to new 6-month lows, and back to blue once its 6-month change turns positive.
  &nbsp;&nbsp;Composites start in 1995. Inputs with shorter histories join as they become available.</p>
</div>
{charts}
<div class="source">Source: 5i Research, Bank of Canada, FRED, Yahoo Finance.</div>
</body>
</html>
"""


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    charts, last_month = build_report()
    html = PAGE_TEMPLATE.format(fit_js=FIT_AXES_JS, date_str=datetime.now().strftime("%B %d, %Y"),
                                data_month=last_month.strftime("%B %Y"),
                                now_month=(last_month + pd.offsets.MonthEnd(1)).strftime("%B"), charts=charts)
    out_path = os.path.join(OUTPUT_DIR, "Liquidity_Index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(with_fullscreen(html))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        annotate("error", f"Liquidity page failed: {e.__class__.__name__}: {str(e)[:300]}")
        raise
    if STALE:
        hint = " FRED_API_KEY is not set." if not os.environ.get("FRED_API_KEY") else ""
        annotate("warning", f"Used cached data for {len(STALE)} series ({', '.join(STALE[:8])}{'...' if len(STALE) > 8 else ''}).{hint}")
