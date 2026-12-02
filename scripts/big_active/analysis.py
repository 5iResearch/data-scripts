"""Big Active Tracker - window ladder analysis.

Reads the data already built into Big_Active_Tracker.html and checks the same names across
windows (all history / 1M / 5D / 1D) and views (stock pickers vs all, $ vs % of market cap) to find:
  - steady buying/selling: top of the list in every window
  - accelerating: buying pace in the last 5 days well above its longer-run pace (moving up the list)
  - fading: big on the longer windows, little or nothing lately (moving down the list)
  - flips: top buy on 1M but top sell on 5D, or the other way
  - rolling 5D rank history: how many recent days each name sat in the top list
Writes Big_Active_Analysis.html. Run after tracker.py (run.bat does both).
"""
import html
import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PAGES = Path(os.environ.get("BAT_OUT") or HERE)   # same folder the tracker writes its page to
SRC = PAGES / "Big_Active_Tracker.html"
OUT = PAGES / "Big_Active_Analysis.html"
TOPN = 25                 # "top of the list" = top 25, same as the page's first screen
MIN_BPS_USD = 250_000     # % of mkt cap view ignores trades smaller than this (tiny-cap noise)
ROLL_LOOKBACK = 20        # rolling 5D history: last 20 trading days

# ------------------------------------------------------------------ load
txt = SRC.read_text(encoding="utf-8")
m = re.search(r"const DATA = (\{.*?\});\n", txt, re.S)
D = json.loads(m.group(1))
S, F, dates = D["stocks"], D["funds"], D["dates"]
NS, NF, ND = len(S), len(F), len(dates)
first = {int(k): v for k, v in D["first"].items()}
mcap = np.array([(s["m"] or np.nan) * 1e6 for s in S])          # USD

act = np.zeros((NS, ND, NF))                                    # ex-flows $ per stock/date/fund
net = np.zeros((NS, ND, NF))
for si, di, fi, n, a, fl in D["trades"]:
    act[si, di, fi] += a * 1e3
    net[si, di, fi] += n * 1e3
cum = np.concatenate([np.zeros((NS, 1, NF)), np.cumsum(act, axis=1)], axis=1)  # cum[:, d+1] = sum through d


def covered(start, style):
    """Funds counted in a window: right style, fetched OK, with a snapshot at/before the window start."""
    out = []
    for i, f in enumerate(F):
        if style != "All" and f["sty"] != style:
            continue
        if i in first and first[i] <= start and f["last"]:
            out.append(i)
    return out


def window(end, length, style="Discretionary"):
    """Per-stock, per-fund ex-flows $ for trades dated in (start, end]."""
    start = max(0, end - length)
    fs = covered(start, style)
    w = cum[:, end + 1, :] - cum[:, start + 1, :]
    return w[:, fs], fs, start


def ranks(v, by="usd"):
    """Buy ranks (1 = biggest buy) and sell ranks for a per-stock value vector; None outside TOPN."""
    key = v.copy()
    if by == "bps":
        ok = np.isfinite(mcap) & (np.abs(v) >= MIN_BPS_USD)
        key = np.where(ok, v / np.where(np.isfinite(mcap), mcap, 1) * 1e4, 0)
    order_b = [i for i in np.argsort(-key) if key[i] > 0][:TOPN]
    order_s = [i for i in np.argsort(key) if key[i] < 0][:TOPN]
    rb = {int(i): r + 1 for r, i in enumerate(order_b)}
    rs = {int(i): r + 1 for r, i in enumerate(order_s)}
    return rb, rs, key


END = ND - 1
WINS = [("all", END, f"All ({END}d)"), ("1M", 21, "1M"), ("5D", 5, "5D"), ("1D", 1, "1D")]
WINS = [w for w in WINS if w[1] <= END]
if END <= 5:  # need more than a week of history to compare windows
    OUT.write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Big Active — window ladder analysis</title></head>
<body style="font:15px -apple-system,Segoe UI,sans-serif;color:#363636;max-width:760px;margin:40px auto">
<h1 style="font-size:22px">Big Active — window ladder analysis</h1><p>Only {ND} days of holdings so far (through {D["latest"]}).
The ladder compares all history, 1M, 5D and 1D, so it needs more than a week of history. It fills in on its own as the daily runs add days.</p>
</body></html>""", encoding="utf-8")
    print(f"wrote {OUT.name}: placeholder, only {ND} dates")
    raise SystemExit(0)

# ------------------------------------------------------------------ ladder (main view)
lad = {}
cov_note = {}
for key, L, lab in WINS:
    w, fs, start = window(END, L)
    v = w.sum(axis=1)
    rb, rs, _ = ranks(v)
    lad[key] = dict(v=v, rb=rb, rs=rs, w=w, fs=fs, L=END - start)
    cov_note[lab] = [F[i]["t"] for i in fs]

# robustness: in how many of 4 views is the name top-N on 5D (and 1M)
def view_hits(L):
    hits_b, hits_s = np.zeros(NS, int), np.zeros(NS, int)
    for style in ("Discretionary", "All"):
        w, fs, _ = window(END, L, style)
        v = w.sum(axis=1)
        for by in ("usd", "bps"):
            rb, rs, _ = ranks(v, by)
            for i in rb: hits_b[i] += 1
            for i in rs: hits_s[i] += 1
    return hits_b, hits_s

L_mid = 21 if END >= 21 else END
L_short = 5 if END >= 5 else END
vh_b, vh_s = view_hits(L_short)

# ------------------------------------------------------------------ rolling 5D ranks
roll_dates = list(range(L_short, ND))
roll_b = {}   # si -> list of rank or None for each roll date
roll_s = {}
for d in roll_dates:
    w, fs, _ = window(d, L_short)
    rb, rs, _ = ranks(w.sum(axis=1))
    for si, r in rb.items(): roll_b.setdefault(si, {})[d] = r
    for si, r in rs.items(): roll_s.setdefault(si, {})[d] = r

recent = roll_dates[-ROLL_LOOKBACK:]


def roll_stats(book, si):
    r = book.get(si, {})
    days = sum(1 for d in recent if d in r)
    streak = 0
    for d in reversed(roll_dates):
        if d in r: streak += 1
        else: break
    return days, streak, [r.get(d) for d in roll_dates]


# ------------------------------------------------------------------ classify
def pace(si, longkey="all"):
    """5D pace vs longer-window pace: 1 = steady, >1 speeding up, <1 slowing, <0 reversed."""
    lv, ll = lad[longkey]["v"][si], lad[longkey]["L"]
    sv, sl = lad["5D"]["v"][si], lad["5D"]["L"]
    if lv == 0 or ll <= sl:
        return np.nan
    return (sv / sl) / (lv / ll)


def drivers(si, key):
    w, fs = lad[key]["w"][si], lad[key]["fs"]
    tot = w.sum()
    if tot == 0:
        return ""
    parts = sorted(((F[fs[j]]["t"], x) for j, x in enumerate(w) if np.sign(x) == np.sign(tot) and abs(x) > 0),
                   key=lambda t: -abs(t[1]))
    return ", ".join(f"{t} {abs(x)/abs(tot)*100:.0f}%" for t, x in parts[:3])


def nfunds(si, key, sign):
    w = lad[key]["w"][si]
    return int(((w * sign) > 0).sum())


have = [k for k, _, _ in WINS]
longk = "all" if "all" in have else have[0]
cand = set()
for k in have:
    cand |= set(lad[k]["rb"]) | set(lad[k]["rs"])
rows = []
for si in cand:
    s = S[si]
    r = dict(si=si, t=s["t"] or s["y"], n=s["n"], reg=s["r"], m=s["m"], sec=s["s"])
    for k in have:
        r["b_" + k] = lad[k]["rb"].get(si)
        r["s_" + k] = lad[k]["rs"].get(si)
        r["v_" + k] = lad[k]["v"][si]
    r["pace"] = pace(si, longk) if "5D" in have and longk != "5D" else np.nan
    r["dB"], r["stB"], r["trB"] = roll_stats(roll_b, si)
    r["dS"], r["stS"], r["trS"] = roll_stats(roll_s, si)
    r["vhb"], r["vhs"] = int(vh_b[si]), int(vh_s[si])
    rows.append(r)

long_keys = [k for k in ("all", "1M") if k in have]


def top(r, side, k):
    return r[("b_" if side > 0 else "s_") + k] is not None


groups = {}
for side, nm in ((1, "buy"), (-1, "sell")):
    steady = [r for r in rows if all(top(r, side, k) for k in long_keys + ["5D"])]
    steady.sort(key=lambda r: -(r["dB"] if side > 0 else r["dS"]) * 1e12 - abs(r["v_" + longk]))
    accel = [r for r in rows if top(r, side, "5D") and not top(r, side, longk)
             and r["v_5D"] * side > 0 and (np.isnan(r["pace"]) or r["pace"] > 2 or r["v_" + longk] * side <= 0)]
    accel.sort(key=lambda r: -abs(r["v_5D"]))
    fade = [r for r in rows if top(r, side, longk) and not top(r, side, "5D")
            and (np.isnan(r["pace"]) or r["pace"] < 0.35)]
    fade.sort(key=lambda r: -abs(r["v_" + longk]))
    groups[nm] = dict(steady=steady, accel=accel, fade=fade)

flips = []
if "1M" in have:
    for r in rows:
        if r["b_1M"] and r["s_5D"]:
            flips.append((r, "Bought on 1M → selling on 5D"))
        elif r["s_1M"] and r["b_5D"]:
            flips.append((r, "Sold on 1M → buying on 5D"))
    flips.sort(key=lambda x: -abs(x[0]["v_5D"]))

# ------------------------------------------------------------------ html
def fm(v):
    a = abs(v)
    s = "−" if v < 0 else "+"
    if a >= 1e9: return f"{s}${a/1e9:.2f}B"
    if a >= 1e6: return f"{s}${a/1e6:.1f}M"
    return f"{s}${a/1e3:.0f}K"


def fcap(mm):
    if not mm: return "—"
    return f"${mm/1e6:.2f}T" if mm >= 1e6 else (f"${mm/1e3:.1f}B" if mm >= 1e3 else f"${mm:.0f}M")


def rk(r, k):
    b, s = r.get("b_" + k), r.get("s_" + k)
    if b: return f'<td class="rk b" style="--a:{(TOPN + 1 - b) / TOPN:.2f}">B{b}</td>'
    if s: return f'<td class="rk s" style="--a:{(TOPN + 1 - s) / TOPN:.2f}">S{s}</td>'
    v = r.get("v_" + k, 0)
    return f'<td class="rk muted">{"·" if abs(v) < 1 else ("+" if v > 0 else "−")}</td>'


def spark(tr, side):
    """rank over time, top of chart = rank 1; gaps where outside top N."""
    W, H, n = 150, 26, len(tr)
    if n < 2: return ""
    xs = lambda i: 2 + i * (W - 4) / (n - 1)
    ys = lambda r: 2 + (r - 1) * (H - 4) / (TOPN - 1)
    col = "#1F79BE" if side > 0 else "#C67A29"
    segs, cur = [], []
    for i, r in enumerate(tr):
        if r is None:
            if cur: segs.append(cur); cur = []
        else:
            cur.append(f"{xs(i):.1f},{ys(r):.1f}")
    if cur: segs.append(cur)
    body = "".join(f'<polyline points="{" ".join(sg)}" fill="none" stroke="{col}" stroke-width="1.6"/>' if len(sg) > 1
                   else f'<circle cx="{sg[0].split(",")[0]}" cy="{sg[0].split(",")[1]}" r="1.8" fill="{col}"/>' for sg in segs)
    return (f'<svg width="{W}" height="{H}" class="sp"><rect x="0" y="0" width="{W}" height="{H}" fill="#f4f6f8"/>'
            f'<line x1="0" x2="{W}" y1="{ys(10):.1f}" y2="{ys(10):.1f}" stroke="#dde2e8" stroke-dasharray="2 2"/>{body}</svg>')


def table(rs, side, extra_col, extra_fn, limit=15):
    if not rs:
        return '<p class="muted">None right now.</p>'
    hd = "".join(f"<th>{lab}</th>" for k, _, lab in WINS)
    h = (f'<table><thead><tr><th>Stock</th><th class="n">Mkt cap</th>{hd}<th class="n">{extra_col}</th>'
         f'<th class="n" title="days in top {TOPN} on the rolling 5D list, last {len(recent)} days">5D-list days</th>'
         f'<th>Rolling 5D rank</th><th class="n" title="of 4 views (stock pickers/all × $/% of cap) where it is top {TOPN} on 5D">Views</th>'
         f'<th>Driven by ({lad[longk]["L"]}d)</th></tr></thead><tbody>')
    for r in rs[:limit]:
        d = r["dB"] if side > 0 else r["dS"]
        tr = r["trB"] if side > 0 else r["trS"]
        vh = r["vhb"] if side > 0 else r["vhs"]
        tag = '<span class="tag ca">CA</span>' if r["reg"] == "Canada" else ('<span class="tag">Intl</span>' if r["reg"] == "Intl" else "")
        h += (f'<tr><td><b>{html.escape(str(r["t"]))}</b> <span class="nm">{html.escape(str(r["n"]))}</span>{tag}</td>'
              f'<td class="n">{fcap(r["m"])}</td>' + "".join(rk(r, k) for k, _, _ in WINS) +
              f'<td class="n">{extra_fn(r)}</td><td class="n">{d}/{len(recent)}</td><td>{spark(tr[-ROLL_LOOKBACK - 5:], side)}</td>'
              f'<td class="n">{vh}/4</td><td class="drv">{html.escape(drivers(r["si"], longk))}</td></tr>')
    return h + "</tbody></table>"


fp = lambda r: ("—" if np.isnan(r["pace"]) else f'{r["pace"]:.1f}×')
pace_col = "Pace 5D vs all"
v5 = lambda r: fm(r["v_5D"])
vL = lambda r: fm(r["v_" + longk])


def bullets():
    out = []
    for nm, side in (("buy", 1), ("sell", -1)):
        g = groups[nm]
        word = "buying" if side > 0 else "selling"
        if g["steady"]:
            names = ", ".join(f'<b>{html.escape(str(r["t"]))}</b> ({fm(r["v_" + longk])})' for r in g["steady"][:6])
            out.append(f"Steady {word}, top {TOPN} on every window: {names}.")
        if g["accel"]:
            names = ", ".join(f'<b>{html.escape(str(r["t"]))}</b> ({fm(r["v_5D"])} in 5D)' for r in g["accel"][:6])
            out.append(f"{word.capitalize()} picking up (big on 5D, not on the longer window): {names}.")
        if g["fade"]:
            names = ", ".join(f'<b>{html.escape(str(r["t"]))}</b>' for r in g["fade"][:6])
            out.append(f"{word.capitalize()} fading (big on the longer window, little lately): {names}.")
    if flips:
        names = ", ".join(f'<b>{html.escape(str(r["t"]))}</b> ({lab.split("→")[1].strip()})' for r, lab in flips[:6])
        out.append(f"Flipped direction: {names}.")
    robust = sorted([r for r in rows if r["vhb"] == 4], key=lambda r: -r["v_5D"])
    if robust:
        out.append("Top-25 buys on 5D in all four views (stock pickers and all funds, $ and % of cap): " +
                   ", ".join(f'<b>{html.escape(str(r["t"]))}</b>' for r in robust[:8]) + ".")
    return "".join(f"<li>{b}</li>" for b in out)


cov_html = "".join(f"<li><b>{lab}</b>: {len(v)} funds — {', '.join(v) if v else 'none yet'}</li>" for lab, v in cov_note.items())
all_funds = [f["t"] for f in F if f["sty"] == "Discretionary"]
missing = sorted(set(all_funds) - set(cov_note[WINS[0][2]]))

flip_html = '<p class="muted">None right now.</p>'
if flips:
    hd = "".join(f"<th>{lab}</th>" for k, _, lab in WINS)
    flip_html = f'<table><thead><tr><th>Stock</th><th>What changed</th>{hd}<th class="n">1M $</th><th class="n">5D $</th></tr></thead><tbody>'
    for r, lab in flips[:15]:
        flip_html += (f'<tr><td><b>{html.escape(str(r["t"]))}</b> <span class="nm">{html.escape(str(r["n"]))}</span></td><td>{lab}</td>' +
                      "".join(rk(r, k) for k, _, _ in WINS) + f'<td class="n">{fm(r["v_1M"])}</td><td class="n">{fm(r["v_5D"])}</td></tr>')
    flip_html += "</tbody></table>"

page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Big Active — window ladder analysis</title>
<style>
body{{font:14px/1.45 -apple-system,Segoe UI,Roboto,sans-serif;color:#363636;background:#fff;margin:0}}
main{{max-width:1240px;margin:0 auto;padding:24px 28px 60px}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:17px;margin:34px 0 6px;color:#1F79BE}} h3{{font-size:14px;margin:20px 0 6px}}
.sub,.muted{{color:#7a8089}} .note{{background:#fff7ec;border-left:3px solid #C67A29;padding:10px 14px;margin:14px 0;font-size:13px}}
.key{{background:#f2f7fc;border-left:3px solid #1F79BE;padding:10px 14px 10px 30px;margin:14px 0}} .key li{{margin:4px 0}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;margin:6px 0}} th{{text-align:left;font-weight:600;color:#59606a;border-bottom:2px solid #e3e7ec;padding:5px 6px;white-space:nowrap}}
td{{border-bottom:1px solid #eef1f4;padding:4px 6px;vertical-align:middle}} .n{{text-align:right;white-space:nowrap}}
.nm{{color:#7a8089;font-size:11.5px}} .drv{{font-size:11.5px;color:#59606a}}
.rk{{text-align:center;font-weight:600;font-size:11.5px;width:58px}}
.rk.b{{background:rgba(31,121,190,calc(.12 + .5*var(--a)));color:#0d3e66}} .rk.s{{background:rgba(198,122,41,calc(.12 + .5*var(--a)));color:#6b3a07}}
.tag{{font-size:10px;padding:1px 5px;border-radius:3px;background:#eceff3;margin-left:5px}} .tag.ca{{background:#fde8e8;color:#a22}}
.sp{{display:block}} .two{{display:grid;grid-template-columns:1fr;gap:6px}}
</style></head><body><main>
<h1>Big Active — window ladder analysis</h1>
<div class="sub">Same names checked across windows and views · holdings through <b>{D["latest"]}</b> · built {datetime.now():%Y-%m-%d %H:%M} · main view: stock pickers, ex-flows $, top {TOPN}</div>

<div class="note"><b>Coverage.</b> A fund only counts in a window if the tracker has its holdings from the start of that window.
Capital Group, JPMorgan and ARK don't publish past holdings, so until their history builds up every window here is BlackRock only
(not yet counted: {", ".join(missing) if missing else "none"}). Rerun after each daily update; this page widens on its own.
<ul style="margin:6px 0 0">{cov_html}</ul></div>

<h2>What stands out</h2>
<ul class="key">{bullets() or "<li>Not enough history yet.</li>"}</ul>

<p class="muted" style="font-size:12.5px">How to read the ladder: <b>B3</b> = 3rd-biggest buy in that window, <b>S3</b> = 3rd-biggest sell, darker = higher on the list;
<b>+</b>/<b>−</b> = bought/sold but outside the top {TOPN}. <b>Pace</b> = buying per day over the last 5 days ÷ buying per day over all history
(1× = steady, 3× = speeding up, below 0.35× = slowing, negative = reversed). The rolling chart shows the name's rank on the 5-day list each day
(top of the box = #1, dashed line = #10, gaps = not in the top {TOPN}).</p>

<h2>Buys</h2>
<h3>Steady buying — top {TOPN} on every window</h3>{table(groups["buy"]["steady"], 1, "$ all", vL)}
<h3>Moving up — buying picking up lately</h3>{table(groups["buy"]["accel"], 1, pace_col, fp)}
<h3>Moving down — buying fading</h3>{table(groups["buy"]["fade"], 1, pace_col, fp)}

<h2>Sells</h2>
<h3>Steady selling — top {TOPN} on every window</h3>{table(groups["sell"]["steady"], -1, "$ all", vL)}
<h3>Selling picking up lately</h3>{table(groups["sell"]["accel"], -1, pace_col, fp)}
<h3>Selling fading</h3>{table(groups["sell"]["fade"], -1, pace_col, fp)}

<h2>Flips — direction changed between 1M and 5D</h2>{flip_html}

<h2>Caveats</h2>
<ul class="muted" style="font-size:12.5px">
<li>Ex-flows strips out buying that just invests new ETF money; what's left is the managers' own decisions (plus some noise from cash management).</li>
<li>BlackRock's stock pickers here are mostly thematic (BAI, IDEF, BILT) plus BLCR, BLCV and BFLX, so the lists lean to AI, defense and infrastructure until Capital Group and JPMorgan history arrives.</li>
<li>Trades under ${D["min_trade"]/1e3:.0f}K per fund per day are not in the data. The % of market cap view ignores trades under ${MIN_BPS_USD/1e3:.0f}K.</li>
<li>One manager can dominate a name: check "Driven by". A name bought by several funds is a stronger signal than one fund's big trade.</li>
</ul></main></body></html>"""
OUT.write_text(page, encoding="utf-8")
print(f"wrote {OUT.name}: {len(rows)} names on some list; steady buys {len(groups['buy']['steady'])}, "
      f"accel {len(groups['buy']['accel'])}, fade {len(groups['buy']['fade'])}, flips {len(flips)}")
