"""CTA Positioning: audit of the two notebooks + rebuilt model report. Run fetch_data.py first."""
import json, os, pathlib, datetime as dt
import numpy as np, pandas as pd
import cta_model as M

OUT = (pathlib.Path(os.environ['CTA_OUT']) / 'CTA_Positioning_Model.html') if os.environ.get('CTA_OUT') else pathlib.Path(__file__).parent / 'CTA Positioning Model.html'
OUT.parent.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, INK, MUTED, GRID, FAINT = '#1F79BE', '#C67A29', '#363636', '#6B7280', '#E5E7EB', '#9CA3AF'

B, Bavg = M.fund_beta_panel()
calib = np.polyfit(*pd.concat([M.new_eq.reindex(Bavg.index), Bavg], axis=1).dropna().T.values, 1)
calib_o = np.polyfit(*pd.concat([M.orig_eq.reindex(Bavg.index), Bavg], axis=1).dropna().T.values, 1)
new_beta = M.new_eq * calib[0] + calib[1]
orig_beta = M.orig_eq * calib_o[0] + calib_o[1]
lev = M.cftc_levfunds()
spx = M.spx


def iso(ix):
    return [d.strftime('%Y-%m-%d') for d in ix]


def L(s, d=4):
    return [None if pd.isna(v) else round(float(v), d) for v in s]


def fmt(v, d=1, plus=True):
    return '–' if v is None or pd.isna(v) else (f'{v:+.{d}f}' if plus else f'{v:.{d}f}')


def table(head, rows, cls='num'):
    h = ''.join(f'<th>{x}</th>' for x in head)
    b = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in r) + '</tr>' for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


base = dict(paper_bgcolor='#fff', plot_bgcolor='#fff', font=dict(family='Segoe UI, Arial', color=INK, size=12),
            margin=dict(l=60, r=20, t=30, b=40), hovermode='x unified', legend=dict(orientation='h', y=1.1, x=0))
ax = dict(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
charts = {}

# 1. tracking chart (weekly)
w = Bavg.index
corr = {nm: m.reindex(w).corr(Bavg) for nm, m in [('orig', M.orig_eq), ('new', M.new_eq)]}
corr_test = {nm: m.reindex(w)['2019':].corr(Bavg['2019':]) for nm, m in [('orig', M.orig_eq), ('new', M.new_eq)]}
charts['track'] = dict(data=[
    dict(type='scatter', x=iso(w), y=L(Bavg * 100, 1), name='Measured: avg equity beta of 5 managed-futures funds', line=dict(color=INK, width=2), hovertemplate='%{y:.0f}%'),
    dict(type='scatter', x=iso(w), y=L(new_beta.reindex(w) * 100, 1), name=f'Rebuilt model (r = {corr["new"]:.2f})', line=dict(color=BLUE, width=2), hovertemplate='%{y:.0f}%'),
    dict(type='scatter', x=iso(w), y=L(orig_beta.reindex(w) * 100, 1), name=f'Original notebook (r = {corr["orig"]:.2f})', line=dict(color=ORANGE, width=1.5, dash='dot'), hovertemplate='%{y:.0f}%')],
    layout=dict(**base, height=400, yaxis=dict(**{**ax, 'zeroline': True, 'zerolinecolor': MUTED}, title='Equity exposure, % of fund NAV', ticksuffix='%'), xaxis=dict(**ax)))

# 2. long history: model + S&P
h = M.new_eq.loc['1990':].resample('W-FRI').last()
sp = spx.loc['1990':].resample('W-FRI').last()
charts['hist'] = dict(data=[
    dict(type='scatter', x=iso(sp.index), y=L(sp, 1), name='S&P 500 (log)', line=dict(color=INK, width=1.5), xaxis='x', yaxis='y', hovertemplate='%{y:,.0f}'),
    dict(type='scatter', x=iso(h.index), y=L((h.clip(lower=0) * calib[0] + 0) * 100, 1), fill='tozeroy', fillcolor='rgba(31,121,190,0.25)', line=dict(width=0), hoverinfo='skip', showlegend=False, xaxis='x', yaxis='y2'),
    dict(type='scatter', x=iso(h.index), y=L((h.clip(upper=0) * calib[0]) * 100, 1), fill='tozeroy', fillcolor='rgba(198,122,41,0.3)', line=dict(width=0), hoverinfo='skip', showlegend=False, xaxis='x', yaxis='y2'),
    dict(type='scatter', x=iso(h.index), y=L(h * calib[0] * 100, 1), name='Model CTA equity exposure (% NAV, net of avg)', line=dict(color=BLUE, width=1.5), xaxis='x', yaxis='y2', hovertemplate='%{y:+.0f}%')],
    layout=dict(**base, height=560, xaxis=dict(**ax, anchor='y2'),
                yaxis=dict(**ax, domain=[0.45, 1], type='log', title='S&P 500', tickvals=[250, 500, 1000, 2000, 4000, 8000]),
                yaxis2=dict(**{**ax, 'zeroline': True, 'zerolinecolor': MUTED}, domain=[0, 0.38], title='Long / short', ticksuffix='%')))

# 3. predictive tests
lab = ['<20 (stretched short)', '20-50', '50-80', '>80 (stretched long)']
pr_o, pr_n = M.pct_rank_1y(M.orig_eq), M.pct_rank_1y(M.new_eq)
t21_o = M.fwd_stats(pr_o, [-1, 20, 50, 80, 101], lab)
t63_o = M.fwd_stats(pr_o, [-1, 20, 50, 80, 101], lab, h=63)
t63_n = M.fwd_stats(pr_n, [-1, 20, 50, 80, 101], lab, h=63)
t63_lvl = M.fwd_stats(M.new_eq, [-9, -0.5, 0, 0.5, 9], ['Deep short (< −0.5)', 'Short', 'Long', 'Strong long (> 0.5)'], h=63)
beta_d = Bavg.reindex(spx.index, method='ffill')
t63_beta = M.fwd_stats(beta_d, [-9, -0.05, 0.1, 0.25, 9], ['Short (< −5%)', 'Flat (−5 to 10%)', 'Long (10–25%)', 'Very long (> 25%)'], h=63, start='2010')
cats = lab
charts['pred'] = dict(data=[
    dict(type='bar', name='Original notebook', x=cats, y=L(t63_o.loc[cats, 'dd10%'], 1), marker=dict(color=ORANGE), text=[f'{v:.0f}%' for v in t63_o.loc[cats, 'dd10%']], textposition='outside'),
    dict(type='bar', name='Rebuilt model', x=cats, y=L(t63_n.loc[cats, 'dd10%'], 1), marker=dict(color=BLUE), text=[f'{v:.0f}%' for v in t63_n.loc[cats, 'dd10%']], textposition='outside')],
    layout=dict(**{**base, 'hovermode': 'closest'}, height=330, barmode='group', bargap=0.35, bargroupgap=0.08,
                yaxis=dict(**ax, title='Odds of a 10%+ drop in 3 months (%)', range=[0, 32]), xaxis=dict(**ax),
                shapes=[dict(type='line', xref='paper', x0=0, x1=1, y0=t63_o.loc['All days', 'dd10%'], y1=t63_o.loc['All days', 'dd10%'], line=dict(color=MUTED, dash='dash', width=1))],
                annotations=[dict(xref='paper', x=1, y=t63_o.loc['All days', 'dd10%'], text=f'All days {t63_o.loc["All days", "dd10%"]:.0f}%', showarrow=False, xanchor='right', yanchor='bottom', font=dict(color=MUTED, size=11))]))


def stats_rows(t):
    return [[k, f'{int(r["days"]):,}', f'{r["avg"]:+.1f}%', f'{r["up%"]:.0f}%', f'{r["dd5%"]:.0f}%', f'{r["dd10%"]:.0f}%'] for k, r in t.iterrows()]


SH = ['', 'Days', 'Avg S&P return', '% up', 'Odds of 5%+ drop', 'Odds of 10%+ drop']

# 4. current + scenarios
names = {'SPX': 'S&P 500', 'NDX': 'Nasdaq 100', 'Bonds': 'Long Treasuries', 'Gold': 'Gold', 'Oil': 'Crude oil', 'USD': 'US dollar'}
# ── Section 4: plain-English positions table ──
def flip_any(s, days):
    """Smallest straight-line move over `days` sessions that flips the sign of the trend signal (bisection; up to +200% / -90%)."""
    s = s.dropna(); base = M.trend_strength(s).iloc[-1]; d = 1 if base < 0 else -1
    idx = pd.bdate_range(s.index[-1] + pd.Timedelta(days=1), periods=days); w = np.arange(1, days + 1) / days
    flips = lambda sh: np.sign(M.trend_strength(pd.concat([s, pd.Series(s.iloc[-1] * (1 + sh / 100) ** w, index=idx)])).iloc[-1]) != np.sign(base)
    lo, hi = 0.0, (200.0 if d > 0 else -90.0)
    if not flips(hi): return np.nan, np.nan
    for _ in range(14):
        mid = (lo + hi) / 2
        if flips(mid): hi = mid
        else: lo = mid
    return hi, s.iloc[-1] * (1 + hi / 100)


def where(v):
    a = abs(v); side = 'long' if v > 0 else 'short'
    if a < 0.05: return 'Flat'
    if a < 0.25: return f'Slightly {side}'
    if a < 0.6: return side.capitalize()
    return f'Heavily {side}'


_bp = pd.read_csv(M.D / 'book_prices.csv', index_col=0, parse_dates=True)
SER = {'S&P 500': M.P['SPX'], 'Nasdaq 100': M.P['NDX'], 'Russell 2000': _bp['^RUT'], 'S&P/TSX': M.px['^GSPTSE'],
       'Long Treasuries': M.P['Bonds'], 'Gold': M.P['Gold'], 'Crude oil': M.P['Oil'], 'US dollar': M.P['USD'],
       'Bitcoin': _bp['BTC-USD'][_bp.index.dayofweek < 5]}
LVL = {'S&P 500': '{:,.0f}', 'Nasdaq 100': '{:,.0f}', 'Russell 2000': '{:,.0f}', 'S&P/TSX': '{:,.0f}',
       'Long Treasuries': None, 'Gold': '${:,.0f}', 'Crude oil': '${:,.2f}', 'US dollar': '{:.1f}', 'Bitcoin': '${:,.0f}'}
cur_rows, det_rows = [], []
for nm, s in SER.items():
    s = s.dropna(); sig = M.trend_strength(s).dropna(); v = sig.iloc[-1]
    f5, l5 = flip_any(s, 5); f21, l21 = flip_any(s, 21)
    lv = lambda l: '' if LVL[nm] is None or pd.isna(l) else f' (≈{LVL[nm].format(l)})'
    fl = lambda f, l: 'not within 40%' if pd.isna(f) else f'{"up" if f > 0 else "down"} {abs(f):.1f}%{lv(l)}'
    means = ('CTAs switch from selling to <b>buying</b>' if v < 0 else 'CTAs switch from buying to <b>selling</b>')
    cur_rows.append([f'<b>{nm}</b>', f'<span style="color:{ORANGE if v < 0 else BLUE};font-weight:600">{where(v)}</span>', fmt(v, 2),
                     fmt(v - sig.iloc[-2], 2), fmt(v - sig.iloc[-22], 2), fl(f5, l5), fl(f21, l21), means])
    k = {v_: k_ for k_, v_ in names.items()}.get(nm)
    if k:
        pr = M.pct_rank_1y(M.new_sig[k]).dropna()
        det_rows.append([f'<b>{nm}</b>', f'{pr.iloc[-1]:.0f}', fmt(M.orig[k].dropna().iloc[-1], 2)])
# ── Section 4b: price charts with the level needed to flip CTAs, by date ──
flip_ids = []
for i, (nm, s) in enumerate(SER.items()):
    s = s.dropna(); sig = M.trend_strength(s); v = sig.iloc[-1]
    h = s.iloc[-260:]; sg = sig.reindex(h.index)
    pos, neg = h.where((sg > 0) | (sg.shift(1) > 0)), h.where((sg <= 0) | (sg.shift(1) <= 0))
    f5, l5 = flip_any(s, 5); f21, l21 = flip_any(s, 21)
    x0, x1 = h.index[0].strftime('%Y-%m-%d'), pd.bdate_range(s.index[-1], periods=45)[-1].strftime('%Y-%m-%d')
    xr = pd.bdate_range(s.index[-1], periods=45)[-1]
    fmtl = (LVL[nm] or '{:,.2f}')
    data = [dict(type='scatter', x=iso(pos.index), y=L(pos, 4), mode='lines', line=dict(color=BLUE, width=1.8), hovertemplate='%{x|%b %d %Y}: %{y:,.2f}<extra>CTAs long</extra>'),
            dict(type='scatter', x=iso(neg.index), y=L(neg, 4), mode='lines', line=dict(color=ORANGE, width=1.8), hovertemplate='%{x|%b %d %Y}: %{y:,.2f}<extra>CTAs short</extra>'),
            dict(type='scatter', x=[s.index[-1].strftime('%Y-%m-%d')], y=[round(float(s.iloc[-1]), 4)], mode='markers', marker=dict(color=INK, size=7),
                 hovertemplate=f"today: {fmtl.format(s.iloc[-1])}<extra></extra>")]
    shapes, ann = [], []
    lv = [(l, f, lab, dash) for l, f, lab, dash in ((l5, f5, 'within 1 week', 'dash'), (l21, f21, 'over 1 month', 'dot')) if pd.notna(l)]
    hi_first = sorted(lv, key=lambda z: -z[0])
    for j, (l, f, lab, dash) in enumerate(lv):
        shapes.append(dict(type='line', xref='x', yref='y', x0=x0, x1=x1, y0=float(l), y1=float(l), line=dict(color=INK, width=1.3, dash=dash)))
        above = hi_first.index((l, f, lab, dash)) == 0
        ann.append(dict(x=x1, y=float(l), xanchor='right', yanchor='bottom' if above else 'top', showarrow=False,
                        text=('1 wk' if '1 week' in lab else '1 mo'), font=dict(size=10, color=INK)))
    if not lv:
        ann.append(dict(x=x1, y=float(s.iloc[-1]), xanchor='right', showarrow=False, text='no flip within +200% / −90%', font=dict(size=11, color=MUTED)))
    shapes.append(dict(type='rect', xref='x', yref='paper', x0=s.index[-1].strftime('%Y-%m-%d'), x1=x1, y0=0, y1=1, fillcolor='#F3F4F6', line=dict(width=0), layer='below'))
    lo_y = min([h.min()] + [z[0] for z in lv]); hi_y = max([h.max()] + [z[0] for z in lv]); pad = (hi_y - lo_y) * 0.08
    charts[f'flip_{i}'] = dict(data=data, layout=dict(**{**base, 'hovermode': 'closest', 'margin': dict(l=55, r=15, t=66, b=30)}, height=315, showlegend=False,
        title=dict(text=f"<b>{nm}</b>  <span style='font-size:12px;color:{MUTED}'>{where(v)} ({v:+.2f})</span><br><span style='font-size:11.5px'>"
                   + (' · '.join(f"{'1 wk' if '1 week' in lab else '1 mo'}: <b>{fmtl.format(l)}</b> ({f:+.1f}%)" for l, f, lab, dash in lv) if lv else 'no flip within +200% / −90%')
                   + "</span>", x=0.02, y=0.96, yanchor='top', font=dict(size=14)),
        annotations=ann, shapes=shapes, xaxis=dict(**ax, range=[x0, x1]),
        yaxis=dict(**ax, range=[lo_y - pad, hi_y + pad], tickformat=',.0f' if s.iloc[-1] > 100 else ',.2f')))
    flip_ids.append(f'flip_{i}')
flip_grid = '<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px">' + ''.join(f'<div class="card" style="margin:0;padding:6px"><div id="{c}"></div></div>' for c in flip_ids) + '</div>'

import rules_section
rules_html = rules_section.build(SER, LVL, base, ax, where, flip_any)

scen = {}
for k in ['SPX', 'NDX']:
    b0, df = M.scenario(k, [-10, -7, -5, -3, -1, 0, 1, 3, 5, 7, 10])
    f5, lvl5 = M.flip_level(k, 5)
    f21, lvl21 = M.flip_level(k, 21)
    scen[k] = (b0, df, f5, lvl5, f21, lvl21)
sc_rows = []
for sh in scen['SPX'][1].index:
    r = [f'{sh:+d}%']
    for k in ['SPX', 'NDX']:
        df = scen[k][1]
        r += [fmt(df.loc[sh, 'sig'], 2), fmt(df.loc[sh, 'change'] * calib[0] * 100, 1) + '%']
    sc_rows.append(r)
charts['scen'] = dict(data=[
    dict(type='bar', name='S&P 500', x=[f'{s:+d}%' for s in scen['SPX'][1].index], y=L(scen['SPX'][1]['change'] * calib[0] * 100, 2), marker=dict(color=[BLUE if v >= 0 else ORANGE for v in scen['SPX'][1]['change']])),
], layout=dict(**{**base, 'hovermode': 'closest'}, height=300, showlegend=False,
               yaxis=dict(**{**ax, 'zeroline': True, 'zerolinecolor': MUTED}, title='Change in CTA equity exposure (% NAV)', ticksuffix='%'),
               xaxis=dict(**ax, type='category', title='S&P 500 move over the next 5 sessions')))

import book_section
book_html, book_charts = book_section.build(base, ax, table, fmt, iso, L)
charts.update(book_charts)
charts.pop('track', None); charts.pop('pred', None)
cl = M.cftc_levfunds()
lev_corr = M.new_eq.reindex(cl.index, method='ffill').corr(cl)
lev_beta_corr = Bavg.reindex(cl.index, method='ffill').corr(cl)
spx_now, ndx_now = M.P['SPX'].dropna().iloc[-1], M.P['NDX'].dropna().iloc[-1]
asof = M.P['SPX'].dropna().index[-1]
eq_now = M.new_eq.dropna().iloc[-1]
beta_now = Bavg.dropna().iloc[-1]

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>CTA Positioning Model</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
body{{font-family:'Segoe UI',Arial,sans-serif;color:{INK};background:#F7F8FA;margin:0}}
.wrap{{max-width:1180px;margin:0 auto;padding:28px 24px 60px}}
h1{{font-size:28px;margin:0 0 4px}} h2{{font-size:20px;margin:36px 0 8px;border-top:1px solid {GRID};padding-top:24px}}
.sub{{color:{MUTED};margin:0 0 20px}} p,li{{line-height:1.55;font-size:15px}}
.card{{background:#fff;border:1px solid {GRID};border-radius:10px;padding:18px 20px;margin:14px 0}}
.tiles{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
.tile{{background:#fff;border:1px solid {GRID};border-radius:10px;padding:14px 16px}}
.tile .k{{font-size:12px;color:{MUTED};text-transform:uppercase;letter-spacing:.04em}}
.tile .v{{font-size:28px;font-weight:700;margin-top:4px}} .tile .n{{font-size:13px;color:{MUTED};margin-top:2px}}
table{{border-collapse:collapse;width:100%;font-size:13.5px;background:#fff}}
th{{text-align:left;color:{MUTED};font-weight:600;border-bottom:2px solid {GRID};padding:7px 8px}}
td{{border-bottom:1px solid {GRID};padding:6px 8px;vertical-align:top}}
table.num td:not(:first-child),table.num th:not(:first-child){{text-align:right}}
.callout{{border-left:4px solid {BLUE};background:#fff;padding:12px 16px;margin:14px 0}} .callout.warn{{border-color:{ORANGE}}}
.src{{color:{MUTED};font-size:12px;margin-top:6px}} ol li{{margin-bottom:6px}}
</style></head><body><div class="wrap">
<h1>CTA Positioning Model</h1>
<p class="sub">Audit of the CTA Equity Positioning History and CTA Positioning Tracker notebooks, and a rebuilt model checked against real trend-following funds. Data to {asof:%b %d, %Y}. Built {dt.date.today():%b %d, %Y}.</p>

<div class="tiles">
 <div class="tile"><div class="k">Measured CTA equity beta</div><div class="v">{beta_now*100:+.0f}%</div><div class="n">avg of 5 managed-futures funds, last 3 months</div></div>
 <div class="tile"><div class="k">Rebuilt model, S&amp;P 500</div><div class="v" style="color:{ORANGE if scen['SPX'][0] < 0 else BLUE}">{scen['SPX'][0]:+.2f}</div><div class="n">−1 full short … +1 full long</div></div>
 <div class="tile"><div class="k">Rebuilt model, Nasdaq 100</div><div class="v" style="color:{ORANGE if scen['NDX'][0] < 0 else BLUE}">{scen['NDX'][0]:+.2f}</div><div class="n">trend signal, 6- and 12-month</div></div>
 <div class="tile"><div class="k">S&amp;P move that flips CTAs</div><div class="v">{scen['SPX'][2]:+.1f}%</div><div class="n">if it happens within 5 sessions (≈{scen['SPX'][3]:,.0f}); needs {scen['SPX'][4]:+.1f}% if spread over a month</div></div>
</div>

<div class="callout"><b>Verdict.</b> The idea is useful as a description of where trend followers probably sit, and the rebuilt version tracks
real managed-futures funds' equity exposure reasonably well (correlation {corr['new']:.2f}; {corr_test['new']:.2f} on 2019+ data it wasn't tuned on).
But the notebooks' key trading claim fails: ">80th percentile = stretched long, unwind risk" was followed by the <i>fewest</i> 10% drops,
not the most. Heavy CTA longs just mean a strong, calm uptrend. The real information is the opposite end: when CTAs are short, the market
is already in a falling, volatile regime and the odds of a further 10% drop are about double normal. The Tracker notebook also has a data bug that puts every
number on the wrong asset, so its outputs shouldn't be used.</div>

<div class="callout warn"><b>Now.</b> Real CTA funds are close to flat equities (measured beta {beta_now*100:+.0f}% of NAV) and the model has both indexes
slightly short. There is little long position left to unwind, so forced CTA selling isn't a big risk from here. The asymmetry is upward:
a {scen['SPX'][2]:+.1f}% S&amp;P move over the next week would flip the S&amp;P signal back to long, which would mean CTA buying. The Nasdaq needs about {scen['NDX'][2]:+.0f}%.
Across assets, the model's biggest position is long the US dollar.<br>One caution: both indexes are at the bottom of their 1-year range (S&amp;P signal at the {M.pct_rank_1y(M.new_sig['SPX']).dropna().iloc[-1]:.0f}% mark of its 1-year range, down {abs(M.new_sig['SPX'].iloc[-1]-M.new_sig['SPX'].iloc[-22]):.2f} in a month). That is the notebooks' "stretched short" zone, and historically it has meant a {t63_n.loc['<20 (stretched short)','dd10%']:.0f}% chance of a further 10% drop within 3 months (vs {t63_n.loc['All days','dd10%']:.0f}% on all days) alongside normal average returns ({t63_n.loc['<20 (stretched short)','avg']:+.1f}%): more two-way risk, not a squeeze signal.</div>

<h2>1. What's wrong with the notebooks</h2>
<div class="card"><ol>
<li><b>Tracker: every asset is mislabelled.</b> <code>yf.download</code> returns columns in alphabetical ticker order (CL, DX, ES, GC, NQ, ZN), but the notebook renames them in dictionary order (SPX, NDX, Bonds, Gold, Oil, DXY). Its "SPX" is crude oil, "NDX" is the dollar index, "Bonds" is the S&amp;P future, "Oil" is the Nasdaq future and "DXY" is 10-year Treasuries. Only gold is right. Every position, percentile and scenario in it is on the wrong asset. (The History notebook happens to be right because ES sorts before NQ.) Fix: <code>raw = raw[list(TICKERS.values())]</code> before renaming.</li>
<li><b>The "stretched long = unwind risk" rule is backwards</b>: since 1990, readings above the 80th percentile were followed by the fewest 10% S&amp;P drops, not the most. Neither notebook tested it.</li>
<li><b>The dollar figures are made up.</b> $300B × a hand-picked weight × the signal isn't positioning; it's a rescaled momentum score. The rebuilt model is instead calibrated to the measured equity beta of real CTA funds (% of NAV), which can be checked.</li>
<li><b>Wrong speed.</b> The 21-day leg makes the original too jumpy. Real CTA fund exposure is best matched by 6- and 12-month trends (chosen on 2010–2018, tested on 2019+: {corr_test['new']:.2f} vs {corr_test['orig']:.2f} for the original).</li>
<li><b>Scenario flows are a rule of thumb.</b> The "×0.3 short-term weight" heuristic gives perfectly symmetric, linear flows. The rebuilt version re-runs the full model on each hypothetical path, so it shows the real non-linear response and the level where the signal flips.</li>
<li><b>Continuous futures from Yahoo (ES=F, CL=F) have roll gaps</b>, which distort 21–252-day returns (badly for crude). Rebuilt uses cash indexes, a Treasury fund and the dollar index for the equity/bond/dollar legs.</li>
<li><b>Hard-coded event labels</b> ("CTA Flip Short May 2025", "Flip Long Mar 2026") are typed in, not computed. Only 10 years of history.</li>
<li><b>CFTC "leveraged funds" are not a CTA proxy.</b> I checked: their net E-mini S&amp;P position has no relationship with the funds' measured equity beta (correlation {lev_beta_corr:+.2f}) or the model ({lev_corr:+.2f}). That category is dominated by basis and relative-value trades.</li>
</ol></div>

<h2>2. CTA equity positioning since 1990</h2>
<div class="card"><div id="hist"></div><div class="src">Rebuilt model, weekly, scaled to fund-beta units (% of NAV) relative to the funds' average equity tilt.
It tracks the measured equity exposure of five real managed-futures funds (AQMIX, ASFYX, PQTIX, DBMF, KMLM): correlation {corr['new']:.2f}, {corr_test['new']:.2f} on 2019+ data it wasn't tuned on.</div></div>

<h2>3. Current positions and what would move them</h2>
<div class="callout"><b>How to read this table.</b>
<ul style="margin:6px 0 0">
<li><b>Where CTAs are</b>: the model's trend signal in words. The number runs from −1 (fully short) through 0 (flat) to +1 (fully long). Anything between about −0.25 and +0.25 is a small position.</li>
<li><b>The sign is what matters for flows.</b> While the signal is below zero CTAs are adding to shorts on weakness; once it crosses above zero they start buying. So the question is how far the market has to move to push it across zero.</li>
<li><b>Flips if it moves…</b>: the move, in a straight line, that would carry the signal across zero, with the price level it implies. "In 5 sessions" = a sharp week; "over a month" = the same move spread over about 21 trading days.
The two differ because old prices keep dropping out of the 6- and 12-month lookbacks as days pass, so time alone moves the signal.</li>
<li><b>Since yesterday / past month</b>: how fast the signal is moving. Positive = moving toward long.</li>
</ul></div>
<div class="card">{table(['Market', 'Where CTAs are', 'Signal (−1 to +1)', 'Since yesterday', 'Past month', 'Flips if it moves… in 5 sessions', '…or over a month', 'What a flip means'], cur_rows)}
<div class="src">Signal = average of 6- and 12-month trend strength (return in volatility units), squashed to −1…+1; the same model that tracks real managed-futures funds in section 2. Levels are approximate: straight-line paths re-run through the full model. Russell 2000 and S&amp;P/TSX added Dec 2026.</div></div>
<details class="card"><summary style="cursor:pointer;color:{MUTED};font-size:13px">More detail: 1-year percentile and the original notebook's signal</summary>
{table(['Asset', '1-yr percentile of the signal', 'Original notebook signal'], det_rows)}
<div class="src">Percentile = where today's signal sits within its own past year (0 = most short of the year). Original notebook signal shown for comparison only (see section 1).</div></details>
{rules_html}
<h3>Where each market has to go to flip CTAs</h3>
<p>Last year of prices, <span style="color:{BLUE};font-weight:600">blue</span> while CTAs were long and <span style="color:{ORANGE};font-weight:600">orange</span> while short.
The black dot is today. The dashed line (1 wk) is the price that flips CTAs if the market gets there within a week; the dotted line (1 mo) is the price that flips them if it gets there over about a month. Levels are listed under each title.
If the dotted line is closer to today's price than the dashed one, time is helping (old prices are rolling out of the lookbacks); if it's further away, waiting makes it harder.</p>
{flip_grid}
<div class="src">Straight-line paths over 5 and 21 sessions, re-run through the full model. Long Treasuries = the VUSTX fund price. Bitcoin on weekday closes, like the other markets. Flips beyond +200% or −90% are not drawn.</div>
<p style="margin-top:18px"><b>How much buying or selling a move would cause.</b> The bars show the change in CTAs' S&amp;P exposure, as % of their assets, if the S&amp;P moves that much over the next 5 sessions.
Blue = CTAs buy, orange = they sell. The table gives the same for the Nasdaq.</p>
<div class="card"><div id="scen"></div>
{table(['If the S&amp;P / Nasdaq moves this much in 5 sessions', 'S&amp;P signal after', 'CTA buying (+) / selling (−) of S&amp;P, % of assets', 'Nasdaq signal after', 'CTA buying (+) / selling (−) of Nasdaq, % of assets'], sc_rows)}
<div class="src">The +0% row is not zero because old prices drop out of the 6- and 12-month windows as days pass. Each row re-runs the full model on a straight-line path to that level over 5 sessions. Flow = change in modelled equity exposure as % of CTA NAV.
Signal flips: S&amp;P {scen['SPX'][2]:+.1f}% in 5 sessions (≈{scen['SPX'][3]:,.0f}) or {scen['SPX'][4]:+.1f}% over 21 (≈{scen['SPX'][5]:,.0f}); Nasdaq {scen['NDX'][2]:+.1f}% / {scen['NDX'][4]:+.1f}% (≈{scen['NDX'][3]:,.0f} / {scen['NDX'][5]:,.0f}).
Over a longer window the 6- and 12-month lookbacks also roll off old prices, so the flip level changes even if the market goes nowhere.</div></div>

{book_html}
<h2>6. Method notes</h2>
<div class="card"><ul>
<li><b>Signal:</b> for 126 and 252 trading days, log return ÷ (daily vol × √days), divided by 2, then tanh; averaged. Equity sleeve = 60% S&amp;P 500 + 40% Nasdaq 100.</li>
<li><b>Calibration:</b> measured fund beta ≈ {calib[0]:.2f} × signal {calib[1]:+.2f}, used to put the model in % of NAV.</li>
<li><b>Prices:</b> ^GSPC, ^NDX, VUSTX (long Treasuries), GC=F, CL=F, DX-Y.NYB from Yahoo. Drawdown tests use S&amp;P closes.</li>
<li><b>Not tested:</b> dollar AUM (no reliable daily figure exists; industry estimates for trend-following assets run about $300–400B).</li>
<li><b>Book universe:</b> cash indexes and ETFs (^GSPC, ^NDX, ^RUT, ^GSPTSE, ^N225, ^STOXX50E, EEM, IEF, TLT, GLD, SLV, HG=F, USO, UNG, DBA), spot FX vs USD and bitcoin; daily, from 1995 where available.</li>
<li><b>Refresh:</b> run <code>fetch_data.py</code> and <code>fetch_book.py</code>, then <code>build_report.py</code> in this folder.</li>
</ul></div>
<p class="src">Source: 5i Research, Yahoo Finance, CFTC.</p>
</div>
<script>
const C = {json.dumps(charts)};
const cfg = {{displaylogo:false, responsive:true}};
for (const [id, f] of Object.entries(C)) {{ if (document.getElementById(id)) Plotly.newPlot(id, f.data, f.layout, cfg); }}
</script></body></html>"""
OUT.write_text(html, encoding='utf-8')
print('Wrote', OUT)
print(t63_o.round(1)); print(t63_n.round(1)); print(t63_lvl.round(1)); print(t63_beta.round(1))
print({k: (round(v[0], 3), v[2], round(v[3]), v[4], round(v[5])) for k, v in scen.items()}, corr, corr_test, calib)
