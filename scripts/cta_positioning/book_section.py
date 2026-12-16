"""Sections 5-6 of the CTA report: the model CTA book and 'where the puck is going'. Imported by build_report.py."""
import numpy as np, pandas as pd
import cta_book as K
import cta_model as M

BLUE, ORANGE, INK, MUTED, GRID = '#1F79BE', '#C67A29', '#363636', '#6B7280', '#E5E7EB'
SECTOR_ORDER = ['Equities', 'Bonds', 'Commodities', 'Currencies', 'Crypto']


def build(base, ax, table, fmt, iso, L):
    charts = {}
    t = K.puck_table()
    t['sec_i'] = t['sector'].map(SECTOR_ORDER.index)
    t = t.sort_values(['sec_i', 'sig'])
    W = K.W.iloc[-1]
    risk = (W * K.VOL_A.iloc[-1]).abs()
    t['risk_share'] = (risk / risk.sum() * 100).reindex(t.index)
    t['future'] = t['sig'] + t['drift']

    # chart: where CTAs are (bars) vs where flat prices take them in a month (dots)
    labels = [f'{n}  ' for n in t.index]
    charts['puck'] = dict(data=[
        dict(type='bar', orientation='h', y=labels, x=L(t['sig'], 3), name='Signal now', marker=dict(color=[BLUE if v >= 0 else ORANGE for v in t['sig']]),
             hovertemplate='%{y}: %{x:+.2f}<extra>now</extra>'),
        dict(type='scatter', mode='markers', y=labels, x=L(t['future'], 3), name='In 1 month if prices are flat',
             marker=dict(color=INK, size=9, symbol='diamond'), hovertemplate='%{y}: %{x:+.2f}<extra>in 1 month, flat prices</extra>')],
        layout=dict(**{**base, 'hovermode': 'closest', 'margin': dict(l=130, r=20, t=40, b=40)}, height=640,
                    xaxis=dict(**{**ax, 'zeroline': True, 'zerolinecolor': MUTED}, range=[-1, 1], title='Trend signal: −1 full short … +1 full long'),
                    yaxis=dict(**{**ax, 'tickfont': dict(size=12, color=INK)}, autorange='reversed')))

    # sector net exposure
    net = (K.W.iloc[-1].groupby(K.SECTOR).sum() * 100).reindex(SECTOR_ORDER)
    rk = (risk.groupby(K.SECTOR).sum() / risk.sum() * 100).reindex(SECTOR_ORDER)

    # P&L vs real funds
    pnl = K.PNL
    start = '2010-06-30'
    eq_m = (1 + pnl.loc[start:]).cumprod()
    fr = M.px[['AQMIX', 'ASFYX', 'DBMF']].pct_change(fill_method=None).loc[start:]
    data = [dict(type='scatter', x=iso(eq_m.index[::5]), y=L(eq_m.iloc[::5], 3), name='Model CTA book (this page)', line=dict(color=BLUE, width=2))]
    for f, c in [('AQMIX', INK), ('ASFYX', MUTED), ('DBMF', ORANGE)]:
        e = (1 + fr[f].dropna()).cumprod()
        data.append(dict(type='scatter', x=iso(e.index[::5]), y=L(e.iloc[::5], 3), name=f, line=dict(color=c, width=1.4, dash='dot' if f == 'DBMF' else 'solid')))
    charts['pnl'] = dict(data=data, layout=dict(**base, height=360, yaxis=dict(**ax, type='log', title='Growth of $1 (log)', tickvals=[0.8, 1, 1.25, 1.5, 2, 2.5, 3]), xaxis=dict(**ax)))
    perf_all, perf_19 = K.perf(pnl), K.perf(pnl.loc['2019':])
    fc = K.fund_compare()

    # tests
    P_, res = K.panel_tests()
    st = res['setups'].reindex(['Strong long, steady', 'Long, drift turning down', 'Short, drift turning up', 'Strong short, steady', 'Other'])

    def tag(r):
        if r['sig'] < -0.05 and r['drift'] > 0.03 and r['asym'] > 1.2:
            return 'Short, drifting toward buying'
        if r['sig'] > 0.05 and r['drift'] < -0.03:
            return 'Long, drifting toward selling'
        if abs(r['flip_sig']) <= 1 if pd.notna(r['flip_sig']) else False:
            return 'Close to flipping'
        return ''

    t['tag'] = t.apply(tag, axis=1)
    book_rows = [[f'<b>{n}</b>', r['sector'], 'Long' if r['sig'] > 0.05 else ('Short' if r['sig'] < -0.05 else 'Flat'), fmt(r['sig'], 2), fmt(r['chg1m'], 2),
                  fmt(r['w'] * 100, 0) + '%', f"{r['risk_share']:.0f}%"] for n, r in t.iterrows()]
    puck_rows = []
    for n, r in t.sort_values('asym', ascending=False, na_position='last').iterrows():
        fl = '–' if pd.isna(r['flip_sig']) else f"{r['flip_pct']:+.1f}% ({abs(r['flip_sig']):.2f}σ)"
        puck_rows.append([f'<b>{n}</b>', fmt(r['sig'], 2), fmt(r['drift'], 2), fl, fmt(r['up_flow'], 1) + '%', fmt(r['dn_flow'], 1) + '%',
                          f"{r['asym']:.1f}×" if pd.notna(r['asym']) else 'one-way', r['tag']])

    up_list = t[(t['tag'] == 'Short, drifting toward buying')].sort_values('asym', ascending=False).index.tolist()
    dn_list = t[(t['tag'] == 'Long, drifting toward selling')].index.tolist()
    near = t[t['flip_sig'].abs() <= 1].index.tolist()
    snow = t[t['asym'] <= 0.5].sort_values('asym')
    snow_txt = ', '.join(f"{n} ({1/r['asym']:.0f}×)" for n, r in snow.iterrows())

    html = f"""
<h2>4. If I were a CTA: the full book</h2>
<p>The same 6- and 12-month trend signal run across 22 markets, sized the way trend followers do it: each sector gets a risk budget
(stocks 30%, bonds 25%, commodities 25%, currencies 15%, bitcoin 5%), split evenly across its markets, each position scaled by the inverse of its volatility,
and the whole book scaled to 10% annual volatility. Currencies are measured against the US dollar (short euro = long US dollar).</p>
<div class="card"><div id="pnl"></div>
<div class="src">Model book: {perf_all['cagr']:.1f}% a year since 2004, {perf_all['vol']:.0f}% volatility, Sharpe {perf_all['sharpe']:.2f}, worst drawdown {perf_all['maxdd']:.0f}% (no costs or fees; since 2019: {perf_19['cagr']:.1f}% a year).
Monthly return correlation with real funds: AQMIX {fc['AQMIX'][0]:.2f}, ASFYX {fc['ASFYX'][0]:.2f}, PQTIX {fc['PQTIX'][0]:.2f}, DBMF {fc['DBMF'][0]:.2f}, KMLM {fc['KMLM'][0]:.2f}.
Close enough to treat its positions as a reasonable stand-in for the industry's.</div></div>
<div class="card">{table(['Market', 'Sector', 'Position', 'Signal', '1-month change', 'Notional (% NAV)', 'Share of risk'], book_rows)}
<div class="src">Net by sector (% NAV): {', '.join(f'{s} {net[s]:+.0f}%' for s in SECTOR_ORDER)}. Share of risk: {', '.join(f'{s} {rk[s]:.0f}%' for s in SECTOR_ORDER)}.
Low-volatility markets (currencies, 10-year bonds) carry big notional for the same risk.</div></div>

<h2>5. Where the puck is going</h2>
<p>Bars show where the model CTA is today. Diamonds show where the signal goes in a month if every price stays exactly where it is:
old prices drop out of the 6- and 12-month windows, so CTAs keep trading even in a flat market.</p>
<div class="card"><div id="puck"></div></div>
<div class="card">{table(['Market', 'Signal now', 'Drift in 1 month (flat prices)', 'Move in 10 days that flips it', 'Flow on a +1σ move (% NAV)', 'Flow on a −1σ move (% NAV)', 'Up/down flow ratio', 'Setup'], puck_rows)}
<div class="src">σ = one 10-day standard deviation for that market. Flows are the change in the model's position as % of NAV if the market moves 1σ over the next 10 days (paths re-run through the full model).
Up/down ratio above 1 = a rally forces more buying than a selloff forces selling; "one-way" = both moves push the position the same way (drift dominates). "–" = no flip within 6σ.</div></div>

<div class="callout"><b>Where CTA flows lean now.</b>
<ul style="margin:6px 0 0">
<li><b>Toward buying:</b> {', '.join(up_list) if up_list else 'none'}. CTAs are short, the trend math is already easing their shorts even if prices go nowhere, and a rally would force more covering than a selloff would add.</li>
<li><b>Toward selling:</b> {', '.join(dn_list) if dn_list else 'none'}. Longs that flat prices will erode, so CTAs trim even if nothing happens.</li>
<li><b>Selloffs would snowball:</b> {snow_txt}. A 1σ drop forces at least twice as much CTA selling as a 1σ rally forces buying (ratio in brackets), so downside moves here are the ones most likely to be extended by trend followers.</li>
<li><b>Closest to flipping</b> (within 1σ over 10 days): {', '.join(near) if near else 'none'}.</li>
<li><b>The big position is the US dollar:</b> short every major currency, about {abs(net['Currencies']):.0f}% of NAV in notional. That's the crowded trade if the dollar turns.</li>
</ul></div>

<h3>Does the puck predict prices?</h3>
<div class="card">{table(['Setup (month end, all 22 markets, 2005+)', 'Observations', 'Avg next-month return', 'Avg next-month return (σ units)', '% up'],
    [[k, int(r['obs']), f"{r['avg_fwd_%']:+.2f}%", f"{r['avg_fwd_sigma']:+.2f}", f"{r['up%']:.0f}%"] for k, r in st.iterrows()])}
<div class="src">Drift predicts what CTAs will actually do next month (correlation with the real signal change {res['drift_vs_actual_flow']:.2f}), but not prices: rank correlation of drift with next-month returns {res['pooled_drift']:+.2f},
vs {res['pooled_sig']:+.2f} for the trend signal itself. "Short, drift turning up" averaged {st.loc['Short, drift turning up','avg_fwd_%']:+.2f}%, no better than other months.</div></div>
<div class="callout warn"><b>How to use it.</b> This shows where trend-following money is likely to move, which helps explain moves and
judge how crowded a trade is. It is not a return signal: the forced buying or selling it measures has not, on average, been enough to
move monthly returns. The edge in the data is the plain trend itself (strong, steady trends kept going a little more often), which is small and slow.
Treat the "toward buying" list as places where a rally could run further on CTA covering, not as buys in their own right.</div>
"""
    return html, charts
