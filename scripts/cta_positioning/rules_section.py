"""Section 3b: how the model decides long/short, market by market.
Price vs its 6- and 12-month 'anchor' prices (the lines that decide the sign), the two trend scores,
the combined signal and the vol-sized position. One chart at a time, chosen from a dropdown."""
import json
import numpy as np, pandas as pd
import cta_model as M

BLUE, ORANGE, INK, MUTED, GRID = '#1F79BE', '#C67A29', '#363636', '#6B7280', '#E5E7EB'
LBLUE, GREY = '#7FB2DC', '#B8BEC6'
SHOW = 504          # sessions of history shown (~2 years)
AHEAD = 30          # sessions of known future anchor values


def _parts(s):
    """Everything the model computes, by date."""
    lr = np.log(s)
    vol_d = lr.diff().ewm(span=63, min_periods=40).std()
    out = pd.DataFrame({'px': s, 'vol_d': vol_d})
    for h, k in ((126, '6m'), (252, '12m')):
        out[f'anchor_{k}'] = s.shift(h)
        out[f'z_{k}'] = (lr - lr.shift(h)) / (vol_d * np.sqrt(h))
        out[f'score_{k}'] = np.tanh(out[f'z_{k}'] / M.SCALE)
    out['signal'] = out[['score_6m', 'score_12m']].mean(axis=1)
    vol_a = lr.diff().ewm(span=21, min_periods=15).std() * np.sqrt(252)
    out['vol_a'] = vol_a
    out['exposure'] = (out['signal'] * M.TARGET_VOL / vol_a).clip(-M.MAX_LEV, M.MAX_LEV)
    out['ma200'] = s.rolling(200).mean()
    return out


def _L(s, d=4):
    return [None if pd.isna(v) else round(float(v), d) for v in s]


def _iso(ix):
    return [d.strftime('%Y-%m-%d') for d in ix]


def build(SER, LVL, base, ax, where, flip_any):
    figs, cards, opts = {}, {}, []
    agree_rows = []
    for i, (nm, s) in enumerate(SER.items()):
        s = s.dropna()
        p = _parts(s)
        # weekly before the last 2 years (keeps the file small), daily after
        old = p.iloc[:-SHOW]
        old_w = old.groupby(old.index.to_period('W-FRI')).tail(1)
        h = pd.concat([old_w, p.iloc[-SHOW:]])
        h = h[h['signal'].notna() | h.index.isin(p.index[-SHOW:])]
        last = p.iloc[-1]
        fmtl = LVL.get(nm) or '{:,.2f}'
        # future anchors are already known: the prices 126/252 sessions before each coming day
        fut_idx = pd.bdate_range(s.index[-1] + pd.Timedelta(days=1), periods=AHEAD)
        fut6 = s.iloc[-126:-126 + AHEAD].values
        fut12 = s.iloc[-252:-252 + AHEAD].values
        a6 = pd.concat([h['anchor_6m'], pd.Series(fut6, index=fut_idx)])
        a12 = pd.concat([h['anchor_12m'], pd.Series(fut12, index=fut_idx)])
        sg = h['signal']
        pos = h['px'].where((sg > 0) | (sg.shift(1) > 0))
        neg = h['px'].where((sg <= 0) | (sg.shift(1) <= 0))
        f5, l5 = flip_any(s, 5)
        x_end = fut_idx[-1].strftime('%Y-%m-%d')
        hv = '%{y:,.2f}'
        data = [
            # row 1: price + anchors
            dict(type='scatter', x=_iso(h.index), y=_L(h['ma200']), name='200-day average (reference only, not used)', line=dict(color=GREY, width=1, dash='dot'), xaxis='x', yaxis='y', hovertemplate=hv),
            dict(type='scatter', x=_iso(a12.index), y=_L(a12), name='12-month anchor: price 252 sessions earlier', line=dict(color=INK, width=1.4, dash='dash'), xaxis='x', yaxis='y', hovertemplate=hv),
            dict(type='scatter', x=_iso(a6.index), y=_L(a6), name='6-month anchor: price 126 sessions earlier', line=dict(color=LBLUE, width=1.6, dash='dash'), xaxis='x', yaxis='y', hovertemplate=hv),
            dict(type='scatter', x=_iso(pos.index), y=_L(pos), name='Price, CTAs long', line=dict(color=BLUE, width=2), xaxis='x', yaxis='y', hovertemplate=hv),
            dict(type='scatter', x=_iso(neg.index), y=_L(neg), name='Price, CTAs short', line=dict(color=ORANGE, width=2), xaxis='x', yaxis='y', hovertemplate=hv),
            # row 2: scores
            dict(type='scatter', x=_iso(h.index), y=_L(h['signal'].clip(lower=0), 3), fill='tozeroy', fillcolor='rgba(31,121,190,0.22)', line=dict(width=0), hoverinfo='skip', showlegend=False, xaxis='x', yaxis='y2'),
            dict(type='scatter', x=_iso(h.index), y=_L(h['signal'].clip(upper=0), 3), fill='tozeroy', fillcolor='rgba(198,122,41,0.28)', line=dict(width=0), hoverinfo='skip', showlegend=False, xaxis='x', yaxis='y2'),
            dict(type='scatter', x=_iso(h.index), y=_L(h['score_6m'], 3), name='6-month score', line=dict(color=LBLUE, width=1.2), xaxis='x', yaxis='y2', hovertemplate='%{y:+.2f}'),
            dict(type='scatter', x=_iso(h.index), y=_L(h['score_12m'], 3), name='12-month score', line=dict(color=INK, width=1.2, dash='dash'), xaxis='x', yaxis='y2', hovertemplate='%{y:+.2f}'),
            dict(type='scatter', x=_iso(h.index), y=_L(h['signal'], 3), name='Signal = average of the two', line=dict(color=INK, width=2.4), xaxis='x', yaxis='y2', hovertemplate='%{y:+.2f}'),
            # row 3: position size
            dict(type='scatter', x=_iso(h.index), y=_L(h['exposure'].clip(lower=0), 3), fill='tozeroy', fillcolor='rgba(31,121,190,0.55)', line=dict(width=0), name='Position, × NAV (signal × 10% ÷ recent vol)', xaxis='x', yaxis='y3', hovertemplate='%{y:+.2f}×'),
            dict(type='scatter', x=_iso(h.index), y=_L(h['exposure'].clip(upper=0), 3), fill='tozeroy', fillcolor='rgba(198,122,41,0.6)', line=dict(width=0), showlegend=False, xaxis='x', yaxis='y3', hovertemplate='%{y:+.2f}×'),
        ]
        shapes = [dict(type='rect', xref='x', yref='paper', x0=s.index[-1].strftime('%Y-%m-%d'), x1=x_end, y0=0, y1=1, fillcolor='#F3F4F6', line=dict(width=0), layer='below')]
        for y in (0.25, 0.6, -0.25, -0.6):
            shapes.append(dict(type='line', xref='paper', yref='y2', x0=0, x1=1, y0=y, y1=y, line=dict(color=GRID, width=1, dash='dot')))
        shapes.append(dict(type='line', xref='paper', yref='y2', x0=0, x1=1, y0=0, y1=0, line=dict(color=MUTED, width=1.2)))
        shapes.append(dict(type='line', xref='paper', yref='y3', x0=0, x1=1, y0=0, y1=0, line=dict(color=MUTED, width=1)))
        ann = [dict(xref='paper', yref='y2', x=1.0, y=yv, text=t, showarrow=False, xanchor='right', yanchor='bottom', font=dict(size=10, color=MUTED))
               for yv, t in ((0.6, 'heavily long'), (0.25, 'long'), (0.0, 'slightly long ↑ / slightly short ↓'), (-0.25, 'short'), (-0.6, 'heavily short'))]
        if pd.notna(l5):
            shapes.append(dict(type='line', xref='x', yref='y', x0=h.index[-60].strftime('%Y-%m-%d'), x1=x_end, y0=float(l5), y1=float(l5), line=dict(color=INK, width=1.2, dash='dot')))
            ann.append(dict(xref='x', yref='y', x=x_end, y=float(l5), text=f'flips in 1 wk: {fmtl.format(l5)}', showarrow=False, xanchor='right', yanchor='bottom', font=dict(size=10.5, color=INK)))
        ann.append(dict(xref='x', yref='y', x=x_end, y=float(fut6[-1]), text='6m anchor ahead', showarrow=False, xanchor='right', yanchor='top', font=dict(size=10, color=LBLUE)))
        # zoom windows: x range plus fitted y ranges (Plotly doesn't refit y on x zoom)
        win = {}
        for key, n_ in (('1Y', 252), ('2Y', 504), ('5Y', 1260), ('10Y', 2520), ('All', None)):
            st = p.index[max(0, len(p) - n_)] if n_ else h['signal'].first_valid_index()
            v = h.loc[st:]
            ys = pd.concat([v['px'], v['anchor_6m'], v['anchor_12m'], v['ma200'], pd.Series(list(fut6) + list(fut12))] + ([pd.Series([l5])] if pd.notna(l5) else [])).dropna()
            lo_, hi_ = float(ys.min()), float(ys.max())
            lg = hi_ / lo_ > 2.2
            if lg:
                yr = [np.log10(lo_) - 0.03, np.log10(hi_) + 0.03]
            else:
                pad = (hi_ - lo_) * 0.05; yr = [lo_ - pad, hi_ + pad]
            e = v['exposure'].dropna(); m = max(abs(e.min()), abs(e.max()), 0.1) * 1.1
            win[key] = dict(x=[st.strftime('%Y-%m-%d'), x_end], y=yr, type='log' if lg else 'linear', y3=[-m, m])
        log = win['2Y']['type'] == 'log'
        figs[f'rule_{i}'] = dict(win=win, data=data, layout=dict(**{**base, 'margin': dict(l=60, r=20, t=40, b=30), 'legend': dict(orientation='h', y=1.07, x=0, font=dict(size=11))}, height=760, bargap=0,
            xaxis=dict(**ax, anchor='y3', range=win['2Y']['x']),
            yaxis=dict(**ax, domain=[0.47, 1.0], title=nm, type='log' if log else 'linear', tickformat=',.0f' if s.iloc[-1] > 100 else ',.2f'),
            yaxis2=dict(**ax, domain=[0.17, 0.43], range=[-1.05, 1.05], title='Score (−1 to +1)', tickformat='+.1f'),
            yaxis3=dict(**ax, domain=[0.0, 0.13], title='× NAV', tickformat='+.1f'),
            shapes=shapes, annotations=ann))

        # rule card with today's numbers
        def leg(k, h_):
            a, z, sc = last[f'anchor_{k}'], last[f'z_{k}'], last[f'score_{k}']
            r = last['px'] / a - 1
            d = s.index[-1 - h_]
            return (f"<tr><td><b>{k.replace('m', '-month')}</b></td><td>{fmtl.format(a)} <span class='src'>({d:%b %d, %Y})</span></td>"
                    f"<td style='color:{BLUE if r > 0 else ORANGE}'><b>{'above' if r > 0 else 'below'}</b> by {abs(r)*100:.1f}%</td>"
                    f"<td>{last['vol_d']*np.sqrt(h_)*100:.1f}%</td><td>{z:+.2f}σ</td><td><b>{sc:+.2f}</b></td></tr>")
        a6n, a6f = last['anchor_6m'], s.iloc[-126 + AHEAD - 1] if AHEAD < 126 else np.nan
        a12n, a12f = last['anchor_12m'], s.iloc[-252 + AHEAD - 1]
        drift = lambda a, b: (f"<b style='color:{BLUE}'>falls</b> from {fmtl.format(a)} to {fmtl.format(b)} ({(b/a-1)*100:+.1f}%): the bar gets easier to clear" if b < a
                              else f"<b style='color:{ORANGE}'>rises</b> from {fmtl.format(a)} to {fmtl.format(b)} ({(b/a-1)*100:+.1f}%): the bar gets harder to clear")
        sig, exp_ = last['signal'], last['exposure']
        agree = (np.sign(p['signal']) == np.sign(p['px'] - p['ma200'])).loc[p['ma200'].notna() & p['signal'].notna()]
        agree_rows.append((nm, agree.mean() * 100, agree.iloc[-504:].mean() * 100, 'above' if last['px'] > last['ma200'] else 'below'))
        cards[f'rule_{i}'] = f"""
<table class="num" style="margin-bottom:8px"><thead><tr><th>Lookback</th><th>Anchor price (where it was)</th><th>Today ({fmtl.format(last['px'])}) is…</th><th>Normal move over that span (1σ)</th><th>Move in σ</th><th>Score = tanh(σ ÷ 2)</th></tr></thead><tbody>
{leg('6m', 126)}{leg('12m', 252)}
<tr><td colspan="5"><b>Signal</b> = average of the two scores → <b style="color:{BLUE if sig > 0 else ORANGE}">{where(sig)}</b></td><td><b style="color:{BLUE if sig > 0 else ORANGE}">{sig:+.2f}</b></td></tr>
<tr><td colspan="5"><b>Position</b> = signal × 10% target vol ÷ recent 1-month vol ({last['vol_a']*100:.0f}% annualised), capped at ±2.5×</td><td><b>{exp_:+.2f}× NAV</b></td></tr>
</tbody></table>
<ul style="margin:4px 0 0;font-size:14px">
<li>Over the next {AHEAD} sessions the 6-month anchor {drift(a6n, a6f)}; the 12-month anchor {drift(a12n, a12f)}. These are known today: they're just the prices from 6 and 12 months ago rolling forward.</li>
<li>{'The flip back to long' if sig < 0 else 'The flip to short'} needs a move to about <b>{fmtl.format(l5) if pd.notna(l5) else 'n/a'}</b> within a week ({f5:+.1f}%), because it's the <i>average</i> of the two scores that has to cross zero, not just one leg.</li>
<li>For reference, price is {agree_rows[-1][3]} its 200-day average; the model's long/short call has matched "above/below the 200-day" on {agree_rows[-1][1]:.0f}% of days since data starts ({agree_rows[-1][2]:.0f}% over the last 2 years).</li>
</ul>"""
        opts.append(f'<option value="rule_{i}">{nm}</option>')

    agree_tbl = ''.join(f'<tr><td>{n}</td><td>{a:.0f}%</td><td>{b:.0f}%</td></tr>' for n, a, b, _ in agree_rows)
    html = f"""
<h3 id="rules">How the model decides, market by market</h3>
<div class="callout"><b>The rules, in four steps.</b> The model doesn't use moving-average crossovers. It asks one question twice: <i>is the price above or below where it was 6 months ago, and 12 months ago?</i>
<ol style="margin:6px 0 0">
<li><b>Anchors.</b> The price 126 sessions ago (6-month anchor) and 252 sessions ago (12-month anchor). Above an anchor = that leg votes long; below = short. On the chart these are the two dashed lines; they do the job the moving averages do in a crossover system.</li>
<li><b>How far, in volatility units.</b> The gap to each anchor is divided by the market's normal move over that span (daily volatility × √days). A 10% gain is a big trend for Treasuries and a small one for bitcoin.</li>
<li><b>Score.</b> Each leg's σ-distance is squashed to −1…+1 with tanh(σ ÷ 2): 1σ → ±0.46, 2σ → ±0.76, 3σ → ±0.91. The <b>signal</b> is the average of the two scores. Above 0 = long, below 0 = short; −0.25…+0.25 is a small position.</li>
<li><b>Size.</b> Position = signal × 10% ÷ recent 1-month volatility, capped at 2.5× assets. When volatility spikes, positions shrink even if the trend hasn't changed: that's the "CTA selling into a vol spike" effect.</li>
</ol>
Because the anchors are past prices, you can see the next {AHEAD} sessions of them today (shaded area). A falling anchor ahead means the trend test gets easier to pass even if the market goes nowhere; a rising one means it gets harder.</div>
<div class="card">
<label style="font-size:14px"><b>Market:</b> <select id="ruleSel" style="font-size:14px;padding:3px 6px">{''.join(opts)}</select></label>
<span style="margin-left:18px;font-size:14px"><b>Period:</b> {''.join(f'<button class="rwin" data-w="{k}" style="margin-left:4px;padding:3px 10px;border:1px solid {GRID};border-radius:6px;background:#fff;cursor:pointer">{k}</button>' for k in ('1Y', '2Y', '5Y', '10Y', 'All'))}</span>
<div id="ruleChart" style="margin-top:8px"></div>
<div id="ruleCard"></div>
<div class="src">Daily closes for the last 2 years, weekly before that; pick 1Y to All above (All = from when the signal starts, a year after the data). Top: price (blue while the signal is long, orange while short) with the two anchors and the 200-day average for reference. Middle: the 6- and 12-month scores and their average (the signal); dotted guides at ±0.25 and ±0.6. Bottom: the vol-sized position. Shaded area = next {AHEAD} sessions, where the anchors are already known. Dotted flat line = price that flips the signal within a week.</div>
</div>
<details class="card"><summary style="cursor:pointer;color:{MUTED};font-size:13px">How close is this to a simple 200-day rule?</summary>
<table class="num"><thead><tr><th>Market</th><th>Same long/short call as price vs 200-day, all data</th><th>Last 2 years</th></tr></thead><tbody>{agree_tbl}</tbody></table>
<div class="src">The 6/12-month anchors and the 200-day average mostly agree; they split around turns, where the anchors react to where prices were exactly 6 and 12 months ago rather than to the whole average.</div></details>
<script>
const RULES = {json.dumps(figs)};
const RCARDS = {json.dumps(cards)};
let ruleId = 'rule_0', ruleWin = '2Y';
function showRule(id) {{
  ruleId = id || ruleId;
  const f = RULES[ruleId], w = f.win[ruleWin];
  const lay = JSON.parse(JSON.stringify(f.layout));
  lay.xaxis.range = w.x; lay.yaxis.type = w.type; lay.yaxis.range = w.y; lay.yaxis3.range = w.y3;
  Plotly.react('ruleChart', f.data, lay, {{displaylogo:false, responsive:true}});
  document.getElementById('ruleCard').innerHTML = RCARDS[ruleId];
  document.querySelectorAll('.rwin').forEach(b => {{ const on = b.dataset.w === ruleWin;
    b.style.background = on ? '{BLUE}' : '#fff'; b.style.color = on ? '#fff' : '{INK}'; }});
}}
document.getElementById('ruleSel').addEventListener('change', e => showRule(e.target.value));
document.querySelectorAll('.rwin').forEach(b => b.addEventListener('click', () => {{ ruleWin = b.dataset.w; showRule(); }}));
window.addEventListener('load', () => showRule('rule_0'));
</script>"""
    return html
