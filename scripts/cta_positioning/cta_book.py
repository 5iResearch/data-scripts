"""'If I were a CTA': multi-asset trend book using the rebuilt (6/12-month) signal, risk-balanced sizing,
a P&L backtest checked against real managed-futures funds, and 'where the puck is going' diagnostics
(flat-price drift, flip distance, up/down flow asymmetry) with an honest test of whether they predict returns."""
import os, pathlib, warnings
import numpy as np, pandas as pd
import cta_model as M
warnings.filterwarnings('ignore')
D = pathlib.Path(os.environ.get('CTA_DATA') or pathlib.Path(__file__).parent / 'data')

# name: (ticker, sector, invert)
UNIVERSE = {
    'S&P 500': ('^GSPC', 'Equities', False), 'Nasdaq 100': ('^NDX', 'Equities', False), 'Russell 2000': ('^RUT', 'Equities', False),
    'S&P/TSX': ('^GSPTSE', 'Equities', False), 'Nikkei 225': ('^N225', 'Equities', False), 'Euro Stoxx 50': ('^STOXX50E', 'Equities', False),
    'Emerging mkts': ('EEM', 'Equities', False),
    'US 10-yr bonds': ('IEF', 'Bonds', False), 'US 30-yr bonds': ('TLT', 'Bonds', False),
    'Gold': ('GLD', 'Commodities', False), 'Silver': ('SLV', 'Commodities', False), 'Copper': ('HG=F', 'Commodities', False),
    'Crude oil': ('USO', 'Commodities', False), 'Natural gas': ('UNG', 'Commodities', False), 'Agriculture': ('DBA', 'Commodities', False),
    'Euro': ('EURUSD=X', 'Currencies', False), 'Yen': ('JPY=X', 'Currencies', True), 'Pound': ('GBPUSD=X', 'Currencies', False),
    'Canadian dollar': ('CAD=X', 'Currencies', True), 'Aussie dollar': ('AUDUSD=X', 'Currencies', False), 'Swiss franc': ('CHF=X', 'Currencies', True),
    'Bitcoin': ('BTC-USD', 'Crypto', False),
}
SECTOR_RISK = {'Equities': 0.30, 'Bonds': 0.25, 'Commodities': 0.25, 'Currencies': 0.15, 'Crypto': 0.05}
BOOK_VOL = 0.10
H, SCALE = M.HORIZONS, M.SCALE

raw = pd.read_csv(D / 'book_prices.csv', index_col=0, parse_dates=True)
raw = raw[raw.index.dayofweek < 5]
OWN = {n: (1 / raw[t] if inv else raw[t]).dropna() for n, (t, _, inv) in UNIVERSE.items()}   # each market's own trading days
SECTOR = {n: s for n, (_, s, _) in UNIVERSE.items()}


def signal_from(lr, vol_d):
    return pd.concat([np.tanh((lr - lr.shift(h)) / (vol_d * np.sqrt(h)) / SCALE) for h in H], axis=1).mean(axis=1)


def _own(f):
    """Compute f on each market's own calendar, then line the markets up (carry over local holidays, max 3 days)."""
    return pd.DataFrame({n: f(s) for n, s in OWN.items()}).sort_index().ffill(limit=3)


PX = _own(lambda s: s)
LR = np.log(PX)
RET = PX.pct_change(fill_method=None)
VOL_D = _own(lambda s: np.log(s).diff().ewm(span=63, min_periods=40).std())
VOL_A = _own(lambda s: np.log(s).diff().ewm(span=21, min_periods=15).std() * np.sqrt(252))
SIG = _own(lambda s: signal_from(np.log(s), np.log(s).diff().ewm(span=63, min_periods=40).std()))


def weights(sig=SIG, vol_a=VOL_A):
    """Notional weights (x NAV). Each asset gets its sector's risk budget split evenly among the sector's live assets,
    times its signal, divided by its own vol; then the whole book is scaled to BOOK_VOL using trailing realised vol."""
    live = sig.notna() & vol_a.notna()
    by_sec = live.T.groupby(SECTOR).sum().T          # live markets per sector (groupby axis=1 was removed in pandas 3)
    n_sec = pd.DataFrame({n: by_sec[SECTOR[n]] for n in sig})
    budget = pd.DataFrame({n: SECTOR_RISK[SECTOR[n]] for n in sig}, index=sig.index) / n_sec.replace(0, np.nan)
    w = (sig * budget / vol_a).where(live)
    raw_ret = (w.shift(1) * RET).sum(axis=1, min_count=1)
    rv = raw_ret.rolling(63, min_periods=40).std() * np.sqrt(252)
    k = (BOOK_VOL / rv).clip(upper=10).shift(1)
    return w.mul(k, axis=0)


W = weights()
PNL = (W.shift(1) * RET).sum(axis=1, min_count=1).loc['2004':]


def perf(r):
    r = r.dropna(); eq = (1 + r).cumprod(); yrs = len(r) / 252
    return dict(cagr=(eq.iloc[-1] ** (1 / yrs) - 1) * 100, vol=r.std() * np.sqrt(252) * 100,
                sharpe=r.mean() / r.std() * np.sqrt(252), maxdd=(eq / eq.cummax() - 1).min() * 100, eq=eq)


def fund_compare():
    fr = M.px[M.FUNDS].pct_change(fill_method=None)
    m_model = (1 + PNL).resample('ME').prod() - 1
    m_funds = (1 + fr).resample('ME').prod() - 1
    out = {}
    for f in M.FUNDS:
        d = pd.concat([m_model, m_funds[f]], axis=1).dropna()
        d = d[d.iloc[:, 1] != 0]
        out[f] = (d.iloc[:, 0].corr(d.iloc[:, 1]), len(d), d.index[0])
    return out


# ── 'Where the puck is going' diagnostics ─────────────────────────────────────
def drift_flat(days=21):
    """Signal change over the next `days` if every price stays exactly where it is (old prices roll out of the
    6/12-month windows). Vectorised: the future h-day return is today's log price minus the price h-days back from then."""
    def one(s):
        lr = np.log(s); vd = lr.diff().ewm(span=63, min_periods=40).std()
        return pd.concat([np.tanh((lr - lr.shift(h - days)) / (vd * np.sqrt(h)) / SCALE) for h in H], axis=1).mean(axis=1)
    return _own(one) - SIG


def path_signal(name, move, days):
    s = OWN[name]
    path = s.iloc[-1] * (1 + move) ** (np.arange(1, days + 1) / days)
    idx = pd.bdate_range(s.index[-1] + pd.Timedelta(days=1), periods=days)
    s2 = pd.concat([s, pd.Series(path, index=idx)])
    lr = np.log(s2)
    return signal_from(lr, lr.diff().ewm(span=63, min_periods=40).std()).iloc[-1]


def puck_table(days=10):
    rows = []
    dr = drift_flat(21).iloc[-1]
    for n in PX:
        s = SIG[n].dropna()
        if s.empty or s.index[-1] < SIG.index[-1] - pd.Timedelta(days=7):
            continue
        sig = s.iloc[-1]
        sd = VOL_D[n].dropna().iloc[-1] * np.sqrt(days)            # 1-sigma move over `days`
        up, dn = path_signal(n, sd, days) - sig, path_signal(n, -sd, days) - sig
        # flip distance (in sigmas) toward the other side
        flip = np.nan
        direction = -1 if sig > 0 else 1
        for k in np.arange(0.25, 6.01, 0.25):
            if np.sign(path_signal(n, direction * k * sd, days)) != np.sign(sig):
                flip = direction * k
                break
        w = W[n].dropna().iloc[-1]
        rows.append(dict(asset=n, sector=SECTOR[n], sig=sig, chg1m=sig - s.iloc[-22], w=w,
                         drift=dr[n], up=up, dn=dn, flip_sig=flip, flip_pct=(np.exp(0) * ((1 + sd) ** flip - 1) * 100 if pd.notna(flip) else np.nan),
                         vol=VOL_A[n].dropna().iloc[-1] * 100))
    df = pd.DataFrame(rows).set_index('asset')
    # flows in % of NAV: change in weight implied by the signal change, at today's sizing per unit of signal
    unit = (W.iloc[-1] / SIG.iloc[-1]).reindex(df.index)
    for c in ['drift', 'up', 'dn']:
        df[c + '_flow'] = df[c] * unit * 100
    df['asym'] = (df['up'].abs() / df['dn'].abs()).where((df['up'] > 0) & (df['dn'] < 0))   # only meaningful if the moves push opposite ways
    return df


# ── Do the diagnostics predict anything? Monthly panel since 2005 ──────────────
def panel_tests():
    me = SIG.resample('ME').last().index
    me = me[(me >= '2005-01-31') & (me <= SIG.index[-1] - pd.Timedelta(days=35))]
    dr = drift_flat(21)
    fwd = PX.shift(-21) / PX - 1
    vol_m = VOL_D * np.sqrt(21)
    recs = []
    for t in me:
        t0 = SIG.index[SIG.index <= t][-1]
        for n in PX:
            s, d, f, v = SIG.at[t0, n], dr.at[t0, n], fwd.at[t0, n], vol_m.at[t0, n]
            if pd.isna(s) or pd.isna(d) or pd.isna(f) or not v:
                continue
            recs.append(dict(date=t0, asset=n, sector=SECTOR[n], sig=s, drift=d, fwd=f, fwd_z=f / v))
    P_ = pd.DataFrame(recs)
    res = {}
    res['n'] = len(P_)
    res['ic_sig'] = P_.groupby('date').apply(lambda g: g['sig'].rank().corr(g['fwd_z'].rank())).mean()
    res['ic_drift'] = P_.groupby('date').apply(lambda g: g['drift'].rank().corr(g['fwd_z'].rank())).mean()
    res['pooled_sig'] = P_['sig'].corr(P_['fwd_z'], method='spearman')
    res['pooled_drift'] = P_['drift'].corr(P_['fwd_z'], method='spearman')
    # setups
    P_['setup'] = 'Other'
    P_.loc[(P_['sig'] < 0) & (P_['drift'] > 0.05), 'setup'] = 'Short, drift turning up'
    P_.loc[(P_['sig'] > 0) & (P_['drift'] < -0.05), 'setup'] = 'Long, drift turning down'
    P_.loc[(P_['sig'] > 0.3) & (P_['drift'] >= -0.05), 'setup'] = 'Strong long, steady'
    P_.loc[(P_['sig'] < -0.3) & (P_['drift'] <= 0.05), 'setup'] = 'Strong short, steady'
    g = P_.groupby('setup')
    res['setups'] = pd.DataFrame({'obs': g.size(), 'avg_fwd_%': g['fwd'].mean() * 100, 'avg_fwd_sigma': g['fwd_z'].mean(),
                                  'up%': g['fwd'].apply(lambda x: (x > 0).mean() * 100)})
    by_sec = {}
    for sec, gs in P_.groupby('sector'):
        by_sec[sec] = (gs['sig'].corr(gs['fwd_z'], method='spearman'), gs['drift'].corr(gs['fwd_z'], method='spearman'), len(gs))
    res['by_sector'] = by_sec
    # does drift predict the SIGNAL change (i.e. actual CTA flow)? it should, mechanically
    sig_fwd = SIG.shift(-21) - SIG
    res['drift_vs_actual_flow'] = pd.concat([dr.stack(), sig_fwd.stack()], axis=1).dropna().corr().iloc[0, 1]
    return P_, res


if __name__ == '__main__':
    pd.set_option('display.width', 250)
    p = perf(PNL)
    print('Model CTA book since 2004: CAGR %.1f%% vol %.1f%% Sharpe %.2f maxDD %.0f%%' % (p['cagr'], p['vol'], p['sharpe'], p['maxdd']))
    for k in ['2004', '2010', '2019']:
        q = perf(PNL.loc[k:]); print(k, {a: round(b, 2) for a, b in q.items() if a != 'eq'})
    print('monthly corr vs funds:', {f: (round(c, 2), n) for f, (c, n, _) in fund_compare().items()})
    t = puck_table()
    print(t.round(2).sort_values('sector').to_string())
    P_, res = panel_tests()
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k not in ('setups', 'by_sector')})
    print(res['setups'].round(2)); print({k: tuple(round(x, 3) if isinstance(x, float) else x for x in v) for k, v in res['by_sector'].items()})
    print('gross notional by sector now:', (W.iloc[-1].abs().groupby(SECTOR).sum() * 100).round(0).to_dict())
    print('net by sector now:', (W.iloc[-1].groupby(SECTOR).sum() * 100).round(0).to_dict())
