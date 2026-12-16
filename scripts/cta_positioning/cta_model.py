"""CTA equity positioning: original notebook model vs a rebuilt one, validated against real
trend-following funds and CFTC leveraged-fund positioning, then tested for predictive value."""
import os, pathlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
D = pathlib.Path(os.environ.get('CTA_DATA') or pathlib.Path(__file__).parent / 'data')
px = pd.read_csv(D / 'prices.csv', index_col=0, parse_dates=True)
px = px[px.index.dayofweek < 5]

ASSETS = {'SPX': '^GSPC', 'NDX': '^NDX', 'Bonds': 'VUSTX', 'Gold': 'GC=F', 'Oil': 'CL=F', 'USD': 'DX-Y.NYB'}
FUNDS = ['AQMIX', 'ASFYX', 'PQTIX', 'DBMF', 'KMLM']
P = px[list(ASSETS.values())].rename(columns={v: k for k, v in ASSETS.items()})
P = P[P['SPX'].notna()].ffill(limit=3)


# ── Original notebook signal (as coded, correct labels) ────────────────────────
def original_signal(s):
    r = (s.pct_change(21) + s.pct_change(63) + s.pct_change(252)) / 3
    vol = s.pct_change().rolling(63).std() * np.sqrt(252)
    return (r / vol.replace(0, np.nan)).clip(-2, 2) / 2


# ── Rebuilt: standard trend-follower construction ─────────────────────────────
HORIZONS = (126, 252)     # chosen by tracking real CTA funds' equity beta, 2010-18; tested 2019+
SCALE = 2.0               # a trend of 2 sigma over the horizon -> tanh(1) = 0.76 of full position
TARGET_VOL = 0.10        # each asset sized to 10% annualised vol at full signal
MAX_LEV = 2.5            # cap on notional per asset (x NAV)


def trend_strength(s):
    """Average over horizons of the h-day return measured in units of h-day volatility,
    squashed to -1..+1 (so a 2-sigma trend is ~ fully on)."""
    lr = np.log(s)
    vol_d = lr.diff().ewm(span=63, min_periods=40).std()
    parts = [np.tanh((lr - lr.shift(h)) / (vol_d * np.sqrt(h)) / SCALE) for h in HORIZONS]
    return pd.concat(parts, axis=1).mean(axis=1)


def exposure(s):
    """Notional exposure as a multiple of NAV: signal x (target vol / current vol). Higher vol -> smaller position,
    which is what forces CTAs to sell into volatility spikes even before the trend flips."""
    vol_a = np.log(s).diff().ewm(span=21, min_periods=15).std() * np.sqrt(252)
    return (trend_strength(s) * TARGET_VOL / vol_a).clip(-MAX_LEV, MAX_LEV)


orig = pd.DataFrame({k: original_signal(P[k]) for k in P})
new_sig = pd.DataFrame({k: trend_strength(P[k]) for k in P})
new_exp = pd.DataFrame({k: exposure(P[k]) for k in P})
orig_eq = orig['SPX'] * 0.25 + orig['NDX'] * 0.15          # notebook weights
new_eq = new_sig['SPX'] * 0.6 + new_sig['NDX'] * 0.4       # equity trend signal, -1..+1 (tracks fund betas best unscaled)


# ── Validation 1: rolling betas of real CTA funds ─────────────────────────────
def rolling_equity_beta(fund, window=63):
    """Rolling multivariate regression of daily fund returns on asset returns; returns the SPX+NDX beta.
    Mutual fund NAVs strike at the close, so same-day returns line up."""
    R = pd.concat([P.pct_change(), px[fund].pct_change().rename('f')], axis=1).dropna()
    X = R[['SPX', 'Bonds', 'Gold', 'Oil', 'USD']]
    out = {}
    vals_X, vals_y, idx = X.values, R['f'].values, R.index
    for i in range(window, len(R) + 1, 5):          # weekly step is plenty
        x = np.column_stack([np.ones(window), vals_X[i - window:i]])
        b = np.linalg.lstsq(x, vals_y[i - window:i], rcond=None)[0]
        out[idx[i - 1]] = b[1]
    return pd.Series(out)


def fund_beta_panel():
    betas = {f: rolling_equity_beta(f) for f in FUNDS if px[f].notna().sum() > 300}
    B = pd.DataFrame(betas)
    return B, B.mean(axis=1, skipna=True).where(B.notna().sum(1) >= 1)


# ── Validation 2: CFTC leveraged funds, E-mini S&P ────────────────────────────
def cftc_levfunds():
    t = pd.read_csv(D / 'cftc_tff.csv', low_memory=False)
    t = t[t['CFTC_Contract_Market_Code'].astype(str).str.strip() == '13874A']
    t['date'] = pd.to_datetime(t['Report_Date_as_YYYY-MM-DD'])
    t = t.drop_duplicates('date').set_index('date').sort_index()
    net = t['Lev_Money_Positions_Long_All'] - t['Lev_Money_Positions_Short_All']
    return (net / t['Open_Interest_All'] * 100).rename('LevFunds net % OI')


# ── Predictive tests ──────────────────────────────────────────────────────────
spx = P['SPX']


def fwd_stats(signal, buckets, labels, h=21, start='1990'):
    fr = (spx.shift(-h) / spx - 1) * 100
    # worst close within next h days vs today
    fmin = pd.concat([spx.shift(-k) for k in range(1, h + 1)], axis=1).min(axis=1)
    dd = (fmin / spx - 1) * 100
    d = pd.DataFrame({'s': signal, 'f': fr, 'dd': dd}).loc[start:].dropna()
    d['b'] = pd.cut(d['s'], buckets, labels=labels)
    g = d.groupby('b', observed=True)
    out = pd.DataFrame({'days': g.size(), 'avg': g['f'].mean(), 'up%': g['f'].apply(lambda x: (x > 0).mean() * 100),
                        'dd5%': g['dd'].apply(lambda x: (x <= -5).mean() * 100),
                        'dd10%': g['dd'].apply(lambda x: (x <= -10).mean() * 100)})
    base = pd.Series({'days': len(d), 'avg': d['f'].mean(), 'up%': (d['f'] > 0).mean() * 100,
                      'dd5%': (d['dd'] <= -5).mean() * 100, 'dd10%': (d['dd'] <= -10).mean() * 100}, name='All days')
    return pd.concat([out, base.to_frame().T])


def pct_rank_1y(s):
    return s.rolling(252, min_periods=200).apply(lambda x: (x <= x[-1]).mean() * 100, raw=True)


# ── Scenario engine (rebuilt): re-run the full model on hypothetical paths ─────
def scenario(asset_key, shocks, days=5):
    """Re-run the model on a hypothetical straight-line path of `days` sessions ending `shock`% away."""
    s = P[asset_key].dropna()
    base = trend_strength(s).iloc[-1]
    rows = []
    for sh in shocks:
        path = s.iloc[-1] * (1 + sh / 100) ** (np.arange(1, days + 1) / days)
        idx = pd.bdate_range(s.index[-1] + pd.Timedelta(days=1), periods=days)
        s2 = pd.concat([s, pd.Series(path, index=idx)])
        rows.append((sh, trend_strength(s2).iloc[-1]))
    df = pd.DataFrame(rows, columns=['shock', 'sig']).set_index('shock')
    df['change'] = df['sig'] - base
    return base, df


def flip_level(asset_key, days=5):
    """Smallest move over `days` sessions that flips the trend signal's sign (up if short now, down if long)."""
    s = P[asset_key].dropna()
    base = trend_strength(s).iloc[-1]
    step = 0.25 if base < 0 else -0.25
    for sh in np.arange(step, 40 * np.sign(step), step):
        _, df = scenario(asset_key, [sh], days)
        if np.sign(df['sig'].iloc[0]) != np.sign(base):
            return sh, s.iloc[-1] * (1 + sh / 100)
    return np.nan, np.nan


if __name__ == '__main__':
    pd.set_option('display.width', 200)
    B, Bavg = fund_beta_panel()
    print('Fund equity beta coverage:', B.apply(lambda c: c.first_valid_index().date()).to_dict())
    for nm, m in [('original', orig_eq), ('rebuilt', new_eq)]:
        mm = m.reindex(Bavg.index)
        print(f'{nm:9s} corr w/ avg fund equity beta: {mm.corr(Bavg):.2f}', {f: round(mm.corr(B[f]), 2) for f in B})
    lev = cftc_levfunds()
    for nm, m in [('original', orig_eq), ('rebuilt', new_eq)]:
        mm = m.reindex(lev.index, method='ffill')
        print(f'{nm:9s} corr w/ CFTC lev funds ES net %OI: {mm.corr(lev):.2f}  (chg 13w corr {mm.diff(13).corr(lev.diff(13)):.2f})')
    print('fund beta vs CFTC:', Bavg.reindex(lev.index, method='ffill').corr(lev).round(2))
    # calibration: fund beta ~ a + b * model
    d = pd.concat([new_eq.reindex(Bavg.index), Bavg], axis=1).dropna()
    b = np.polyfit(d.iloc[:, 0], d.iloc[:, 1], 1); print('calib beta = %.3f*model + %.3f' % tuple(b))
    print('latest: orig_eq %.2f  new_eq %.2f  fund beta %.2f (%s)' % (orig_eq.iloc[-1], new_eq.iloc[-1], Bavg.iloc[-1], Bavg.index[-1].date()))
    print(new_exp.iloc[-1].round(2).to_dict(), new_sig.iloc[-1].round(2).to_dict())

    pr_o = pct_rank_1y(orig_eq)
    pr_n = pct_rank_1y(new_eq)
    lab = ['<20 (stretched short)', '20-50', '50-80', '>80 (stretched long)']
    print('\nORIGINAL 1y pct rank -> SPX next 21d'); print(fwd_stats(pr_o, [-1, 20, 50, 80, 101], lab).round(1))
    print('\nREBUILT 1y pct rank -> next 21d'); print(fwd_stats(pr_n, [-1, 20, 50, 80, 101], lab).round(1))
    print('\nREBUILT level -> next 21d'); print(fwd_stats(new_eq, [-9, -0.5, 0, 0.5, 1.0, 9], ['short <-0.5', 'short', 'long <0.5', 'long 0.5-1', 'long >1']).round(1))
    print('\nREBUILT level -> next 63d'); print(fwd_stats(new_eq, [-9, -0.5, 0, 0.5, 1.0, 9], ['short <-0.5', 'short', 'long <0.5', 'long 0.5-1', 'long >1'], h=63).round(1))
    lv = lev.reindex(spx.index, method='ffill')
    print('\nCFTC lev funds %OI terciles -> next 63d'); print(fwd_stats(lv, [-99, lv.quantile(1/3), lv.quantile(2/3), 99], ['low', 'mid', 'high'], h=63, start='2006').round(1))
    for k in ['SPX', 'NDX']:
        be, df = scenario(k, [-7, -5, -3, -1, 0, 1, 3, 5, 7])
        print(f'\n{k} signal now {be:.2f}'); print(df.round(3).to_string())
        print('flip 5d', flip_level(k), 'flip 21d', flip_level(k, 21))
