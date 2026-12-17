"""yfinance download that survives Yahoo hiccups on GitHub runners.
Threaded downloads share one SQLite timezone cache and can fail with 'database is locked', leaving a ticker empty.
So: download without threads, then retry any ticker that came back empty (one at a time, with a pause)."""
import time, pandas as pd, yfinance as yf


def download(tickers, start, tries=4):
    px = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=False)['Close']
    px = px.reindex(columns=tickers)
    for k in range(tries):
        missing = [t for t in tickers if px[t].dropna().empty]
        if not missing: break
        print(f'retry {k + 1}: {missing}'); time.sleep(5 * (k + 1))
        for t in missing:
            s = yf.download(t, start=start, auto_adjust=True, progress=False, threads=False)['Close']
            s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
            if not s.dropna().empty:
                px = px.reindex(px.index.union(s.index)); px[t] = s
    missing = [t for t in tickers if px[t].dropna().empty]
    if missing:
        raise SystemExit(f'Yahoo returned no data for {missing} after {tries} retries; not publishing a broken page.')
    return px.sort_index()
