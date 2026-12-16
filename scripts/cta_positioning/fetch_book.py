"""Multi-asset universe for the 'if I were a CTA' book. Cash indexes / ETFs / spot FX to avoid futures roll gaps."""
import os, pathlib, yfinance as yf
D = pathlib.Path(os.environ.get('CTA_DATA') or pathlib.Path(__file__).parent / 'data')
D.mkdir(parents=True, exist_ok=True)
U = ['^GSPC', '^NDX', '^RUT', '^GSPTSE', '^N225', '^STOXX50E', 'EEM',
     'IEF', 'TLT', 'GLD', 'SLV', 'HG=F', 'USO', 'UNG', 'DBA',
     'EURUSD=X', 'JPY=X', 'GBPUSD=X', 'CAD=X', 'AUDUSD=X', 'CHF=X', 'BTC-USD']
px = yf.download(U, start='1995-01-01', auto_adjust=True, progress=False)['Close']
import datetime as _dt, zoneinfo as _zi
_now = _dt.datetime.now(_zi.ZoneInfo('America/New_York'))
if _now.hour < 17: px = px[px.index < str(_now.date())]   # drop today's partial bar before the close
px.to_csv(D / 'book_prices.csv')
print(px.apply(lambda c: f'{c.first_valid_index().date()} -> {c.last_valid_index().date()} {c.dropna().iloc[-1]:.4g}'))
