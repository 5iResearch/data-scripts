"""Prices (Yahoo) + CFTC Traders in Financial Futures history for the CTA positioning study."""
import io, os, pathlib, zipfile, requests, pandas as pd, yfinance as yf
D = pathlib.Path(os.environ.get('CTA_DATA') or pathlib.Path(__file__).parent / 'data')
D.mkdir(parents=True, exist_ok=True)
TICK = ['^GSPC', '^NDX', 'VUSTX', 'IEF', 'GC=F', 'CL=F', 'DX-Y.NYB', '^GSPTSE',
        'AQMIX', 'ASFYX', 'DBMF', 'KMLM', 'PQTIX', 'SPY']
px = yf.download(TICK, start='1985-01-01', auto_adjust=True, progress=False)['Close']
import datetime as _dt, zoneinfo as _zi
_now = _dt.datetime.now(_zi.ZoneInfo('America/New_York'))
if _now.hour < 17: px = px[px.index < str(_now.date())]   # drop today's partial bar before the close
px.to_csv(D / 'prices.csv')
print(px.apply(lambda c: f'{c.first_valid_index().date()} -> {c.last_valid_index().date()}'))
frames = []
urls = ['https://www.cftc.gov/files/dea/history/fin_fut_txt_2006_2016.zip'] + \
       [f'https://www.cftc.gov/files/dea/history/fut_fin_txt_{y}.zip' for y in range(2017, 2027)]
for u in urls:
    try:
        r = requests.get(u, timeout=120, headers={'User-Agent': 'Mozilla/5.0'}); r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        df = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
        frames.append(df); print(u.split('/')[-1], len(df))
    except Exception as e:
        print(u.split('/')[-1], 'FAIL', str(e)[:80])
if frames:
    tff = pd.concat(frames)
    keep = tff[tff['Market_and_Exchange_Names'].str.contains('E-MINI S&P 500|NASDAQ-100|NASDAQ MINI|UST 10Y|10-YEAR', case=False, regex=True)]
    keep.to_csv(D / 'cftc_tff.csv', index=False)
    print(keep['Market_and_Exchange_Names'].value_counts().head(15))
