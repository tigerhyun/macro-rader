"""Data ingestion v0.2. Research-only; no secrets in output or source control."""
import argparse, hashlib, io, json, os, re, time
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

FRED_DAILY = ['DEXKOUS','VIXCLS','DFII10','T10Y2Y','DEXJPUS','NIKKEI225','BAA10Y','DGS10','DCOILWTICO','DTWEXBGS','NASDAQSOX','BAMLH0A0HYM2']
FRED_WEEKLY = ['NFCI','NFCICREDIT']
REQUIRED = ['KOSPI','DEXKOUS','VIXCLS','DFII10','T10Y2Y','DEXJPUS','NIKKEI225','BAA10Y','DGS10','JGB2','JGB10']
MOF = 'https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/'

def session():
    s=requests.Session(); s.headers['User-Agent']='MacroRadarResearch/0.2'
    s.mount('https://',HTTPAdapter(max_retries=Retry(total=2,backoff_factor=.7,status_forcelist=[429,500,502,503,504],allowed_methods=['GET'],respect_retry_after_header=False)))
    return s

def clean(d, positive=False):
    d=d.copy(); d['date']=pd.to_datetime(d['date'],errors='raise').dt.normalize(); d['value']=pd.to_numeric(d['value'].astype(str).str.replace(',',''),errors='coerce')
    d=d.dropna(subset=['value']).sort_values('date')
    if d.empty or d.date.duplicated().any() or not d.value.map(lambda x: abs(x)<1e20).all(): raise ValueError('empty, duplicate or non-finite data')
    if positive and (d.value<=0).any(): raise ValueError('non-positive price')
    return d.reset_index(drop=True)

def compare(a,b,tol=.02):
    joined=a.merge(b,on='date',suffixes=('_a','_b')); delta=(joined.value_a-joined.value_b).abs()
    return {'overlap':len(joined),'mismatch':int((delta>tol).sum()),'max_abs_diff':float(delta.max()) if len(delta) else None,'last_common':str(joined.date.max().date()) if len(delta) else None}

def kospi_sources(start,end,manual):
    import FinanceDataReader as fdr
    found={}; errors={}
    for label,symbol in [('KRX_cache','KRX-INDEX:1001'),('Yahoo','YAHOO:^KS11'),('Naver','NAVER:KOSPI')]:
        try:
            k=fdr.DataReader(symbol,start,end); found[label]=clean(k['Close'].rename('value').rename_axis('date').reset_index(),True)
        except Exception as exc: errors[label]=type(exc).__name__+': '+str(exc)[:150]
    if manual and manual.exists():
        k=pd.read_csv(manual); k.columns=[x.lower() for x in k.columns]; found['KRX_manual']=clean(k.rename(columns={'close':'value'}),True)
    return found,errors

def choose_kospi(found,start,end):
    if not found: raise ValueError('no KOSPI sources')
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    found={s:d.loc[d.date.between(start,end)].reset_index(drop=True) for s,d in found.items()}; found={s:d for s,d in found.items() if len(d)}
    if not found: raise ValueError('no observations in range')
    primary=max(found,key=lambda s:(len(found[s]),s in ('KRX_manual','KRX_cache'))); a=found[primary]
    checks={s:compare(a,b) for s,b in found.items() if s!=primary}
    if any(c['mismatch'] for c in checks.values()): raise ValueError('KOSPI conflicting sources: '+json.dumps(checks))
    verified=any(c['overlap']>=252 and c['last_common']==str(a.date.max().date()) for c in checks.values())
    if not verified: raise ValueError('KOSPI latest close not cross-checked with 252+ overlapping observations')
    if a.date.min()>start+pd.Timedelta(days=14) or a.date.max()<end-pd.Timedelta(days=7): raise ValueError('KOSPI incomplete requested period')
    import exchange_calendars as xc
    cal=xc.get_calendar('XKRX',start=start.strftime('%Y-%m-%d'),end=end.strftime('%Y-%m-%d'))
    expected=pd.DatetimeIndex(cal.sessions).tz_localize(None).normalize()
    expected=expected[(expected>=start)&(expected<=end)]
    missing=expected.difference(a.date); extra=pd.DatetimeIndex(a.date).difference(expected)
    if len(missing) or len(extra): raise ValueError(f'KOSPI calendar discrepancy; manual review needed: missing={list(map(str,missing[:10]))}, extra={list(map(str,extra[:10]))}')
    if (a.value.pct_change().abs()>.25).any(): raise ValueError('KOSPI daily movement exceeds sanity threshold; review required')
    return a,primary,checks

def fred(s,sid,start,end):
    r=s.get('https://fred.stlouisfed.org/graph/fredgraph.csv',params={'id':sid,'cosd':start,'coed':end},timeout=(8,30)); r.raise_for_status()
    d=pd.read_csv(io.StringIO(r.text)); date=next(c for c in d if c.lower() in ('date','observation_date')); return clean(d.rename(columns={date:'date',sid:'value'})[['date','value']],sid in ('DEXKOUS','DEXJPUS','NIKKEI225'))

def fred_initial(s,sid,start,end,key):
    # Initial releases only: conservative, no revised history. API vintage date + one day
    # because US release time and Korean market close can differ.
    url='https://api.stlouisfed.org/fred/series/observations'
    r=s.get(url,params={'series_id':sid,'api_key':key,'file_type':'json','observation_start':start,'observation_end':end,'realtime_start':'1776-07-04','realtime_end':end,'output_type':4,'limit':100000},timeout=(8,45))
    if not r.ok: raise ValueError(f'ALFRED HTTP {r.status_code}')
    j=r.json(); rows=j['observations'];
    if j.get('count',len(rows))>len(rows): raise ValueError('ALFRED pagination required')
    d=pd.DataFrame(rows); d['available_date']=pd.to_datetime(d.realtime_start)+pd.Timedelta(days=1)
    d=clean(d[['date','value','available_date']]);
    if (d.available_date<d.date).any(): raise ValueError('invalid initial release dates')
    return d

def parse_mof(raw):
    for enc in ('utf-8-sig','cp932','shift_jis'):
        try: txt=raw.decode(enc); break
        except UnicodeDecodeError: pass
    else: raise ValueError('MOF encoding unknown')
    lines=txt.splitlines(); import csv
    for i,line in enumerate(lines[:15]):
        cols=[c.strip().lower().replace(' ','') for c in next(csv.reader([line]))]
        two=next((j for j,c in enumerate(cols) if re.fullmatch(r'2(?:y|yr|year|years|年)',c)),None)
        ten=next((j for j,c in enumerate(cols) if re.fullmatch(r'10(?:y|yr|year|years|年)',c)),None)
        if two is not None and ten is not None:
            d=pd.read_csv(io.StringIO('\n'.join(lines[i:])),dtype=str); out={}
            for sid,col in [('JGB2',two),('JGB10',ten)]:
                sub=d.iloc[:,[0,col]].copy(); sub.columns=['date','value']; sub=sub.loc[sub.date.str.match(r'^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}',na=False)]
                out[sid]=clean(sub)
            return out
    raise ValueError('MOF header not recognized; inspect source CSV')

def mof(s):
    results=[]
    for url in (MOF+'historical/jgbcme_all.csv',MOF+'jgbcme.csv'):
        r=s.get(url,timeout=(8,45)); r.raise_for_status(); results.append(parse_mof(r.content))
    out={}
    for sid in ('JGB2','JGB10'):
        a,b=[x[sid] for x in results]; c=compare(a,b,tol=.00001)
        if c['mismatch']: raise ValueError('MOF historical/current mismatch')
        d=pd.concat([a,b]).drop_duplicates('date',keep='last').sort_values('date')
        # Publication 09:30 JST on following Japanese business day. Conservative +1 calendar day
        # beyond next observed Japanese trading date, so holidays cannot introduce lookahead.
        d['available_date']=d.date.shift(-1)+pd.Timedelta(days=1)
        out[sid]=d.dropna(subset=['available_date'])
    return out

def collect(root,start,end,manual=None):
    root.mkdir(parents=True,exist_ok=True); manifest={}; s=session(); now=datetime.now(timezone.utc).isoformat()
    def save(sid,d,source,verification):
        d=d.loc[d.date.between(pd.Timestamp(start),pd.Timestamp(end))].copy()
        if d.empty: raise ValueError('empty selected date range')
        p=root/(sid+'.csv'); d.to_csv(p,index=False,date_format='%Y-%m-%d'); manifest[sid]={'status':'collected','source':source,'verification':verification,'rows':len(d),'first':str(d.date.min().date()),'last':str(d.date.max().date()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'retrieved_utc':now}
    def fail(sid,exc): manifest[sid]={'status':'failed','error':type(exc).__name__+': '+str(exc)[:250]}
    try:
        found,errors=kospi_sources(start,end,manual); d,primary,checks=choose_kospi(found,start,end); save('KOSPI',d,primary,checks); manifest['KOSPI']['source_errors']=errors
    except Exception as e: fail('KOSPI',e)
    for sid in FRED_DAILY:
        try: save(sid,fred(s,sid,start,end),'FRED:'+sid,'single source; latest vintage, lag assumed')
        except Exception as e: fail(sid,e)
    key=os.getenv('FRED_API_KEY')
    for sid in FRED_WEEKLY:
        if not key: manifest[sid]={'status':'deferred','reason':'ALFRED key absent; revised weekly data excluded from historical model'}; continue
        try: save(sid,fred_initial(s,sid,start,end,key),'ALFRED initial release','initial vintage, date + 1 day')
        except Exception as e: manifest[sid]={'status':'failed','error':type(e).__name__+' (ALFRED; details suppressed to protect key)'}
    try:
        for sid,d in mof(s).items(): save(sid,d,'Japan MOF historical + current','conservative next observed session + 1 day; CSV overlap checked if present')
    except Exception as e:
        for sid in ['JGB2','JGB10']: fail(sid,e)
    for sid in REQUIRED:
        m=manifest.get(sid,{})
        if m.get('status')=='collected' and (pd.Timestamp(m['first'])>pd.Timestamp(start)+pd.Timedelta(days=31) or pd.Timestamp(m['last'])<pd.Timestamp(end)-pd.Timedelta(days=15)):
            m['status']='coverage_failed'
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--start',default='2006-01-01'); p.add_argument('--end',default=(pd.Timestamp.now(tz='Asia/Seoul').normalize()-pd.Timedelta(days=1)).date().isoformat()); p.add_argument('--krx-csv',type=Path); a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()): raise SystemExit('Use a new empty snapshot directory; never silently overwrite raw data')
    m=collect(a.out,a.start,a.end,a.krx_csv); print(json.dumps(m,ensure_ascii=False,indent=2)); missing=[s for s in REQUIRED if m.get(s,{}).get('status')!='collected'];
    if missing: raise SystemExit('REQUIRED DATA FAILED: '+', '.join(missing))
if __name__=='__main__': main()
