"""Macro Radar v0.2: research only. All allocations are experimental.
Run: python collect.py --out data/snapshot; python macro_radar.py --data data/snapshot --out results
Or:  python macro_radar.py --self-test
Input CSV: data/KOSPI.csv (date,close); data/<FRED ID>.csv (date,value).
Optional publication timestamps: available_date (date known by Korean close).
"""
import argparse, io, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

SERIES={'DEXKOUS':(10,25),'VIXCLS':(4,14),'DFII10':(4,14),'T10Y2Y':(4,14),'DEXJPUS':(10,25),'NIKKEI225':(2,14),'BAMLH0A0HYM2':(4,14),'DCOILWTICO':(10,25),'DTWEXBGS':(10,25),'NASDAQSOX':(4,14),'BAA10Y':(4,14),'DGS10':(4,14),'JGB2':(3,14),'JGB10':(3,14),'NFCI':(12,25),'NFCICREDIT':(12,25),'USJP10':(4,14)}
US=['DEXKOUS','VIXCLS','DFII10','T10Y2Y','BAA10Y','DGS10']
CORE=US+['DEXJPUS','NIKKEI225','JGB2','JGB10']
RATE_SERIES={'VIXCLS','DFII10','T10Y2Y','BAMLH0A0HYM2','BAA10Y','DGS10','JGB2','JGB10','USJP10','NFCI','NFCICREDIT'}
HORIZONS={5:.05,20:.10,60:.20}

def read(path, value_name):
    d=pd.read_csv(path); d.columns=[c.lower() for c in d.columns]
    date=next(c for c in d if c in ('date','observation_date'))
    val=next(c for c in d if c in (value_name.lower(),'value','close'))
    d=d.rename(columns={date:'date',val:'value'}); d['date']=pd.to_datetime(d.date).dt.normalize(); d['value']=pd.to_numeric(d.value,errors='coerce')
    if d.date.duplicated().any(): raise ValueError(f'duplicate dates: {path}')
    if 'available_date' in d:
        d['available_date']=pd.to_datetime(d.available_date).dt.normalize()
        if (d.available_date<d.date).any(): raise ValueError(f'publication before observation: {path}')
    return d.dropna(subset=['value']).sort_values('date').reset_index(drop=True)

def align(d, idx, lag, maxage):
    d=d.copy(); d['known']=d.get('available_date',d.date+pd.to_timedelta(lag,unit='D'))
    d=d.sort_values(['known','date']); d=d[d.date.eq(d.date.cummax())].drop_duplicates('known',keep='last')
    a=pd.merge_asof(pd.DataFrame({'asof':idx}),d[['known','date','value']],left_on='asof',right_on='known',direction='backward').set_index('asof')
    v=a.value.where((a.index-a.date).dt.days<=maxage); return v,a.date

def features(k, data):
    f=pd.DataFrame(index=k.index); r=k.pct_change(fill_method=None); vol=r.rolling(20).std()
    rank=vol.rolling(756).rank(pct=True)
    gap=k/k.rolling(200).mean()-1
    for h in (5,20,60): f[f'KOSPI_ret{h}']=k.pct_change(h)
    f['KOSPI_gap20']=k/k.rolling(20).mean()-1; f['KOSPI_gap60']=k/k.rolling(60).mean()-1; f['KOSPI_gap200']=gap; f['KOSPI_vol20']=vol; f['KOSPI_volrank']=rank
    for sid,s in data.items():
        f[sid+'_level']=s
        for h in (5,20,60):
            f[f'{sid}_d{h}']=s.diff(h) if sid in RATE_SERIES else s.pct_change(h,fill_method=None)
        f[sid+'_rank756']=s.rolling(756,min_periods=500).rank(pct=True)
        f[sid+'_accel']=f[f'{sid}_d5']-f[f'{sid}_d20']/4
    return f.replace([np.inf,-np.inf],np.nan),gap,rank

def target(k,h,cut):
    future=pd.concat([k.shift(-i)/k-1 for i in range(1,h+1)],axis=1)
    return (future.min(axis=1)<=-cut).astype(float).where(future.notna().all(axis=1))

def walk(f,y,h):
    pred=pd.Series(np.nan,index=f.index); complete=f.notna().all(axis=1)
    for year in sorted(set(f.index.year)):
        test=(f.index.year==year)&complete
        if not test.any(): continue
        first=np.flatnonzero(f.index.year==year)[0]
        train=(np.arange(len(f))<first-h)&complete&y.notna()
        if train.sum()<756 or y[train].sum()<20 or (1-y[train]).sum()<20: continue
        model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000))
        model.fit(f.loc[train],y.loc[train].astype(int)); pred.loc[test]=model.predict_proba(f.loc[test])[:,1]
    return pred

def perf(k, weights, fee=.001):
    # Signal at close t, execute at close t+1, earn close-to-close return starting t+2.
    w=weights.shift(2); turnover=weights.diff().abs().shift(2)
    r=(w*k.pct_change()-fee*turnover).dropna(); wealth=(1+r).cumprod(); peak=wealth.cummax().clip(lower=1)
    mdd=(wealth/peak-1).min(); cagr=wealth.iloc[-1]**(252/len(r))-1
    return {'days':len(r),'CAGR':cagr,'MDD':mdd,'Calmar':cagr/abs(mdd) if mdd<0 else np.nan,'ann_vol':r.std()*np.sqrt(252),'avg_weight':w.loc[r.index].mean(),'annual_turnover':turnover.loc[r.index].mean()*252}

def analyze(k,data,out):
    out.mkdir(parents=True,exist_ok=True); data=data.copy()
    if 'DGS10' in data and 'JGB10' in data: data['USJP10']=data['DGS10']-data['JGB10']
    f,gap,rank=features(k,data)
    baseline=pd.Series(np.select([(gap>=0)&(rank<=2/3),(gap>=0)&(rank>2/3),(gap<0)&(rank<=2/3),(gap<0)&(rank<=.9)], [1,.8,.8,.6],default=.6),index=k.index).where(gap.notna()&rank.notna())
    groups={'Korea_only':[c for c in f if c.startswith('KOSPI_')], 'Korea_US':[c for c in f if c.startswith(tuple(['KOSPI_']+[s+'_' for s in US]))], 'Korea_US_Japan':[c for c in f if c.startswith(tuple(['KOSPI_']+[s+'_' for s in CORE+['USJP10']]))]}
    if not all(s in data for s in CORE): raise ValueError('Missing core series: '+str(set(CORE)-set(data)))
    if all(x in data for x in ['NFCI','NFCICREDIT']): groups['Korea_US_Japan_NFCI']=groups['Korea_US_Japan']+[c for c in f if c.startswith(('NFCI_','NFCICREDIT_'))]
    rows=[]; preds=pd.DataFrame(index=k.index); univariate=[]
    for h,cut in HORIZONS.items():
        y=target(k,h,cut); pp={name:walk(f[cols],y,h) for name,cols in groups.items()};
        base_names=list(groups)[:3]; common=y.notna()&pd.concat([pp[n] for n in base_names],axis=1).notna().all(axis=1)
        for name,p in pp.items():
            preds[f'{name}_{h}']=p; mask=common if name in base_names else y.notna()&p.notna()
            if mask.sum() and y[mask].nunique()==2:
                rows.append({'model':name,'horizon':h,'start':str(y[mask].index.min().date()),'end':str(y[mask].index.max().date()),'days':int(mask.sum()),'base_rate':y[mask].mean(),'AUC':roc_auc_score(y[mask],p[mask]),'PR_AUC':average_precision_score(y[mask],p[mask]),'Brier':brier_score_loss(y[mask],p[mask]),'Brier_constant_full_test_base_rate_descriptive':brier_score_loss(y[mask],np.repeat(y[mask].mean(),mask.sum())),'alert_precision':y[mask & (p>=.20)].mean(),'alert_recall':((p>=.20)&mask&(y==1)).sum()/y[mask].sum()})
        for c in f:
            mask=f[c].notna()&y.notna()
            if mask.sum()>100 and y[mask].nunique()==2:
                univariate.append({'feature':c,'horizon':h,'days':int(mask.sum()),'unadjusted_AUC':roc_auc_score(y[mask],f.loc[mask,c])})
    pd.DataFrame(rows).to_csv(out/'prediction_metrics.csv',index=False); pd.DataFrame(univariate).to_csv(out/'exploratory_features.csv',index=False)
    preds.to_csv(out/'predictions.csv'); w=pd.DataFrame({'Buy_hold':1.,'MA200':(gap>=0).astype(float).where(gap.notna()),'Legacy_5stage':baseline},index=k.index)
    for name in list(groups)[:3]:
        p=preds[f'{name}_20']; w[name]=pd.Series(np.select([p<.10,p<.20,p<.35],[1,.8,.6],default=.4),index=k.index).where(p.notna())
    w=w.dropna(); w.to_csv(out/'weights.csv'); results=[]
    if len(w)>5:
        if not w.index.equals(k.loc[w.index.min():w.index.max()].index): raise ValueError('Internal gaps in common portfolio period; inspect data before evaluating')
        for name in w: results.append({'model':name,**perf(k.loc[w.index],w[name])})
    pd.DataFrame(results).to_csv(out/'portfolio_metrics.csv',index=False)
    return len(rows),len(results)

def self_test():
    rng=np.random.default_rng(42); idx=pd.bdate_range('2006-01-01',periods=4200); k=pd.Series(100*np.exp(np.cumsum(rng.normal(.0002,.022,len(idx)))),index=idx)
    data={s:pd.Series(100*np.exp(np.cumsum(rng.normal(0,.01,len(idx)))),index=idx) for s in CORE}
    d=pd.DataFrame({'date':pd.to_datetime(['2020-01-01','2020-01-03']),'value':[1.,2.]}); a,_=align(d,pd.date_range('2020-01-01',periods=7),2,5)
    assert np.isnan(a.iloc[0]) and a.iloc[2]==1 and a.iloc[4]==2
    assert target(pd.Series([100.,94.,110.]),1,.05).iloc[0]==1 and np.isnan(target(pd.Series([100.,94.,110.]),1,.05).iloc[-1])
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        n,m=analyze(k,data,Path(tmp)); assert n==9 and m==6,(n,m)
    print('PASS: synthetic-data pipeline, availability lag, forward labels, walk-forward and 6 portfolio comparisons. NOT market performance.')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data')); p.add_argument('--out',type=Path,default=Path('results')); p.add_argument('--start',default='2006-01-01'); p.add_argument('--end',default=(pd.Timestamp.now(tz='Asia/Seoul').normalize()-pd.Timedelta(days=1)).date().isoformat()); p.add_argument('--self-test',action='store_true'); a=p.parse_args()
    if a.self_test: self_test(); return
    import hashlib
    manifest=json.loads((a.data/'manifest.json').read_text())
    for sid in ['KOSPI']+CORE:
        m=manifest.get(sid,{})
        if m.get('status')!='collected': raise ValueError(f'Missing validated core input: {sid}')
    for sid,m in manifest.items():
        if m.get('status')=='collected' and hashlib.sha256((a.data/f'{sid}.csv').read_bytes()).hexdigest()!=m['sha256']: raise ValueError(f'Input changed since collection: {sid}')
    a.out.mkdir(parents=True,exist_ok=True)
    kraw=read(a.data/'KOSPI.csv','close'); k=kraw.set_index('date').value.loc[a.start:a.end];
    if len(k)<1000 or (k<=0).any(): raise ValueError('Insufficient or invalid KOSPI data')
    print('KOSPI coverage',k.index.min(),k.index.max(),len(k)); data={}; audit=[]
    for s,(lag,age) in SERIES.items():
        path=a.data/f'{s}.csv'
        if not path.exists() or manifest.get(s,{}).get('status')!='collected': audit.append({'series':s,'status':'MISSING'}); continue
        d=read(path,'value'); v,obs=align(d,k.index,lag,age); data[s]=v
        audit.append({'series':s,'status':'PARTIAL' if v.isna().any() else 'AVAILABLE','raw_start':d.date.min(),'raw_end':d.date.max(),'aligned_count':v.count(),'missing':v.isna().sum(),'latest_observation':obs.iloc[-1],'availability':'provided date' if 'available_date' in d else f'assumed {lag} calendar days'})
    pd.DataFrame(audit).to_csv(a.out/'data_audit.csv',index=False)
    stale=[s for s in CORE if s not in data or pd.isna(data[s].iloc[-1])]
    if stale: raise ValueError('Stale or unavailable latest core inputs: '+', '.join(stale))
    print('RESEARCH ONLY: assumed publication lags and latest vintage daily data; not certified point-in-time backtest.'); n,m=analyze(k,data,a.out)
    if n<9 or m<6: raise ValueError(f'Incomplete model results: prediction={n}, portfolio={m}')
    print(n,m)
if __name__=='__main__': main()
