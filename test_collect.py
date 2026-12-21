import unittest
import pandas as pd
from collect import clean,compare,parse_mof,choose_kospi
class TestCollector(unittest.TestCase):
    def test_clean(self):
        d=clean(pd.DataFrame({'date':['2024-01-02','2024-01-01'],'value':['1,200.01','1199']}),True)
        self.assertEqual(d.value.tolist(),[1199.,1200.01])
        with self.assertRaises(ValueError): clean(pd.concat([d,d]))
        with self.assertRaises(ValueError): clean(pd.DataFrame({'date':['2024-01-01'],'value':[-1]}),True)
    def test_compare(self):
        a=clean(pd.DataFrame({'date':['2024-01-01','2024-01-02'],'value':[1000,1001]}))
        b=a.copy(); b.loc[1,'value']=1002
        self.assertEqual(compare(a,b)['mismatch'],1)
    def test_calendar_and_overlap(self):
        import exchange_calendars as xc
        start,end='2006-01-01','2007-12-31'
        idx=xc.get_calendar('XKRX',start=start,end=end).sessions
        a=pd.DataFrame({'date':idx,'value':range(1000,1000+len(idx))})
        self.assertEqual(len(choose_kospi({'KRX_cache':a,'Yahoo':a.copy()},start,end)[0]),len(a))
        with self.assertRaises(ValueError): choose_kospi({'KRX_cache':a},start,end)
        with self.assertRaises(ValueError): choose_kospi({'KRX_cache':a.iloc[1:],'Yahoo':a.iloc[1:].copy()},start,end)
    def test_mof_header(self):
        raw=b'Japanese Government Bonds\nDate,1Y,2Y,3Y,10Y\n2024/01/04,0.1,-0.02,0.3,0.7\n2024/01/05,0.1,0.04,0.3,0.8\n'
        d=parse_mof(raw); self.assertEqual(d['JGB2'].value.tolist(),[-.02,.04]); self.assertEqual(d['JGB10'].value.tolist(),[.7,.8])
        with self.assertRaises(ValueError): parse_mof(b'error page')
if __name__=='__main__': unittest.main()
