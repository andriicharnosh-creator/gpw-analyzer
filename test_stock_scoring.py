import unittest
from stock_scoring import score_stock

class Frame:
    def __init__(self,row): self.iloc=[row]

VALID={
 'Close':100.0,'RSI':25.0,'MACD':-0.1,'MACD_diff':0.1,
 'BB_pct':0.05,'BB_upper':110.0,'BB_lower':90.0,
 'Change_1d':1.0,'Change_5d':2.0,'Change_22d':3.0
}

class TestStockScoring(unittest.TestCase):
    def test_valid_series_preserves_existing_score(self):
        r=score_stock(Frame(VALID),30,70)
        self.assertEqual(r.get('status'),'READY')
        self.assertEqual(r['score'],8)
        self.assertEqual(r['recommendation'],'MOCNY KUP')
    def test_missing_macd_is_hold_not_buy_or_negative_momentum(self):
        r=score_stock(Frame({**VALID,'MACD_diff':float('nan')}),30,70)
        self.assertEqual(r.get('status'),'HOLD')
        self.assertEqual(r['missing_fields'],['MACD_diff'])
        self.assertNotIn('recommendation',r)
    def test_missing_column_infinite_and_invalid_price_are_hold(self):
        for field,value in [('RSI',float('inf')),('Close',0),('Change_22d',None)]:
            with self.subTest(field=field):
                r=score_stock(Frame({**VALID,field:value}),30,70)
                self.assertEqual(r.get('status'),'HOLD')
                self.assertIn(field,r['missing_fields'])
                self.assertNotIn('recommendation',r)
        row=dict(VALID);del row['MACD']
        self.assertIn('MACD',score_stock(Frame(row),30,70).get('missing_fields',[]))
    def test_zero_macd_is_neutral_not_negative_momentum(self):
        r=score_stock(Frame({**VALID,'MACD_diff':0.0}),30,70)
        self.assertEqual(r.get('status'),'READY')
        self.assertEqual(r['score'],6)
        self.assertFalse(any('momentum spadkowe' in signal for signal in r['signals']))

if __name__=='__main__': unittest.main()
