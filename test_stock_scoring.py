import unittest
from datetime import date, datetime, timezone
from stock_scoring import score_stock, validate_daily_history, validate_daily_ohlcv, qualify_and_score_daily_history

class Frame:
    def __init__(self,row,index=None):
        self.index = [date(2026,1,2)] if index is None else index
        self.iloc = [dict(row) for _ in self.index]

def score(df, low=30, high=70, as_of_date=date(2026,1,6)):
    return score_stock(df,low,high,as_of_date=as_of_date)

VALID={
 'Close':100.0,'RSI':25.0,'MACD':-0.1,'MACD_diff':0.1,
 'BB_pct':0.05,'BB_upper':110.0,'BB_lower':90.0,
 'Change_1d':1.0,'Change_5d':2.0,'Change_22d':3.0
}

class TestStockScoring(unittest.TestCase):
    def test_valid_series_preserves_existing_score(self):
        r=score(Frame(VALID),30,70)
        self.assertEqual(r.get('status'),'READY')
        self.assertEqual(r['score'],8)
        self.assertEqual(r['recommendation'],'MOCNY KUP')
    def test_missing_macd_is_hold_not_buy_or_negative_momentum(self):
        r=score(Frame({**VALID,'MACD_diff':float('nan')}),30,70)
        self.assertEqual(r.get('status'),'HOLD')
        self.assertEqual(r['missing_fields'],['MACD_diff'])
        self.assertNotIn('recommendation',r)
    def test_missing_column_infinite_and_invalid_price_are_hold(self):
        for field,value in [('RSI',float('inf')),('Close',0),('Change_22d',None)]:
            with self.subTest(field=field):
                r=score(Frame({**VALID,field:value}),30,70)
                self.assertEqual(r.get('status'),'HOLD')
                self.assertIn(field,r['missing_fields'])
                self.assertNotIn('recommendation',r)
        row=dict(VALID);del row['MACD']
        self.assertIn('MACD',score(Frame(row),30,70).get('missing_fields',[]))
    def test_zero_macd_is_neutral_not_negative_momentum(self):
        r=score(Frame({**VALID,'MACD_diff':0.0}),30,70)
        self.assertEqual(r.get('status'),'READY')
        self.assertEqual(r['score'],6)
        self.assertFalse(any('momentum spadkowe' in signal for signal in r['signals']))

class TestInputQualification(unittest.TestCase):
    def assert_hold(self, result, reason):
        self.assertEqual(result["status"],"HOLD")
        self.assertEqual(result["reason"],reason)
        self.assertNotIn("score",result)
        self.assertNotIn("recommendation",result)

    def test_valid_sorted_historical_dates_preserve_original_score(self):
        r=score(Frame(VALID,[date(2026,1,2),date(2026,1,5)]))
        self.assertEqual(r["status"],"READY")
        self.assertEqual(r["score"],8)
        self.assertEqual(r["as_of"],"2026-01-05")
        self.assertEqual(r["evaluation_date"],"2026-01-06")
        self.assertEqual(r["freshness_status"],"UNVERIFIED")
        self.assertEqual(r["session_completion_status"],"UNVERIFIED")

    def test_non_monotonic_or_duplicate_dates_are_not_silently_sorted(self):
        for index in [
            [date(2026,1,5),date(2026,1,2)],
            [date(2026,1,2),date(2026,1,2)],
            [date(2026,1,2),date(2026,1,5),date(2026,1,4)],
            [datetime(2026,1,2),datetime(2026,1,2,tzinfo=timezone.utc)],
        ]:
            with self.subTest(index=index):
                self.assert_hold(score(Frame(VALID,index)),"HISTORY_DATES_NOT_STRICTLY_INCREASING")

    def test_future_or_current_session_does_not_score(self):
        self.assert_hold(score(Frame(VALID,[date(2026,1,7)])),"FUTURE_HISTORY_DATE")
        self.assert_hold(score(Frame(VALID,[date(2026,1,6)])),"CURRENT_SESSION_COMPLETION_UNVERIFIED")

    def test_missing_invalid_or_intraday_labels_are_hold(self):
        for index in [[None],[float("nan")],["2026-01-02"],[datetime(2026,1,2,12)]]:
            with self.subTest(index=index):
                self.assert_hold(score(Frame(VALID,index)),"INVALID_DAILY_HISTORY_DATE")
        self.assert_hold(score(Frame(VALID,[])),"HISTORY_EMPTY")
        self.assert_hold(score(Frame(VALID),as_of_date=None),"AS_OF_DATE_REQUIRED")
        self.assert_hold(score(Frame(VALID),as_of_date=datetime(2026,1,6)),"AS_OF_DATE_REQUIRED")

    def test_historical_midnight_datetime_preserves_vendor_date_label(self):
        for stamp in [datetime(2026,1,2),datetime(2026,1,2,tzinfo=timezone.utc)]:
            r=score(Frame(VALID,[stamp]))
            self.assertEqual(r["status"],"READY")
            self.assertEqual(r["as_of"],"2026-01-02")
            self.assertEqual(r["freshness_status"],"UNVERIFIED")

    def test_invalid_finite_rsi_and_bollinger_bounds_are_hold(self):
        for changes,fields in [
            ({"RSI":-0.01},["RSI"]),({"RSI":100.01},["RSI"]),
            ({"BB_upper":90.0,"BB_lower":110.0},["BB_upper","BB_lower"]),
            ({"BB_upper":90.0,"BB_lower":90.0},["BB_upper","BB_lower"]),
        ]:
            with self.subTest(changes=changes):
                r=score(Frame({**VALID,**changes}))
                self.assert_hold(r,"INDICATORS_UNAVAILABLE")
                self.assertEqual(r["missing_fields"],fields)

    def test_valid_indicator_edges_and_outside_band_not_changed(self):
        for rsi,pct in [(0,-0.2),(100,1.2)]:
            self.assertEqual(score(Frame({**VALID,"RSI":rsi,"BB_pct":pct}))["status"],"READY")

    def test_qualification_available_before_indicator_computation(self):
        r=validate_daily_history(Frame(VALID,[date(2026,1,5),date(2026,1,2)]),date(2026,1,6))
        self.assert_hold(r,"HISTORY_DATES_NOT_STRICTLY_INCREASING")

class RawFrame(Frame):
    def __init__(self, data, columns=None):
        super().__init__(VALID,[date(2026,1,2),date(2026,1,5)])
        self.data=data
        self.columns=list(data) if columns is None else columns
    def __getitem__(self,key):
        return self.data[key]

RAW={"Open":[99.0,100.0],"High":[101.0,102.0],"Low":[98.0,99.0],
     "Close":[100.0,101.0],"Volume":[0,15]}

class TestRawInputQualification(unittest.TestCase):
    def check_hold(self,result,reason):
        self.assertEqual(result["status"],"HOLD")
        self.assertEqual(result["reason"],reason)
        self.assertNotIn("score",result)
        self.assertNotIn("recommendation",result)

    def test_missing_close_or_duplicate_columns_hold_before_indicators(self):
        for frame,reason in [
            (RawFrame({k:v for k,v in RAW.items() if k!="Close"}),"OHLCV_REQUIRED_COLUMNS_MISSING"),
            (RawFrame(RAW,[*RAW,"Close"]),"OHLCV_DUPLICATE_COLUMNS"),
        ]:
            with self.subTest(reason=reason):
                calls=[]
                r,output=qualify_and_score_daily_history(frame,30,70,as_of_date=date(2026,1,6),
                    compute_indicators=lambda x:calls.append(x))
                self.check_hold(r,reason)
                self.assertIsNone(output)
                self.assertEqual(calls,[])

    def test_nonfinite_or_invalid_prices_and_volume_hold(self):
        for field,bad in [("Close",float("inf")),("Close",float("nan")),("Close","100"),
                          ("Open",0),("High",-1),("Low",True),("Volume",-1),("Volume",float("inf"))]:
            with self.subTest(field=field,bad=bad):
                data={**RAW,field:[bad,RAW[field][1]]}
                r=validate_daily_ohlcv(RawFrame(data),date(2026,1,6))
                self.check_hold(r,"OHLCV_VALUES_INVALID")
                self.assertIn(field,r["missing_fields"])

    def test_invalid_ohlc_bounds_hold_and_zero_volume_is_valid(self):
        r=validate_daily_ohlcv(RawFrame({**RAW,"High":[97.0,102.0]}),date(2026,1,6))
        self.check_hold(r,"OHLCV_BOUNDS_INVALID")
        self.assertEqual(validate_daily_ohlcv(RawFrame(RAW),date(2026,1,6))["status"],"READY")

    def test_indicator_exception_is_bounded_and_other_ticker_can_continue(self):
        def broken(_):
            raise KeyError("untrusted implementation detail")
        first,output=qualify_and_score_daily_history(RawFrame(RAW),30,70,as_of_date=date(2026,1,6),
                                                     compute_indicators=broken)
        self.check_hold(first,"INDICATOR_COMPUTATION_FAILED")
        self.assertIsNone(output)
        self.assertNotIn("untrusted",str(first))
        good,output=qualify_and_score_daily_history(RawFrame(RAW),30,70,as_of_date=date(2026,1,6),
            compute_indicators=lambda _:Frame(VALID,[date(2026,1,2),date(2026,1,5)]))
        self.assertEqual(good["score"],8)
        self.assertIsNotNone(output)

    def test_invalid_post_computation_frame_cannot_score(self):
        r,output=qualify_and_score_daily_history(RawFrame(RAW),30,70,as_of_date=date(2026,1,6),
                                                compute_indicators=lambda _:None)
        self.check_hold(r,"INVALID_DAILY_HISTORY_DATE")
        self.assertIsNone(output)

if __name__=='__main__': unittest.main()
