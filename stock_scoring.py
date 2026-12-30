import math
from datetime import date, datetime, time
from numbers import Real

REQUIRED_FIELDS = ("Close", "RSI", "MACD", "MACD_diff", "BB_pct", "BB_upper", "BB_lower", "Change_1d", "Change_5d", "Change_22d")

def finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)

def validate_daily_history(df, as_of_date) -> dict:
    """Validate vendor daily labels; no exchange calendar or freshness proof."""
    def hold(reason):
        return {"status": "HOLD", "reason": reason}
    if type(as_of_date) is not date:
        return hold("AS_OF_DATE_REQUIRED")
    try:
        index = list(df.index)
    except (AttributeError, TypeError):
        return hold("INVALID_DAILY_HISTORY_DATE")
    if not index:
        return hold("HISTORY_EMPTY")
    dates = []
    for stamp in index:
        try:
            if isinstance(stamp, datetime):
                if stamp != stamp or stamp.time() != time(0) or getattr(stamp, 'nanosecond', 0) != 0:
                    return hold("INVALID_DAILY_HISTORY_DATE")
                day = stamp.date()
            elif type(stamp) is date:
                day = stamp
            else:
                return hold("INVALID_DAILY_HISTORY_DATE")
        except (ValueError, TypeError, OverflowError):
            return hold("INVALID_DAILY_HISTORY_DATE")
        if type(day) is not date:
            return hold("INVALID_DAILY_HISTORY_DATE")
        dates.append(day)
    if any(b <= a for a, b in zip(dates, dates[1:])):
        return hold("HISTORY_DATES_NOT_STRICTLY_INCREASING")
    if dates[-1] > as_of_date:
        return hold("FUTURE_HISTORY_DATE")
    # Same-day bars may still be forming. No venue-close calendar is inferred.
    if dates[-1] == as_of_date:
        return hold("CURRENT_SESSION_COMPLETION_UNVERIFIED")
    return {"status": "READY", "as_of": dates[-1].isoformat(),
            "evaluation_date": as_of_date.isoformat(),
            "freshness_status": "UNVERIFIED", "session_completion_status": "UNVERIFIED"}

REQUIRED_OHLCV = ("Open", "High", "Low", "Close", "Volume")

def validate_daily_ohlcv(df, as_of_date) -> dict:
    history = validate_daily_history(df, as_of_date)
    if history["status"] != "READY":
        return history
    try:
        columns = list(df.columns)
        if len(columns) != len(set(columns)):
            return {"status": "HOLD", "reason": "OHLCV_DUPLICATE_COLUMNS"}
    except (AttributeError, TypeError, ValueError):
        return {"status": "HOLD", "reason": "OHLCV_SCHEMA_INVALID"}
    missing = [field for field in REQUIRED_OHLCV if field not in columns]
    if missing:
        return {"status": "HOLD", "reason": "OHLCV_REQUIRED_COLUMNS_MISSING", "missing_fields": missing}
    values = {}
    invalid = []
    try:
        expected = len(df.index)
        for field in REQUIRED_OHLCV:
            column = list(df[field])
            values[field] = column
            if len(column) != expected or any(
                not finite_number(v) or (v < 0 if field == "Volume" else v <= 0)
                for v in column
            ):
                invalid.append(field)
    except (AttributeError, TypeError, ValueError, KeyError, OverflowError):
        return {"status": "HOLD", "reason": "OHLCV_SCHEMA_INVALID"}
    if invalid:
        return {"status": "HOLD", "reason": "OHLCV_VALUES_INVALID", "missing_fields": invalid}
    # Basic range consistency, not a venue/session or market microstructure rule.
    for op, hi, lo, cl in zip(values["Open"], values["High"], values["Low"], values["Close"]):
        if hi < max(op, lo, cl) or lo > min(op, hi, cl):
            return {"status": "HOLD", "reason": "OHLCV_BOUNDS_INVALID"}
    return history

def qualify_and_score_daily_history(df, rsi_oversold, rsi_overbought, *, as_of_date, compute_indicators):
    """Run one ticker safely; do not score before raw schema qualification."""
    history = validate_daily_ohlcv(df, as_of_date)
    if history["status"] != "READY":
        return history, None
    try:
        scored_df = compute_indicators(df)
    except Exception:
        return {"status": "HOLD", "reason": "INDICATOR_COMPUTATION_FAILED"}, None
    try:
        score = score_stock(scored_df, rsi_oversold, rsi_overbought, as_of_date=as_of_date)
        if score["status"] != "READY":
            return score, None
        if list(scored_df.index) != list(df.index):
            return {"status": "HOLD", "reason": "INDICATOR_HISTORY_CHANGED"}, None
    except Exception:
        return {"status": "HOLD", "reason": "SCORING_FAILED"}, None
    return score, scored_df

def score_stock(df, rsi_oversold: int, rsi_overbought: int, *, as_of_date=None) -> dict:
    history = validate_daily_history(df, as_of_date)
    if history["status"] != "READY":
        return history
    last = df.iloc[-1]
    missing = [field for field in REQUIRED_FIELDS if not finite_number(last.get(field))]
    if "Close" not in missing and last["Close"] <= 0:
        missing.append("Close")
    if "RSI" not in missing and not 0 <= last["RSI"] <= 100:
        missing.append("RSI")
    if not {"BB_upper", "BB_lower"}.intersection(missing) and last["BB_upper"] <= last["BB_lower"]:
        missing.extend(("BB_upper", "BB_lower"))
    if missing:
        return {"status": "HOLD", "reason": "INDICATORS_UNAVAILABLE", "missing_fields": missing}
    score = 0
    signals = []

    rsi = last['RSI']
    macd_diff = last['MACD_diff']
    bb_pct = last['BB_pct']
    change_1d = last['Change_1d']
    change_5d = last['Change_5d']

    # RSI signals
    if rsi < rsi_oversold:
        score += 3
        signals.append(f"🟢 RSI={rsi:.1f} — wyprzedanie (sygnał KUP)")
    elif rsi > rsi_overbought:
        score -= 3
        signals.append(f"🔴 RSI={rsi:.1f} — wykupienie (sygnał SPRZEDAJ)")
    elif rsi < 45:
        score += 1
        signals.append(f"🟡 RSI={rsi:.1f} — neutralny, lekko niedowartościowany")
    else:
        signals.append(f"⚪ RSI={rsi:.1f} — neutralny")

    # MACD
    if macd_diff > 0 and last['MACD'] < 0:
        score += 2
        signals.append("🟢 MACD crossover pozytywny")
    elif macd_diff < 0 and last['MACD'] > 0:
        score -= 2
        signals.append("🔴 MACD crossover negatywny")
    elif macd_diff > 0:
        score += 1
        signals.append("🟡 MACD — momentum wzrostowe")
    elif macd_diff < 0:
        score -= 1
        signals.append("🟡 MACD — momentum spadkowe")
    else:
        signals.append("⚪ MACD — momentum neutralne")

    # Bollinger
    if bb_pct < 0.1:
        score += 2
        signals.append("🟢 Cena blisko dolnej Bollingera — potencjalne odbicie")
    elif bb_pct > 0.9:
        score -= 2
        signals.append("🔴 Cena blisko górnej Bollingera — ryzyko korekty")

    # Trend
    if change_5d > 0 and change_1d > 0:
        score += 1
        signals.append(f"🟢 Trend wzrostowy: +{change_5d:.1f}% (5d)")
    elif change_5d < -5:
        score -= 1
        signals.append(f"🔴 Trend spadkowy: {change_5d:.1f}% (5d)")

    # Rekomendacja
    if score >= 4:
        recommendation = "MOCNY KUP"
        color = "#00e676"
    elif score >= 2:
        recommendation = "KUP"
        color = "#69f0ae"
    elif score <= -4:
        recommendation = "MOCNA SPRZEDAŻ"
        color = "#ff5252"
    elif score <= -2:
        recommendation = "SPRZEDAJ"
        color = "#ff8a80"
    else:
        recommendation = "TRZYMAJ"
        color = "#ffeb3b"

    return {
        **history,
        "score": score,
        "recommendation": recommendation,
        "color": color,
        "signals": signals,
        "rsi": rsi,
        "macd_diff": macd_diff,
        "bb_pct": bb_pct,
        "change_1d": change_1d,
        "change_5d": change_5d,
        "change_22d": last['Change_22d'],
        "price": last['Close'],
        "bb_upper": last['BB_upper'],
        "bb_lower": last['BB_lower'],
    }
