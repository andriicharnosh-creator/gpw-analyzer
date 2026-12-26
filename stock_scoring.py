import math
from numbers import Real

REQUIRED_FIELDS = ("Close", "RSI", "MACD", "MACD_diff", "BB_pct", "BB_upper", "BB_lower", "Change_1d", "Change_5d", "Change_22d")

def finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)

def score_stock(df, rsi_oversold: int, rsi_overbought: int) -> dict:
    last = df.iloc[-1]
    missing = [field for field in REQUIRED_FIELDS if not finite_number(last.get(field))]
    if "Close" not in missing and last["Close"] <= 0:
        missing.append("Close")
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
        "status": "READY",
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
