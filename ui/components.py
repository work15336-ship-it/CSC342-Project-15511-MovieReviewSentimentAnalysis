"""Reusable, escaped HTML components (score bars, token chips, banners)."""
import html


def score_bar(label, score, color):
    pct = max(0.0, min(1.0, float(score))) * 100
    return (
        f'<div style="margin:8px 0">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.92rem">'
        f'<span>{html.escape(label)}</span><strong>{pct:.1f}%</strong></div>'
        f'<div style="background:#E2E8F0;border-radius:999px;height:14px;overflow:hidden">'
        f'<div class="cs-score-fill" style="width:{pct:.1f}%;'
        f'background:linear-gradient(90deg,{color}CC,{color});height:14px;'
        f'border-radius:999px"></div></div></div>')


def sentiment_banner(predicted_class, confidence):
    positive = predicted_class == "Positive"
    color = "#15803D" if positive else "#B91C1C"
    tint = "#F0FDF4" if positive else "#FEF2F2"
    symbol = "▲ Positive" if positive else "▼ Negative"
    strength = ("Very strong" if confidence >= 0.9 else
                "Strong" if confidence >= 0.75 else
                "Moderate" if confidence >= 0.65 else "Weak — treat with caution")
    return (
        f'<div style="border:1px solid #E2E8F0;border-left:6px solid {color};'
        f'border-radius:12px;padding:16px 18px;'
        f'background:linear-gradient(135deg,{tint},#FFFFFF);'
        f'box-shadow:0 2px 8px rgba(15,23,42,0.05)">'
        f'<div style="font-size:0.82rem;letter-spacing:0.06em;color:#64748B;'
        f'font-weight:700">PREDICTED SENTIMENT</div>'
        f'<div style="font-size:1.9rem;font-weight:800;color:{color};line-height:1.15">'
        f'{symbol}</div>'
        f'<div style="color:#0F172A">{strength} signal · model confidence score: '
        f"<strong>{confidence:.1%}</strong> "
        f'<span style="color:#64748B">(a model score, not a guarantee of correctness)</span>'
        f"</div></div>")


def token_chips(tokens, vocab_index, limit=80):
    chips = []
    for tok in tokens[:limit]:
        known = tok in vocab_index
        bg = "#ECFDF5" if known else "#FEF3C7"
        border = "#0F766E" if known else "#B45309"
        suffix = "" if known else " [UNK]"
        chips.append(
            f'<span style="display:inline-block;margin:2px;padding:2px 8px;'
            f'border:1px solid {border};background:{bg};border-radius:999px;'
            f'font-size:0.85rem">{html.escape(tok)}{suffix}</span>')
    if len(tokens) > limit:
        chips.append(f'<span style="color:#64748B">… +{len(tokens)-limit} more tokens</span>')
    return "".join(chips)


def header_banner():
    return (
        '<div style="border:1px solid #CCFBF1;border-radius:14px;padding:20px 22px;'
        'background:linear-gradient(120deg,#0F766E 0%,#115E59 55%,#134E4A 100%);'
        'margin-bottom:16px;box-shadow:0 8px 24px rgba(15,118,110,0.25)">'
        '<div style="font-size:0.82rem;letter-spacing:0.10em;color:#99F6E4;'
        'font-weight:700">🎬 CINESENTIMENT AI · TXT-01</div>'
        '<div style="font-size:1.8rem;font-weight:800;color:#FFFFFF;margin:4px 0">'
        "Understand the sentiment behind movie reviews.</div>"
        '<div style="color:#CCFBF1">Simple RNN vs LSTM sequence classification on the '
        "Stanford IMDb Large Movie Review Dataset — real trained models, no keyword rules."
        "</div></div>")
