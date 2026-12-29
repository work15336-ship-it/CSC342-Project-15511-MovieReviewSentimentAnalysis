"""Reusable, escaped HTML components (score bars, token chips, banners)."""
import html


def score_bar(label, score, color):
    pct = max(0.0, min(1.0, float(score))) * 100
    return (
        f'<div style="margin:6px 0">'
        f'<div style="display:flex;justify-content:space-between;font-size:0.92rem">'
        f'<span>{html.escape(label)}</span><strong>{pct:.1f}%</strong></div>'
        f'<div style="background:#E2E8F0;border-radius:999px;height:14px;overflow:hidden">'
        f'<div style="width:{pct:.1f}%;background:{color};height:14px;border-radius:999px">'
        f"</div></div></div>")


def sentiment_banner(predicted_class, confidence):
    color = "#15803D" if predicted_class == "Positive" else "#B91C1C"
    symbol = "▲ Positive" if predicted_class == "Positive" else "▼ Negative"
    return (
        f'<div style="border:1px solid #E2E8F0;border-left:6px solid {color};'
        f'border-radius:10px;padding:14px 16px;background:#F8FAFC">'
        f'<div style="font-size:0.85rem;color:#64748B">Predicted sentiment</div>'
        f'<div style="font-size:1.7rem;font-weight:700;color:{color}">{symbol}</div>'
        f'<div style="color:#0F172A">Model confidence score: '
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
        '<div style="border:1px solid #E2E8F0;border-radius:12px;padding:18px 20px;'
        'background:linear-gradient(135deg,#FFFFFF,#F0FDF9);margin-bottom:14px">'
        '<div style="font-size:0.85rem;letter-spacing:0.08em;color:#0F766E;'
        'font-weight:700">🎬 CINESENTIMENT AI · TXT-01</div>'
        '<div style="font-size:1.65rem;font-weight:750;color:#0F172A;margin:4px 0">'
        "Understand the sentiment behind movie reviews.</div>"
        '<div style="color:#64748B">Simple RNN vs LSTM sequence classification on the '
        "Stanford IMDb Large Movie Review Dataset — real trained models, no keyword rules."
        "</div></div>")
