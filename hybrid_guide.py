"""Two educational hybrid families; original trigger names remain visible."""
import streamlit as st
import streamlit.components.v1 as components

TREND = "Trend Continuation Hybrid"
REVERSAL = "Zone Reversal + Liquidity Sweep Hybrid"
TREND_PATTERNS = {"BOS Retest", "Trend Pullback", "Momentum Breakout", "EMA Reclaim", "Volatility Squeeze", "Trend Channel Retest", "Swing Pivot Pullback"}

def family(pattern):
    return TREND if pattern in TREND_PATTERNS else REVERSAL

def render_guide(pattern=None):
    """Render chart-based revision images, not live trading signals."""
    families = [family(pattern)] if pattern else [TREND, REVERSAL]
    for name in families:
        trend = name == TREND
        accent = "#2ddf9a" if trend else "#ff7088"
        heading = "TREND CONTINUATION" if trend else "ZONE REVERSAL + LIQUIDITY SWEEP"
        subtitle = "HH / HL → BOS → EMA or structure retest → LTF confirmation" if trend else "HTF supply/demand → sweep → rejection → LTF CHoCH / BOS"
        prices = [(50,235),(95,211),(140,226),(185,170),(230,186),(275,140),(320,160),(365,115),(410,138),(455,95),(500,122),(545,77),(590,105),(635,60)] if trend else [(50,240),(95,195),(140,216),(185,162),(230,182),(275,146),(320,167),(365,123),(410,150),(455,85),(500,168),(545,204),(590,248),(635,273)]
        segments = "".join(f'<line x1="{x}" y1="{y-17}" x2="{x}" y2="{y+17}" stroke="{accent if i==0 or prices[i][1]<prices[i-1][1] else "#ff7088"}" stroke-width="8" stroke-linecap="round"/>' for i,(x,y) in enumerate(prices))
        zone_y = 65 if trend else 100
        zone_color = "#2ddf9a" if trend else "#ff7088"
        stop_y = 245 if trend else 75
        target_y = 50 if trend else 275
        entry_y = 135 if trend else 172
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="900" height="440" viewBox="0 0 900 440">
<rect width="900" height="440" rx="18" fill="#0a1424"/>
<g stroke="#26364c" stroke-width="1" opacity=".65">{''.join(f'<line x1="{x}" y1="70" x2="{x}" y2="325"/>' for x in range(30,690,45))}{''.join(f'<line x1="20" y1="{y}" x2="690" y2="{y}"/>' for y in range(85,325,40))}</g>
<text x="28" y="35" fill="{accent}" font-family="Arial" font-size="23" font-weight="bold">{heading}</text>
<text x="28" y="59" fill="#c4d4e6" font-family="Arial" font-size="13">{subtitle}</text>
<rect x="25" y="{zone_y}" width="650" height="26" rx="5" fill="{zone_color}" opacity=".18" stroke="{zone_color}" stroke-width="2"/>
{segments}
<line x1="370" y1="{entry_y}" x2="685" y2="{entry_y}" stroke="#6cc7ff" stroke-dasharray="8 6" stroke-width="2"/>
<line x1="370" y1="{stop_y}" x2="685" y2="{stop_y}" stroke="#ff7088" stroke-dasharray="7 5" stroke-width="2"/>
<line x1="370" y1="{target_y}" x2="685" y2="{target_y}" stroke="#2ddf9a" stroke-dasharray="7 5" stroke-width="2"/>
<rect x="700" y="85" width="185" height="260" rx="10" fill="#14243a"/>
<text x="713" y="112" fill="#fff" font-family="Arial" font-size="17" font-weight="bold">REVISION CHECKLIST</text>
{''.join(f'<text x="714" y="{145+i*33}" fill="#d5e3f0" font-family="Arial" font-size="14">{item}</text>' for i,item in enumerate(["1. HTF structure / zone","2. BOS / sweep","3. Retest / rejection","4. LTF confirmation","5. Stop beyond structure","6. Target real zone","7. Volume optional"]))}
<text x="28" y="368" fill="#6cc7ff" font-family="Arial" font-size="16">BLUE = entry / confirmation</text>
<text x="28" y="395" fill="#ff7088" font-family="Arial" font-size="16">RED = structural stop-loss</text>
<text x="28" y="422" fill="#2ddf9a" font-family="Arial" font-size="16">GREEN = structural take-profit</text>
</svg>"""
        responsive = svg.replace('width="900" height="440"', 'width="100%" height="auto"')
        components.html(responsive, height=450, scrolling=False)
        st.caption(f"{name} · educational schematic, not a live chart")
        st.caption("Trend: confirm HTF direction, retest and LTF structure. Reversal: confirm HTF zone, sweep/rejection and LTF structure shift. Volume, RSI and divergence improve quality but are not mandatory.")
