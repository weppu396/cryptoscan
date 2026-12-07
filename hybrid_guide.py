"""Display the user's exact two hybrid strategy reference images from assets/."""
from pathlib import Path
import streamlit as st
import hashlib

TREND = "Trend Continuation Hybrid"
REVERSAL = "Zone Reversal + Liquidity Sweep Hybrid"
TREND_PATTERNS = {"BOS Retest", "Trend Pullback", "Momentum Breakout", "EMA Reclaim", "Volatility Squeeze", "Trend Channel Retest", "Swing Pivot Pullback"}
ASSETS = Path(__file__).resolve().parent / "assets"
IMAGES = {
    TREND: ASSETS / "trend_continuation_hybrid.png",
    REVERSAL: ASSETS / "zone_reversal_liquidity_sweep_hybrid.png",
}

def family(pattern):
    return TREND if pattern in TREND_PATTERNS else REVERSAL

def render_guide(pattern=None):
    families = [family(pattern)] if pattern else [TREND, REVERSAL]
    for name in families:
        st.markdown(f"**{name}**")
        path = IMAGES[name]
        if path.is_file():
            image_bytes = path.read_bytes()
            digest = hashlib.sha256(image_bytes).hexdigest()[:10]
            st.image(image_bytes, caption=f"{name} · original PNG · {digest}", use_container_width=True)
        else:
            st.info(f"Original infographic is pending upload to assets/{path.name}.")
        if name == TREND:
            st.caption("HTF trend → confirmed structure/BOS → pullback/retest → LTF confirmation → structural SL/TP.")
        else:
            st.caption("HTF supply/demand → liquidity sweep → rejection → LTF CHoCH/BOS → structural SL/TP.")
