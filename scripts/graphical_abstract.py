"""
Graphical Abstract for CEA Paper
Style: matching Figure 1 TikZ — white boxes, colored borders, formal
Elsevier format: 1328 x 531 pixels minimum, 300 DPI
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

# --- Configuration ---
WIDTH_PX, HEIGHT_PX = 2656, 1062
DPI = 300
fig_w = WIDTH_PX / DPI
fig_h = HEIGHT_PX / DPI

# Colors — matching Figure 1 TikZ palette
C_BG = '#FFFFFF'
C_TEXT = '#2C3E50'
C_BLUE = '#2855A0'       # RS / ECM
C_GREEN = '#3D7A3D'      # features / Tier 3
C_GRAY = '#606060'       # ML / general
C_RED = '#A02828'         # alerts / case study
C_ORANGE = '#B86E00'     # Tier 2
C_PURPLE = '#6B3FA0'     # conformal
C_TEAL = '#1A8A7A'       # MoE
C_ARROW = '#707070'

fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h), dpi=DPI)
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.set_aspect('equal')
ax.axis('off')
fig.patch.set_facecolor(C_BG)
ax.set_facecolor(C_BG)


def draw_box(ax, x, y, w, h, border_color, title, body,
             fontsize=4.8, lw=1.2):
    """White box with colored border. Title in border color, body in dark."""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                         facecolor='white', edgecolor=border_color,
                         linewidth=lw, zorder=2)
    ax.add_patch(box)
    cx, cy = x + w / 2, y + h / 2
    # Title (bold, colored)
    n_body_lines = body.count('\n') + 1 if body else 0
    title_y = cy + (n_body_lines * 0.38) + 0.3
    ax.text(cx, title_y, title, ha='center', va='center',
            fontsize=fontsize + 0.5, color=border_color, fontfamily='Arial',
            fontweight='bold', zorder=3, linespacing=1.2)
    # Separator line
    sep_y = title_y - 0.55
    ax.plot([x + 0.8, x + w - 0.8], [sep_y, sep_y],
            color=border_color, lw=0.4, alpha=0.4, zorder=3)
    # Body (normal, dark)
    if body:
        body_y = cy - 0.4
        ax.text(cx, body_y, body, ha='center', va='center',
                fontsize=fontsize, color=C_TEXT, fontfamily='Arial',
                fontweight='normal', zorder=3, linespacing=1.3)


def draw_arrow(ax, x1, y1, x2, y2, color=C_ARROW, lw=1.0):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw),
                zorder=1)


# =========================================================================
# TITLE
# =========================================================================
ax.text(50, 38.5,
        'Regime-Aware Machine Learning Framework for Agricultural'
        ' Price Spike Early Warning',
        ha='center', va='center', fontsize=7.5, fontweight='bold',
        color=C_TEXT, fontfamily='Arial')
ax.text(50, 37.2,
        'and Food Affordability Implications for Developing Countries',
        ha='center', va='center', fontsize=6.5, fontweight='bold',
        color=C_TEXT, fontfamily='Arial')

# =========================================================================
# DATA INPUT (top-left)
# =========================================================================
draw_box(ax, 1, 31, 14, 4.5, C_GRAY,
         'CBOT Daily Prices',
         '8 Agricultural Commodities\n2010\u20132026 | 4,062 obs each',
         fontsize=5, lw=1.5)

draw_arrow(ax, 8, 31, 8, 29.5)

# =========================================================================
# THREE-TIER EWS
# =========================================================================

# Tier 1 — RS (blue)
draw_box(ax, 1, 22.5, 14, 6.5, C_BLUE,
         'TIER 1: ALERT',
         'Regime-Switching Models\n(HMM, MS-AR, MS-GARCH)\nRecall: ~77%\n'
         'Lead time: ~1.7 days',
         fontsize=4.8)

draw_arrow(ax, 15, 25.75, 17.5, 25.75, color=C_BLUE, lw=1.2)

# Tier 2 — Baselines (orange)
draw_box(ax, 17.5, 22.5, 14, 6.5, C_ORANGE,
         'TIER 2: CONFIRMATION',
         'GARCH / ARIMA\nResidual Analysis\nPrecision: 76.0%\nF1: 0.660',
         fontsize=4.8)

draw_arrow(ax, 31.5, 25.75, 34, 25.75, color=C_ORANGE, lw=1.2)

# Tier 3 — ML (green)
draw_box(ax, 34, 22.5, 14, 6.5, C_GREEN,
         'TIER 3: ASSESSMENT',
         'XGBoost / LSTM / MoE\nMagnitude Forecasting\nRMSE: \u22126%\n'
         'F1 (MoE): 0.710',
         fontsize=4.8)

# =========================================================================
# INNOVATIONS (right side)
# =========================================================================

# MoE (teal)
draw_box(ax, 51, 29, 24, 6.5, C_TEAL,
         'Mixture-of-Experts with Markov Gating',
         'Regime probs as gating weights\nRecovers 90% of detection gap\n'
         'F1 = 0.710 | Higher recall + Lower RMSE',
         fontsize=4.8)

draw_arrow(ax, 48, 27.5, 51, 32, color=C_TEAL, lw=1.0)

# Conformal (purple)
draw_box(ax, 51, 22.5, 24, 5.5, C_PURPLE,
         'Adaptive Conformal Inference (ACI)',
         '\u226595% coverage under distribution shift\n'
         'Recall: +30% (0.563 to 0.731)',
         fontsize=4.8)

draw_arrow(ax, 48, 25.5, 51, 25.5, color=C_PURPLE, lw=1.0)

# =========================================================================
# ECM TRANSMISSION (bottom row)
# =========================================================================

# ECM (blue)
draw_box(ax, 1, 14, 30, 6.5, C_BLUE,
         'Error Correction Models (Monthly Data)',
         'CBOT to 12 Developing Countries | 44 pairs\n'
         '22/44 cointegrated (Johansen, 5%)\n'
         '\u03b2: 0.45\u20131.11 | Half-lives: 12\u201395 months',
         fontsize=4.8)

draw_arrow(ax, 8, 22.5, 8, 20.5, color=C_BLUE, lw=1.0)
ax.text(4.5, 21.5, 'CBOT alert\ntriggers', ha='center', va='center',
        fontsize=3.8, color=C_BLUE, fontstyle='italic')

# Case study (red)
draw_box(ax, 34, 14, 18, 6.5, C_RED,
         'Case Study: 2022',
         'Russia\u2013Ukraine Crisis\nTier 2 alert: 2 days before invasion\n'
         'KC HRW Wheat +50%',
         fontsize=4.8)

draw_arrow(ax, 31, 17.25, 34, 17.25, color=C_ARROW, lw=1.0)

# Country projections (gray)
draw_box(ax, 55, 14, 20, 6.5, C_GRAY,
         'Country-Specific Projections',
         'Egypt: +39%, HL 47 mo.\nPakistan: +36%, HL 73 mo.\n'
         'Paraguay: +42%, HL 25 mo.',
         fontsize=4.8)

draw_arrow(ax, 52, 17.25, 55, 17.25, color=C_ARROW, lw=1.0)

# =========================================================================
# KEY MESSAGE BAR (bottom)
# =========================================================================
bar = FancyBboxPatch((1, 7.5), 74, 4.5, boxstyle="round,pad=0.3",
                     facecolor=C_TEXT, edgecolor=C_GRAY,
                     linewidth=0.8, alpha=0.95, zorder=2)
ax.add_patch(bar)

ax.text(38, 9.7,
        'First integrated framework: Rapid CBOT detection (days) '
        '\u00bb Country-specific food affordability impact (months)',
        ha='center', va='center', fontsize=6, fontweight='bold',
        color='white', fontfamily='Arial', zorder=3)
ax.text(38, 8.3,
        'Open-source R/Python  |  10 benchmark models  |  '
        'Walk-forward validation  |  Robustness across 8 commodities',
        ha='center', va='center', fontsize=4.5, color='#BDC3C7',
        fontfamily='Arial', zorder=3)

# =========================================================================
# FLOW LABEL
# =========================================================================
ax.text(50, 21,
        'CBOT spike detected \u00bb ECM translates to local market impact',
        ha='center', va='center', fontsize=4.5, color=C_BLUE,
        fontfamily='Arial', fontstyle='italic')

# =========================================================================
# VERTICAL LABELS (right edge)
# =========================================================================
ax.text(78, 31.5, 'INNOVATIONS', ha='center', va='center', fontsize=5,
        fontweight='bold', color=C_GRAY, fontfamily='Arial', rotation=90)
ax.text(78, 17.25, 'TRANSMISSION', ha='center', va='center', fontsize=5,
        fontweight='bold', color=C_GRAY, fontfamily='Arial', rotation=90)

ax.plot([76.5, 76.5], [22.5, 35.5], color=C_GRAY, lw=0.8, zorder=1)
ax.plot([76.5, 76.5], [14, 20.5], color=C_GRAY, lw=0.8, zorder=1)

# =========================================================================
# SAVE
# =========================================================================
plt.tight_layout(pad=0.5)
fig.savefig('C:/Users/rodri/OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/output/graphical_abstract.png',
            dpi=DPI, bbox_inches='tight', facecolor=C_BG, pad_inches=0.1)
fig.savefig('C:/Users/rodri/OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/output/graphical_abstract.tiff',
            dpi=DPI, bbox_inches='tight', facecolor=C_BG, pad_inches=0.1)
print("Graphical abstract saved!")

from PIL import Image
img = Image.open('C:/Users/rodri/OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/output/graphical_abstract.png')
print(f"Dimensions: {img.size[0]} x {img.size[1]} pixels")
print(f"Min required: 1328 x 531 pixels")
print(f"OK: {img.size[0] >= 1328 and img.size[1] >= 531}")

tiff = Image.open('C:/Users/rodri/OneDrive - Grupo Marista/Doutorado/Artigo - Early Warnings for food security/commodity_regime_project/output/graphical_abstract.tiff')
print(f"TIFF DPI: {tiff.info.get('dpi', (None, None))}")
