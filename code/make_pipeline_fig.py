# -*- coding: utf-8 -*-
"""Graphical abstract / pipeline schematic for the PHYCOM version (v3)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os

OUT = os.environ.get("PHYCOM_OUT", r"D:\ace\uavsenmatic\outputs\Multi-Teacher_润色\phycom_exp")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "mathtext.fontset": "stix"})

W, H = 13.2, 5.6
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

C_BOX, C_EDGE, C_ACC, C_TEA, C_Q = "#f2f4f7", "#2b3a55", "#0b6e4f", "#7d3c98", "#b03a2e"


def box(x, y, w, h, text, fc=C_BOX, ec=C_EDGE, fs=7.9, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=4, linespacing=1.55)


def arrow(p, q, style="-|>", color=C_EDGE, lw=1.15, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10,
                                 color=color, lw=lw, ls=ls, zorder=2,
                                 shrinkA=1.5, shrinkB=1.5))


# ------------------------------------------------------------------ lanes
YM, HM = 2.90, 1.55          # online lane
YB, HB = 0.72, 1.15          # offline / loop lane
WB, GAP = 1.62, 0.22
XS = [0.25 + i * (WB + GAP) for i in range(7)]

box(XS[0], YM, WB, HM,
    "Estimated CSI\nper sub-band\n\n$\\mathbf{c}_b=[\\Re\\{\\mathbf{H}_b\\};\\Im\\{\\mathbf{H}_b\\}]$\n"
    "$2N_tN_r$ reals\n$\\sigma_e^2$ error, $B$ bit", fs=7.4)
box(XS[1], YM, WB, HM, "Sliding window\n$W$ frames\n\n+ link-budget\nindicator")
box(XS[2], YM, WB, HM,
    "Spectral-norm.\nencoder\n\n$\\Vert\\mathbf{W}_l\\Vert_2\\leq 1$\nper layer", fs=7.7)
box(XS[3], YM, WB, HM,
    "IB latent\n$\\mathcal{N}(\\mu,\\sigma^2)$\n\nreplaces\nthe raw 64-D CSI", fs=7.6)
box(XS[4], YM, WB, HM,
    "Value map\n\n$v(\\mathbf{x})\\in(0,1)$\n\nslope certified\n$L_v\\leq 1/4$",
    ec=C_ACC, lw=1.7, fs=7.6)
box(XS[5], YM, WB, HM,
    "Admission test\n\n$v(\\mathbf{x})\\geq\\alpha P^{*}_b$\nonly if\n$P^{*}_b\\leq P_{max}$",
    ec=C_ACC, lw=1.7, fs=7.6)
box(XS[6], YM, WB, HM,
    "Transmit power\n\n$P_b\\in\\{0,P^{*}_b\\}$\n\n$\\sum_b P_b\\leq P_{max}$\nsilent otherwise", fs=7.4)

box(0.25, YB, 1.75, HB, "Training loss\n$\\mathcal{L}_{NLL}+\\beta_{IB}\\mathcal{L}_{IB}$\n$+\\eta_t\\mathcal{L}_{track}$", ec=C_TEA, fs=7.4)
box(2.20, YB, 1.75, HB, "Moment-matched\ntargets\n$\\mathcal{N}(\\mu_g,\\sigma_g^2)$\n(not a scalar)", ec=C_TEA, fs=7.4)
box(4.15, YB, 2.25, HB,
    "Analytic DPP teachers\n\n$g_k=\\frac{\\lambda_{Lyap}(\\bar{e}-e)}{e_{ref}}-\\alpha_k P^{*}$\n$k=1,2,3$", ec=C_TEA, fs=6.9)
box(7.05, YB, 2.10, HB, "Formation control loop\n\nPD followers + leader\n$e(t)$ = offset RMSE", ec=C_Q, fs=7.4)
box(9.55, YB, 2.10, HB, "Virtual queue\n\n$Q\\leftarrow\\max(Q+e-\\bar{e},0)$\n$\\Delta Q\\leq B+Q(e-\\bar{e})$", ec=C_Q, fs=7.0)

# ------------------------------------------------------------------ online flow
yc = YM + HM / 2
for i in range(6):
    arrow((XS[i] + WB, yc), (XS[i + 1], yc))

# ------------------------------------------------------------------ supervision
arrow((4.15, YB + HB / 2), (3.97, YB + HB / 2), color=C_TEA, ls="--")
arrow((2.20, YB + HB / 2), (2.02, YB + HB / 2), color=C_TEA, ls="--")
ax.plot([3.07, 3.07, XS[4] + WB / 2], [YB + HB, 2.52, 2.52], color=C_TEA, lw=1.0, ls="--", zorder=2)
arrow((XS[4] + WB / 2, 2.52), (XS[4] + WB / 2, YM), color=C_TEA, ls="--")

# ------------------------------------------------------------------ closed loop
ax.plot([XS[6] + WB / 2, XS[6] + WB / 2, 8.10], [YM, 2.24, 2.24], color=C_Q, lw=1.1, zorder=2)
arrow((8.10, 2.24), (8.10, YB + HB), color=C_Q)
arrow((9.13, YB + HB / 2), (9.53, YB + HB / 2), color=C_Q)
ax.plot([10.60, 10.60, 1.06], [YB, 0.32, 0.32], color=C_Q, lw=1.1, zorder=2)
arrow((1.06, 0.32), (1.06, YM), color=C_Q)

# ------------------------------------------------------------------ texts
ax.text(0.25, 5.30, "Physical-layer view of the learnt power-allocation map", fontsize=13, fontweight="bold")
ax.text(0.25, 5.04,
        "Solid path: runs online in every 50 ms slot.   Dashed path: offline training only, never at test time.",
        fontsize=8.3, color="#404040")
ax.text(0.25, 4.76,
        "Certified slope: the change of the admitted power under CSI error and $B$-bit feedback is bounded by "
        "$L_v\\Vert\\Delta\\mathbf{c}\\Vert$, with $L_v\\leq 1/4$ by construction.",
        fontsize=8.0, color=C_ACC)
ax.text(4.60, 2.26, "priced tracking error closes the loop", fontsize=6.9, color=C_Q, ha="center", va="bottom")

fig.tight_layout(pad=0.15)
for ext, dpi in (("pdf", None), ("png", 400)):
    p = os.path.join(OUT, "fig_pipeline_phy." + ext)
    fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
    print("saved", p)
plt.close(fig)

