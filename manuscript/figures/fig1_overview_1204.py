#!/usr/bin/env python3
"""Figure 1 for report_1204.tex: True-vector publication overview combining isolated
BioRender-style botanical & anatomical spot illustrations with hand-coded vector graphics:
  (a) Study background: KTKP prescriptions (18,138 formulas; 10,772 dosed), bidirectional
      tasks, and dual disease granularity (953 atomic codes -> 100 WIPO IPC A61P classes)
  (b) Five aligned herb-by-feature representations (I, K, H, R, C) & cosine matching geometry
  (c) Leakage-blocked lineage holdout, FIT/ES/CAL nested cross-fitting, & IPW binary LightGBM
  (d) Primary Label-AUC evaluation, Q1/Q2 ladder, 32-subset Shapley lattice, & diagnostics

Writes manuscript/figures/fig1_overview_1204.{pdf,png} (183 mm wide, pdf.fonttype=42).
"""
import re
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc, FancyArrowPatch, Polygon, Circle
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parent
ASSETS = OUT / 'assets'
NUM_TEX = OUT.parent / 'numbers_1204.tex'
MM = 1 / 25.4

OI = dict(
    I='#009E73',
    K='#E69F00',
    H='#56B4E9',
    R='#CC79A7',
    C='#0072B2',
    ALL='#1B4965',
    NEG='#D55E00',
    DARK='#1F2937',
    MUTED='#64748B',
    RULE='#E2E8F0',
)

STYLE = {
    'font.family': 'Liberation Sans',
    'font.size': 6.1,
    'axes.titlesize': 6.8,
    'xtick.labelsize': 5.4,
    'ytick.labelsize': 5.4,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5,
    'ytick.major.width': 0.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'savefig.dpi': 300,
}


def load_rv():
    txt = NUM_TEX.read_text(encoding='utf-8')
    return dict(re.findall(r'\\csname RV@([^\\]+)\\endcsname\{([^}]*)\}', txt))


def single_cmap(hex_col, bg='#F8FAFC'):
    return LinearSegmentedColormap.from_list('c', [bg, hex_col])


def draw_benzene_motif(ax, cx, cy, r=0.08, color='#0072B2'):
    """Minimalist crisp vector fused-ring natural-product motif (zero raster)."""
    # Left hexagon + right fused hexagon
    for dx in (-r * 0.866, r * 0.866):
        angles = np.deg2rad(np.arange(30, 390, 60))
        xs = cx + dx + r * np.cos(angles)
        ys = cy + r * np.sin(angles)
        ax.add_patch(Polygon(np.column_stack([xs, ys]), closed=True,
                             fill=False, edgecolor=color, linewidth=0.75, zorder=4))
    # Inner aromatic circle on left ring
    ax.add_patch(Circle((cx - r * 0.866, cy), r * 0.48, fill=False,
                        edgecolor=color, linewidth=0.55, zorder=4))
    # Two small substituent bonds
    ax.plot([cx + r * 1.732, cx + r * 2.25], [cy + r * 0.5, cy + r * 0.85], color=color, lw=0.7)
    ax.plot([cx - r * 1.732, cx - r * 2.25], [cy - r * 0.5, cy - r * 0.85], color=color, lw=0.7)


def draw_decision_tree(ax, x0, y0, w, h, color='#1B4965'):
    """Minimalist crisp vector decision-tree ensemble glyph."""
    nodes = [
        (0.50, 0.86),
        (0.26, 0.52), (0.74, 0.52),
        (0.12, 0.16), (0.38, 0.16), (0.62, 0.16), (0.88, 0.16),
    ]
    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    pts = [(x0 + nx * w, y0 + ny * h) for nx, ny in nodes]
    for u, v in edges:
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color='#64748B', lw=0.75, zorder=2)
    leaf_cols = [OI['ALL'], OI['H'], OI['K'], OI['I'], OI['ALL'], OI['K'], OI['I']]
    for i, (px, py) in enumerate(pts):
        ax.scatter([px], [py], s=18 if i < 3 else 13, fc=leaf_cols[i], ec='white', lw=0.45, zorder=4)


def main():
    rv = load_rv()
    rng = np.random.default_rng(7)

    im_herbs = np.asarray(Image.open(ASSETS / 'spot_herbs_book.png'))
    im_organs = np.asarray(Image.open(ASSETS / 'spot_organs.png'))

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(183 * MM, 124 * MM), facecolor='white')

        # Crisp editorial hairline dividers (pure white canvas, ZERO boxes!)
        ax_div = fig.add_axes([0, 0, 1, 1], zorder=0)
        ax_div.set_xlim(0, 1)
        ax_div.set_ylim(0, 1)
        ax_div.axis('off')
        ax_div.plot([0.012, 0.988], [0.515, 0.515], color=OI['RULE'], lw=0.75)
        ax_div.plot([0.495, 0.495], [0.535, 0.975], color=OI['RULE'], lw=0.65)
        ax_div.plot([0.585, 0.585], [0.025, 0.495], color=OI['RULE'], lw=0.65)

        # ==================================================================
        # PANEL a (Top-left): Background — KTKP Prescriptions -> Dual Granularity
        # ==================================================================
        fig.text(0.012, 0.968, 'a', fontsize=8.8, fontweight='bold', color=OI['DARK'])
        fig.text(0.029, 0.968, 'Background: KTKP prescriptions & bidirectional tasks',
                 fontsize=6.9, fontweight='bold', color=OI['DARK'])

        # BioRender botanical + scale + classical book illustration
        ax_hb = fig.add_axes([0.018, 0.742, 0.162, 0.198])
        ax_hb.imshow(im_herbs)
        ax_hb.axis('off')

        # Clean corpus stats right under botanical illustration
        fig.text(0.099, 0.726, 'KTKP prescriptions', ha='center', va='top',
                 fontsize=5.8, fontweight='bold', color=OI['DARK'])
        fig.text(0.099, 0.703, f"{rv['N.analysis']} formulas · {rv['N.dosed']} dosed",
                 ha='center', va='top', fontsize=5.0, color=OI['MUTED'])

        # Miniature worked-example dose bars right below corpus stats (Cheongwi-san, 1884)
        ax_dose = fig.add_axes([0.068, 0.568, 0.105, 0.105])
        herbs = ['Cimicifuga', 'Paeonia', 'Angelica', 'Rehmannia', 'Coptis']
        doses = [7.5, 5.625, 3.75, 3.75, 3.75]
        shares = [d / sum(doses) for d in doses]
        ys_d = np.arange(5)[::-1]
        ax_dose.barh(ys_d, doses, height=0.60, color='#64748B', edgecolor='none')
        ax_dose.set_yticks(ys_d, [f'$\\it{{{h}}}$' for h in herbs], fontsize=4.6)
        ax_dose.set_xlim(0, 8.8)
        ax_dose.set_xticks([0, 4, 8])
        ax_dose.tick_params(axis='x', labelsize=4.5, pad=1)
        ax_dose.tick_params(axis='y', length=0, pad=2)
        ax_dose.spines['left'].set_visible(False)
        ax_dose.set_xlabel('Gram dose (Cheongwi-san)', fontsize=4.55, labelpad=1.5, color=OI['MUTED'])

        # Center-left flow canvas: Bidirectional arrows + 953 disease-code scatter -> BioRender organs (100 IPC)
        ax_flow = fig.add_axes([0.185, 0.540, 0.300, 0.405])
        ax_flow.set_xlim(0, 1)
        ax_flow.set_ylim(0, 1)
        ax_flow.axis('off')

        # Bidirectional task arrows
        ax_flow.annotate('', xy=(0.24, 0.67), xytext=(0.01, 0.67),
                         arrowprops=dict(arrowstyle='-|>', mutation_scale=8.5, color=OI['ALL'], lw=1.15))
        ax_flow.text(0.125, 0.71, 'Task 1', ha='center', va='bottom', fontsize=5.5, fontweight='bold', color=OI['ALL'])
        ax_flow.annotate('', xy=(0.01, 0.51), xytext=(0.24, 0.51),
                         arrowprops=dict(arrowstyle='-|>', mutation_scale=8.5, color=OI['NEG'], lw=1.15))
        ax_flow.text(0.125, 0.47, 'Task 2\n(+dose)', ha='center', va='top', fontsize=5.1, fontweight='bold', color=OI['NEG'])

        # Dense cluster of fine disease-code nodes (representing 953 atomic codes)
        ang = rng.uniform(0, 2 * np.pi, 68)
        rad = np.sqrt(rng.uniform(0, 1, 68)) * 0.145
        cx_d, cy_d = 0.41, 0.59
        ax_flow.scatter(cx_d + rad * np.cos(ang) * 0.85, cy_d + rad * np.sin(ang) * 1.15,
                        s=rng.uniform(3.5, 11, 68), fc=OI['C'], alpha=0.62, ec='none', zorder=3)
        # Highlight 3 representative nodes connecting to organs
        hi_pts = [(0.47, 0.71), (0.49, 0.59), (0.46, 0.46)]
        for hx, hy in hi_pts:
            ax_flow.scatter([hx], [hy], s=14, fc=OI['ALL'], ec='white', lw=0.4, zorder=4)
        ax_flow.text(cx_d, 0.36, f"Task 1a\n{rv['N.t1.cand.cv.med']} disease codes",
                     ha='center', va='top', fontsize=5.2, fontweight='bold', color=OI['DARK'], linespacing=1.18)
        ax_flow.text(cx_d, 0.21, '(synonym-fragmented,\n50.4% vocab coverage)',
                     ha='center', va='top', fontsize=4.6, color=OI['MUTED'], linespacing=1.15)

        # Converging arrow from disease codes -> BioRender organs (100 IPC A61P classes)
        ax_flow.annotate('', xy=(0.64, 0.59), xytext=(0.54, 0.59),
                         arrowprops=dict(arrowstyle='-|>', mutation_scale=8.0, color=OI['I'], lw=1.05))
        ax_flow.text(0.59, 0.63, 'IPC\nmap', ha='center', va='bottom', fontsize=4.7, color=OI['I'], fontweight='bold')

        # BioRender human organs illustration (therapeutic classes)
        ax_org = fig.add_axes([0.376, 0.705, 0.102, 0.175])
        ax_org.imshow(im_organs)
        ax_org.axis('off')

        ax_flow.text(0.82, 0.36, f"Task 1b\n{rv['N.ipc.cand.cv.med']} IPC A61P",
                     ha='center', va='top', fontsize=5.2, fontweight='bold', color=OI['I'], linespacing=1.18)
        ax_flow.text(0.82, 0.21, '(therapeutic classes,\n99.7% vocab coverage)',
                     ha='center', va='top', fontsize=4.6, color=OI['MUTED'], linespacing=1.15)

        ax_flow.text(0.49, 0.03, f"Task 2: indications → {rv['N.t2.cand.cv.med']} candidate herbs + conditional dose",
                     ha='center', va='bottom', fontsize=4.75, color=OI['MUTED'], style='italic')

        # ==================================================================
        # PANEL b (Top-right): Five Information Layers & Cosine Matching Geometry
        # ==================================================================
        fig.text(0.510, 0.968, 'b', fontsize=8.8, fontweight='bold', color=OI['DARK'])
        fig.text(0.527, 0.968, 'Five herb-level information layers & candidate cosine matching',
                 fontsize=6.9, fontweight='bold', color=OI['DARK'])

        hm_specs = [
            ('I', 'Listed\nindications', OI['I'], 0.535, 0.046, np.array([
                [1, 0, 1, 0, 0, 1],
                [0, 1, 0, 1, 0, 0],
                [0, 0, 1, 0, 1, 0],
                [0, 1, 0, 0, 1, 0],
                [1, 1, 0, 1, 0, 1],
            ], dtype=float)),
            ('K', 'Dose\nw(F)', OI['K'], 0.589, 0.015, np.array(shares)[:, None]),
            ('H', 'Properties\nH1–H4', OI['H'], 0.612, 0.068, rng.choice([0.0, 0.35, 0.8, 1.0], size=(5, 9), p=[0.45, 0.2, 0.2, 0.15])),
            ('R', 'Co-use\nP(h′|h)', OI['R'], 0.688, 0.048, np.array([
                [1.0, 0.6, 0.4, 0.3, 0.7],
                [0.6, 1.0, 0.5, 0.6, 0.4],
                [0.4, 0.5, 1.0, 0.8, 0.3],
                [0.3, 0.6, 0.8, 1.0, 0.5],
                [0.7, 0.4, 0.3, 0.5, 1.0],
            ])),
            ('C', 'Morgan FP\n2,048 bits', OI['C'], 0.744, 0.068, rng.choice([0.0, 1.0], size=(5, 22), p=[0.74, 0.26])),
        ]

        hm_y, hm_h = 0.655, 0.195
        ax_hl = fig.add_axes([0.502, hm_y, 0.030, hm_h])
        ax_hl.set_xlim(0, 1)
        ax_hl.set_ylim(-0.5, 4.5)
        ax_hl.axis('off')
        for idx_h in range(5):
            ax_hl.text(0.92, 4 - idx_h, f'$h_{idx_h+1}$', ha='right', va='center', fontsize=5.2, color=OI['MUTED'])
        ax_hl.text(0.55, 4.75, 'Herbs', ha='center', va='bottom', fontsize=4.9, color=OI['MUTED'])

        for code, lbl, col, x0, w0, mat in hm_specs:
            axm = fig.add_axes([x0, hm_y, w0, hm_h])
            axm.imshow(mat, aspect='auto', cmap=single_cmap(col), vmin=0, vmax=1, interpolation='nearest')
            axm.set_xticks([])
            axm.set_yticks([])
            for sp in axm.spines.values():
                sp.set_visible(True)
                sp.set_color(col)
                sp.set_linewidth(0.7)
            axm.text(0.5, 1.24, code, transform=axm.transAxes, ha='center', va='center',
                     fontsize=6.1, fontweight='bold', color='white',
                     bbox=dict(boxstyle='round,pad=0.22', fc=col, ec='none'))
            axm.text(0.5, -0.09, lbl, transform=axm.transAxes, ha='center', va='top',
                     fontsize=4.75, color=OI['DARK'], linespacing=1.12)

        # Tiny vector chemical structure motif next to pill C
        ax_chem = fig.add_axes([0.785, 0.875, 0.045, 0.045])
        ax_chem.set_xlim(-0.32, 0.32)
        ax_chem.set_ylim(-0.22, 0.22)
        ax_chem.axis('off')
        draw_benzene_motif(ax_chem, 0.0, 0.0, r=0.10, color=OI['C'])

        # Bracket under H, R, C (label-free)
        ax_br = fig.add_axes([0.612, 0.548, 0.200, 0.048])
        ax_br.set_xlim(0, 1)
        ax_br.set_ylim(0, 1)
        ax_br.axis('off')
        ax_br.plot([0.01, 0.01, 0.99, 0.99], [0.85, 0.55, 0.55, 0.85], color=OI['MUTED'], lw=0.65)
        ax_br.text(0.5, 0.38, 'Strictly label-free blocks (H, R, C)', ha='center', va='top', fontsize=5.0, color=OI['MUTED'])

        # Arrow -> Cosine vector glyph
        fig.patches.append(FancyArrowPatch(
            (0.818, 0.752), (0.842, 0.752),
            transform=fig.transFigure, arrowstyle='-|>', mutation_scale=7.8,
            color='#64748B', lw=0.85,
        ))

        ax_cos = fig.add_axes([0.842, 0.610, 0.145, 0.275])
        ax_cos.set_xlim(-0.08, 1.15)
        ax_cos.set_ylim(-0.18, 1.15)
        ax_cos.axis('off')
        ax_cos.annotate('', xy=(1.05, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', mutation_scale=6.5, color='#CBD5E1', lw=0.7))
        ax_cos.annotate('', xy=(0, 1.05), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', mutation_scale=6.5, color='#CBD5E1', lw=0.7))
        v1, v2 = (0.46, 0.88), (0.90, 0.40)
        ax_cos.annotate('', xy=v1, xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', mutation_scale=8.5, color=OI['ALL'], lw=1.35))
        ax_cos.text(v1[0] + 0.05, v1[1] + 0.02, '$p_b(F)$', fontsize=5.8, fontweight='bold', color=OI['ALL'], va='bottom')
        ax_cos.annotate('', xy=v2, xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', mutation_scale=8.5, color=OI['I'], lw=1.35))
        ax_cos.text(v2[0] + 0.07, v2[1] - 0.12, '$\\mu_b(e)$', fontsize=5.8, fontweight='bold', color=OI['I'], va='top', ha='right')
        ax_cos.add_patch(Arc((0, 0), 0.60, 0.60, angle=0,
                             theta1=np.degrees(np.arctan2(v2[1], v2[0])),
                             theta2=np.degrees(np.arctan2(v1[1], v1[0])), color=OI['NEG'], lw=1.05))
        ax_cos.text(0.36, 0.36, '$\\theta$', fontsize=6.4, fontweight='bold', color=OI['NEG'], ha='center', va='center')
        ax_cos.text(0.52, -0.06, '$\\mathrm{match}_b(F,e)=\\cos\\theta$\n(+ coverage $c_b(F)$)',
                    ha='center', va='top', fontsize=4.95, color=OI['DARK'], linespacing=1.2)

        # ==================================================================
        # PANEL c (Bottom-left): Lineage Holdout, Cross-Fitting & IPW Binary LightGBM
        # ==================================================================
        fig.text(0.012, 0.482, 'c', fontsize=8.8, fontweight='bold', color=OI['DARK'])
        fig.text(0.029, 0.482, f"Leakage-blocked modeling pipeline ({rv['N.lineages']} lineages)",
                 fontsize=6.9, fontweight='bold', color=OI['DARK'])

        # Left sub-column of c: Connected-component lineage graph + proportional split bars
        ax_g = fig.add_axes([0.020, 0.295, 0.270, 0.165])
        ax_g.set_xlim(0, 1)
        ax_g.set_ylim(0, 1)
        ax_g.axis('off')
        clusters = [
            ([(0.10, 0.68), (0.21, 0.80), (0.20, 0.48), (0.07, 0.44), (0.28, 0.60)], OI['ALL'],
             [(0, 1), (0, 2), (1, 2), (0, 3), (1, 4), (2, 4)]),
            ([(0.44, 0.72), (0.56, 0.76), (0.50, 0.48), (0.62, 0.56)], OI['I'],
             [(0, 1), (1, 2), (0, 2), (1, 3), (2, 3)]),
            ([(0.78, 0.66), (0.90, 0.74), (0.85, 0.44)], OI['NEG'],
             [(0, 1), (0, 2), (1, 2)]),
        ]
        ax_g.plot([0.70, 0.70], [0.22, 0.90], color='#B91C1C', lw=0.85, ls='--')
        ax_g.text(0.35, 0.93, 'Train lineages (80%)', ha='center', fontsize=5.1, color=OI['ALL'], fontweight='bold')
        ax_g.text(0.84, 0.93, 'Test (20%)', ha='center', fontsize=5.1, color=OI['NEG'], fontweight='bold')
        for pts, col, edges in clusters:
            for u, v in edges:
                ax_g.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=col, lw=0.85, alpha=0.65, zorder=1)
            xs_p, ys_p = zip(*pts)
            ax_g.scatter(xs_p, ys_p, s=15, fc=col, ec='white', lw=0.4, zorder=3)
        ax_g.text(0.50, 0.08, 'Variant edges: same base name, gagam affix, or Jaccard ≥ 0.8',
                  ha='center', fontsize=4.6, color=OI['MUTED'])

        # Proportional split strips (Train/Test -> 5-fold CV -> FIT/ES/CAL)
        ax_sp = fig.add_axes([0.022, 0.040, 0.275, 0.235])
        ax_sp.set_xlim(0, 1)
        ax_sp.set_ylim(0, 1)
        ax_sp.axis('off')

        tr_frac = 14801 / 18138
        ax_sp.add_patch(Rectangle((0.0, 0.75), tr_frac - 0.008, 0.15, fc='#CBD5E1', ec='none'))
        ax_sp.add_patch(Rectangle((tr_frac, 0.75), 1.0 - tr_frac, 0.15, fc='#334155', ec='none'))
        ax_sp.text(0.0, 0.93, f"Train: {rv['N.train']}", ha='left', va='bottom', fontsize=5.0, color=OI['DARK'])
        ax_sp.text(1.0, 0.93, f"Test: {rv['N.test']}", ha='right', va='bottom', fontsize=5.0, fontweight='bold', color='#334155')

        fw = (tr_frac - 0.008 - 4 * 0.010) / 5
        for f_i in range(5):
            fx = f_i * (fw + 0.010)
            ax_sp.add_patch(Rectangle((fx, 0.45), fw, 0.14, fc='#475569' if f_i == 4 else '#CBD5E1', ec='none'))
        ax_sp.text(0.0, 0.62, '5-fold lineage CV (×3 seeds)', ha='left', va='bottom', fontsize=4.8, color=OI['MUTED'])
        ax_sp.text(4 * (fw + 0.010) + fw / 2, 0.62, 'Val', ha='center', va='bottom', fontsize=4.6, color='#475569')

        iw = (4 * fw + 3 * 0.010 - 4 * 0.008) / 5
        for idx_i, (ilbl, icol) in enumerate([('FIT $g_1$', OI['ALL']), ('FIT $g_2$', OI['ALL']),
                                              ('FIT $g_3$', OI['ALL']), ('ES', OI['K']), ('CAL', OI['I'])]):
            ix = idx_i * (iw + 0.008)
            ax_sp.add_patch(Rectangle((ix, 0.14), iw, 0.16, fc=icol, alpha=0.90, ec='none'))
            ax_sp.text(ix + iw / 2, 0.22, ilbl, ha='center', va='center', fontsize=4.5, fontweight='bold', color='white')
        ax_sp.text(0.0, 0.01, 'Split-first cross-fit on FIT \\ {$g$} (zero leakage)',
                   ha='left', va='bottom', fontsize=4.7, color=OI['MUTED'])

        # Arrow from split bars -> IPW matrix (clear of Formulas label)
        fig.patches.append(FancyArrowPatch(
            (0.300, 0.230), (0.319, 0.230),
            transform=fig.transFigure, arrowstyle='-|>', mutation_scale=7.8,
            color=OI['ALL'], lw=0.95,
        ))

        # Middle-right sub-column of c: IPW sparse candidate matrix + LightGBM tree + Platt sigmoid
        ax_ipw = fig.add_axes([0.338, 0.165, 0.108, 0.265])
        n_f, n_c = 11, 10
        mat = np.zeros((n_f, n_c))
        for r_i in range(n_f):
            pos_cols = rng.choice(n_c, size=rng.integers(1, 3), replace=False)
            rem = [c for c in range(n_c) if c not in pos_cols]
            neg_cols = rng.choice(rem, size=3, replace=False)
            mat[r_i, neg_cols] = 1
            mat[r_i, pos_cols] = 2
        mat[:, 6] = 0
        mat[[1, 5, 8], 6] = 2
        mat[[0, 3, 7, 10], 6] = 1
        cmap_ipw = LinearSegmentedColormap.from_list('ipw', ['#F1F5F9', '#FDBA74', OI['I']], N=3)
        ax_ipw.imshow(mat, aspect='auto', cmap=cmap_ipw, vmin=0, vmax=2, interpolation='nearest')
        for r_i in range(n_f):
            ax_ipw.axhline(r_i - 0.5, color='white', lw=0.55)
        for c_i in range(n_c):
            ax_ipw.axvline(c_i - 0.5, color='white', lw=0.55)
        ax_ipw.add_patch(Rectangle((5.5, -0.5), 1.0, n_f, fill=False, ec=OI['ALL'], lw=1.2, zorder=5))
        ax_ipw.set_xticks([6], ['cand $j$'], fontsize=4.8)
        ax_ipw.set_yticks([])
        ax_ipw.set_ylabel('Formulas', fontsize=5.0, labelpad=2)
        ax_ipw.set_title('IPW sampling matrix', fontsize=5.3, color=OI['DARK'], pad=3)
        for sp in ax_ipw.spines.values():
            sp.set_visible(True)
            sp.set_color('#CBD5E1')
            sp.set_linewidth(0.5)

        # Compact 2-line IPW weight legend under matrix
        fig.text(0.388, 0.095, 'Pos: $w_+=1$  ·  100 negs: $w_-$\nES: full-cand binary log-loss',
                 ha='center', va='top', fontsize=4.6, color=OI['MUTED'], linespacing=1.25)

        # Arrow -> Boosted Tree + Platt sigmoid
        fig.patches.append(FancyArrowPatch(
            (0.449, 0.300), (0.470, 0.300),
            transform=fig.transFigure, arrowstyle='-|>', mutation_scale=8.0,
            color=OI['ALL'], lw=0.95,
        ))

        ax_mod = fig.add_axes([0.472, 0.055, 0.105, 0.390])
        ax_mod.set_xlim(0, 1)
        ax_mod.set_ylim(0, 1)
        ax_mod.axis('off')
        draw_decision_tree(ax_mod, 0.08, 0.62, 0.84, 0.30, color=OI['ALL'])
        ax_mod.text(0.50, 0.58, 'IPW Binary\nLightGBM', ha='center', va='top',
                    fontsize=5.2, fontweight='bold', color=OI['ALL'], linespacing=1.12)

        # Tiny Platt calibration sigmoid below tree
        xs_s = np.linspace(-5, 5, 80)
        ys_s = 1 / (1 + np.exp(-xs_s))
        ax_mod.plot(0.18 + 0.64 * (xs_s + 5) / 10, 0.24 + 0.17 * ys_s, color=OI['I'], lw=1.15)
        ax_mod.plot([0.18, 0.82], [0.24, 0.24], color='#CBD5E1', lw=0.55)
        ax_mod.plot([0.18, 0.18], [0.24, 0.42], color='#CBD5E1', lw=0.55)
        ax_mod.text(0.50, 0.20, 'Platt calibration\n(on CAL)', ha='center', va='top',
                    fontsize=4.7, color=OI['MUTED'], linespacing=1.15)
        ax_mod.text(0.50, 0.01, 'T1a · T1b · T2', ha='center', va='bottom',
                    fontsize=4.9, fontweight='bold', color=OI['DARK'])

        # ==================================================================
        # PANEL d (Bottom-right): Label-AUC, Ladder, 32-Subset Shapley, & Controls
        # ==================================================================
        fig.text(0.600, 0.482, 'd', fontsize=8.8, fontweight='bold', color=OI['DARK'])
        fig.text(0.617, 0.482, 'Evaluation, controls, & multi-label decomposition',
                 fontsize=6.9, fontweight='bold', color=OI['DARK'])

        # d1 (Top-left of d): Column-wise Label-AUC ROC curve
        ax_roc = fig.add_axes([0.625, 0.295, 0.130, 0.145])
        fpr = np.linspace(0, 1, 100)
        tpr = np.clip(fpr ** 0.36, 0, 1)
        ax_roc.plot([0, 1], [0, 1], color='#94A3B8', lw=0.75, ls='--')
        ax_roc.fill_between(fpr, fpr, tpr, color=OI['ALL'], alpha=0.14)
        ax_roc.plot(fpr, tpr, color=OI['ALL'], lw=1.2)
        ax_roc.text(0.52, 0.22, 'B1 = 0.50', fontsize=4.6, color=OI['MUTED'], rotation=28)
        ax_roc.text(0.06, 0.84, 'Label-AUC', fontsize=4.9, fontweight='bold', color=OI['ALL'])
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1.03)
        ax_roc.set_xticks([0, 1])
        ax_roc.set_yticks([0, 1])
        ax_roc.set_xlabel('FPR (cand $j$)', fontsize=4.7, labelpad=1)
        ax_roc.set_ylabel('TPR', fontsize=4.7, labelpad=1)
        ax_roc.set_title('Primary metric (+ Dev. $R^2$)', fontsize=5.2, color=OI['DARK'], pad=3)

        # d2 (Top-right of d): Progressive Q1/Q2 hypothesis ladder (exact Okabe-Ito palette)
        ax_lad = fig.add_axes([0.790, 0.295, 0.192, 0.145])
        l_x = [0, 1, 2, 3, 4, 5]
        l_y = [0.50, 0.55, 0.66, 0.685, 0.695, 0.658]
        l_c = ['#6B7280', OI['I'], OI['K'], OI['H'], OI['R'], OI['C']]
        l_lbl = ['B1', 'B2', 'B3', '+H', '+R', '+C']
        ax_lad.axhline(0.66, color='#CBD5E1', lw=0.65, ls=':', zorder=0)
        ax_lad.plot(l_x[:3], l_y[:3], color='#94A3B8', lw=0.8, zorder=1)
        for xi, yi, ci in zip(l_x, l_y, l_c):
            ax_lad.scatter([xi], [yi], s=22, fc=ci, ec='white', lw=0.4, zorder=3)
        ax_lad.set_xticks(l_x, l_lbl, fontsize=4.7)
        ax_lad.set_yticks([])
        ax_lad.set_xlim(-0.5, 5.5)
        ax_lad.set_ylim(0.46, 0.74)
        ax_lad.spines['left'].set_visible(False)
        ax_lad.set_title('Q1 / Q2 hypothesis ladder', fontsize=5.2, color=OI['DARK'], pad=3)
        ax_lad.text(3.5, 0.715, 'H, R > B3', ha='center', fontsize=4.6, fontweight='bold', color=OI['I'])
        ax_lad.text(5.0, 0.620, 'C ≤ B3', ha='center', fontsize=4.5, color=OI['MUTED'])

        # d3 (Bottom-left of d): 2^5 = 32-subset Hasse lattice (Shapley order analysis)
        ax_lat = fig.add_axes([0.605, 0.045, 0.170, 0.185])
        ax_lat.set_xlim(0, 1)
        ax_lat.set_ylim(0, 1)
        ax_lat.axis('off')
        # 6 levels of the 5-cube: sizes 1, 5, 10, 10, 5, 1
        level_counts = [1, 5, 10, 10, 5, 1]
        level_ys = np.linspace(0.24, 0.86, 6)
        level_pts = []
        for k, cnt in enumerate(level_counts):
            xs_k = [0.5] if cnt == 1 else np.linspace(0.08, 0.92, cnt)
            level_pts.append([(x, level_ys[k]) for x in xs_k])
        # Subtle representative lattice edges between adjacent levels
        for k in range(5):
            for i_u, (ux, uy) in enumerate(level_pts[k]):
                # Connect to 2-3 nearest neighbors in next level for crisp Hasse look
                dists = sorted([(abs(ux - vx), i_v) for i_v, (vx, _) in enumerate(level_pts[k + 1])])
                for _, i_v in dists[:min(3, len(dists))]:
                    vx, vy = level_pts[k + 1][i_v]
                    ax_lat.plot([ux, vx], [uy, vy], color='#CBD5E1', lw=0.45, zorder=1)
        lvl_cols = ['#94A3B8', OI['I'], OI['K'], OI['H'], OI['R'], OI['ALL']]
        for k, pts in enumerate(level_pts):
            xs_k, ys_k = zip(*pts)
            ax_lat.scatter(xs_k, ys_k, s=9 if k in (2, 3) else 13, fc=lvl_cols[k], ec='white', lw=0.3, zorder=3)
        ax_lat.text(0.50, 0.94, '$2^5=32$-subset Shapley', ha='center', va='bottom',
                    fontsize=5.2, color=OI['DARK'])
        ax_lat.text(0.50, 0.04, 'All insertion orders (pos. 1–5)', ha='center', va='bottom',
                    fontsize=4.6, color=OI['MUTED'])

        # d4 (Bottom-right of d): 99x Herb-vector shuffle + Diagnostics (TreeSHAP / log-loss / cases)
        ax_ctrl = fig.add_axes([0.790, 0.045, 0.195, 0.185])
        ax_ctrl.set_xlim(0, 1)
        ax_ctrl.set_ylim(0, 1)
        ax_ctrl.axis('off')
        ax_ctrl.text(0.50, 0.94, '99× permutations & diagnostics', ha='center', va='bottom',
                     fontsize=5.2, color=OI['DARK'])

        # Left tiny graphic inside d4: Herb-row shuffle arrows
        ys_sh = [0.74, 0.58, 0.42, 0.26]
        cols_sh = [OI['H'], OI['R'], OI['C'], OI['I']]
        for i_s, (yy, cc) in enumerate(zip(ys_sh, cols_sh)):
            ax_ctrl.add_patch(Rectangle((0.02, yy - 0.045), 0.14, 0.09, fc=cc, alpha=0.85, ec='none'))
            ax_ctrl.add_patch(Rectangle((0.30, yy - 0.045), 0.14, 0.09, fc=cols_sh[(i_s + 2) % 4], alpha=0.85, ec='none'))
        # Crossing shuffle arrows
        for i_s, j_s in [(0, 2), (1, 3), (2, 0), (3, 1)]:
            ax_ctrl.annotate('', xy=(0.295, ys_sh[j_s]), xytext=(0.165, ys_sh[i_s]),
                             arrowprops=dict(arrowstyle='->', mutation_scale=5.5, color='#64748B', lw=0.6))
        ax_ctrl.text(0.23, 0.04, 'Herb shuffle', ha='center', va='bottom', fontsize=4.5, color=OI['MUTED'])

        # Right tiny graphic inside d4: TreeSHAP / Base-Within horizontal attribution bars
        bar_ys = [0.72, 0.56, 0.40, 0.24]
        bar_ws = [0.38, 0.30, 0.22, 0.11]
        bar_cs = [OI['K'], OI['H'], OI['R'], OI['C']]
        bar_ls = ['K', 'H', 'R', 'C']
        for by, bw, bc, bl in zip(bar_ys, bar_ws, bar_cs, bar_ls):
            ax_ctrl.add_patch(Rectangle((0.57, by - 0.045), bw, 0.09, fc=bc, alpha=0.88, ec='none'))
            ax_ctrl.text(0.55, by, bl, ha='right', va='center', fontsize=4.5, fontweight='bold', color=OI['DARK'])
        ax_ctrl.plot([0.57, 0.57], [0.18, 0.80], color='#64748B', lw=0.6)
        ax_ctrl.text(0.76, 0.04, 'SHAP · LL parts · Cases', ha='center', va='bottom', fontsize=4.5, color=OI['MUTED'])

        fig.savefig(OUT / 'fig1_overview_1204.pdf')
        fig.savefig(OUT / 'fig1_overview_1204.png')
        plt.close(fig)
        print('Wrote true-vector', OUT / 'fig1_overview_1204.pdf')


if __name__ == '__main__':
    main()
