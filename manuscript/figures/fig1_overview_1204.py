#!/usr/bin/env python3
"""Figure 1 for report_1204.tex: Publication-grade true-vector overview combining
isolated BioRender-style botanical & anatomical illustrations with large, readable
vector typography (6.8-9.5 pt at 183 mm width).

Writes manuscript/figures/fig1_overview_1204.{pdf,png}.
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
    H='#2B90D9',
    R='#C25993',
    C='#1E4E8C',
    ALL='#1B4965',
    NEG='#D55E00',
    DARK='#111827',
    MUTED='#4B5563',
    RULE='#CBD5E1',
)

STYLE = {
    'font.family': 'Liberation Sans',
    'font.size': 7.0,
    'axes.titlesize': 7.8,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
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


def draw_benzene_motif(ax, cx, cy, r=0.10, color='#1E4E8C'):
    for dx in (-r * 0.866, r * 0.866):
        angles = np.deg2rad(np.arange(30, 390, 60))
        xs = cx + dx + r * np.cos(angles)
        ys = cy + r * np.sin(angles)
        ax.add_patch(Polygon(np.column_stack([xs, ys]), closed=True,
                             fill=False, edgecolor=color, linewidth=0.85, zorder=4))
    ax.add_patch(Circle((cx - r * 0.866, cy), r * 0.48, fill=False,
                        edgecolor=color, linewidth=0.65, zorder=4))
    ax.plot([cx + r * 1.732, cx + r * 2.25], [cy + r * 0.5, cy + r * 0.85], color=color, lw=0.8)
    ax.plot([cx - r * 1.732, cx - r * 2.25], [cy - r * 0.5, cy - r * 0.85], color=color, lw=0.8)


def draw_decision_tree(ax, x0, y0, w, h):
    nodes = [
        (0.50, 0.88),
        (0.25, 0.52), (0.75, 0.52),
        (0.11, 0.16), (0.39, 0.16), (0.61, 0.16), (0.89, 0.16),
    ]
    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    pts = [(x0 + nx * w, y0 + ny * h) for nx, ny in nodes]
    for u, v in edges:
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color='#64748B', lw=0.85, zorder=2)
    leaf_cols = [OI['ALL'], OI['H'], OI['K'], OI['I'], OI['ALL'], OI['K'], OI['I']]
    for i, (px, py) in enumerate(pts):
        ax.scatter([px], [py], s=26 if i < 3 else 18, fc=leaf_cols[i], ec='white', lw=0.5, zorder=4)


def main():
    rv = load_rv()
    rng = np.random.default_rng(7)

    im_herbs = np.asarray(Image.open(ASSETS / 'spot_herbs_book.png'))
    im_organs = np.asarray(Image.open(ASSETS / 'spot_organs.png'))

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(183 * MM, 130 * MM), facecolor='white')

        # Subtle editorial hairline dividers (pure white canvas, zero boxed cards)
        ax_div = fig.add_axes([0, 0, 1, 1], zorder=0)
        ax_div.set_xlim(0, 1)
        ax_div.set_ylim(0, 1)
        ax_div.axis('off')
        ax_div.plot([0.010, 0.990], [0.515, 0.515], color=OI['RULE'], lw=0.8)
        ax_div.plot([0.492, 0.492], [0.535, 0.980], color=OI['RULE'], lw=0.7)
        ax_div.plot([0.578, 0.578], [0.020, 0.495], color=OI['RULE'], lw=0.7)

        # ==================================================================
        # PANEL a (Top-left): Background — KTKP Prescriptions & Dual Granularity
        # ==================================================================
        fig.text(0.010, 0.968, 'a', fontsize=10.0, fontweight='bold', color=OI['DARK'])
        fig.text(0.030, 0.968, 'KTKP prescriptions & bidirectional tasks',
                 fontsize=8.0, fontweight='bold', color=OI['DARK'])

        # BioRender botanical + scale + classical book illustration
        ax_hb = fig.add_axes([0.012, 0.720, 0.175, 0.215])
        ax_hb.imshow(im_herbs)
        ax_hb.axis('off')

        fig.text(0.099, 0.708, 'KTKP Corpus', ha='center', va='top',
                 fontsize=7.0, fontweight='bold', color=OI['DARK'])
        fig.text(0.099, 0.678, f"{rv['N.analysis']} formulas\n{rv['N.dosed']} dosed",
                 ha='center', va='top', fontsize=6.4, color=OI['MUTED'], linespacing=1.22)

        # Worked-example dose bars (Cheongwi-san) — crisp 6pt ticks
        ax_dose = fig.add_axes([0.072, 0.572, 0.095, 0.072])
        doses = [7.5, 5.625, 3.75, 3.75, 3.75]
        shares = [d / sum(doses) for d in doses]
        ys_d = np.arange(5)[::-1]
        ax_dose.barh(ys_d, doses, height=0.62, color='#64748B', edgecolor='none')
        ax_dose.set_yticks([])
        ax_dose.set_xlim(0, 8.8)
        ax_dose.set_xticks([0, 4, 8])
        ax_dose.tick_params(axis='x', labelsize=5.8, pad=1)
        ax_dose.spines['left'].set_visible(False)
        ax_dose.set_ylabel('5 herbs', fontsize=5.8, color=OI['MUTED'], labelpad=2)
        ax_dose.set_xlabel('Dose (g)', fontsize=6.0, labelpad=1.5, color=OI['MUTED'])

        # Center-left flow: Task 1 / Task 2 arrows -> 953 disease codes -> BioRender organs (100 IPC)
        ax_flow = fig.add_axes([0.188, 0.535, 0.298, 0.415])
        ax_flow.set_xlim(0, 1)
        ax_flow.set_ylim(0, 1)
        ax_flow.axis('off')

        ax_flow.annotate('', xy=(0.24, 0.69), xytext=(0.01, 0.69),
                         arrowprops=dict(arrowstyle='-|>', mutation_scale=9.5, color=OI['ALL'], lw=1.3))
        ax_flow.text(0.125, 0.73, 'Task 1', ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=OI['ALL'])
        ax_flow.annotate('', xy=(0.01, 0.51), xytext=(0.24, 0.51),
                         arrowprops=dict(arrowstyle='-|>', mutation_scale=9.5, color=OI['NEG'], lw=1.3))
        ax_flow.text(0.125, 0.46, 'Task 2\n(+dose)', ha='center', va='top', fontsize=6.4, fontweight='bold', color=OI['NEG'], linespacing=1.12)

        # Disease-code cluster (953 codes)
        ang = rng.uniform(0, 2 * np.pi, 65)
        rad = np.sqrt(rng.uniform(0, 1, 65)) * 0.14
        cx_d, cy_d = 0.41, 0.61
        ax_flow.scatter(cx_d + rad * np.cos(ang) * 0.85, cy_d + rad * np.sin(ang) * 1.15,
                        s=rng.uniform(5, 13, 65), fc=OI['C'], alpha=0.65, ec='none', zorder=3)
        ax_flow.text(cx_d, 0.36, f"Task 1a\n{rv['N.t1.cand.cv.med']} codes",
                     ha='center', va='top', fontsize=6.6, fontweight='bold', color=OI['DARK'], linespacing=1.18)

        # IPC mapping arrow -> BioRender organs
        ax_flow.annotate('', xy=(0.64, 0.61), xytext=(0.54, 0.61),
                         arrowprops=dict(arrowstyle='-|>', mutation_scale=9.0, color=OI['I'], lw=1.2))
        ax_flow.text(0.59, 0.65, 'IPC', ha='center', va='bottom', fontsize=6.2, color=OI['I'], fontweight='bold')

        ax_org = fig.add_axes([0.376, 0.700, 0.105, 0.185])
        ax_org.imshow(im_organs)
        ax_org.axis('off')

        ax_flow.text(0.82, 0.36, f"Task 1b\n{rv['N.ipc.cand.cv.med']} IPC",
                     ha='center', va='top', fontsize=6.6, fontweight='bold', color=OI['I'], linespacing=1.18)
        ax_flow.text(0.49, 0.04, f"Task 2: {rv['N.t2.cand.cv.med']} candidate herbs",
                     ha='center', va='bottom', fontsize=6.4, color=OI['MUTED'], style='italic')

        # ==================================================================
        # PANEL b (Top-right): Five Information Layers & Cosine Matching
        # ==================================================================
        fig.text(0.506, 0.968, 'b', fontsize=10.0, fontweight='bold', color=OI['DARK'])
        fig.text(0.526, 0.968, 'Five information layers & cosine matching',
                 fontsize=8.0, fontweight='bold', color=OI['DARK'])

        hm_specs = [
            ('I', 'Listed\nind.', OI['I'], 0.532, 0.046, np.array([
                [1, 0, 1, 0, 0, 1],
                [0, 1, 0, 1, 0, 0],
                [0, 0, 1, 0, 1, 0],
                [0, 1, 0, 0, 1, 0],
                [1, 1, 0, 1, 0, 1],
            ], dtype=float)),
            ('K', 'Dose', OI['K'], 0.586, 0.016, np.array(shares)[:, None]),
            ('H', 'Herbal\nH1–H4', OI['H'], 0.610, 0.068, rng.choice([0.0, 0.35, 0.8, 1.0], size=(5, 9), p=[0.45, 0.2, 0.2, 0.15])),
            ('R', 'Co-use\nP(h′|h)', OI['R'], 0.686, 0.048, np.array([
                [1.0, 0.6, 0.4, 0.3, 0.7],
                [0.6, 1.0, 0.5, 0.6, 0.4],
                [0.4, 0.5, 1.0, 0.8, 0.3],
                [0.3, 0.6, 0.8, 1.0, 0.5],
                [0.7, 0.4, 0.3, 0.5, 1.0],
            ])),
            ('C', 'Chem.\nMorgan', OI['C'], 0.742, 0.068, rng.choice([0.0, 1.0], size=(5, 22), p=[0.74, 0.26])),
        ]

        hm_y, hm_h = 0.660, 0.195
        ax_hl = fig.add_axes([0.498, hm_y, 0.030, hm_h])
        ax_hl.set_xlim(0, 1)
        ax_hl.set_ylim(-0.5, 4.5)
        ax_hl.axis('off')
        for idx_h in range(5):
            ax_hl.text(0.92, 4 - idx_h, f'$h_{idx_h+1}$', ha='right', va='center', fontsize=6.4, color=OI['MUTED'])

        for code, lbl, col, x0, w0, mat in hm_specs:
            axm = fig.add_axes([x0, hm_y, w0, hm_h])
            axm.imshow(mat, aspect='auto', cmap=single_cmap(col), vmin=0, vmax=1, interpolation='nearest')
            axm.set_xticks([])
            axm.set_yticks([])
            for sp in axm.spines.values():
                sp.set_visible(True)
                sp.set_color(col)
                sp.set_linewidth(0.8)
            axm.text(0.5, 1.24, code, transform=axm.transAxes, ha='center', va='center',
                     fontsize=7.2, fontweight='bold', color='white',
                     bbox=dict(boxstyle='round,pad=0.22', fc=col, ec='none'))
            axm.text(0.5, -0.09, lbl, transform=axm.transAxes, ha='center', va='top',
                     fontsize=6.0, color=OI['DARK'], linespacing=1.12)

        # Tiny vector chemical motif next to pill C
        ax_chem = fig.add_axes([0.788, 0.880, 0.045, 0.045])
        ax_chem.set_xlim(-0.32, 0.32)
        ax_chem.set_ylim(-0.22, 0.22)
        ax_chem.axis('off')
        draw_benzene_motif(ax_chem, 0.0, 0.0, r=0.10, color=OI['C'])

        # Bracket under H, R, C
        ax_br = fig.add_axes([0.610, 0.542, 0.200, 0.046])
        ax_br.set_xlim(0, 1)
        ax_br.set_ylim(0, 1)
        ax_br.axis('off')
        ax_br.plot([0.01, 0.01, 0.99, 0.99], [0.85, 0.58, 0.58, 0.85], color=OI['MUTED'], lw=0.75)
        ax_br.text(0.5, 0.38, 'Label-free layers', ha='center', va='top', fontsize=6.4, color=OI['MUTED'], fontweight='bold')

        fig.patches.append(FancyArrowPatch(
            (0.816, 0.758), (0.838, 0.758),
            transform=fig.transFigure, arrowstyle='-|>', mutation_scale=8.5,
            color='#475569', lw=1.0,
        ))

        ax_cos = fig.add_axes([0.840, 0.615, 0.148, 0.275])
        ax_cos.set_xlim(-0.08, 1.15)
        ax_cos.set_ylim(-0.22, 1.15)
        ax_cos.axis('off')
        ax_cos.annotate('', xy=(1.05, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', mutation_scale=7.0, color='#CBD5E1', lw=0.75))
        ax_cos.annotate('', xy=(0, 1.05), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', mutation_scale=7.0, color='#CBD5E1', lw=0.75))
        v1, v2 = (0.46, 0.88), (0.90, 0.40)
        ax_cos.annotate('', xy=v1, xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', mutation_scale=9.5, color=OI['ALL'], lw=1.5))
        ax_cos.text(v1[0] + 0.05, v1[1] + 0.02, '$p_b(F)$', fontsize=7.0, fontweight='bold', color=OI['ALL'], va='bottom')
        ax_cos.annotate('', xy=v2, xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', mutation_scale=9.5, color=OI['I'], lw=1.5))
        ax_cos.text(v2[0] + 0.08, v2[1] - 0.13, '$\\mu_b(e)$', fontsize=7.0, fontweight='bold', color=OI['I'], va='top', ha='right')
        ax_cos.add_patch(Arc((0, 0), 0.60, 0.60, angle=0,
                             theta1=np.degrees(np.arctan2(v2[1], v2[0])),
                             theta2=np.degrees(np.arctan2(v1[1], v1[0])), color=OI['NEG'], lw=1.2))
        ax_cos.text(0.36, 0.36, '$\\theta$', fontsize=7.5, fontweight='bold', color=OI['NEG'], ha='center', va='center')
        ax_cos.text(0.52, -0.07, '$\\cos\\theta$ match\n+ coverage', ha='center', va='top',
                    fontsize=6.2, color=OI['DARK'], linespacing=1.18)

        # ==================================================================
        # PANEL c (Bottom-left): Lineage Holdout, Cross-Fitting & IPW Binary Model
        # ==================================================================
        fig.text(0.010, 0.480, 'c', fontsize=10.0, fontweight='bold', color=OI['DARK'])
        fig.text(0.030, 0.480, f"Lineage holdout ({rv['N.lineages']}) & IPW binary model",
                 fontsize=8.0, fontweight='bold', color=OI['DARK'])

        ax_g = fig.add_axes([0.016, 0.295, 0.275, 0.165])
        ax_g.set_xlim(0, 1)
        ax_g.set_ylim(0, 1)
        ax_g.axis('off')
        clusters = [
            ([(0.09, 0.65), (0.20, 0.78), (0.19, 0.44), (0.06, 0.40), (0.27, 0.58)], OI['ALL'],
             [(0, 1), (0, 2), (1, 2), (0, 3), (1, 4), (2, 4)]),
            ([(0.43, 0.70), (0.55, 0.74), (0.49, 0.44), (0.61, 0.52)], OI['I'],
             [(0, 1), (1, 2), (0, 2), (1, 3), (2, 3)]),
            ([(0.78, 0.64), (0.91, 0.72), (0.85, 0.42)], OI['NEG'],
             [(0, 1), (0, 2), (1, 2)]),
        ]
        ax_g.plot([0.70, 0.70], [0.22, 0.88], color='#B91C1C', lw=0.95, ls='--')
        ax_g.text(0.34, 0.90, 'Train (80%)', ha='center', fontsize=6.5, color=OI['ALL'], fontweight='bold')
        ax_g.text(0.84, 0.90, 'Test (20%)', ha='center', fontsize=6.5, color=OI['NEG'], fontweight='bold')
        for pts, col, edges in clusters:
            for u, v in edges:
                ax_g.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=col, lw=0.95, alpha=0.7, zorder=1)
            xs_p, ys_p = zip(*pts)
            ax_g.scatter(xs_p, ys_p, s=20, fc=col, ec='white', lw=0.45, zorder=3)
        ax_g.text(0.50, 0.04, 'Variant graph (name / gagam / Jaccard ≥ 0.8)',
                  ha='center', fontsize=5.8, color=OI['MUTED'])

        # Proportional split strips
        ax_sp = fig.add_axes([0.018, 0.035, 0.275, 0.240])
        ax_sp.set_xlim(0, 1)
        ax_sp.set_ylim(0, 1)
        ax_sp.axis('off')

        tr_frac = 14801 / 18138
        ax_sp.add_patch(Rectangle((0.0, 0.74), tr_frac - 0.008, 0.16, fc='#CBD5E1', ec='none'))
        ax_sp.add_patch(Rectangle((tr_frac, 0.74), 1.0 - tr_frac, 0.16, fc='#334155', ec='none'))
        ax_sp.text(0.0, 0.93, f"Train: {rv['N.train']}", ha='left', va='bottom', fontsize=6.3, color=OI['DARK'])
        ax_sp.text(1.0, 0.93, f"Test: {rv['N.test']}", ha='right', va='bottom', fontsize=6.3, fontweight='bold', color='#334155')

        fw = (tr_frac - 0.008 - 4 * 0.010) / 5
        for f_i in range(5):
            fx = f_i * (fw + 0.010)
            ax_sp.add_patch(Rectangle((fx, 0.44), fw, 0.15, fc='#475569' if f_i == 4 else '#CBD5E1', ec='none'))
        ax_sp.text(0.0, 0.62, '5-fold CV (×3 seeds)', ha='left', va='bottom', fontsize=6.1, color=OI['MUTED'])
        ax_sp.text(4 * (fw + 0.010) + fw / 2, 0.62, 'Val', ha='center', va='bottom', fontsize=5.8, color='#475569')

        iw = (4 * fw + 3 * 0.010 - 4 * 0.008) / 5
        for idx_i, (ilbl, icol) in enumerate([('FIT1', OI['ALL']), ('FIT2', OI['ALL']),
                                              ('FIT3', OI['ALL']), ('ES', OI['K']), ('CAL', OI['I'])]):
            ix = idx_i * (iw + 0.008)
            ax_sp.add_patch(Rectangle((ix, 0.14), iw, 0.17, fc=icol, alpha=0.92, ec='none'))
            ax_sp.text(ix + iw / 2, 0.225, ilbl, ha='center', va='center', fontsize=5.6, fontweight='bold', color='white')
        ax_sp.text(0.0, 0.00, 'Nested cross-fit (zero leakage)', ha='left', va='bottom', fontsize=6.0, color=OI['MUTED'])

        # Arrow -> IPW matrix
        fig.patches.append(FancyArrowPatch(
            (0.298, 0.235), (0.318, 0.235),
            transform=fig.transFigure, arrowstyle='-|>', mutation_scale=8.5,
            color=OI['ALL'], lw=1.05,
        ))

        ax_ipw = fig.add_axes([0.336, 0.165, 0.106, 0.255])
        n_f, n_c = 10, 9
        mat = np.zeros((n_f, n_c))
        for r_i in range(n_f):
            pos_cols = rng.choice(n_c, size=rng.integers(1, 3), replace=False)
            rem = [c for c in range(n_c) if c not in pos_cols]
            neg_cols = rng.choice(rem, size=3, replace=False)
            mat[r_i, neg_cols] = 1
            mat[r_i, pos_cols] = 2
        mat[:, 5] = 0
        mat[[1, 5, 8], 5] = 2
        mat[[0, 3, 7], 5] = 1
        cmap_ipw = LinearSegmentedColormap.from_list('ipw', ['#F1F5F9', '#FDBA74', OI['I']], N=3)
        ax_ipw.imshow(mat, aspect='auto', cmap=cmap_ipw, vmin=0, vmax=2, interpolation='nearest')
        for r_i in range(n_f):
            ax_ipw.axhline(r_i - 0.5, color='white', lw=0.6)
        for c_i in range(n_c):
            ax_ipw.axvline(c_i - 0.5, color='white', lw=0.6)
        ax_ipw.add_patch(Rectangle((4.5, -0.5), 1.0, n_f, fill=False, ec=OI['ALL'], lw=1.3, zorder=5))
        ax_ipw.set_xticks([5], ['cand $j$'], fontsize=6.0)
        ax_ipw.set_yticks([])
        ax_ipw.set_ylabel('Formulas', fontsize=6.2, labelpad=2)
        ax_ipw.set_title('IPW matrix', fontsize=6.6, fontweight='bold', color=OI['DARK'], pad=4)
        for sp in ax_ipw.spines.values():
            sp.set_visible(True)
            sp.set_color('#CBD5E1')
            sp.set_linewidth(0.55)

        fig.text(0.389, 0.090, 'Pos: $w_+=1$\n100 negs: $w_-$', ha='center', va='top',
                 fontsize=6.0, color=OI['MUTED'], linespacing=1.22)

        fig.patches.append(FancyArrowPatch(
            (0.446, 0.295), (0.466, 0.295),
            transform=fig.transFigure, arrowstyle='-|>', mutation_scale=8.5,
            color=OI['ALL'], lw=1.05,
        ))

        ax_mod = fig.add_axes([0.466, 0.045, 0.108, 0.395])
        ax_mod.set_xlim(0, 1)
        ax_mod.set_ylim(0, 1)
        ax_mod.axis('off')
        draw_decision_tree(ax_mod, 0.06, 0.63, 0.88, 0.30)
        ax_mod.text(0.50, 0.59, 'IPW Binary\nLightGBM', ha='center', va='top',
                    fontsize=6.5, fontweight='bold', color=OI['ALL'], linespacing=1.15)
        xs_s = np.linspace(-5, 5, 80)
        ys_s = 1 / (1 + np.exp(-xs_s))
        ax_mod.plot(0.16 + 0.68 * (xs_s + 5) / 10, 0.23 + 0.18 * ys_s, color=OI['I'], lw=1.35)
        ax_mod.plot([0.16, 0.84], [0.23, 0.23], color='#CBD5E1', lw=0.6)
        ax_mod.plot([0.16, 0.16], [0.23, 0.42], color='#CBD5E1', lw=0.6)
        ax_mod.text(0.50, 0.18, 'Platt CAL\nT1a · T1b · T2', ha='center', va='top',
                    fontsize=6.0, color=OI['DARK'], linespacing=1.22)

        # ==================================================================
        # PANEL d (Bottom-right): Evaluation & Multi-Label Decomposition
        # ==================================================================
        fig.text(0.592, 0.480, 'd', fontsize=10.0, fontweight='bold', color=OI['DARK'])
        fig.text(0.612, 0.480, 'Evaluation & decomposition',
                 fontsize=8.0, fontweight='bold', color=OI['DARK'])

        # d1: Column-wise Label-AUC ROC
        ax_roc = fig.add_axes([0.625, 0.290, 0.130, 0.145])
        fpr = np.linspace(0, 1, 100)
        tpr = np.clip(fpr ** 0.36, 0, 1)
        ax_roc.plot([0, 1], [0, 1], color='#94A3B8', lw=0.85, ls='--')
        ax_roc.fill_between(fpr, fpr, tpr, color=OI['ALL'], alpha=0.15)
        ax_roc.plot(fpr, tpr, color=OI['ALL'], lw=1.4)
        ax_roc.text(0.46, 0.20, 'B1=0.5', fontsize=5.8, color=OI['MUTED'], rotation=28)
        ax_roc.text(0.05, 0.82, 'Label-AUC', fontsize=6.1, fontweight='bold', color=OI['ALL'])
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1.04)
        ax_roc.set_xticks([0, 1])
        ax_roc.set_yticks([0, 1])
        ax_roc.set_xlabel('FPR', fontsize=6.0, labelpad=1)
        ax_roc.set_ylabel('TPR', fontsize=6.0, labelpad=1)
        ax_roc.set_title('Primary (+ Dev. $R^2$)', fontsize=6.5, fontweight='bold', color=OI['DARK'], pad=4)

        # d2: Q1/Q2 Hypothesis Ladder
        ax_lad = fig.add_axes([0.790, 0.290, 0.195, 0.145])
        l_x = [0, 1, 2, 3, 4, 5]
        l_y = [0.50, 0.55, 0.66, 0.688, 0.698, 0.656]
        l_c = ['#6B7280', OI['I'], OI['K'], OI['H'], OI['R'], OI['C']]
        l_lbl = ['B1', 'B2', 'B3', '+H', '+R', '+C']
        ax_lad.axhline(0.66, color='#CBD5E1', lw=0.75, ls=':', zorder=0)
        ax_lad.plot(l_x[:3], l_y[:3], color='#94A3B8', lw=0.95, zorder=1)
        for xi, yi, ci in zip(l_x, l_y, l_c):
            ax_lad.scatter([xi], [yi], s=30, fc=ci, ec='white', lw=0.5, zorder=3)
        ax_lad.set_xticks(l_x, l_lbl, fontsize=5.8)
        ax_lad.set_yticks([])
        ax_lad.set_xlim(-0.5, 5.5)
        ax_lad.set_ylim(0.46, 0.75)
        ax_lad.spines['left'].set_visible(False)
        ax_lad.set_title('Q1 / Q2 ladder', fontsize=6.5, fontweight='bold', color=OI['DARK'], pad=4)
        ax_lad.text(3.5, 0.718, 'H, R > B3', ha='center', fontsize=5.8, fontweight='bold', color=OI['I'])
        ax_lad.text(5.0, 0.610, 'C ≤ B3', ha='center', fontsize=5.6, color=OI['MUTED'])

        # d3: 2^5 = 32-subset Shapley Hasse lattice
        ax_lat = fig.add_axes([0.598, 0.038, 0.178, 0.185])
        ax_lat.set_xlim(0, 1)
        ax_lat.set_ylim(0, 1)
        ax_lat.axis('off')
        level_counts = [1, 5, 10, 10, 5, 1]
        level_ys = np.linspace(0.24, 0.84, 6)
        level_pts = [[(x, level_ys[k]) for x in ([0.5] if cnt == 1 else np.linspace(0.08, 0.92, cnt))]
                     for k, cnt in enumerate(level_counts)]
        for k in range(5):
            for ux, uy in level_pts[k]:
                dists = sorted([(abs(ux - vx), i_v) for i_v, (vx, _) in enumerate(level_pts[k + 1])])
                for _, i_v in dists[:min(3, len(dists))]:
                    vx, vy = level_pts[k + 1][i_v]
                    ax_lat.plot([ux, vx], [uy, vy], color='#CBD5E1', lw=0.5, zorder=1)
        lvl_cols = ['#94A3B8', OI['I'], OI['K'], OI['H'], OI['R'], OI['ALL']]
        for k, pts in enumerate(level_pts):
            xs_k, ys_k = zip(*pts)
            ax_lat.scatter(xs_k, ys_k, s=11 if k in (2, 3) else 15, fc=lvl_cols[k], ec='white', lw=0.35, zorder=3)
        ax_lat.text(0.50, 0.93, '32-subset Shapley', ha='center', va='bottom',
                    fontsize=6.5, fontweight='bold', color=OI['DARK'])
        ax_lat.text(0.50, 0.02, 'All insertion orders', ha='center', va='bottom',
                    fontsize=5.9, color=OI['MUTED'])

        # d4: 99x Herb shuffle & Diagnostics
        ax_ctrl = fig.add_axes([0.790, 0.038, 0.198, 0.185])
        ax_ctrl.set_xlim(0, 1)
        ax_ctrl.set_ylim(0, 1)
        ax_ctrl.axis('off')
        ax_ctrl.text(0.50, 0.93, 'Controls & diagnostics', ha='center', va='bottom',
                     fontsize=6.5, fontweight='bold', color=OI['DARK'])

        ys_sh = [0.74, 0.58, 0.42, 0.26]
        cols_sh = [OI['H'], OI['R'], OI['C'], OI['I']]
        for i_s, (yy, cc) in enumerate(zip(ys_sh, cols_sh)):
            ax_ctrl.add_patch(Rectangle((0.02, yy - 0.048), 0.14, 0.096, fc=cc, alpha=0.88, ec='none'))
            ax_ctrl.add_patch(Rectangle((0.30, yy - 0.048), 0.14, 0.096, fc=cols_sh[(i_s + 2) % 4], alpha=0.88, ec='none'))
        for i_s, j_s in [(0, 2), (1, 3), (2, 0), (3, 1)]:
            ax_ctrl.annotate('', xy=(0.295, ys_sh[j_s]), xytext=(0.165, ys_sh[i_s]),
                             arrowprops=dict(arrowstyle='->', mutation_scale=6.0, color='#64748B', lw=0.65))
        ax_ctrl.text(0.23, 0.02, '99× shuffle', ha='center', va='bottom', fontsize=5.8, color=OI['MUTED'])

        bar_ys = [0.72, 0.56, 0.40, 0.24]
        bar_ws = [0.36, 0.28, 0.21, 0.10]
        bar_cs = [OI['K'], OI['H'], OI['R'], OI['C']]
        bar_ls = ['K', 'H', 'R', 'C']
        for by, bw, bc, bl in zip(bar_ys, bar_ws, bar_cs, bar_ls):
            ax_ctrl.add_patch(Rectangle((0.60, by - 0.048), bw, 0.096, fc=bc, alpha=0.90, ec='none'))
            ax_ctrl.text(0.57, by, bl, ha='right', va='center', fontsize=5.8, fontweight='bold', color=OI['DARK'])
        ax_ctrl.plot([0.60, 0.60], [0.18, 0.80], color='#64748B', lw=0.7)
        ax_ctrl.text(0.78, 0.02, 'SHAP & audits', ha='center', va='bottom', fontsize=5.8, color=OI['MUTED'])

        fig.savefig(OUT / 'fig1_overview_1204.pdf')
        fig.savefig(OUT / 'fig1_overview_1204.png')
        plt.close(fig)
        print('Wrote readable true-vector', OUT / 'fig1_overview_1204.pdf')


if __name__ == '__main__':
    main()
