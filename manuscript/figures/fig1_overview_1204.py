#!/usr/bin/env python3
"""Figure 1 for report_1204.tex: Bioinformatics-style visual overview (zero text-box slop).
  (a) Concrete bidirectional example: Cheongwi-san (Bangyak happyeon, 1884) doses -> Task 1a/1b & Task 2
  (b) Five-layer herb-by-feature visual matrices (I, K, H, R, C) & cosine matching geometry
  (c) Real variant lineage matrix (Cheongwi-san family), lineage graph, & split-first FIT/ES/CAL bars
  (d) IPW binary candidate sampling matrix & column-wise Label-AUC score distributions / ROC

Writes manuscript/figures/fig1_overview_1204.{pdf,png} (183 mm wide).
"""
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Arc, FancyArrowPatch, Circle
from matplotlib.colors import LinearSegmentedColormap

OUT = Path(__file__).resolve().parent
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
    LIGHT='#E2E8F0',
)

STYLE = {
    'font.family': 'Liberation Sans',
    'font.size': 6.2,
    'axes.titlesize': 7.0,
    'xtick.labelsize': 5.6,
    'ytick.labelsize': 5.6,
    'axes.linewidth': 0.55,
    'xtick.major.width': 0.55,
    'ytick.major.width': 0.55,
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


def main():
    rv = load_rv()
    rng = np.random.default_rng(42)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(183 * MM, 114 * MM), facecolor='white')

        # ==================================================================
        # PANEL a (Top-left): Worked example Cheongwi-san (1884) + dual granularity
        # ==================================================================
        ax_a = fig.add_axes([0.095, 0.575, 0.165, 0.315])
        herbs = ['Cimicifuga', 'Paeonia', 'Angelica', 'Rehmannia', 'Coptis']
        doses = [7.5, 5.625, 3.75, 3.75, 3.75]
        shares = [d / sum(doses) for d in doses]
        ys = np.arange(len(herbs))[::-1]

        ax_a.barh(ys, doses, height=0.58, color='#64748B', edgecolor='none', zorder=3)
        for y, d, s in zip(ys, doses, shares):
            ax_a.text(d + 0.25, y, f'{100*s:.0f}%', va='center', ha='left', fontsize=5.2, color=OI['MUTED'])
        ax_a.set_yticks(ys, [f'$\\it{{{h}}}$' for h in herbs])
        ax_a.set_xlim(0, 10.2)
        ax_a.set_xticks([0, 4, 8])
        ax_a.set_xlabel('Dose (g)')
        ax_a.tick_params(axis='y', length=0)
        ax_a.spines['left'].set_visible(False)

        # Right companion canvas for Panel a arrows + disease codes -> IPC classes
        ax_a2 = fig.add_axes([0.265, 0.555, 0.225, 0.360])
        ax_a2.set_xlim(0, 1)
        ax_a2.set_ylim(0, 1)
        ax_a2.axis('off')

        # Panel a title across both sub-axes
        fig.text(0.012, 0.955, 'a', fontsize=8.8, fontweight='bold', color=OI['DARK'])
        fig.text(0.030, 0.955, 'Bidirectional tasks & dual granularity (Cheongwi-san, 1884)',
                 fontsize=7.0, fontweight='bold', color=OI['DARK'])

        # Bidirectional arrows (crisp mutation_scale)
        ax_a2.annotate('', xy=(0.27, 0.62), xytext=(0.01, 0.62),
                       arrowprops=dict(arrowstyle='-|>', mutation_scale=8.5, color=OI['ALL'], lw=1.1))
        ax_a2.text(0.14, 0.655, 'Task 1', ha='center', va='bottom', fontsize=5.6, fontweight='bold', color=OI['ALL'])
        ax_a2.annotate('', xy=(0.01, 0.42), xytext=(0.27, 0.42),
                       arrowprops=dict(arrowstyle='-|>', mutation_scale=8.5, color=OI['NEG'], lw=1.1))
        ax_a2.text(0.14, 0.38, 'Task 2\n(+dose)', ha='center', va='top', fontsize=5.2, fontweight='bold', color=OI['NEG'])

        # Atomic codes column (Task 1a)
        ax_a2.text(0.32, 0.88, f"Task 1a\n({rv['N.t1.cand.cv.med']} codes)", fontsize=5.2,
                   fontweight='bold', color=OI['DARK'], ha='left', va='top')
        ind_y = [0.68, 0.52, 0.36]
        ind_txt = ['facial heat', 'stomach heat', 'toothache']
        for y, t in zip(ind_y, ind_txt):
            ax_a2.scatter([0.33], [y], s=13, color=OI['C'], zorder=3)
            ax_a2.text(0.37, y, t, va='center', ha='left', fontsize=5.2, color=OI['DARK'])

        # Converging edges from atomic codes -> IPC A61P therapeutic classes (Task 1b)
        ax_a2.text(0.75, 0.88, f"Task 1b\n({rv['N.ipc.cand.cv.med']} IPC)", fontsize=5.2,
                   fontweight='bold', color=OI['I'], ha='left', va='top')
        ipc_y = [0.60, 0.38]
        ipc_txt = ['A61P 29/00\n(anti-inflam.)', 'A61P 1/02\n(stomatol.)']
        for y_src, y_dst in [(0.68, 0.60), (0.52, 0.60), (0.36, 0.38)]:
            ax_a2.plot([0.67, 0.74], [y_src, y_dst], color='#94A3B8', lw=0.75)
        for y, t in zip(ipc_y, ipc_txt):
            ax_a2.scatter([0.75], [y], s=16, color=OI['I'], zorder=3)
            ax_a2.text(0.79, y, t, va='center', ha='left', fontsize=4.9, color=OI['DARK'], linespacing=1.15)

        ax_a2.text(0.50, 0.08, f"Task 2: {rv['N.t2.cand.cv.med']} candidate herbs", ha='center',
                   fontsize=5.2, color=OI['MUTED'], style='italic')

        # ==================================================================
        # PANEL b (Top-right): 5-Layer Herb x Feature Heatmaps & Cosine Matching Geometry
        # ==================================================================
        fig.text(0.515, 0.955, 'b', fontsize=8.8, fontweight='bold', color=OI['DARK'])
        fig.text(0.533, 0.955, 'Five-layer feature matrices & cosine matching geometry',
                 fontsize=7.0, fontweight='bold', color=OI['DARK'])

        # 5 miniature aligned heatmaps/matrices (rows = 5 herbs of formula F)
        # x layout inside [0.53, 0.81], y inside [0.57, 0.91]
        hm_specs = [
            ('I', 'Monograph\nindications', OI['I'], 0.545, 0.048, np.array([
                [1, 0, 1, 0, 0, 1],
                [0, 1, 0, 1, 0, 0],
                [0, 0, 1, 0, 1, 0],
                [0, 1, 0, 0, 1, 0],
                [1, 1, 0, 1, 0, 1],
            ], dtype=float)),
            ('K', 'Dose\nw(F)', OI['K'], 0.601, 0.015, np.array(shares)[:, None]),
            ('H', 'Properties\nH1–H4', OI['H'], 0.624, 0.068, rng.choice([0.0, 0.35, 0.8, 1.0], size=(5, 9), p=[0.45, 0.2, 0.2, 0.15])),
            ('R', 'Co-use\nP(h′|h)', OI['R'], 0.700, 0.048, np.array([
                [1.0, 0.6, 0.4, 0.3, 0.7],
                [0.6, 1.0, 0.5, 0.6, 0.4],
                [0.4, 0.5, 1.0, 0.8, 0.3],
                [0.3, 0.6, 0.8, 1.0, 0.5],
                [0.7, 0.4, 0.3, 0.5, 1.0],
            ])),
            ('C', 'Morgan FP\n2,048 bits', OI['C'], 0.756, 0.066, rng.choice([0.0, 1.0], size=(5, 22), p=[0.74, 0.26])),
        ]

        hm_y, hm_h = 0.640, 0.210
        # Tiny herb row labels on far left of heatmaps
        ax_hl = fig.add_axes([0.505, hm_y, 0.038, hm_h])
        ax_hl.set_xlim(0, 1)
        ax_hl.set_ylim(-0.5, 4.5)
        ax_hl.axis('off')
        for idx_h, hname in enumerate(['h1', 'h2', 'h3', 'h4', 'h5']):
            ax_hl.text(0.92, 4 - idx_h, f'$h_{idx_h+1}$', ha='right', va='center', fontsize=5.3, color=OI['MUTED'])
        ax_hl.text(0.5, 4.85, 'Herbs', ha='center', va='bottom', fontsize=5.1, color=OI['MUTED'])

        for code, lbl, col, x0, w0, mat in hm_specs:
            axm = fig.add_axes([x0, hm_y, w0, hm_h])
            axm.imshow(mat, aspect='auto', cmap=single_cmap(col), vmin=0, vmax=1, interpolation='nearest')
            axm.set_xticks([])
            axm.set_yticks([])
            for sp in axm.spines.values():
                sp.set_visible(True)
                sp.set_color(col)
                sp.set_linewidth(0.7)
            # Layer pill header right above matrix
            axm.text(0.5, 1.24, code, transform=axm.transAxes, ha='center', va='center',
                     fontsize=6.2, fontweight='bold', color='white',
                     bbox=dict(boxstyle='round,pad=0.22', fc=col, ec='none'))
            axm.text(0.5, -0.08, lbl, transform=axm.transAxes, ha='center', va='top',
                     fontsize=4.8, color=OI['DARK'], linespacing=1.1)

        # Bracket under H, R, C noting label-free
        ax_br = fig.add_axes([0.624, 0.548, 0.198, 0.042])
        ax_br.set_xlim(0, 1)
        ax_br.set_ylim(0, 1)
        ax_br.axis('off')
        ax_br.plot([0.02, 0.02, 0.98, 0.98], [0.85, 0.55, 0.55, 0.85], color=OI['MUTED'], lw=0.65)
        ax_br.text(0.5, 0.35, 'Strictly label-free blocks', ha='center', va='top', fontsize=5.1, color=OI['MUTED'])

        # Right side of Panel b: Crisp 2D cosine-angle vector glyph
        ax_cos = fig.add_axes([0.840, 0.600, 0.145, 0.285])
        ax_cos.set_xlim(-0.08, 1.15)
        ax_cos.set_ylim(-0.15, 1.15)
        ax_cos.axis('off')

        # Subtle coordinate axes
        ax_cos.annotate('', xy=(1.05, 0), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', color='#CBD5E1', lw=0.7))
        ax_cos.annotate('', xy=(0, 1.05), xytext=(0, 0),
                        arrowprops=dict(arrowstyle='->', color='#CBD5E1', lw=0.7))

        # Vector 1: Formula profile p_b(F)
        v1 = (0.45, 0.88)
        ax_cos.annotate('', xy=v1, xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', mutation_scale=9.0, color=OI['ALL'], lw=1.35))
        ax_cos.text(v1[0] + 0.05, v1[1] + 0.02, '$p_b(F)$', fontsize=5.9, fontweight='bold', color=OI['ALL'], va='bottom')

        # Vector 2: Cross-fitted indication centroid mu_b(e)
        v2 = (0.90, 0.40)
        ax_cos.annotate('', xy=v2, xytext=(0, 0),
                        arrowprops=dict(arrowstyle='-|>', mutation_scale=9.0, color=OI['I'], lw=1.35))
        ax_cos.text(v2[0] + 0.06, v2[1] - 0.11, '$\\mu_b(e)$', fontsize=5.9, fontweight='bold', color=OI['I'], va='top', ha='right')

        # Angle arc theta
        ang1 = np.degrees(np.arctan2(v2[1], v2[0]))
        ang2 = np.degrees(np.arctan2(v1[1], v1[0]))
        ax_cos.add_patch(Arc((0, 0), 0.62, 0.62, angle=0, theta1=ang1, theta2=ang2, color=OI['NEG'], lw=1.1))
        ax_cos.text(0.37, 0.37, '$\\theta$', fontsize=6.5, fontweight='bold', color=OI['NEG'], ha='center', va='center')

        # Tiny caption below vector glyph
        ax_cos.text(0.52, -0.05, '$\\mathrm{match}_b(F,e)=\\cos\\theta$\n(+ coverage $c_b(F)$)',
                    ha='center', va='top', fontsize=5.1, color=OI['DARK'], linespacing=1.2)

        # Tiny arrow from heatmaps to cosine glyph
        fig.patches.append(FancyArrowPatch(
            (0.825, 0.745), (0.848, 0.745),
            transform=fig.transFigure, arrowstyle='-|>', mutation_scale=7.5,
            color='#64748B', lw=0.85,
        ))

        # ==================================================================
        # PANEL c (Bottom-left): Real Lineage Matrix + Lineage Graph + Split Strips
        # ==================================================================
        fig.text(0.012, 0.480, 'c', fontsize=8.8, fontweight='bold', color=OI['DARK'])
        fig.text(0.030, 0.480, f"Lineage-blocked holdout & split-first cross-fitting ({rv['N.lineages']} lineages)",
                 fontsize=7.0, fontweight='bold', color=OI['DARK'])

        # Left-top of Panel c: Real Cheongwi-san 3x9 herb presence-absence matrix
        ax_lin = fig.add_axes([0.115, 0.305, 0.165, 0.125])
        # Actual rows from fig1_design_data.tex: B={1,2,3,4,5}, A={1,2,3,4,5}, Gami C={1,2,4,5,6,7,8,9}
        lin_mat = np.array([
            [1, 1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 1, 1, 1],
        ], dtype=float)
        ax_lin.imshow(lin_mat, aspect='auto', cmap=single_cmap(OI['ALL'], '#F1F5F9'), vmin=0, vmax=1)
        ax_lin.set_yticks([0, 1, 2], ['Cheongwi-san B', 'Cheongwi-san A', 'Gami-cheongwi C'], fontsize=5.1)
        ax_lin.set_xticks(range(9), [f'$h_{i+1}$' for i in range(9)], fontsize=4.8)
        ax_lin.tick_params(length=0)
        for r_i in range(3):
            ax_lin.axhline(r_i - 0.5, color='white', lw=1.0)
        for c_i in range(9):
            ax_lin.axvline(c_i - 0.5, color='white', lw=1.0)
        for sp in ax_lin.spines.values():
            sp.set_visible(True)
            sp.set_color('#CBD5E1')
            sp.set_linewidth(0.5)
        ax_lin.set_title('Variant lineage example (herb overlap)', fontsize=5.4, color=OI['MUTED'], pad=3)

        # Right-top of Panel c: Mini connected-component lineage graph (3 clusters)
        ax_g = fig.add_axes([0.305, 0.295, 0.175, 0.150])
        ax_g.set_xlim(0, 1)
        ax_g.set_ylim(0, 1)
        ax_g.axis('off')
        clusters = [
            ([(0.16, 0.72), (0.30, 0.82), (0.28, 0.55), (0.12, 0.52)], OI['ALL'], [(0, 1), (0, 2), (1, 2), (0, 3)]),
            ([(0.56, 0.76), (0.70, 0.78), (0.64, 0.55)], OI['I'], [(0, 1), (1, 2), (0, 2)]),
            ([(0.82, 0.42), (0.93, 0.54), (0.88, 0.24)], OI['NEG'], [(0, 1), (0, 2)]),
        ]
        # Dashed train/test cut line between cluster 2 and cluster 3
        ax_g.plot([0.75, 0.75], [0.12, 0.90], color='#B91C1C', lw=0.8, ls='--')
        ax_g.text(0.42, 0.92, 'Train lineages', ha='center', fontsize=5.0, color=OI['ALL'], fontweight='bold')
        ax_g.text(0.88, 0.92, 'Test', ha='center', fontsize=5.0, color=OI['NEG'], fontweight='bold')
        for pts, col, edges in clusters:
            for u, v in edges:
                ax_g.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=col, lw=0.9, alpha=0.7, zorder=1)
            xs_p, ys_p = zip(*pts)
            ax_g.scatter(xs_p, ys_p, s=16, fc=col, ec='white', lw=0.4, zorder=3)
        ax_g.text(0.50, 0.04, 'Edges: base name, gagam, or Jaccard ≥ 0.8', ha='center', fontsize=4.8, color=OI['MUTED'])

        # Bottom of Panel c: Crisp proportional split bars (exact Nature style)
        ax_sp = fig.add_axes([0.032, 0.045, 0.448, 0.220])
        ax_sp.set_xlim(0, 1)
        ax_sp.set_ylim(0, 1)
        ax_sp.axis('off')

        # Row 1: 80/20 Train / Test
        tr_frac = 14801 / 18138
        ax_sp.add_patch(Rectangle((0.0, 0.72), tr_frac - 0.008, 0.16, fc='#CBD5E1', ec='none'))
        ax_sp.add_patch(Rectangle((tr_frac, 0.72), 1.0 - tr_frac, 0.16, fc='#334155', ec='none'))
        ax_sp.text(0.0, 0.91, f"Train: {rv['N.train']} formulas (80%)", ha='left', va='bottom', fontsize=5.3, color=OI['DARK'])
        ax_sp.text(1.0, 0.91, f"Test: {rv['N.test']} (20%)", ha='right', va='bottom', fontsize=5.3, fontweight='bold', color='#334155')

        # Row 2: 5-fold lineage CV inside Train
        fw = (tr_frac - 0.008 - 4 * 0.010) / 5
        for f_i in range(5):
            fx = f_i * (fw + 0.010)
            ax_sp.add_patch(Rectangle((fx, 0.43), fw, 0.15, fc='#475569' if f_i == 4 else '#CBD5E1', ec='none'))
        ax_sp.text(4 * (fw + 0.010) + fw / 2, 0.60, 'Val fold', ha='center', va='bottom', fontsize=4.8, color='#475569')
        ax_sp.text(0.0, 0.60, '5-fold lineage CV (× 3 seeds)', ha='left', va='bottom', fontsize=5.1, color=OI['MUTED'])

        # Row 3: Inner 5-group split (FIT g1, g2, g3 | ES | CAL)
        iw = (4 * fw + 3 * 0.010 - 4 * 0.008) / 5
        inner_specs = [
            ('FIT $g_1$', OI['ALL']),
            ('FIT $g_2$', OI['ALL']),
            ('FIT $g_3$', OI['ALL']),
            ('ES', OI['K']),
            ('CAL', OI['I']),
        ]
        for idx_i, (ilbl, icol) in enumerate(inner_specs):
            ix = idx_i * (iw + 0.008)
            ax_sp.add_patch(Rectangle((ix, 0.13), iw, 0.16, fc=icol, alpha=0.88, ec='none'))
            ax_sp.text(ix + iw / 2, 0.21, ilbl, ha='center', va='center', fontsize=5.0, fontweight='bold', color='white')
        ax_sp.text(0.0, 0.02, 'Cross-fit on FIT \\ {$g$} → zero target leakage; ES early stopping; CAL Platt calibration',
                   ha='left', va='bottom', fontsize=4.9, color=OI['MUTED'])

        # ==================================================================
        # PANEL d (Bottom-right): IPW Binary Sampling Matrix + Column-Wise Label-AUC
        # ==================================================================
        fig.text(0.515, 0.480, 'd', fontsize=8.8, fontweight='bold', color=OI['DARK'])
        fig.text(0.533, 0.480, 'IPW binary training matrix & column-wise Label-AUC',
                 fontsize=7.0, fontweight='bold', color=OI['DARK'])

        # Left of Panel d: Formulas x Candidates IPW matrix heatmap
        ax_ipw = fig.add_axes([0.535, 0.165, 0.215, 0.265])
        n_f, n_c = 12, 16
        mat = np.zeros((n_f, n_c))  # 0 = unsampled grey, 1 = sampled neg orange, 2 = positive teal
        for r_i in range(n_f):
            pos_cols = rng.choice(n_c, size=rng.integers(1, 3), replace=False)
            rem = [c for c in range(n_c) if c not in pos_cols]
            neg_cols = rng.choice(rem, size=4, replace=False)
            mat[r_i, neg_cols] = 1
            mat[r_i, pos_cols] = 2
        # Make highlighted column j=10 have 3 clear positives for visual clarity
        j_hi = 10
        mat[:, j_hi] = 0
        mat[[1, 5, 9], j_hi] = 2
        mat[[0, 3, 6, 11], j_hi] = 1

        cmap_ipw = LinearSegmentedColormap.from_list('ipw', ['#F1F5F9', '#FDBA74', OI['I']], N=3)
        ax_ipw.imshow(mat, aspect='auto', cmap=cmap_ipw, vmin=0, vmax=2, interpolation='nearest')
        for r_i in range(n_f):
            ax_ipw.axhline(r_i - 0.5, color='white', lw=0.6)
        for c_i in range(n_c):
            ax_ipw.axvline(c_i - 0.5, color='white', lw=0.6)
        # Highlight single candidate column j
        ax_ipw.add_patch(Rectangle((j_hi - 0.5, -0.5), 1.0, n_f, fill=False, ec=OI['ALL'], lw=1.4, zorder=5))
        ax_ipw.set_xticks([j_hi], ['cand $j$'])
        ax_ipw.set_yticks([])
        ax_ipw.set_ylabel('Formulas $F$', fontsize=5.6, labelpad=3)
        ax_ipw.set_xlabel('Candidate labels ($N_{\\mathrm{cand}}$)', fontsize=5.6, labelpad=2)
        for sp in ax_ipw.spines.values():
            sp.set_visible(True)
            sp.set_color('#CBD5E1')
            sp.set_linewidth(0.5)

        # Compact inline legend right under IPW matrix
        ax_leg = fig.add_axes([0.525, 0.018, 0.245, 0.052])
        ax_leg.set_xlim(0, 1)
        ax_leg.set_ylim(0, 1)
        ax_leg.axis('off')
        for xk, ck, tk in [(0.00, OI['I'], 'Pos ($w_+=1$)'), (0.35, '#FDBA74', 'Sampled neg ($w_-$)'), (0.80, '#E2E8F0', 'Unsampled')]:
            ax_leg.add_patch(Rectangle((xk, 0.28), 0.042, 0.44, fc=ck, ec='#94A3B8', lw=0.4))
            ax_leg.text(xk + 0.056, 0.50, tk, va='center', ha='left', fontsize=4.65, color=OI['DARK'])

        # Arrow from highlighted candidate column -> column-wise Label-AUC panel
        fig.patches.append(FancyArrowPatch(
            (0.755, 0.295), (0.785, 0.295),
            transform=fig.transFigure, arrowstyle='-|>', mutation_scale=8.5,
            color=OI['ALL'], lw=1.0,
        ))

        # Right-top of Panel d: Score distribution for candidate column j (pos vs neg)
        ax_den = fig.add_axes([0.802, 0.285, 0.180, 0.140])
        xs_d = np.linspace(-3.4, 5.4, 200)
        y_neg = np.exp(-0.5 * ((xs_d + 0.8) / 0.92) ** 2)
        y_pos = np.exp(-0.5 * ((xs_d - 1.15) / 0.92) ** 2)
        ax_den.fill_between(xs_d, y_neg, color='#CBD5E1', alpha=0.65)
        ax_den.plot(xs_d, y_neg, color='#64748B', lw=0.85, label='Neg ($y=0$)')
        ax_den.fill_between(xs_d, y_pos, color=OI['I'], alpha=0.35)
        ax_den.plot(xs_d, y_pos, color=OI['I'], lw=1.0, label='Pos ($y=1$)')
        ax_den.set_xlim(-3.4, 5.5)
        ax_den.set_ylim(0, 1.12)
        ax_den.set_xticks([])
        ax_den.set_yticks([])
        ax_den.set_xlabel('Model score for cand $j$', fontsize=5.1, labelpad=2)
        ax_den.set_title('Within-candidate discrimination', fontsize=5.4, color=OI['ALL'], pad=3)
        ax_den.legend(loc='upper right', fontsize=4.4, frameon=False, handlelength=0.95)

        # Right-bottom of Panel d: ROC curve (Label-AUC, B1 = 0.50)
        ax_roc = fig.add_axes([0.815, 0.080, 0.155, 0.145])
        fpr = np.linspace(0, 1, 100)
        tpr = np.clip(fpr ** 0.38, 0, 1)
        ax_roc.plot([0, 1], [0, 1], color='#94A3B8', lw=0.8, ls='--')
        ax_roc.fill_between(fpr, fpr, tpr, color=OI['ALL'], alpha=0.14)
        ax_roc.plot(fpr, tpr, color=OI['ALL'], lw=1.25)
        ax_roc.text(0.54, 0.25, 'B1 = 0.50', fontsize=4.8, color='#64748B', rotation=28)
        ax_roc.text(0.06, 0.84, 'Label-AUC', fontsize=5.0, fontweight='bold', color=OI['ALL'])
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1.03)
        ax_roc.set_xticks([0, 1])
        ax_roc.set_yticks([0, 1])
        ax_roc.set_xlabel('FPR', fontsize=5.0, labelpad=1)
        ax_roc.set_ylabel('TPR', fontsize=5.0, labelpad=1)

        fig.savefig(OUT / 'fig1_overview_1204.pdf')
        fig.savefig(OUT / 'fig1_overview_1204.png')
        plt.close(fig)
        print('Wrote', OUT / 'fig1_overview_1204.pdf')


if __name__ == '__main__':
    main()
