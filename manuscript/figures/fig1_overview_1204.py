#!/usr/bin/env python3
"""Figure 1 for report_1204.tex: Study architecture, anti-leakage cross-fitting,
five information layers, and candidate-specific matching representation schematic.

Writes manuscript/figures/fig1_overview_1204.{pdf,png} (183 mm wide, matching report palette).
"""
import re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
NUM_TEX = OUT.parent / 'numbers_1204.tex'
MM = 1 / 25.4


def load_rv():
    txt = NUM_TEX.read_text(encoding='utf-8')
    return dict(re.findall(r'\\csname RV@([^\\]+)\\endcsname\{([^}]*)\}', txt))

OI = dict(
    I='#009E73',
    K='#E69F00',
    H='#56B4E9',
    R='#CC79A7',
    C='#0072B2',
    ALL='#1B4965',
    BASE='#6B7280',
    DARK='#1F2937',
    MUTED='#4B5563',
    LIGHT='#F8FAFC',
    TINT='#EEF4F8',
    BORDER='#CBD5E1',
)

STYLE = {
    'font.family': 'Liberation Sans',
    'font.size': 6.4,
    'pdf.fonttype': 42,
    'savefig.dpi': 300,
}


def box(ax, x, y, w, h, title=None, body=None, fc='#FFFFFF', ec='#94A3B8', lw=0.75,
        title_color='#1F2937', body_color='#374151', title_size=6.5, body_size=5.6,
        pad=0.012, header_fc=None, header_h=None, radius=0.012, align='left'):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f'round,pad=0,rounding_size={radius}',
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(patch)
    if header_fc and header_h:
        hp = FancyBboxPatch(
            (x, y + h - header_h), w, header_h,
            boxstyle=f'round,pad=0,rounding_size={radius}',
            facecolor=header_fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(hp)
        ax.text(x + w / 2 if align == 'center' else x + pad, y + h - header_h / 2,
                title, fontsize=title_size, fontweight='bold', color=title_color,
                ha='center' if align == 'center' else 'left', va='center', zorder=4)
        if body:
            ax.text(x + w / 2 if align == 'center' else x + pad,
                    y + (h - header_h) / 2,
                    body, fontsize=body_size, color=body_color,
                    ha='center' if align == 'center' else 'left', va='center',
                    linespacing=1.32, zorder=4)
    else:
        if title and body:
            ax.text(x + w / 2 if align == 'center' else x + pad, y + h - pad * 1.15,
                    title, fontsize=title_size, fontweight='bold', color=title_color,
                    ha='center' if align == 'center' else 'left', va='top', zorder=4)
            ax.text(x + w / 2 if align == 'center' else x + pad, y + h - pad * 3.1,
                    body, fontsize=body_size, color=body_color,
                    ha='center' if align == 'center' else 'left', va='top',
                    linespacing=1.30, zorder=4)
        elif title:
            ax.text(x + w / 2 if align == 'center' else x + pad, y + h / 2,
                    title, fontsize=title_size, fontweight='bold', color=title_color,
                    ha='center' if align == 'center' else 'left', va='center', zorder=4)


def arrow(ax, x1, y1, x2, y2, color='#475569', lw=0.9, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='-|>,head_length=3.6,head_width=2.1',
        connectionstyle=f'arc3,rad={rad}',
        color=color, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)


def main():
    rv = load_rv()
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(183 * MM, 118 * MM))
        ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

        # ------------------------------------------------------------------
        # PANEL a: End-to-End Anti-Leakage Pipeline & IPW Binary Evaluation
        # ------------------------------------------------------------------
        ax.text(0.008, 0.985, 'a', fontsize=9.0, fontweight='bold', color=OI['DARK'], va='top')
        ax.text(0.028, 0.984, 'End-to-End Pipeline: Lineage Holdout, Nested Cross-Fitting, IPW Binary Learning, and Evaluation',
                fontsize=7.3, fontweight='bold', color=OI['ALL'], va='top')

        # Subtle background band for Panel a
        ax.add_patch(FancyBboxPatch(
            (0.008, 0.615), 0.984, 0.340,
            boxstyle='round,pad=0,rounding_size=0.012',
            facecolor='#F8FAFC', edgecolor='#DCE5EE', linewidth=0.65, zorder=0,
        ))

        y0, bh = 0.635, 0.300
        hh = 0.056

        # Step 1: KTKP Corpus
        box(ax, 0.018, y0, 0.178, bh,
            title='1. KTKP Corpus',
            body=(
                f"{rv['N.analysis']} analysis formulas\n"
                f"  ({rv['N.dosed']} fully dosed)\n"
                f"{rv['N.ktkp.herbs']} KTKP herbs\n"
                f"{rv['N.formula_indications']} unique formula\n"
                f"  indication codes\n"
                f"Gram dose shares $w_h(F)$"
            ),
            fc='#FFFFFF', ec='#94A3B8', header_fc='#E6EEF5', header_h=hh,
            title_color=OI['ALL'], body_size=5.45)

        # Step 2: Lineage Graph & Split
        box(ax, 0.214, y0, 0.212, bh,
            title='2. Lineage Holdout',
            body=(
                f"Variant graph edges:\n"
                f"  • Same base name / gagam affix\n"
                f"  • Herb-set Jaccard ≥ 0.8\n"
                f"→ {rv['N.lineages']} connected lineages\n"
                f"80% Train ({rv['N.train']}) | 20% Test ({rv['N.test']})\n"
                f"CV: 3 seeds × 5 lineage folds"
            ),
            fc='#FFFFFF', ec='#94A3B8', header_fc='#E6EEF5', header_h=hh,
            title_color=OI['ALL'], body_size=5.35)

        # Step 3: Split-First Inner Cross-Fitting
        box(ax, 0.444, y0, 0.205, bh,
            title='3. Split-First Cross-Fitting',
            body=(
                'Each fold split into 5 lineage groups:\n'
                '  [ FIT 3 ]   [ ES 1 ]   [ CAL 1 ]\n'
                'Vocabs (≥5 FIT), R, U, centroids $\\mu_b$:\n'
                '  • FIT group $g$ uses FIT $\\backslash\\{g\\}$\n'
                '  • ES, CAL, held-out use full FIT\n'
                'Zero target leakage into train rows'
            ),
            fc='#FFFFFF', ec='#94A3B8', header_fc='#E6EEF5', header_h=hh,
            title_color=OI['ALL'], body_size=5.30)

        # Step 4: IPW Binary LightGBM
        box(ax, 0.667, y0, 0.165, bh,
            title='4. IPW Binary Model',
            body=(
                'LightGBM binary log-loss\n'
                'All positives ($w_+=1$) +\n'
                '100 sampled negs / formula\n'
                '  $w_- = (N_{\\mathrm{cand}}-n_+)/100$\n'
                'ES: full-cand log-loss\n'
                'Platt calibration on CAL'
            ),
            fc='#FFFFFF', ec=OI['ALL'], lw=0.9, header_fc=OI['ALL'], header_h=hh,
            title_color='#FFFFFF', body_size=5.30)

        # Step 5: Three Tasks & Controls
        box(ax, 0.850, y0, 0.132, bh,
            title='5. Tasks & Audits',
            body=(
                f"T1a: {rv['N.t1.cand.cv.med']} disease codes\n"
                f"T1b: {rv['N.ipc.cand.cv.med']} IPC A61P\n"
                f"T2: {rv['N.t2.cand.cv.med']} herbs + dose\n"
                f"Primary: Label-AUC\n"
                f"2nd: Deviance R²\n"
                f"99× perm · 32 Shapley"
            ),
            fc='#FFFFFF', ec=OI['ALL'], lw=0.9, header_fc='#DCEAF4', header_h=hh,
            title_color=OI['ALL'], body_size=5.25)

        for x_from, x_to in [(0.196, 0.214), (0.426, 0.444), (0.649, 0.667), (0.832, 0.850)]:
            arrow(ax, x_from, y0 + bh * 0.46, x_to, y0 + bh * 0.46, color=OI['ALL'], lw=1.0)

        # ------------------------------------------------------------------
        # PANEL b (Left): Five Information Layers + Baseline
        # ------------------------------------------------------------------
        ax.text(0.008, 0.592, 'b', fontsize=9.0, fontweight='bold', color=OI['DARK'], va='top')
        ax.text(0.028, 0.591, 'Five Information Layers (Color-Matched to Figs. 3–4)',
                fontsize=7.3, fontweight='bold', color=OI['ALL'], va='top')

        layers = [
            ('B1', 'Base (Popularity)', 'Candidate ID + log FIT frequency (Label-AUC = 0.5000 identically)', OI['BASE'], '#F3F4F6', ''),
            ('I', 'Listed Indications', 'Dose-weighted share of herbs listing e (exact code, IPC class, or name)', OI['I'], '#ECFDF5', 'Monograph'),
            ('K', 'Composition', 'T1: cross-fitted cosine match_K(F, e) | T2: multi-hot query indications Q', OI['K'], '#FFFBEB', 'Formula'),
            ('H', 'Herbal Properties', 'H1 nature/taste/meridian (24) · H2 efficacy · H3 part · H4 GBIF taxonomy', OI['H'], '#F0F9FF', 'Label-free'),
            ('R', 'Co-Occurrence', 'Cross-fitted P(h′ | h) across candidate herbs + 3 usage scalars U', OI['R'], '#FDF2F8', 'Label-free'),
            ('C', 'Compounds', 'C1: 27 KTKP compound classes · C2: 2,048-bit PubChem Morgan FP', OI['C'], '#EFF6FF', 'Label-free'),
        ]

        lx, lw_box = 0.008, 0.482
        top_y = 0.556
        row_h = 0.078
        gap = 0.011
        for i, (code, name, desc, col, bg, tag) in enumerate(layers):
            yy = top_y - (i + 1) * row_h - i * gap
            # Card background
            ax.add_patch(FancyBboxPatch(
                (lx, yy), lw_box, row_h,
                boxstyle='round,pad=0,rounding_size=0.009',
                facecolor=bg, edgecolor=col, linewidth=0.8, zorder=2,
            ))
            # Left color pill
            ax.add_patch(FancyBboxPatch(
                (lx + 0.006, yy + 0.011), 0.042, row_h - 0.022,
                boxstyle='round,pad=0,rounding_size=0.007',
                facecolor=col, edgecolor='none', zorder=3,
            ))
            ax.text(lx + 0.027, yy + row_h / 2, code, fontsize=6.7, fontweight='bold',
                    color='#FFFFFF', ha='center', va='center', zorder=4)
            ax.text(lx + 0.058, yy + row_h - 0.015, name, fontsize=6.1, fontweight='bold',
                    color=OI['DARK'], ha='left', va='top', zorder=4)
            if tag:
                ax.text(lx + lw_box - 0.010, yy + row_h - 0.015, tag, fontsize=5.1, fontweight='bold',
                        color=col, ha='right', va='top', zorder=4)
            ax.text(lx + 0.058, yy + 0.015, desc, fontsize=5.25, color='#374151',
                    ha='left', va='bottom', zorder=4)

        # ------------------------------------------------------------------
        # PANEL c (Right): Candidate-Specific Matching Representation & Ladder
        # ------------------------------------------------------------------
        ax.text(0.512, 0.592, 'c', fontsize=9.0, fontweight='bold', color=OI['DARK'], va='top')
        ax.text(0.532, 0.591, 'Candidate-Specific Matching Geometry & Experimental Designs',
                fontsize=7.3, fontweight='bold', color=OI['ALL'], va='top')

        ax.add_patch(FancyBboxPatch(
            (0.512, 0.032), 0.480, 0.524,
            boxstyle='round,pad=0,rounding_size=0.012',
            facecolor='#F8FAFC', edgecolor='#DCE5EE', linewidth=0.65, zorder=0,
        ))

        # Top sub-box: Task 1 representation
        box(ax, 0.525, 0.365, 0.454, 0.175,
            title='Task 1 (Formula F → Candidate Indication e): Cosine Matching',
            body=(
                '1. Dose-weighted formula profile per block $b \\in \\{\\mathrm{H}_1\\text{–}\\mathrm{H}_4, \\mathrm{R}, \\mathrm{C}_1, \\mathrm{C}_2\\}$:\n'
                '     $p_b(F) = [\\Sigma_h\\, w_h(F)\\,v_b(h)] / c_b(F)$,   coverage $c_b(F) = \\Sigma_{h\\,\\mathrm{has}\\,b}\\, w_h(F)$\n'
                '2. Cross-fitted indication centroid $\\mu_b(e) =$ mean $p_b(F\')$ over FIT $\\backslash\\{g\\}$\n'
                '3. Candidate feature: $\\mathrm{match}_b(F,e) = \\cos(p_b(F), \\mu_b(e))$  (B3: 4 cols → Full: 22 cols)'
            ),
            fc='#FFFFFF', ec=OI['ALL'], lw=0.75, header_fc='#E6EEF5', header_h=0.042,
            title_color=OI['ALL'], body_size=5.20)

        # Middle sub-box: Task 2 representation
        box(ax, 0.525, 0.218, 0.454, 0.128,
            title='Task 2 (Indication Set Q → Candidate Herb h & Dose Share)',
            body=(
                '• Candidate herb $h$ carries own block vectors $v_b(h)$ + query-to-herb cosine:\n'
                '    $\\cos(v_b(h), \\nu_b(Q))$,  where $\\nu_b(Q) = \\mathrm{mean}_{e \\in Q}\\,\\mu_b(e)$ (cross-fitted on FIT)\n'
                '• Conditional dose model: predicts log relative share $\\log\\tilde{w}_h$ (softmax-normalized)'
            ),
            fc='#FFFFFF', ec='#94A3B8', lw=0.75, header_fc='#EDF2F7', header_h=0.040,
            title_color=OI['DARK'], body_size=5.20)

        # Bottom sub-box: Primary Ladder & 32-Subset Shapley / Controls
        box(ax, 0.525, 0.048, 0.454, 0.152,
            title='Hypothesis Tests & Order-Free Controls',
            body=(
                '• Q1 (Monograph): B2 (+I) vs B1    |    Q2 (Additions over B3): B3+{H, R, C} vs B3\n'
                '• Verdict rule: 95% lineage-cluster bootstrap CI (2,000 draws) > 0 in BOTH CV & Test\n'
                '• Permutation control: 99 herb-vector shuffles within FIT herbs (CV seed 0)\n'
                '• Order-free dominance: All $2^5 = 32$ subsets of {I, K, H, R, C} → Shapley values'
            ),
            fc='#FFFFFF', ec='#94A3B8', lw=0.75, header_fc='#EDF2F7', header_h=0.040,
            title_color=OI['DARK'], body_size=5.20)

        # Clean vertical bracket connecting all 5 layers (I..C) into Panel c
        bx = 0.497
        ax.plot([0.490, bx, bx, 0.490], [0.467, 0.467, 0.071, 0.071], color='#64748B', lw=0.9, zorder=3)
        arrow(ax, bx, 0.415, 0.523, 0.415, color='#475569', lw=0.95)
        arrow(ax, bx, 0.282, 0.523, 0.282, color='#475569', lw=0.95)

        fig.savefig(OUT / 'fig1_overview_1204.pdf')
        fig.savefig(OUT / 'fig1_overview_1204.png')
        plt.close(fig)
        print('Wrote', OUT / 'fig1_overview_1204.pdf')


if __name__ == '__main__':
    main()
