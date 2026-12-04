#!/usr/bin/env python3
"""Learning-curve figures of the report stage (DESIGN 6-1), drawn from the curve files of CV seed 0 fold 0 (INTERFACE.md, curves/<model>.tsv).

One figure per set of models, 183 mm wide, one panel per model on a grid, boosting round on a log axis. Lines: the fitting rows (the sampled
candidates the model was trained on, weighted; LightGBM's own binary log loss on the training Dataset, or the L2 of the dose regression), the
early-stopping group (the stopping measure: the binary log loss over all candidates) and the held-out fold (the same over all candidates; recorded at
the round counts of simple_run.CURVE_AT and at the chosen
rounds); vertical lines at the round the training rule (patience 100) kept and, for the ranking models, the round patience 50 would have kept. Data and labels only.
    learning_curves_t1, learning_curves_t1_secondary, learning_curves_t1_raw, learning_curves_t2   binary log loss (nats per row) of the ranking models (t1_raw: the two raw-structure models, two panels)
    dose_curves_t2                                                          L2 of the dose regression (log dose share)
Each as png and pdf under <task folder>/figures/. The files are not committed (the user approves figures first).
"""
import math

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

WIDTH_MM, DPI, NCOL = 183, 300, 4
PANEL_H, FOOT = 1.5, 0.85                                               # inches per row of panels; below the panels: round labels and the legend
LINES = dict(fit=('#7a7a7a', 0.6, None), es=('#0072B2', 0.8, None), heldout=('#D55E00', 0.9, 'o'))     # Okabe-Ito blue and vermillion, grey
LABEL = dict(rank=dict(fit='fitting rows (sampled candidates, weighted; level not comparable to the other two)', es='early-stopping group (all candidates)',
                       heldout='held-out fold (all candidates)', y='binary log loss (nats per row)'),
             dose=dict(fit='fitting rows', es='early-stopping rows', heldout='held-out rows', y='L2 of the log dose share'))
STYLE = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 6.5, 'axes.labelsize': 6.5,
         'axes.titlesize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6.5, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5,
         'ytick.major.width': 0.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'pdf.fonttype': 42, 'savefig.dpi': DPI}


def draw(stem, models, curves, rounds, part, folder):
    """The figure of `models` (panel order), part 'rank' (binary log loss) or 'dose' (L2), written as <folder>/<stem>.png and .pdf.
    curves: {model: DataFrame of curves/<model>.tsv (columns part, round, fit, es, heldout)}; rounds: {model: (patience-100 round, patience-50 round or None)}.
    Returns the Figure (the caller closes it)."""
    lab, n = LABEL[part], len(models)
    nrow = math.ceil(n / NCOL)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(nrow, NCOL, figsize=(WIDTH_MM / 25.4, PANEL_H * nrow + FOOT), sharex=True, squeeze=False,
                                 gridspec_kw=dict(left=0.075, right=0.995, top=0.965, bottom=FOOT / (PANEL_H * nrow + FOOT), wspace=0.42, hspace=0.38))
        for ax in axes.flat[n:]:
            ax.set_visible(False)
        for ax, m in zip(axes.flat, models):
            c = curves[m][curves[m].part == part].sort_values('round')
            for key, (color, lw, marker) in LINES.items():
                d = c.dropna(subset=[key])
                ax.plot(d['round'], d[key], color=color, lw=lw, marker=marker, ms=1.8, mew=0, clip_on=True)
            p100, p50 = rounds[m]
            ax.axvline(p100, color='black', lw=0.6)
            if p50 is not None:
                ax.axvline(p50, color='black', lw=0.6, ls=(0, (3, 2)))
            ax.set_xscale('log')
            ax.set_xlim(0.8, max(c['round'].max(), 10) * 1.25)
            ticks = [t for t in (1, 10, 100, 1000, 10000) if t <= c['round'].max()]       # a curve is 1,000 rounds long or longer (to the stop, at most the cap 10,000)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f'{t:,}' for t in ticks])
            ax.minorticks_off()
            ax.set_title(m, loc='left', pad=2)
            ax.spines[['top', 'right']].set_visible(False)
        for col in range(NCOL):
            shown = [ax for ax in axes[:, col] if ax.get_visible()]
            if shown:
                shown[-1].set_xlabel('boosting round')
                shown[-1].tick_params(labelbottom=True)              # the lowest panel of a column carries the round labels, also when the grid's last row is partly empty
                for ax in axes[:, col]:
                    if ax.get_visible() and ax is not shown[-1]:
                        ax.tick_params(labelbottom=False)
        for ax in axes[:, 0]:
            ax.set_ylabel(lab['y'])
        fig.canvas.draw()                                       # a tick label of the last column ("1,000", "10,000") or a title of a one-row grid can hang over the figure's edge and be cut:
        gs, w, h = axes[0, 0].get_gridspec(), fig.bbox.width, fig.bbox.height          # take the overhang from the grid's right and top margin (the axes' tight boxes), plus two points
        boxes = [ax.get_tightbbox(fig.canvas.get_renderer()) for ax in axes.flat if ax.get_visible()]
        right, top = max(b.x1 for b in boxes) - w, max(b.y1 for b in boxes) - h
        if right > 0:
            gs.update(right=gs.right - (right + 2 * fig.dpi / 72) / w)
        if top > 0:
            gs.update(top=gs.top - (top + 2 * fig.dpi / 72) / h)
        handles = [Line2D([], [], color=LINES[k][0], lw=LINES[k][1], marker=LINES[k][2], ms=2.4, mew=0) for k in LINES]
        handles += [Line2D([], [], color='black', lw=0.6), Line2D([], [], color='black', lw=0.6, ls=(0, (3, 2)))] if part == 'rank' else [Line2D([], [], color='black', lw=0.6)]
        labels = [lab[k] for k in LINES] + (['patience-100 round', 'patience-50 round'] if part == 'rank' else ['patience-100 round'])
        fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.4)
        folder.mkdir(parents=True, exist_ok=True)
        for ext in ('png', 'pdf'):
            fig.savefig(folder / f'{stem}.{ext}')
    return fig
