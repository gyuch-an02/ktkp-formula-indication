# What Predicts Documented Formula–Indication Associations?

**A Multi-Label Decomposition of Listed Indications, Composition, Herbal Properties, Co-Occurrence, and Compounds in the Korean Traditional Knowledge Portal (KTKP)**

Minseo Kang & Gyuchan An (December 4, 2026)

📄 **Final Report (PDF):** [`manuscript/report_1204.pdf`](manuscript/report_1204.pdf)  
📝 **LaTeX Source:** [`manuscript/report_1204.tex`](manuscript/report_1204.tex)

---

## Overview

Across **18,138** multi-herb prescriptions (**7,100** variant lineages) in the Korean Traditional Knowledge Portal (KTKP), we decompose what predicts documented formula–indication associations across five information layers—monograph listed indications (**I**), formula composition (**K**), classical herbal properties and taxonomy (**H**), cross-formula co-occurrence and usage (**R**), and uncurated chemical compounds (**C**).

To prevent variant leakage, eliminate popularity inflation, and align optimization with incomplete positive–unlabeled multi-label records, the pipeline enforces:
- **Strict lineage holdout** (80/20 train/test over connected components of name/affix/Jaccard $\ge 0.8$ variants) and **nested leave-one-group-out cross-fitting**;
- **Inverse-probability-weighted (IPW) binary log-likelihood** (`objective=binary`) with unweighted full-candidate early stopping;
- **Label-AUC** (macro candidate-level ROC AUC; popularity baseline $\text{B1} = 0.5000$ identically) as the primary metric and B1-referenced **Deviance $R^2$** as secondary;
- **Dual disease granularity** (atomic KTKP disease codes vs. WIPO IPC A61P therapeutic subclasses), **exhaustive $2^5 = 32$-subset Shapley order decomposition**, **99-replicate herb-vector permutation controls**, **base-versus-within log-loss decomposition**, **TreeSHAP attributions**, and **descriptive error/case studies**.

![Study background and leakage-blocked multi-label decomposition pipeline](manuscript/figures/fig1_overview_1204.png)

![Claim 1: Label-AUC grouped bars and 99-replicate herb-vector permutation null distributions](manuscript/figures/fig2_claim1_1204.png)

---

## Headline Results (Held-Out Test Set)

| Prediction Setting | Full Model Label-AUC | `+H vs B3` ($\Delta$Label-AUC) | `+R vs B3` ($\Delta$Label-AUC) | `+C vs B3` ($\Delta$Label-AUC) | C Permutation $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Task 1a: Atomic disease codes** | `0.7218` | `+0.0180` ($p=0.01$) | `+0.0306` ($p=0.01$) | `-0.0036` (fails CI) | not run |
| **Task 1b: WIPO IPC A61P classes** | `0.7002` | `+0.0172` ($p=0.01$) | `+0.0292` ($p=0.01$) | `+0.0102` (fails perm) | `0.30` |
| **Task 2: Candidate herbs** | `0.6609` | `+0.0533` ($p=0.01$) | `+0.0437` ($p=0.01$) | `-0.0053` (fails CI) | `0.01` (CI $\le 0$) |

Key structural findings from the 32-subset Shapley decomposition and diagnostics:
1. **Herbal properties match composition:** At disease-code resolution, label-free **H** (`+0.1650` first; Shapley `+0.0611`) matches direct formula composition **K** (`+0.1627` first; Shapley `+0.0591`), driven by nature/taste/meridian ($\text{H}_1$) and efficacy terms ($\text{H}_2$).
2. **Resolution reversal for monograph indications:** Aggregating synonymous disease codes into IPC A61P classes quadruples **I**'s Shapley contribution (`+0.0124` $\to$ `+0.0502`), making **I** the single largest contributor.
3. **Portal compounds are redundant, not uninformative:** **C** adds `+0.0956` when entered first at the disease-code level, but drops to `-0.0001` when entered last; residual log-loss gains arise from base calibration (Task 1) or common-vs-rare candidate cancellation in CV only (Task 2).

---

## Repository Structure

```text
.
├── experiments/ktkp_rules/
│   ├── run_all.sh                 # End-to-end deterministic pipeline driver
│   ├── simple_run.py              # IPW binary LightGBM training, tuning, CV/test scoring
│   ├── simple_features.py         # Cross-fitted matching cosines, Label-AUC, Deviance R²
│   ├── simple_summary.py          # Lineage-cluster bootstrap CIs, contrasts, Shapley tables
│   ├── simple_report.py           # Provenance-stamped Markdown report builder
│   ├── perm99.py                  # 99-replicate herb-vector permutation controls
│   ├── logloss_parts.py           # Base vs. within log-loss decomposition across frequency thirds
│   ├── simple_shap.py             # Exact binary TreeSHAP log-odds attribution
│   ├── case_study.py              # Hard-lineage error audit & outside-union top-10 recoveries
│   ├── feedback_plots.py          # Scale, order-effects, and cutoff sensitivity figures
│   ├── DESIGN.md / PROTOCOL.md    # Pre-registered design and verification protocol
│   └── results/                   # Archived summary TSV tables, reports, and vector plots
├── data/ktkp_api/tables/
│   └── coverage_summary.json      # Summary metadata for corpus counts
└── manuscript/
    ├── report_1204.tex            # Final report LaTeX source (zero hand-typed numbers)
    ├── report_1204.pdf            # Compiled 18-page final report
    ├── make_numbers_1204.py       # Auto-generates all 8,579 LaTeX macros from result TSVs
    ├── numbers_1204.tex           # Generated numerical macros
    ├── references.bib             # Bibliography
    └── figures/
        ├── fig1_overview_1204.py  # Generates Figure 1 (true-vector pipeline + spot illustrations)
        ├── assets/                # Isolated botanical & anatomical spot illustrations
        ├── fig2_claim1_1204.py    # Generates Figure 2 (Claim 1: bars + 99x permutation rainclouds)
        ├── fig3_claim2_1204.py    # Generates Figure 3 (Claim 2: 32-subset CI ribbons & Shapley slopegraph)
        ├── fig4_claim3_1204.py    # Generates Figure 4 (Claim 3: TreeSHAP, Base/Within log-loss, hard lineages)
        ├── fig5_dose_cases_1204.py # Generates Figure 5 (Task 2 dose shares, design sensitivities, outside-union cases)
        ├── data/perm99_replicates.tsv  # Archived 99-replicate permutation null draws
        └── *.{pdf,png}
```

---

## Reproducing the Report and Figures

All tables, numbers, and figures in the report can be regenerated directly from the archived result TSV files without retraining:

```bash
# 1. Regenerate all 8,579 numerical macros from experiments/ktkp_rules/results/
python3 manuscript/make_numbers_1204.py

# 2. Regenerate main figures (requires matplotlib + numpy)
python3 manuscript/figures/fig1_overview_1204.py
python3 manuscript/figures/fig2_claim1_1204.py
python3 manuscript/figures/fig3_claim2_1204.py
python3 manuscript/figures/fig4_claim3_1204.py
python3 manuscript/figures/fig5_dose_cases_1204.py

# 3. Compile the final report PDF (requires XeLaTeX + BibTeX)
cd manuscript
xelatex report_1204.tex && bibtex report_1204 && xelatex report_1204.tex && xelatex report_1204.tex
```

To re-run the full training, permutation, and diagnostic pipeline from raw KTKP OpenAPI snapshots, place the downloaded KTKP tables under `data/ktkp_api/tables/` and run `bash experiments/ktkp_rules/run_all.sh`. Large intermediate prediction arrays and trained LightGBM boosters are excluded from this repository to keep the checkout lightweight.

---

## Notes & Scope

This study analyzes documented associations in the Korean Traditional Knowledge Portal (KTKP) literary corpus. Predictive performance reflects structural regularities of historical prescription records and does not constitute clinical proof of efficacy or pharmacological synergy.
