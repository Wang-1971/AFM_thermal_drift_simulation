from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(
    nbf.v4.new_markdown_cell(
        "# Phase 3A.2 — Measurement-aware adaptive forecasting for AFM thermal drift\n\n"
        "This notebook consumes the executed Phase 3A.2 artifacts under "
        "`results/phase3a2/`. The study is synthetic. The sealed Phase 3 "
        "confirmation protocols were not accessed. No neural network was trained, "
        "no scan correction was implemented, and Phase 3B/3C were not started.\n\n"
        "The primary trajectory metric is the original pixel-time XY RMSE. The "
        "Phase 3A.1 results are preserved and reproduced by the Phase 3A.2 audit."
    )
)

intro_code = """from pathlib import Path
import json
import numpy as np
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().resolve()
if not (ROOT / 'results' / 'phase3a2').exists():
    ROOT = ROOT.parent
RES = ROOT / 'results' / 'phase3a2'
print('Project:', ROOT)
print('Phase 3A.2 results:', RES)
comparisons = pd.read_csv(RES / 'statistics' / 'comparison_summary.csv')
acceptance = pd.read_csv(RES / 'statistics' / 'rule_acceptance_summary.csv')
regimes = pd.read_csv(RES / 'statistics' / 'operating_regimes.csv')
risk = pd.read_csv(RES / 'statistics' / 'risk_coverage.csv')
application = json.loads((RES / 'application' / 'application_summary.json').read_text())
audit = json.loads((RES / 'audit' / 'phase3a2_audit.json').read_text())
design = json.loads((RES / 'design_frozen.json').read_text())
print('Selected acceptance rule:', design['selected_acceptance_rule'])
print('A1 reproduction pass:', audit['phase3a1_reproduction']['reproduction_pass'])
print('Original 3A results unchanged:', audit['preservation']['original_phase3a_outputs_preserved'])
print('Sealed protocols accessed:', audit['preservation']['sealed_protocols_accessed'])"""
cells.append(nbf.v4.new_code_cell(intro_code))

cells.append(
    nbf.v4.new_markdown_cell(
        "## Primary and safety comparisons\n\n"
        "The primary F2/F0 strong-mismatch comparison is positive on average but "
        "heterogeneous across groups. The F3/F1 stable-nominal comparison is "
        "neutral/slightly negative. The matched-base F2 comparison is a negative "
        "safety control."
    )
)
primary_code = """cols = ['comparison','label','n_groups','mean_baseline_nm','mean_candidate_nm','mean_improvement_nm','median_improvement_nm','win_fraction','worst_group_degradation_nm','group_ci_low_nm','group_ci_high_nm','instrument_cluster_ci_low_nm','instrument_cluster_ci_high_nm']
display(comparisons[cols].round(4))"""
cells.append(nbf.v4.new_code_cell(primary_code))

cells.append(
    nbf.v4.new_markdown_cell(
        "## Acceptance and application diagnostics\n\n"
        "The Phase 3A.1 A1 acceptance rule was preserved after development-only rule "
        "selection. The F3 prior-initialized online method accepted rarely; its "
        "accepted updates were worse than fallback. Image metrics use the declared M3 "
        "Z fallback because Z is never observed."
    )
)
app_code = """display(acceptance.round(4))
print('Image rows:', application['n_image_rows'])
print('Mean image RMSE (nm):', application['mean_image_rmse_nm'])
print('Mean Z fallback RMSE (nm):', application['mean_z_rmse_m3_fallback_nm'])
print('Mean feature-localization proxy (nm):', application['mean_feature_localization_proxy_nm'])
print('Note:', application['note'])"""
cells.append(nbf.v4.new_code_cell(app_code))

cells.append(
    nbf.v4.new_markdown_cell(
        "## Figures\n\nThe twelve required Phase 3A.2 figures are generated from "
        "measured benchmark outputs. Operating-regime cells that were not sampled are "
        "marked as gaps; they are not interpolated."
    )
)
figs = [
    "figP3A2_01_measurement_timeline.png",
    "figP3A2_02_error_vs_interval.png",
    "figP3A2_03_error_vs_latency.png",
    "figP3A2_04_history_duration_count.png",
    "figP3A2_05_offline_vs_online.png",
    "figP3A2_06_instrument_stability.png",
    "figP3A2_07_operating_regimes.png",
    "figP3A2_08_acceptance_risk_coverage.png",
    "figP3A2_09_group_stability.png",
    "figP3A2_10_pixel_equivalent_image.png",
    "figP3A2_11_safety_controls.png",
    "figP3A2_12_method_selection.png",
]
fig_code = "figs = " + repr(figs) + "\nfor filename in figs:\n    display(Image(filename=str(RES / 'figures' / filename), width=900))\n    print(filename)"
cells.append(nbf.v4.new_code_cell(fig_code))

cells.append(
    nbf.v4.new_markdown_cell(
        "## Decision categories\n\nThe decision categories answer the seven questions "
        "in the Phase 3A.2 specification. They are evidence categories, not universal "
        "performance guarantees."
    )
)
decision_code = """decisions = pd.DataFrame([
    ('Offline calibration sufficient for stable instruments','SUPPORTED'),
    ('Online adaptation adds value under observed parameter change','CONDITIONAL'),
    ('Measurement availability required','CONDITIONAL'),
    ('Protection under matched/weak mismatch','CONDITIONAL'),
    ('Meaningful at AFM imaging scales','INSUFFICIENT EVIDENCE'),
    ('Further machine learning justified','NOT SUPPORTED'),
    ('Proceed to separately authorized validation / scan correction','CONDITIONAL'),
], columns=['Question','Evidence category'])
display(decisions)
print('No neural network, scan correction, active feedback, or sealed protocol access was used.')"""
cells.append(nbf.v4.new_code_cell(decision_code))

nb.cells = cells
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
path = Path("notebooks/05_phase3a2_measurement_adaptive.ipynb")
path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(path))
print("written", path)
