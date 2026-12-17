from pathlib import Path

import nbformat as nbf


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


nb = nbf.v4.new_notebook()
cells = [
    markdown(
        "# Phase 3A.3 — Prior-aware online update gating\n\n"
        "This notebook consumes the executed Phase 3A.3 artifacts under "
        "`results/phase3a3/`. It is a **negative result**: the development-selected "
        "gate `F3_prior_gate` failed the independent evaluation, F1 is retained, "
        "and Phase 3C is paused.\n\n"
        "Synthetic study. No sealed protocol was accessed. No neural network, "
        "scan correction, active feedback, Ridge re-screen, or Phase 3B/3C "
        "execution was performed."
    ),
    code(
        "from pathlib import Path\n"
        "import json\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "from IPython.display import Image, display\n\n"
        "ROOT = Path.cwd().resolve()\n"
        "if not (ROOT / 'results' / 'phase3a3').exists():\n"
        "    ROOT = ROOT.parent\n"
        "RES = ROOT / 'results' / 'phase3a3'\n"
        "stats = json.loads((RES / 'statistics' / 'statistics_summary.json').read_text())\n"
        "decision = json.loads((RES / 'statistics' / 'decision.json').read_text())\n"
        "historical = json.loads((RES / 'audit' / 'historical_phase3a2_recheck.json').read_text())\n"
        "design = json.loads((RES / 'design_frozen.json').read_text())\n"
        "precision = json.loads((RES / 'pilot' / 'precision_plan.json').read_text())\n"
        "verification = json.loads((RES / 'verification' / 'phase3a3_verification.json').read_text())\n"
        "print('Project:', ROOT)\n"
        "print('Selected gate:', design['selected_gate_rule'])\n"
        "print('Candidate:', design['selected_candidate'])\n"
        "print('Evaluation design:', design['evaluation_design'])\n"
        "print('Candidate pass:', decision['candidate_pass'])\n"
        "print('F1 retained; Phase 3C paused:', decision['decision_categories']['q7_ready_for_independent_validation'])"
    ),
    markdown(
        "## Historical Phase 3A.2 recheck\n\n"
        "All numbers are recomputed from unrounded Phase 3A.2 per-group/per-run "
        "artifacts; the Phase 3A.2 simulation was not rerun."
    ),
    code(
        "print('Recomputed comparisons:', historical['n_comparisons_recomputed'])\n"
        "print('All reported means reproduced:', historical['all_reported_means_reproduced'])\n"
        "print('A2 crossed group design:', historical['shared_random_factors']['n_groups'], 'groups;', "
        "historical['shared_random_factors']['n_instruments'], 'instruments;', "
        "historical['shared_random_factors']['n_protocols'], 'programs')\n"
        "print('F3/A1 acceptance:', historical['f3_a1_acceptance']['n_accepted'], '/', "
        "historical['f3_a1_acceptance']['n_runs'], '=', round(historical['f3_a1_acceptance']['acceptance_rate'], 4))\n"
        "print('Matched RMSE:', historical['f0_f1_base_provenance']['matched']['mean_rmse_nm'])"
    ),
    markdown(
        "## Frozen design and development selection\n\n"
        "The gate was selected on 6 development groups only; the 30-group "
        "evaluation used new instruments and new E1–E5 programs. The design was "
        "frozen with a hash manifest before evaluation."
    ),
    code(
        "print('Candidate gates:', list(design['gate_rules'].keys()))\n"
        "print('Selected gate rule:', design['selected_gate_rule'])\n"
        "print('Precision n_required:', precision['n_required'])\n"
        "print('Evaluation groups:', precision['evaluation_n_groups'], '; instruments:', "
        "precision['evaluation_n_instruments'], '; augmented:', precision['augmented'])\n"
        "display(pd.read_csv(RES / 'pilot' / 'acceptance_gate_selection.csv')[[\n"
        "    'rule_name','primary_mean_improvement_nm','primary_ci_low_nm','primary_ci_high_nm',\n"
        "    'primary_coverage','max_safety_degradation_nm','safety_pass','tail_pass','eligible','selected'\n"
        "]].round(4))"
    ),
    markdown(
        "## Primary benefit and safety\n\n"
        "The candidate is negative and all three safety layers fail. The F1 "
        "default is retained."
    ),
    code(
        "p = stats['primary']\n"
        "primary = p['summary']\n"
        "print('Primary F3_prior_gate vs F1:')\n"
        "for key in ['mean_baseline_nm','mean_candidate_nm','mean_improvement_nm','median_improvement_nm',\n"
        "            'group_ci_low_nm','group_ci_high_nm','win_count','tie_count','degraded_count',\n"
        "            'worst_group_improvement_nm','fraction_degradation_gt_0p05']:\n"
        "    print(' ', key, primary.get(key))\n"
        "print('F3/A1 reference:', p['f3_reference']['mean_improvement_nm'], p['f3_reference']['group_ci_low_nm'], p['f3_reference']['group_ci_high_nm'])\n"
        "display(pd.DataFrame(stats['safety'])[[\n"
        "    'safety_layer','n_groups','mean_degradation_nm','degradation_upper_95_nm',\n"
        "    'max_allowed_degradation_nm','safety_pass','f1_vs_base_gap_nm','candidate_vs_base_gap_nm'\n"
        "]].round(4))"
    ),
    markdown(
        "## Acceptance and error-update cost\n\n"
        "Accepted/fallback errors are subset means over the 360 primary run-to-run "
        "frame run-measurements."
    ),
    code(
        "acc = stats['accepted']\n"
        "print('Candidate acceptance:', acc['n_accepted'], '/', acc['n_total'], '=', round(acc['candidate_acceptance_rate'], 4))\n"
        "print('F3 acceptance:', acc['f3_acceptance_rate'])\n"
        "print('Accepted candidate vs F1:', acc['accepted']['mean_candidate_rmse_nm'], acc['accepted']['mean_f1_rmse_nm'], 'improvement', acc['accepted']['mean_improvement_vs_f1_nm'])\n"
        "print('Harmful frequency:', acc['accepted']['harmful_frequency'], 'magnitude:', acc['accepted']['mean_harmful_magnitude_nm'])\n"
        "print('Gate-rejected F3-accepted:', acc['gate_rejected_f3_accepted']['n'], 'mean F3/F1:', acc['gate_rejected_f3_accepted']['mean_f3_rmse_nm'], acc['gate_rejected_f3_accepted']['mean_f1_rmse_nm'])\n"
        "print('All predictions net benefit vs F1:', acc['all_predictions']['net_benefit_vs_f1_nm'])\n"
        "print('F3 net benefit vs F1:', acc['all_predictions']['net_benefit_f3_vs_f1_nm'])\n"
        "display(pd.DataFrame([\n"
        "    ['F1 vs F0 matched', stats['f1_default_evidence']['f1_vs_f0_stable_levels']['matched']['mean_improvement_nm']],\n"
        "    ['F1 vs F0 weak', stats['f1_default_evidence']['f1_vs_f0_stable_levels']['weak']['mean_improvement_nm']],\n"
        "    ['F1 vs F0 nominal', stats['f1_default_evidence']['f1_vs_f0_stable_levels']['nominal']['mean_improvement_nm']],\n"
        "    ['F1 vs F0 stronger', stats['f1_default_evidence']['f1_vs_f0_stable_levels']['stronger']['mean_improvement_nm']],\n"
        "], columns=['F1 default evidence','Mean improvement (nm)']).round(4))"
    ),
    markdown("## Decision categories"),
    code(
        "display(pd.DataFrame([\n"
        "    ['F1 suitable default', decision['decision_categories']['q1_f1_suitable_default']],\n"
        "    ['Update worthwhile', decision['decision_categories']['q2_when_update_worthwhile']],\n"
        "    ['Matched/weak protected', decision['decision_categories']['q3_matched_weak_protected']],\n"
        "    ['Measurement sufficient', decision['decision_categories']['q4_measurement_information_sufficient']],\n"
        "    ['Cross-instrument/program', decision['decision_categories']['q5_generalize_instruments_programs']],\n"
        "    ['Further ML justified', decision['decision_categories']['q6_further_machine_learning']],\n"
        "    ['Ready for independent validation', decision['decision_categories']['q7_ready_for_independent_validation']],\n"
        "], columns=['Question','Evidence category']))\n"
        "print('Phase 3C paused; no candidate passed.')\n"
        "print('No sealed protocol, neural network, scan correction, or Phase 3B/3C execution.')"
    ),
    markdown(
        "## Figures\n\n"
        "The development risk-coverage curves use the pilot; the independent "
        "evaluation is shown only at the frozen operating point. Pixel-equivalent "
        "conversion is not a registration-accuracy claim."
    ),
    code(
        "figs = [\n"
        "    'figP3A3_01_development_risk_coverage.png',\n"
        "    'figP3A3_02_group_paired_benefit.png',\n"
        "    'figP3A3_03_change_type_measurement_mode.png',\n"
        "    'figP3A3_04_safety_controls.png',\n"
        "    'figP3A3_05_instrument_protocol_sensitivity.png',\n"
        "    'figP3A3_06_accepted_subset.png',\n"
        "    'figP3A3_07_gate_diagnostics.png',\n"
        "    'figP3A3_08_decision_evidence.png',\n"
        "    'figP3A3_09_f1_default_evidence.png',\n"
        "    'figP3A3_10_pixel_equivalent.png',\n"
        "]\n"
        "for filename in figs:\n"
        "    display(Image(filename=str(RES / 'figures' / filename), width=900))\n"
        "    print(filename)"
    ),
    markdown(
        "## Verification and stop\n\n"
        "The final test counts and the deliberate sealed-readability deselection are "
        "recorded in `phase3a3_verification.json`. The sealed readability test is "
        "preserved and not executed."
    ),
    code(
        "print('Historical files unchanged:', json.loads((RES / 'audit' / 'phase3a3_audit.json').read_text())['preservation']['historical_unchanged'])\n"
        "print('Cache equivalent:', json.loads((RES / 'audit' / 'phase3a3_audit.json').read_text())['cache_audit']['history_aware_temperature_cache']['cached_vs_uncached_equivalent'])\n"
        "print('Evaluation complete marker:', (RES / 'evaluation_complete.json').exists())\n"
        "print('Sealed protocols accessed:', verification['scope']['sealed_protocols_accessed'])\n"
        "print('Phase 3C executed:', verification['scope']['phase3c_executed'])\n"
        "print('Final test record:', verification.get('test_result', {}).get('status'))\n"
        "print('Stop after Phase 3A.3; Phase 3C paused.')"
    ),
]
nb.cells = cells
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {"name": "python", "version": "3.14"}
path = Path("notebooks/06_phase3a3_prior_gate.ipynb")
path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, str(path))
print("written", path)
