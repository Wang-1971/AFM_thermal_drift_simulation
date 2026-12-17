# Attribution

This project (SimuScan-Drift) is an add-on for thermal-drift augmentation and
CPU fine-tuning built on top of the SimuScan-AFMtools data and model format.
It does not copy or redistribute SimuScan's datasets or weights; it reads them
from a local clone supplied by the user.

## Upstream project

- Repository: <https://github.com/Rmillansol/SimuScan-AFMtools>
- Author: Ruben Millan-Solsona
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Paper: Millan-Solsona, R. et al. (2025), *SimuScan: Label-Free Deep Learning
  for Autonomous AFM*, <https://doi.org/10.21203/rs.3.rs-7724735/v1>

## Upstream data and weights

- AFM Image Dataset: <https://doi.org/10.5281/zenodo.17037229>
- Trained model weights: <https://doi.org/10.5281/zenodo.17179725>
- SimuScan synthetic data generator: <https://doi.org/10.5281/zenodo.17957102>

If you use the datasets, weights, or this workflow in a publication, cite the
SimuScan paper and follow the CC BY 4.0 attribution requirements.

## Local additions

The drift bank is generated from `afm_thermal_digital_twin` (the local thermal
drift project in this workspace). The rest of the code in this folder is an
original add-on implementing drift augmentation, label transformation, dataset
construction, CPU fine-tuning adapters, evaluation, and the demo.
