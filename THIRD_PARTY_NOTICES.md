# Third-party notices

## synth-afm

- **Project:** [elkins-lab/synth-afm](https://github.com/elkins-lab/synth-afm)
- **Author:** George Elkins and the Elkins lab
- **License:** MIT, as declared in the upstream README and `pyproject.toml` at the time of review.
- **Use here:** [`docs/assets/js/structure-kernel.js`](docs/assets/js/structure-kernel.js)
  adapts the spherical-tip, log-sum-exp height kernel, the smoothness constant
  and the van der Waals radii table for a dependency-free browser port.
- **Not included:** the original Python/JAX package, its fitting and gradient
  machinery, scanning-lag movies, molecular dynamics, force maps or substrate
  tilt.
- **Source accessed:** 2026-12-17.

The upstream repository contained no standalone `LICENSE` file at the time of
review; the MIT identification above comes from its repository metadata.

## RCSB PDB 1AEI

- **Sample file:** [`docs/assets/data/structures/1AEI.pdb`](docs/assets/data/structures/1AEI.pdb)
- **Source:** [RCSB PDB 1AEI](https://www.rcsb.org/structure/1AEI), downloaded
  unmodified from `https://files.rcsb.org/download/1AEI.pdb` on 2026-12-17.
- **Structure:** annexin XII hexamer, X-ray, 2.80 Å, six chains (A–F).
- **Primary citation:** Luecke, H., Chang, B. T., Mailliard, W. S.,
  Schlaepfer, D. D. & Haigler, H. T. “Crystal structure of the annexin XII
  hexamer and implications for bilayer insertion.” *Nature* **378**, 512–515
  (1995). [doi:10.1038/378512A0](https://doi.org/10.1038/378512A0).

The browser lab reorients and z-levels the coordinates for viewing and applies
a synthetic height kernel and recorded thermal-drift trajectories. Those
additions are not part of the PDB deposition and are not measured AFM data.
