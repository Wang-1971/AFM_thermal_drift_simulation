# When Heat Bends the Image — A Digital Twin of Thermal Drift in AFM

**Why can a stationary feature keep moving after the stage reaches its target temperature?**

The holder, scanner and frame warm at different rates. Their continued expansion and relaxation shift the tip relative to the sample even while the stage set-point stays fixed. In two synthetic scans, slower heating reduced lateral drift over the hold by 20.7%, yet image-height RMSE rose by 10.2%. What happens during the scan matters.

![Composite figure: stage heating programs A and B, internal holder, frame and scanner temperatures, scan-relative lateral drift, and the reference, A-distorted and B-distorted height images on a shared height scale.](outputs/00_hero.png)

**Figure 1.** Stage programs A and B, internal temperatures, scan-relative lateral drift, and the reference, A and B height images on a shared scale. Shaded: 480 s holds. Hatched: 240 s scans starting at hold onset. The table uses the absolute start-to-end XY displacement over the full hold.

| Quantity | A | B |
| --- | ---: | ---: |
| Heating duration (s) | 180 | 257 |
| Heating rate (°C/s) | 0.1111 | 0.07782 |
| Lateral drift over the 480 s hold (nm) | 36.06 | 28.59 |
| Hold-end speed (nm/s) | 0.1064 | 0.0999 |
| Image-height RMSE over the 240 s scan (nm) | 1.3969 | 1.5395 |
| Common valid pixels (%) | 100 | 100 |

**Tested setup and execution.** Python 3.14.0; numpy 2.4.6, scipy 1.18.1, matplotlib 3.11.2, pandas 3.1.2, PyYAML 6.0.4, nbformat 5.11.1, nbclient 0.11.0, ipykernel 7.4.0. From this directory:

```bash
python -m pip install -r requirements.txt
python -m jupyter lab When_Heat_Bends_the_Image.ipynb

# non-interactive, clean-kernel execution
python -m nbconvert --to notebook --execute --inplace When_Heat_Bends_the_Image.ipynb
```

**Model and limitations.** The fixed illustrative six-state model has four holder states (35, 70, 100, 150 s), a frame state (420 s, gain 0.45) and a scanner state (210 s, gain 0.75). Four virtual holder-corner sensors (NW, NE, SW, SE) observe the holder states with 1 Hz Gaussian noise (σ = 0.035 °C, seed 2025); the noise is observation-only. Instrument, XYZ coupling, reference surface, 192 × 192 raster, sensor noise and seed are unchanged; only heating duration changes. B was not used in setup, fitting or parameter selection. Both scans start at the hold onset. The scan samples the first 240 s of the 480 s hold, and every pixel records a different time; XY drift changes which surface location is sampled, while Z drift changes apparent height. A single full-hold drift value cannot determine the image error, and these two aggregate results cannot identify which term caused the RMSE increase. Possible contributors include finite holder, frame and scanner time constants and the different scan-relative phase of the drift. All results are synthetic: no real-instrument validation, registration accuracy, statistical significance or universal heating-rate effect is claimed. Historical context is in [APPENDIX.md](APPENDIX.md); the 90-second talk is in [DEMO_TALK.md](DEMO_TALK.md).
