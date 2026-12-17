# 90-Second Talk — When Heat Bends the Image

**Cue 1 — Figure 1, panels (a)–(b): the stationary feature and the thermal lag.**

A sharp feature is fixed on the surface, and the stage reaches 45 °C. But the holder, frame and scanner do not stop changing. Their time constants range from 35 to 420 seconds, so they keep warming and relaxing. The stage is only one node of that network. The tip therefore keeps moving relative to the sample even while the stage set-point is flat.

**Cue 2 — Figure 1, panel (c), and Figure 2: the scan samples that relaxation.**

The scan does not wait for equilibrium. It starts at hold onset and takes 240 seconds of the 480-second hold. Every pixel records a different time. Lateral drift changes where the surface is sampled; vertical drift changes apparent height. A single full-hold drift number cannot determine the image error.

**Cue 3 — Figure 4 and the A/B table: two different measurement windows.**

In the controlled A/B test, slower heating cuts the start-to-end lateral drift over the hold by 20.7%, yet image-height RMSE over the scan rises by 10.2%. The two quantities integrate different windows. The aggregate results do not identify which term caused the increase. This is a synthetic forward model; real AFM behavior remains unknown.
