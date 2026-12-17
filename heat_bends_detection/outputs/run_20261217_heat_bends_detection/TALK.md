# Four-cue talk: When Heat Bends the Image

**Run:** `run_20261217_heat_bends_detection`  
**Spoken word count:** 181 (whitespace-delimited; 182 if the hyphenated compound "240-second" is split)  
**Target length:** 165-185 words; about 90 seconds with pauses.

## Cue 1 -- Thermal lag (about 20 s)

When the stage reaches its temperature plateau, the sample is not at rest. Plateau does not mean stationary. The holder, frame, and scanner relax at different rates. Why can a fixed surface still appear distorted after the stage reaches its plateau?

## Cue 2 -- Raster sampling (about 20 s)

A 240-second raster samples row by row while drift continues, so each row sees different displacement. The image is a time sequence. Controlled comparison changes only heating duration: 180 seconds for A, 257 for B. The ratio is 0.7004.

## Cue 3 -- Controlled physical result (about 25 s)

A has 36.06 nanometres of hold drift; B has 28.59, 20.7 percent less. But B's height RMSE is 1.539 nanometres versus A's 1.397, 10.2 percent more. B's extra error is mostly vertical; the detector sees only lateral drift. The difference is the heating program, not the surface.

## Cue 4 -- Detection result and limitations (about 25 s)

Detection is a downstream measurement: the same sixteen images were replayed in XY over 240 seconds. A matched clean control reaches 0.853 box mAP; the drift arm reaches 0.858 but loses 0.021 more on B. Retention is not uniform. Synthetic, one seed, sixteen images; base overlap unknown. A detector must be tested, not assumed.
