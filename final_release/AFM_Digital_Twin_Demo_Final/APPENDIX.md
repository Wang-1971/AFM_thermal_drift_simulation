# Appendix — Historical Gate Comparison (not computed here)

This appendix preserves historical context only. The comparison below was not computed by the forward notebook and does not enter the A/B table, figures or conclusions.

> In the primary synthetic frame-based evaluation, the online gate increased mean pixel-time XY RMSE by 0.0462 nm relative to F1. Defined as RMSE(F1) − RMSE(gate), mean improvement was −0.0462 nm (95% group bootstrap CI −0.1689 to 0.0529 nm). Across six instruments and five fixed programs, 6 of 30 combinations worsened by more than 0.05 nm. The gate missed the benefit and safety criteria. We retained F1 as the forecasting reference. Phase 3C remains paused.

The historical slow-heating program (600 s heating) and P5 (900 s heating, 300 s hold) are not used. The controlled B program is the 0.7× heating-rate control (257 s heating) and changes only heating duration. The original verified package and its scientific record are preserved unchanged as the fallback.

**Execution note.** In a restricted Windows sandbox, set `JUPYTER_ALLOW_INSECURE_WRITES=true` for the non-interactive notebook command; this only disables Jupyter's ACL call on its temporary kernel file.
