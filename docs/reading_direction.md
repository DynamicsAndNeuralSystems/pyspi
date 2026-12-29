# Reading direction from a directed SPI

A directed SPI returns a matrix that is not symmetric: entry `[i, j]` has row = source and column = target.
The larger of `[i, j]` and `[j, i]` is often read as the direction of influence.
That reading is right for the simplest case and wrong for several common ones, and the errors are systematic, not noise.
No statistic of two series alone can remove them, so they are worth knowing before a direction is reported.

## When the larger entry is the driver

When one process drives another with a delay, and nothing else acts on both, the statistics built on prediction from the past name the driver reliably: Granger causality and transfer entropy, their spectral forms, directed coherence, and the sign of the lag of the cross-correlation peak.

## When it is not

- **A common driver that reaches the two processes at different delays.**
  The process it reaches first looks like the source of the other, although neither drives the other.
  Lag-based and phase-based SPIs (`lagcorr_lag_*`, `psi_*`, spectral Granger causality) then agree with each other and are all wrong.
  Agreement between directed SPIs is therefore not evidence of a direction.
- **A driven process that anticipates its driver.**
  A driven process with delayed feedback of its own can synchronise to the future of its driver, and so run ahead of it.
  SPIs that look one sample back still name the true driver, while those that use a longer history or a scan over lags name the follower as the source, because the follower's past predicts the driver's future (the anticipatory bias of Hahs and Pethel 2011).
- **A map that cannot be inverted.**
  If the target is, say, the square or the cosine of the source, the target is predictable from the source but not the source from the target.
  SPIs that read direction from which process can be reconstructed from the other can then point the wrong way.
- **A filter that shifts phase.**
  A process that is the derivative of another leads it in phase, so phase-based and lag-based SPIs name the output as the source.
- **Convergent cross-mapping.**
  `ccm_*` reads direction from which process's reconstructed state predicts the other, and under noisy lagged coupling this reverses, as the `ConvergentCrossMapping` docstring describes.
  The sign of `lccm_*_tp`, the lag at which cross-map skill peaks, is the more reliable reading (Ye et al. 2015).

## In practice

- Report a direction only where the mechanism makes a delayed drive plausible and a common driver unlikely.
- Compare SPIs that read direction in different ways (prediction from the past, lag of a peak, phase slope): where they disagree, one of the cases above is likely.
- Treat a direction that depends on the history length or the maximum lag as unresolved.

## References

- D. W. Hahs and S. D. Pethel, "Distinguishing anticipation from causality: anticipatory bias in the estimation of information flow", Physical Review Letters 107, 128701 (2011).
- H. Ye, E. R. Deyle, L. J. Gilarranz and G. Sugihara, "Distinguishing time-delayed causal interactions using convergent cross mapping", Scientific Reports 5, 14750 (2015).
