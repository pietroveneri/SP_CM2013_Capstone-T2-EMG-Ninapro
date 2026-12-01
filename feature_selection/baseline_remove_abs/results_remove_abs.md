| Classifier | Within: baseline 50 | Within: without MAV/RMS 30 | Change | New: baseline 50 | New: without MAV/RMS 30 | Change |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.795 ± 0.051 | 0.719 ± 0.061 | −0.076 | 0.177 ± 0.053 | 0.175 ± 0.054 | −0.002 |
| LDA | 0.716 ± 0.047 | 0.635 ± 0.054 | −0.081 | 0.190 ± 0.053 | 0.183 ± 0.049 | −0.007 |
| k-NN (k=5) | 0.674 ± 0.063 | 0.553 ± 0.071 | −0.121 | 0.150 ± 0.039 | 0.142 ± 0.033 | −0.008 |
| SVM-RBF | 0.757 ± 0.053 | 0.671 ± 0.059 | −0.086 | 0.181 ± 0.060 | 0.174 ± 0.054 | −0.007 |

- Removing MAV and RMS jointly reduced the baseline from 50 to 30 features, retaining waveform length, variance and frequency centroid for each channel. 
- Mean subject macro-F1 decreased for all four classifiers in both evaluation modes. 
- Within-subject losses ranged from 0.076 to 0.121, while new-subject losses ranged from 0.002 to 0.008. 

The hypothesis that removing MAV and RMS would improve baseline new-subject generalisation was therefore not supported under the tested configurations, and both features will be retained in the baseline reference? This joint ablation does not isolate their individual contributions; moreover, the remaining WL and VAR features still depend on signal amplitude.