# Sub-problem B rerun with three detectors (b07)

Main sample, reviews of 30+ words. Score: effect per +0.1 of the detector score. Flag: flagged vs not flagged. Votes: negative binomial IRR (below 1 = fewer votes), SEs clustered by product. Ratings: OLS, stars, month fixed effects.

A's detector (lama): raw score p_A; flag at A's 1%-FPR threshold.

## Score

| Model | Fakespot | HC3 | A (lama) |
| --- | --- | --- | --- |
| H1 votes, all reviews | 0.979 (0.961 to 0.997), p = 0.022 | 0.969 (0.960 to 0.978), p < 0.001 | 0.986 (0.976 to 0.997), p = 0.013 |
| H1 votes, pre-ChatGPT only (placebo) | 0.977 (0.950 to 1.004), p = 0.098 | 0.971 (0.960 to 0.982), p < 0.001 | 0.987 (0.973 to 1.002), p = 0.085 |
| H1 votes, post-ChatGPT only | 0.978 (0.958 to 0.999), p = 0.040 | 0.959 (0.946 to 0.973), p < 0.001 | 0.981 (0.966 to 0.996), p = 0.012 |
| H1 votes, AI x post interaction | 1.004 (0.971 to 1.039), p = 0.818 | 0.988 (0.970 to 1.006), p = 0.187 | 0.998 (0.978 to 1.019), p = 0.874 |
| H1 votes, + 7 style controls | 0.976 (0.957 to 0.994), p = 0.011 | 0.972 (0.962 to 0.981), p < 0.001 | 0.985 (0.974 to 0.997), p = 0.011 |
| H2 stars, all reviews | +0.017 (0.010 to 0.025), p < 0.001 | +0.037 (0.033 to 0.041), p < 0.001 | +0.017 (0.013 to 0.022), p < 0.001 |
| H2 stars, pre-ChatGPT only (placebo) | +0.011 (0.001 to 0.022), p = 0.037 | +0.035 (0.030 to 0.040), p < 0.001 | +0.014 (0.008 to 0.020), p < 0.001 |
| H2 stars, post-ChatGPT only | +0.027 (0.016 to 0.038), p < 0.001 | +0.040 (0.033 to 0.047), p < 0.001 | +0.025 (0.017 to 0.033), p < 0.001 |
| H2 stars, AI x post interaction | +0.015 (-0.000 to 0.030), p = 0.052 | +0.006 (-0.002 to 0.014), p = 0.153 | +0.012 (0.002 to 0.022), p = 0.019 |
| H2 stars, + 7 style controls | +0.014 (0.006 to 0.021), p < 0.001 | +0.040 (0.036 to 0.044), p < 0.001 | +0.020 (0.015 to 0.024), p < 0.001 |

## Flag

| Model | Fakespot | HC3 | A (lama) |
| --- | --- | --- | --- |
| H1 votes, all reviews | 0.957 (0.794 to 1.153), p = 0.641 | 0.800 (0.737 to 0.869), p < 0.001 | 0.761 (0.635 to 0.913), p = 0.003 |
| H1 votes, pre-ChatGPT only (placebo) | 0.959 (0.713 to 1.290), p = 0.784 | 0.819 (0.738 to 0.909), p < 0.001 | 0.713 (0.560 to 0.907), p = 0.006 |
| H1 votes, post-ChatGPT only | 0.929 (0.783 to 1.103), p = 0.402 | 0.726 (0.639 to 0.825), p < 0.001 | 0.782 (0.599 to 1.021), p = 0.071 |
| H1 votes, AI x post interaction | 0.996 (0.724 to 1.369), p = 0.980 | 0.877 (0.745 to 1.031), p = 0.112 | 1.120 (0.776 to 1.616), p = 0.545 |
| H1 votes, + 7 style controls | 0.942 (0.777 to 1.142), p = 0.542 | 0.819 (0.752 to 0.892), p < 0.001 | 0.741 (0.619 to 0.886), p < 0.001 |
| H2 stars, all reviews | +0.218 (0.152 to 0.283), p < 0.001 | +0.263 (0.225 to 0.301), p < 0.001 | +0.356 (0.256 to 0.455), p < 0.001 |
| H2 stars, pre-ChatGPT only (placebo) | +0.183 (0.096 to 0.270), p < 0.001 | +0.245 (0.198 to 0.293), p < 0.001 | +0.346 (0.206 to 0.486), p < 0.001 |
| H2 stars, post-ChatGPT only | +0.278 (0.181 to 0.375), p < 0.001 | +0.299 (0.236 to 0.362), p < 0.001 | +0.376 (0.235 to 0.518), p < 0.001 |
| H2 stars, AI x post interaction | +0.088 (-0.040 to 0.216), p = 0.178 | +0.065 (-0.012 to 0.142), p = 0.100 | +0.030 (-0.168 to 0.228), p = 0.769 |
| H2 stars, + 7 style controls | +0.192 (0.128 to 0.256), p < 0.001 | +0.294 (0.257 to 0.332), p < 0.001 | +0.374 (0.273 to 0.474), p < 0.001 |

## Diagnostics

| Detector | Flagged before | Flagged after | Spearman with rating (pre) | with log length (pre) | with votes (pre) |
| --- | --- | --- | --- | --- | --- |
| fakespot | 2.88% | 4.38% | -0.076 | -0.053 | -0.040 |
| hc3 | 9.43% | 10.66% | 0.098 | -0.028 | -0.057 |
| lama | 0.96% | 1.93% | 0.010 | -0.156 | -0.052 |
