# Sub-problem B: H1a and H3 with A's detector (b08)

Fakespot: score = probability, flag at 0.5. A (lama): raw score p_A, flag at A's 1%-FPR threshold; reviews A trained on are dropped. HC3 has no booster or panel scores.

## H1a, pooled main sample + unverified booster (negative binomial IRR)

| Form | Model | Term | Fakespot | A (lama) |
| --- | --- | --- | --- | --- |
| score | M5_pooled | AI x verified | 0.989 (0.953 to 1.026), p = 0.563 | 0.994 (0.976 to 1.012), p = 0.499 |
| score | M8a_verified_only | AI, verified only | 0.975 (0.959 to 0.991), p = 0.002 | 0.985 (0.974 to 0.996), p = 0.008 |
| score | M8b_unverified_only | AI, unverified only | 0.998 (0.969 to 1.028), p = 0.889 | 0.978 (0.965 to 0.992), p = 0.002 |
| score | M6_pooled_month_fe | AI x verified, month FE | 0.991 (0.957 to 1.025), p = 0.586 | 0.994 (0.976 to 1.012), p = 0.483 |
| score | M7_pooled_until_2023_03 | AI x verified, until 2023-03 | 0.973 (0.935 to 1.013), p = 0.189 | 0.991 (0.971 to 1.012), p = 0.404 |
| flag | M5_pooled | AI x verified | 0.908 (0.657 to 1.255), p = 0.559 | 1.116 (0.840 to 1.482), p = 0.449 |
| flag | M8a_verified_only | AI, verified only | 0.890 (0.776 to 1.021), p = 0.096 | 0.755 (0.615 to 0.926), p = 0.007 |
| flag | M8b_unverified_only | AI, unverified only | 1.108 (0.849 to 1.447), p = 0.449 | 0.771 (0.640 to 0.929), p = 0.006 |
| flag | M6_pooled_month_fe | AI x verified, month FE | 0.925 (0.685 to 1.249), p = 0.612 | 1.122 (0.844 to 1.492), p = 0.427 |
| flag | M7_pooled_until_2023_03 | AI x verified, until 2023-03 | 0.787 (0.551 to 1.125), p = 0.189 | 0.992 (0.721 to 1.366), p = 0.961 |

Flagged counts: fakespot: 3,393 unverified / 1,329 verified flagged of 110,027 pooled; lama: 1,229 unverified / 505 verified flagged of 109,917 pooled

## H3, same reviewers before vs after ChatGPT

| Detector | Outcome | Mean before | Mean after | Wilcoxon | FE effect (95% CI) | FE p |
| --- | --- | --- | --- | --- | --- | --- |
| fakespot | ai_flag | 0.0277 | 0.0337 | p = 0.063 | +0.0062 (+0.0011 to +0.0113) | p = 0.018 |
| fakespot | ai_score | 0.0481 | 0.0525 | p = 0.019 | +0.0057 (+0.0015 to +0.0100) | p = 0.008 |
| lama | ai_flag | 0.0091 | 0.0128 | p = 0.038 | +0.0031 (-0.0001 to +0.0062) | p = 0.056 |
| lama | ai_score | 0.1037 | 0.1126 | p = 0.181 | +0.0106 (+0.0039 to +0.0172) | p = 0.002 |

Panel: fakespot: 5,000 users, 20,921 reviews, 676 flagged; lama: 5,000 users, 20,891 reviews, 239 flagged
