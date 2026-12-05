# Placebo and writing-style check (Sub-problem B)

Main sample, 54,448 reviews of 30+ words, Beauty & Personal Care, Jan 2021 - Sep 2023.
Effects per +0.1 AI score. Votes: negative binomial IRR (below 1 = fewer helpful votes),
SEs clustered by product. Ratings: OLS, stars, month fixed effects.
Source: results/b_style_placebo_summary.csv (script: src/b06_style_placebo.py).

## Helpful votes (H1)

| Model | Fakespot IRR (95% CI), p | HC3 IRR (95% CI), p | n |
| --- | --- | --- | --- |
| Pre-ChatGPT only (placebo) | 0.977 (0.950-1.004), p = 0.098 | 0.971 (0.960-0.983), p < 0.001 | 37,961 |
| Post-ChatGPT only | 0.978 (0.958-0.999), p = 0.040 | 0.959 (0.946-0.973), p < 0.001 | 16,487 |
| AI x post-ChatGPT interaction (month FE) | 1.004 (0.971-1.039), p = 0.82 | 0.988 (0.970-1.006), p = 0.19 | 54,448 |
| All reviews + 7 style controls | 0.976 (0.957-0.994), p = 0.011 | 0.972 (0.962-0.981), p < 0.001 | 54,448 |
| Pre-ChatGPT only + style controls | 0.974 (0.946-1.002), p = 0.069 | 0.973 (0.961-0.985), p < 0.001 | 37,961 |

## Star rating (H2)

| Model | Fakespot stars (95% CI), p | HC3 stars (95% CI), p | n |
| --- | --- | --- | --- |
| Pre-ChatGPT only (placebo) | +0.011 (0.001-0.022), p = 0.037 | +0.035 (0.030-0.041), p < 0.001 | 37,961 |
| Post-ChatGPT only | +0.027 (0.016-0.038), p < 0.001 | +0.040 (0.033-0.047), p < 0.001 | 16,487 |
| All reviews + 7 style controls | +0.014 (0.006-0.021), p < 0.001 | +0.040 (0.036-0.044), p < 0.001 | 54,448 |

Style controls (standardised): mean word length, mean sentence length, punctuation per word,
exclamation marks per word, first-person share, Flesch reading ease, MATTR.

## Reading

- The vote penalty is the same size before and after ChatGPT with both detectors (interaction
  not significant), so it reflects AI-like writing style, not AI use.
- Seven surface style measures do not explain it: the penalty barely changes when they are added.
- Of the style measures, more punctuation and more first-person words go with more votes.
- Ratings: with Fakespot the rating link is about 2.4 times larger after ChatGPT than before;
  with HC3 it is about the same. Unresolved until Student A's detector is available.
