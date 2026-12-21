# figure-bench: arms compared

Neutral rows are measured the same way in every arm, on the Figure as saved (`neutral.py`).

## First submission

| Measure | v01_100_sonnet55_mintfig (mintfig) | v01_100_sonnet55_matplotlib_hook (matplotlib-hook) | v01_100_sonnet55_matplotlib_coached (matplotlib-coached) | v01_100_sonnet55_matplotlib_plain (matplotlib-plain) |
| :--- | ---: | ---: | ---: | ---: |
| Figure saved | 85/98 | 95/98 | 84/98 | 90/98 |
| No layout or text defect (all five below) | 85/98 | 56/98 | 46/98 | 30/98 |
| Smallest text >= 11 px at display width | 85/85 | 92/95 | 84/84 | 43/90 |
| No overlapping text | 85/85 | 84/95 | 70/84 | 84/90 |
| No text crossed by a line | 85/85 | 76/95 | 63/84 | 71/90 |
| No malformed text | 85/85 | 81/95 | 84/84 | 75/90 |
| No text past the canvas edge | 85/85 | 89/95 | 74/84 | 85/90 |
| Headline states a number | 85/85 | 79/95 | 84/84 | 77/90 |
| Headline number matches the answer key | 83/85 | 56/95 | 80/84 | 60/90 |
| Reply prose number matches the answer key | 91/98 | 82/98 | 66/98 | 62/98 |
| Uncertainty named (tasks with seeds, replicates or sampling) | 46/48 | 36/53 | 40/43 | 38/49 |
| Median smallest text (px) | 12.3 | 15.3 | 14.6 | 10.9 |
| Figures with a legend | 2 | 34 | 2 | 39 |

## Final submission

| Measure | v01_100_sonnet55_mintfig (mintfig) | v01_100_sonnet55_matplotlib_hook (matplotlib-hook) | v01_100_sonnet55_matplotlib_coached (matplotlib-coached) | v01_100_sonnet55_matplotlib_plain (matplotlib-plain) |
| :--- | ---: | ---: | ---: | ---: |
| Figure saved | 98/98 | 98/98 | 96/98 | 97/98 |
| No layout or text defect (all five below) | 98/98 | 89/98 | 54/98 | 34/98 |
| Smallest text >= 11 px at display width | 98/98 | 98/98 | 96/96 | 48/97 |
| No overlapping text | 98/98 | 97/98 | 80/96 | 91/97 |
| No text crossed by a line | 98/98 | 93/98 | 73/96 | 78/97 |
| No malformed text | 98/98 | 97/98 | 96/96 | 80/97 |
| No text past the canvas edge | 98/98 | 96/98 | 84/96 | 92/97 |
| Headline states a number | 98/98 | 93/98 | 96/96 | 82/97 |
| Headline number matches the answer key | 95/98 | 71/98 | 91/96 | 62/97 |
| Reply prose number matches the answer key | 92/98 | 82/98 | 67/98 | 62/98 |
| Uncertainty named (tasks with seeds, replicates or sampling) | 53/55 | 39/55 | 50/53 | 43/54 |
| Median smallest text (px) | 12.3 | 15.3 | 14.6 | 10.9 |
| Figures with a legend | 2 | 35 | 2 | 42 |

## Gate and time (each arm's own gate)

| Measure | v01_100_sonnet55_mintfig (mintfig) | v01_100_sonnet55_matplotlib_hook (matplotlib-hook) | v01_100_sonnet55_matplotlib_coached (matplotlib-coached) | v01_100_sonnet55_matplotlib_plain (matplotlib-plain) |
| :--- | ---: | ---: | ---: | ---: |
| Passed the arm's gate | 96/98 | 89/98 | 56/98 | 34/98 |
| Passed on the first submission | 73/98 | 56/98 | 48/98 | 30/98 |
| Median seconds to pass | 11.7 | 13.0 | 12.9 | 10.3 |
| Mean seconds to pass | 13.1 | 14.1 | 13.7 | 10.9 |
| p90 seconds to pass | 19.8 | 21.1 | 19.2 | 15.0 |
| Total seconds to pass | 1260.2 | 1258.6 | 765.5 | 371.1 |
| Median total seconds (all tasks) | 11.7 | 13.9 | 12.9 | 10.9 |
| Reply delivers the figure | 98 | 98 | 98 | 98 |
| Median seconds to first submit | 10.75 | 11.22 | 12.53 | 10.64 |
| Median agent think time (s) | 10.69 | 13.19 | 12.27 | 10.49 |
| Median render + audit time (s) | 0.631 | 0.611 | 0.604 | 0.456 |
