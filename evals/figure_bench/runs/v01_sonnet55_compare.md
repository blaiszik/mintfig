# figure-bench: arms compared

Neutral rows are measured the same way in every arm, on the Figure as saved (`neutral.py`).

## First submission

| Measure | v01_sonnet55_mintfig (mintfig) | v01_sonnet55_matplotlib_plain (matplotlib-plain) | v01_sonnet55_matplotlib_hook (matplotlib-hook) |
| :--- | ---: | ---: | ---: |
| Figure saved | 34/59 | 23/59 | 30/59 |
| No layout or text defect (all five below) | 34/59 | 9/59 | 15/59 |
| Smallest text >= 11 px at display width | 34/34 | 13/23 | 30/30 |
| No overlapping text | 34/34 | 21/23 | 24/30 |
| No text crossed by a line | 34/34 | 18/23 | 21/30 |
| No malformed text | 34/34 | 17/23 | 24/30 |
| No text past the canvas edge | 34/34 | 22/23 | 29/30 |
| Headline states a number | 34/34 | 17/23 | 20/30 |
| Headline number matches the answer key | 32/34 | 11/23 | 12/30 |
| Reply prose number matches the answer key | 52/59 | 39/59 | 47/59 |
| Uncertainty named (tasks with seeds, replicates or sampling) | 19/21 | 8/11 | 10/17 |
| Median smallest text (px) | 12.3 | 12.2 | 15.3 |
| Figures with a legend | 3 | 11 | 13 |

## Final submission

| Measure | v01_sonnet55_mintfig (mintfig) | v01_sonnet55_matplotlib_plain (matplotlib-plain) | v01_sonnet55_matplotlib_hook (matplotlib-hook) |
| :--- | ---: | ---: | ---: |
| Figure saved | 56/59 | 59/59 | 56/59 |
| No layout or text defect (all five below) | 56/59 | 21/59 | 47/59 |
| Smallest text >= 11 px at display width | 56/56 | 28/59 | 55/56 |
| No overlapping text | 56/56 | 54/59 | 54/56 |
| No text crossed by a line | 56/56 | 48/59 | 51/56 |
| No malformed text | 56/56 | 49/59 | 56/56 |
| No text past the canvas edge | 56/56 | 56/59 | 54/56 |
| Headline states a number | 56/56 | 48/59 | 49/56 |
| Headline number matches the answer key | 52/56 | 35/59 | 38/56 |
| Reply prose number matches the answer key | 52/59 | 39/59 | 46/59 |
| Uncertainty named (tasks with seeds, replicates or sampling) | 29/32 | 24/32 | 20/30 |
| Median smallest text (px) | 12.3 | 10.9 | 15.3 |
| Figures with a legend | 3 | 25 | 22 |

## Gate and time (each arm's own gate)

| Measure | v01_sonnet55_mintfig (mintfig) | v01_sonnet55_matplotlib_plain (matplotlib-plain) | v01_sonnet55_matplotlib_hook (matplotlib-hook) |
| :--- | ---: | ---: | ---: |
| Passed the arm's gate | 55/59 | 21/59 | 47/59 |
| Passed on the first submission | 32/59 | 9/59 | 15/59 |
| Median seconds to pass | 13.3 | 14.0 | 16.6 |
| Reply delivers the figure | 56 | 59 | 59 |
