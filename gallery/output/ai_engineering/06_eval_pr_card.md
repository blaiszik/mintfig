**Claude Fable 5.2 edges the incumbent on FrontierSWE at $169 a task, against $1,030 for GPT-6 Astra**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="gallery/output/ai_engineering/06_eval_pr_card_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="gallery/output/ai_engineering/06_eval_pr_card_light.png">
  <img alt="Claude Fable 5.2 edges the incumbent on FrontierSWE at $169 a task, against $1,030 for GPT-6 Astra. Panel a: Score. Dot plot of Mean of five runs for 4 items, in %, with intervals (range of runs). highest: Claude Fable 5.2 69.9%. lowest: Claude Opus 5.5 62.3%. Claude Fable 5.2 69.9% vs GPT-6 Astra 65.5%: +4.43 points. Panel b: Cost per task. Bar chart of Average for 4 items, in $. highest: GPT-6 Astra $1,030. lowest: Gemini 4 Neon $96. Claude Fable 5.2 $169 vs GPT-6 Astra $1,030: −$861 (−84%). Source: FrontierSWE V2 leaderboard, frontierswe.com, via Epoch AI Benchmarking Hub, epoch.ai/benchmarks; retrieved 2026-12-05." src="gallery/output/ai_engineering/06_eval_pr_card_light.png" width="700">
</picture>

*Claude Fable 5.2 $169 vs GPT-6 Astra $1,030: −$861 (−84%).*

<details>
<summary>Numbers &amp; reproduce (mintfig)</summary>

**Computed facts:**
- **Score:** highest: Claude Fable 5.2 69.9%
- **Score:** lowest: Claude Opus 5.5 62.3%
- **Score:** range: 62.3% to 69.9% (spread 7.61 points)
- **Score:** Claude Fable 5.2: 69.9% (rank 1 of 4, highest first)
- **Score:** Claude Fable 5.2 69.9% vs GPT-6 Astra 65.5%: +4.43 points
- **Score:** Claude Fable 5.2 62.0–79.2% overlaps GPT-6 Astra 55.1–73.0%
- **Score:** intervals read as absolute bounds (low, high)
- **Cost per task:** highest: GPT-6 Astra $1,030
- **Cost per task:** lowest: Gemini 4 Neon $96
- **Cost per task:** highest/lowest ratio: 11× (from unrounded values)
- **Cost per task:** GPT-6 Astra is 6.1× the next highest (Claude Fable 5.2 $169)
- **Cost per task:** Claude Fable 5.2: $169 (rank 2 of 4, highest first)
- **Cost per task:** Claude Fable 5.2 $169 vs GPT-6 Astra $1,030: −$861 (−84%)

**Source:** FrontierSWE V2 leaderboard, frontierswe.com, via Epoch AI Benchmarking Hub, epoch.ai/benchmarks; retrieved 2026-12-05

**Reproduce from embedded `mintfig:spec`:**
```bash
mintfig explain gallery/output/ai_engineering/06_eval_pr_card_light.png --show-spec
mintfig explain gallery/output/ai_engineering/06_eval_pr_card_light.png --out 06_eval_pr_card_light.png
mintfig explain gallery/output/ai_engineering/06_eval_pr_card_light.png --style obsidian --out 06_eval_pr_card_dark.png
```
</details>
