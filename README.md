# AAA Lab | Anthropic API Integration

This branch uses Claude Haiku 5.5 (`claude-haiku-5-5`) to screen article titles and abstracts for the AAA Lab review on AI overreliance, addiction, and dependency. It uses the same 19-article pilot and eligibility rubric as the TypeSafe integration so the results can be compared by article ID.

## Setup

Open the repository in GitHub Codespaces and switch to this branch.

```bash
git switch Anthropic-API-Integration
python -m pip install --upgrade anthropic
```

Add your Anthropic API key as a Codespaces secret named `ANTHROPIC_API_KEY` and grant this repository access to it. Restart the Codespace if the secret is missing from the terminal environment. Keep the key out of source control.

Run the commands below from the repository root. Keep `baseprompt.txt` and `eligibilitycriteria.txt` next to `haiku_screening.py`. The pilot input is `typesafe_pilot_19_articles.csv`. An alternative input CSV must contain `Title` and `Abstract` columns. Keep the original `ID` column for comparison across runs.

## Run the pilot

Screen one article to verify that the API call works and check the decision and explanation in the test CSV.

```bash
python haiku_screening.py \
  --input typesafe_pilot_19_articles.csv \
  --output haiku_eligibility_test.csv \
  --limit 1
```

Screen the full pilot from the same directory to reuse the cached first result.

```bash
python haiku_screening.py \
  --input typesafe_pilot_19_articles.csv \
  --output haiku_eligibility_results.csv
```

Successful responses are saved in `haiku_eligibility_cache.sqlite3`. If a run stops partway through, rerun the same command to reuse saved responses. Changing the model, prompt, rubric, response schema, title, or abstract causes a new request for the affected records. Use `--cache` to specify a different cache file.

## Screening rules and output

The script sends each article’s title and abstract to the Anthropic API with the screening rubric. Haiku evaluates all seven exclusion criteria first. If any exclusion criterion is **Yes**, the script records **Exclude** and leaves the inclusion fields blank. Otherwise, Haiku evaluates all eight inclusion criteria. Any **Yes** yields **Include**. If all eight are **No**, the decision is **Exclude**.

The output CSV preserves the input columns and appends the model ID, criterion answers (`ex01`–`ex07` and `in01`–`in08`), overall decision, model-reported confidence percentage, explanation, and API token counts. Confidence reflects the model’s self-assessment. Decisions are preliminary and should be reviewed by a human screener.

## Pilot results

| Decision | Articles |
| --- | ---: |
| Include | 9 |
| Exclude | 10 |
| **Total** | **19** |

Three articles triggered an exclusion criterion. Seven were excluded because they met no inclusion criteria. For a side-by-side comparison, match the Haiku and TypeSafe CSVs by the original `ID` column. Use human screening labels to evaluate accuracy.
