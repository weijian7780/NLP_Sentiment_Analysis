# Test results

Each run has two files: `predictions` has every single answer, and `summary` has the scores.

- **`test_20261219_150702`: the final test used in our report.** All three models, on 400 texts per language.
- `test_20261219_143554`: an earlier test of the two original models, before fine-tuning.
- `valid_20261219_143512` and `valid_20261219_150629`: scores on the validation set.
- `test_20261222_135622` and `valid_20261222_135557`: a later fine-tuned model that we tried (`qwen2.5-nusax-v2:1.5b`). It did not score higher, so our report and app do not use it.
