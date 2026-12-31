# View results

Each experiment saves its results, summaries and plots in the same folder.
Run the commands below from the project root.

| Folder                           | Command to regenerate results and plots |
| -------------------------------- | --------------------------------------- |
| `output/experiments/smoke-test/` | `uv run idpa smoke-test`                |
| `output/experiments/pilot/`      | `uv run idpa pilot`                     |
| `output/experiments/main/`       | `uv run idpa main`                      |

## Open the files

| Contents                       | Files                                                          |
| ------------------------------ | -------------------------------------------------------------- |
| Results per epoch              | `<variant>_seed-<seed>.csv`                                    |
| Results per batch              | `<variant>_seed-<seed>_batches.csv`                            |
| Summary per run                | `summary.csv`                                                  |
| Aggregated results             | `by_variant.csv` and, when available, `initializations.csv`    |
| Aggregated results in Markdown | `by_variant.md` and, when available, `initializations.md`      |
| Plots                          | `*_learning_curves` and `*_most_changed_batches` as PNG or SVG |

## Regenerate results and summaries

To redraw the main experiment plots, rerun `uv run idpa main` with the same epoch count as the original run.
Use `--epochs <count>` to specify it. The command reuses completed runs and retrains missing or incomplete runs.
Add `--overwrite` to retrain completed runs and replace their results.

Run `uv run idpa main --evaluate` to regenerate the main experiment summary.
The smoke test regenerates its summary automatically. The pilot produces no summary.
