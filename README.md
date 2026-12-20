# Customer segmentation classification — CSE422

Open `cse422_project.ipynb` for the complete, self-contained experiment and its saved results.
The original notebook is preserved at `archive/cse422_project_original.ipynb`.

The verified run selected random forest by five-fold training CV (53.52%). It
achieved **53.90% accuracy on the preserved holdout**, compared with **49.94%** for
the strongest re-run original configuration. Categorical boosting scored 54.77%
on that holdout; the declared classifier stays the CV-selected random forest,
rather than switching winners after inspecting test scores.

The training-selected confidence threshold accepted **37.73%** of holdout cases
with **71.92% accuracy among those accepted**. Other cases request more
information. This trades coverage for accuracy and does not claim 71.92% accuracy
over the entire dataset. The full executed run took about 13.5 minutes on the
verification machine.

The revision retains the required neural network, KNN, decision tree, K-Means,
confusion matrices, model metric comparisons, and multiclass ROC/AUC. It adds
five-fold training-only hyperparameter search, logistic regression, random forest,
native categorical boosting, mixed-feature association heatmaps, feature ablation,
calibration, a confidence-based deferral policy, error analysis, and cluster profiles.

## Run

Use Python 3.11 or newer. Keep the supplied CSV beside the notebook. Colab users
can upload the CSV to `/content`; other users do not need Colab-specific paths.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Select this environment as the notebook kernel, then restart the kernel and run
all cells in order. All computations run locally; there are no data downloads,
API keys, or paid services. Search uses five stratified folds and 12 parameter
configurations per tuned model. Runtime depends on the machine; progress is printed.

`output/customer_segmentation/` contains exported figures, comparison tables,
search results, holdout predictions, and a JSON manifest with dataset fingerprint,
selected parameters, versions, confidence threshold, and evaluation caveats.
The saved notebook includes its tables, explanations, and plots for review without
rerunning the searches. `requirements-lock.txt` records the versions used to verify it.

## Evaluation boundary

Model selection uses only the original 80% training partition. The confidence
threshold and calibration choice are also selected within that partition. The
original 20% holdout is retained for comparable evaluation, but was inspected in
earlier project work; it is not a fresh external test. CV search maxima and OOF
policy metrics are development estimates rather than fully nested estimates.
The notebook reports this limitation and does not promise an arbitrary accuracy.

The supplied data does not define the business meaning of A–D or `Var_1`, or its
original collection source. The project does not fabricate those definitions or
claim measured marketing/revenue impact.

## Maintenance

`scripts/build_notebook.py` generates the notebook source and backs up the original
on its first run. It overwrites current notebook outputs when run. The normal
workflow is to open and execute the notebook, not rebuild it.

`scripts/verify_results.py` checks that the final executed notebook and exported
evaluation results agree. Use the notebook's **Restart Kernel and Run All** action
to reproduce the complete experiment.

For the separate formal report, add the cover page, table of contents, and page
numbers required by `CSE422 Project Guidelines.pdf`, using the notebook sections
and exported figures as source material.
