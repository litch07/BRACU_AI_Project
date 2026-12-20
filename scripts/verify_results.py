"""Check executed notebook integrity and independently recompute core metrics."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import nbformat
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
notebook = nbformat.read(ROOT / "cse422_project.ipynb", as_version=4)
nbformat.validate(notebook)
code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
assert all(cell.execution_count is not None for cell in code_cells), "Unexecuted code cells remain"
errors = [output for cell in code_cells for output in cell.outputs if output.output_type == "error"]
assert not errors, errors
assert [cell.execution_count for cell in code_cells] == list(range(1, len(code_cells) + 1))
assert sum(cell.cell_type == "markdown" for cell in notebook.cells) >= 10
assert sum("image/png" in output.get("data", {}) for cell in code_cells for output in cell.outputs) >= 15

out = ROOT / "output" / "customer_segmentation"
manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
dataset_path = ROOT / manifest["dataset"]
assert hashlib.sha256(dataset_path.read_bytes()).hexdigest() == manifest["dataset_sha256"]
dataset = pd.read_csv(dataset_path)
predictions = pd.read_csv(out / "holdout_predictions.csv")
comparison = pd.read_csv(out / "final_model_comparison.csv")
cv = pd.read_csv(out / "cv_model_comparison.csv")
assert len(predictions) == manifest["test_rows"] == 1614
assert predictions.Customer_ID.is_unique
_, expected_test_ids = train_test_split(dataset.ID, test_size=0.20,
                                         random_state=manifest["seed"], stratify=dataset.Segmentation)
assert np.array_equal(expected_test_ids.to_numpy(), predictions.Customer_ID.to_numpy())
assert len(comparison) == 10
assert manifest["cv_folds"] == 5 and manifest["search_trials_per_model"] == 12
assert manifest["selected_classifier"] == cv.sort_values("CV accuracy", ascending=False).iloc[0]["Model"]
selected = comparison.set_index("Model").loc[manifest["selected_classifier"]]
recomputed_accuracy = accuracy_score(predictions.Actual, predictions["Selected classifier prediction"])
assert np.isclose(recomputed_accuracy, selected["Test accuracy"])
assert np.isclose(recomputed_accuracy, manifest["selected_classifier_test_accuracy"])
probability_columns = [f"Policy P({label})" for label in "ABCD"]
probabilities = predictions[probability_columns].to_numpy()
assert np.isfinite(probabilities).all()
assert np.allclose(probabilities.sum(axis=1), 1)
assert np.allclose(probabilities.max(axis=1), predictions["Policy confidence"])
accepted = predictions["Policy confidence"] >= manifest["frozen_confidence_threshold"]
assert np.array_equal(accepted, predictions["Policy accepted"])
assert np.isclose(accepted.mean(), manifest["test_policy"]["Coverage"])
assert np.isclose(accuracy_score(predictions.loc[accepted, "Actual"], predictions.loc[accepted, "Policy prediction"]),
                  manifest["test_policy"]["Accepted accuracy"])
assert (comparison["CV accuracy"] > 0).all()
assert np.allclose(comparison["Weighted recall"], comparison["Test accuracy"])
assert set(comparison.Model) >= {"Tuned KNN", "Tuned decision tree", "Tuned neural network"}
assert len(list(out.glob("*.png"))) >= 15
original = nbformat.read(ROOT / "archive" / "cse422_project_original.ipynb", as_version=4)
assert len(original.cells) == 20, "Original backup has unexpected structure"
print(f"Verified {len(code_cells)} executed code cells, 15 figure exports, all 10 models, and independently recomputed predictions.")
print(f"Selected model: {manifest['selected_classifier']}; accuracy: {recomputed_accuracy:.4%}")
print(f"Confidence policy: coverage={accepted.mean():.2%}; accepted accuracy={manifest['test_policy']['Accepted accuracy']:.2%}")
