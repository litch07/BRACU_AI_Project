"""Refit frozen configurations for full-training scores; do not tune on the test set."""
from pathlib import Path
import ast
import json
import sys
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
notebook = json.loads((ROOT / "cse422_project.ipynb").read_text(encoding="utf-8"))
sources = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"]
namespace = {}
for prefix in ["# 1. Reproducible setup", "# Locate and validate", "def standard_preprocessor"]:
    source = next(source for source in sources if source.startswith(prefix))
    exec(compile(source, "notebook_definition", "exec"), namespace)

for prefix, names in [
    ("# Re-run the original", {"baseline_specs"}),
    ("# Bounded, reproducible", {"common_preprocessing_space", "search_specs"}),
]:
    tree = ast.parse(next(source for source in sources if source.startswith(prefix)))
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in statement.targets):
            exec(compile(ast.Module(body=[statement], type_ignores=[]), "frozen_model_specification", "exec"), namespace)

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.exceptions import ConvergenceWarning

out = ROOT / "output" / "customer_segmentation"
manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
existing = pd.read_csv(out / "final_model_comparison.csv")
rows = []
for name in existing.Model:
    if name in namespace["baseline_specs"]:
        model = namespace["model_pipeline"](namespace["baseline_specs"][name], scale=True, indicators=False)
    else:
        model = namespace["search_specs"][name][0].set_params(**manifest["best_parameters"][name])
    print(f"Refitting frozen configuration: {name}", flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(namespace["X_train"], namespace["y_train"])
    train_accuracy = accuracy_score(namespace["y_train"], model.predict(namespace["X_train"]))
    test_predictions = model.predict(namespace["X_test"])
    test_accuracy = accuracy_score(namespace["y_test"], test_predictions)
    previous = existing.set_index("Model").loc[name]
    if not np.isclose(test_accuracy, previous["Test accuracy"], atol=1e-12, rtol=0):
        raise AssertionError(f"Frozen refit did not reproduce stored test accuracy: {name}")
    if name == manifest["selected_classifier"]:
        saved = pd.read_csv(out / "holdout_predictions.csv")
        labels = namespace["label_encoder"].inverse_transform(test_predictions)
        assert np.array_equal(labels, saved["Selected classifier prediction"])
    rows.append({"Model": name, "Full training accuracy": train_accuracy,
                 "CV training accuracy": float(previous["CV training accuracy"]),
                 "CV validation accuracy": float(previous["CV accuracy"]),
                 "Test accuracy": test_accuracy,
                 "Training minus test (pp)": 100 * (train_accuracy - test_accuracy),
                 "Convergence warnings in full refit": sum(issubclass(w.category, ConvergenceWarning) for w in caught)})
    print(f"  full train={train_accuracy:.2%}; test={test_accuracy:.2%}; stored test score reproduced", flush=True)

result = pd.DataFrame(rows)
result.to_csv(out / "full_training_test_outcomes.csv", index=False)
print(result.to_string(index=False))
print("All ten frozen configurations reproduced their stored holdout accuracy. No hyperparameters changed.")
