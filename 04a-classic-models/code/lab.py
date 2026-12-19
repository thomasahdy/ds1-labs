"""Day 3 morning lab: classic models with scikit-learn. Replace each NotImplementedError, then run: pytest test_lab.py

Work in order: core first (pytest -k core), then stretch, then challenge.

Use case: a breast cancer clinic. A pathologist measures 30 features of each biopsy (cell radius, texture, area and so
on). The clinic asks: can a model flag likely-malignant biopsies for a second review, and which kind of model should it
trust? You compare five models on the same honest folds and write a one-paragraph recommendation to the clinic.

Data: the Wisconsin breast cancer dataset (569 real biopsies, 30 features, target 1 = benign, 0 = malignant).
The features sit on very different scales (areas in the hundreds, smoothness near 0.1), which is the point of
scaling_effect below.

Git: commit, push and merge as you go, one branch per lab.
  Your repository (keep this layout):
    ds1-labs/                          one repository for the whole course, shared with aothman-lab
      .gitignore                       from the lab zip
      README.md                        your name and group
      ...                              the Day 1 and Day 2 labs, same pattern
      04a-classic-models/code/         one folder per lab, exactly as the lab zip unpacks
      06-evaluation-validation/code/
      06a-imbalanced-data/code/
      day3-assignment/                 assignment.py, README.md (the memo), AI_USE.md
  1. Before any code, start this lab on its own branch from an up-to-date main:
         git switch main && git pull && git switch -c lab-04a
  2. At every "COMMIT HERE" line below, once that function's test passes, commit it. Small commits, clear messages.
     Run git from this code folder, so "git add ." stages only this lab.
  3. At "PUSH HERE", push the branch to GitHub:   git push -u origin lab-04a   (after that, just: git push)
     Push before you leave class even if the lab is not finished, so your work is saved and tracked.
  4. When the lab works (core tests pass, README section written): on GitHub open a pull request lab-04a -> main,
     check that it changes only 04a-classic-models/, merge it, then on your laptop:   git switch main && git pull
"""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


# Given: you do not need to change these two


def load_data() -> tuple:
    """Return X (569 x 30) and y (569,) for the breast cancer dataset."""
    return load_breast_cancer(return_X_y=True)


def cv_folds(k: int = 5, seed: int = 0) -> StratifiedKFold:
    """The folds every function in this lab uses, so everyone's numbers match."""
    return StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)


# Core: everyone completes these


def make_models(seed: int = 0) -> dict:
    """Return a dict with exactly these five keys and untrained models:
    'dummy':  DummyClassifier(strategy="most_frequent")
    'logreg': LogisticRegression(max_iter=1000)
    'knn':    KNeighborsClassifier(n_neighbors=5)
    'tree':   DecisionTreeClassifier(max_depth=4, random_state=seed)
    'svm':    SVC(kernel="rbf", C=1.0)"""
    raise NotImplementedError
# COMMIT HERE when its test passes:   git add . && git commit -m "04a: make_models passes its test"
# PUSH HERE (first push):   git push -u origin lab-04a


def build_pipeline(model, scale: bool = True) -> Pipeline:
    """Return Pipeline([("scale", StandardScaler()), ("model", model)]) when scale is True,
    and Pipeline([("model", model)]) when scale is False."""
    raise NotImplementedError
# COMMIT HERE when its test passes:   git add . && git commit -m "04a: build_pipeline passes its test"


def compare_models(X: np.ndarray, y: np.ndarray, models: dict, k: int = 5, seed: int = 0) -> dict:
    """For every name and model in models, score build_pipeline(model) with
    cross_val_score(..., cv=cv_folds(k, seed), scoring="accuracy").
    Return {name: (mean, std)} where mean and std are scores.mean() and scores.std()."""
    raise NotImplementedError
# COMMIT HERE when its test passes:   git add . && git commit -m "04a: compare_models passes its test"


def results_table(results: dict) -> str:
    """Turn the output of compare_models into a text table, best mean first.
    First line: f"{'model':<8}{'mean':>7}{'std':>7}"
    Then one line per model: f"{name:<8}{mean:>7.3f}{std:>7.3f}"
    Join the lines with "\\n" (no trailing newline)."""
    raise NotImplementedError
# COMMIT HERE when its test passes:   git add . && git commit -m "04a: results_table passes its test"


def scaling_effect(X: np.ndarray, y: np.ndarray, model, k: int = 5, seed: int = 0) -> dict:
    """Mean cross-validated accuracy of the same model without and with scaling.
    Return {"unscaled": mean of build_pipeline(model, scale=False), "scaled": mean of build_pipeline(model, scale=True)},
    both scored with cv_folds(k, seed). Hint: call sklearn.base.clone(model) if you reuse one model object."""
    raise NotImplementedError
# COMMIT HERE when its test passes:   git add . && git commit -m "04a: scaling_effect passes its test"


# Stretch: same skills, less scaffolding


def knn_k_curve(X: np.ndarray, y: np.ndarray, ks: list, k: int = 5, seed: int = 0) -> list:
    """For each n_neighbors in ks, the mean cross-validated accuracy of a scaled KNeighborsClassifier(n_neighbors).
    Return a list in the same order as ks."""
    raise NotImplementedError
# COMMIT HERE when its test passes:   git add . && git commit -m "04a: knn_k_curve passes its test"


def tree_depth_curve(X: np.ndarray, y: np.ndarray, depths: list, k: int = 5, seed: int = 0) -> dict:
    """For each max_depth in depths (None means grow fully), score an unscaled
    DecisionTreeClassifier(max_depth=d, random_state=seed) with cross_validate(..., cv=cv_folds(k, seed),
    return_train_score=True). Return {"train": [mean train accuracy per depth], "val": [mean validation accuracy per depth]}."""
    raise NotImplementedError
# COMMIT HERE when its test passes:   git add . && git commit -m "04a: tree_depth_curve passes its test"


# Challenge: open-ended, see exercises.md


def tune_svm(X: np.ndarray, y: np.ndarray, Cs: list, gammas: list, k: int = 5, seed: int = 0) -> dict:
    """Grid search over C and gamma for a scaled SVC with GridSearchCV(build_pipeline(SVC()),
    {"model__C": Cs, "model__gamma": gammas}, cv=cv_folds(k, seed), scoring="accuracy").
    Return {"C": best C, "gamma": best gamma, "cv_accuracy": best mean CV accuracy}."""
    raise NotImplementedError
# COMMIT HERE when its test passes:   git add . && git commit -m "04a: tune_svm passes its test"


# Explain in your own words (core): two or three sentences each, written by you, not generated.
# The test only checks that each answer is a real answer (15+ words); your instructor reads them and
# may ask you to explain one aloud. Wrong but honest answers are fine: they show what to revisit.
EXPLAIN = {
    # Why do we score a dummy model before any real model?
    "why_dummy_first": "",
    # Why does scaling change KNN and SVM results but not the decision tree's?
    "why_scaling_knn_svm": "",
    # What happens to training and validation accuracy as a tree grows deeper, and what does the gap tell you?
    "tree_depth": "",
}

# COMMIT HERE when the EXPLAIN answers are written:   git add . && git commit -m "04a: explain answers"
# PUSH HERE:   git push
# FINISHED? Open a pull request lab-04a -> main on GitHub, merge it, then: git switch main && git pull
