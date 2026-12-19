"""Tests for the Day 3 morning lab (classic models).

Learners:   pytest test_lab.py          (or -k core, -k stretch, -k challenge)
"""
import importlib
import os

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

lab = importlib.import_module(os.environ.get("LAB_MODULE", "lab"))


@pytest.fixture(scope="module")
def data():
    return lab.load_data()


def _reference(model, X, y, scale=True, seed=0):
    steps = [("scale", StandardScaler())] if scale else []
    pipe = Pipeline(steps + [("model", clone(model))])
    return cross_val_score(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="accuracy")


def test_core_make_models():
    models = lab.make_models(seed=0)
    assert set(models) == {"dummy", "logreg", "knn", "tree", "svm"}
    assert isinstance(models["dummy"], DummyClassifier) and models["dummy"].strategy == "most_frequent"
    assert isinstance(models["logreg"], LogisticRegression)
    assert isinstance(models["knn"], KNeighborsClassifier) and models["knn"].n_neighbors == 5
    assert isinstance(models["tree"], DecisionTreeClassifier) and models["tree"].max_depth == 4
    assert isinstance(models["svm"], SVC) and models["svm"].kernel == "rbf"


def test_core_build_pipeline():
    scaled = lab.build_pipeline(KNeighborsClassifier(), scale=True)
    assert [name for name, _ in scaled.steps] == ["scale", "model"]
    assert isinstance(scaled.steps[0][1], StandardScaler)
    unscaled = lab.build_pipeline(KNeighborsClassifier(), scale=False)
    assert [name for name, _ in unscaled.steps] == ["model"]


def test_core_compare_models_matches_sklearn(data):
    X, y = data
    models = lab.make_models(seed=0)
    results = lab.compare_models(X, y, models, k=5, seed=0)
    assert set(results) == set(models)
    for name, model in models.items():
        ref = _reference(model, X, y)
        assert results[name][0] == pytest.approx(ref.mean())
        assert results[name][1] == pytest.approx(ref.std())


def test_core_dummy_is_the_floor(data):
    X, y = data
    results = lab.compare_models(X, y, lab.make_models(seed=0))
    assert results["dummy"][0] == pytest.approx(np.mean(y == 1), abs=0.01)
    for name in ("logreg", "knn", "tree", "svm"):
        assert results[name][0] > results["dummy"][0] + 0.2, f"{name} should clearly beat the dummy"


def test_core_results_table():
    results = {"tree": (0.91, 0.02), "svm": (0.97, 0.01), "dummy": (0.63, 0.0)}
    expected = "\n".join([
        f"{'model':<8}{'mean':>7}{'std':>7}",
        f"{'svm':<8}{0.97:>7.3f}{0.01:>7.3f}",
        f"{'tree':<8}{0.91:>7.3f}{0.02:>7.3f}",
        f"{'dummy':<8}{0.63:>7.3f}{0.0:>7.3f}",
    ])
    assert lab.results_table(results) == expected


def test_core_scaling_matters_for_distance_models(data):
    X, y = data
    for model in (KNeighborsClassifier(n_neighbors=5), SVC(kernel="rbf", C=1.0)):
        effect = lab.scaling_effect(X, y, model)
        assert effect["unscaled"] == pytest.approx(_reference(model, X, y, scale=False).mean())
        assert effect["scaled"] == pytest.approx(_reference(model, X, y, scale=True).mean())
        assert effect["scaled"] > effect["unscaled"], f"scaling should help {type(model).__name__}"


def test_core_scaling_does_not_matter_for_trees(data):
    X, y = data
    effect = lab.scaling_effect(X, y, DecisionTreeClassifier(max_depth=4, random_state=0))
    assert effect["scaled"] == pytest.approx(effect["unscaled"], abs=0.01)


def test_stretch_knn_k_curve(data):
    X, y = data
    ks = [1, 5, 15]
    curve = lab.knn_k_curve(X, y, ks)
    assert len(curve) == 3
    for n, value in zip(ks, curve):
        assert value == pytest.approx(_reference(KNeighborsClassifier(n_neighbors=n), X, y).mean())


def test_stretch_tree_depth_curve(data):
    X, y = data
    curve = lab.tree_depth_curve(X, y, [1, 2, 4, None])
    assert len(curve["train"]) == len(curve["val"]) == 4
    assert curve["train"][-1] == pytest.approx(1.0)
    assert curve["train"][0] < curve["train"][-1]
    assert curve["train"][-1] - curve["val"][-1] > curve["train"][0] - curve["val"][0]


def test_challenge_tune_svm(data):
    X, y = data
    Cs, gammas = [0.1, 1.0, 10.0], ["scale", 0.01, 0.1]
    best = lab.tune_svm(X, y, Cs, gammas)
    assert best["C"] in Cs and best["gamma"] in gammas
    assert best["cv_accuracy"] >= _reference(SVC(kernel="rbf", C=1.0), X, y).mean() - 1e-9


def test_core_explain_in_your_own_words():
    """Each explain-back answer is filled in with a real answer (at least 15 words)."""
    keys = ["why_dummy_first", "why_scaling_knn_svm", "tree_depth"]
    explain = getattr(lab, "EXPLAIN", {})
    for key in keys:
        answer = str(explain.get(key, "")).strip()
        assert len(answer.split()) >= 15, f"EXPLAIN[{key!r}]: write two or three sentences in your own words"
