"""Scikit-learn pipelines for the hand-crafted feature baselines.

Every builder returns a complete ``Pipeline`` so that scaling (and any other
transformation) is saved with the fitted model and repeated exactly at
inference time. All estimators expose ``predict_proba`` for the app.
"""

from pathlib import Path
from typing import Any

import joblib
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_knn(n_neighbors: int = 5, weights: str = "distance") -> Pipeline:
    """KNN on standardized features; distance weighting reduces majority bias."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)),
    ])


def build_svm(
    C: float = 10.0,
    gamma: str | float = "scale",
    pca_components: int | float | None = None,
    random_state: int = 42,
) -> Pipeline:
    """RBF SVM on standardized features with balanced class weights.

    ``pca_components`` optionally reduces very long descriptors (HOG has 8,100
    dimensions at 128 x 128) before the kernel, which speeds up training and
    often helps generalization.
    """
    steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components, random_state=random_state)))
    steps.append((
        "svm",
        SVC(
            C=C,
            gamma=gamma,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=random_state,
        ),
    ))
    return Pipeline(steps)


def build_random_forest(
    n_estimators: int = 500,
    max_depth: int | None = None,
    min_samples_leaf: int = 1,
    random_state: int = 42,
) -> Pipeline:
    """Random forest with per-bootstrap class balancing."""
    return Pipeline([
        ("rf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        )),
    ])


def build_logistic_regression(C: float = 1.0, random_state: int = 42) -> Pipeline:
    """Multinomial logistic regression, used on pretrained CNN embeddings."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(
            C=C,
            max_iter=5000,
            class_weight="balanced",
            random_state=random_state,
        )),
    ])


# Small validation grids. Select on the validation split only; never on test.
PARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "knn": [{"n_neighbors": k, "weights": w} for k in (3, 5, 7, 9, 15) for w in ("uniform", "distance")],
    "svm": [{"C": c, "gamma": "scale"} for c in (1.0, 3.0, 10.0, 30.0)],
    "random_forest": [
        {"n_estimators": 500, "max_depth": d, "min_samples_leaf": leaf}
        for d in (None, 20) for leaf in (1, 2)
    ],
    "logistic_regression": [{"C": c} for c in (0.01, 0.1, 1.0)],
}

BUILDERS = {
    "knn": build_knn,
    "svm": build_svm,
    "random_forest": build_random_forest,
    "logistic_regression": build_logistic_regression,
}


def save_model(model: Any, path: str | Path) -> Path:
    """Save a fitted pipeline, creating parent directories."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, destination)
    return destination


def load_model(path: str | Path) -> Any:
    """Load a fitted pipeline saved with :func:`save_model`."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"Model not found: {source}. Train it with scripts/train_classifiers.py "
            "or notebooks/04_traditional_ml.ipynb."
        )
    return joblib.load(source)
