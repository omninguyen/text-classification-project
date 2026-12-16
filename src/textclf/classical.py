"""(1) Phân loại văn bản bằng phương pháp truyền thống.

Biểu diễn câu bằng Bag-of-Words / TF-IDF (n-gram từ và n-gram ký tự), rồi huấn luyện
Naive Bayes, Logistic Regression hoặc Linear SVM. Siêu tham số chọn bằng GridSearchCV
(5-fold stratified) trên tập train, chỉ đánh giá trên test một lần ở cuối.

Lưu ý với TREC: **không bỏ stop-word** — các từ hỏi (what, who, how, many...) chính là
tín hiệu quan trọng nhất. Ta cũng giữ cả token 1 ký tự (token_pattern mặc định bỏ chúng).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import LABELS, SEED
from .evaluation import FAMILY_CLASSICAL, MethodResult

WORD_TOKENS = r"(?u)\b\w+\b"

# scikit-learn >= 1.10 đổi tham số điều chuẩn của LogisticRegression từ C sang alpha = 1/C.
_LR_HAS_ALPHA = "alpha" in LogisticRegression().get_params()


def logistic_regression(c: float, **kwargs) -> LogisticRegression:
    """LogisticRegression với độ mạnh điều chuẩn C (chạy được cả scikit-learn cũ và mới)."""
    if _LR_HAS_ALPHA:
        return LogisticRegression(alpha=1 / c, **kwargs)
    return LogisticRegression(C=c, **kwargs)


def _lr_strength_grid(c_values: list[float]) -> dict:
    if _LR_HAS_ALPHA:
        return {"clf__alpha": [1 / c for c in c_values]}
    return {"clf__C": c_values}


@dataclass
class ClassicalSpec:
    method_id: str
    name: str
    pipeline: Pipeline
    param_grid: dict


def make_specs(seed: int = SEED) -> list[ClassicalSpec]:
    """4 cấu hình: đặc trưng x bộ phân loại, kèm lưới siêu tham số."""
    ngram_grid = [(1, 1), (1, 2), (1, 3)]
    return [
        ClassicalSpec(
            "classical_bow_nb",
            "BoW + Multinomial NB",
            Pipeline([
                ("vect", CountVectorizer(token_pattern=WORD_TOKENS)),
                ("clf", MultinomialNB()),
            ]),
            {"vect__ngram_range": ngram_grid, "clf__alpha": [0.05, 0.1, 0.3, 1.0]},
        ),
        ClassicalSpec(
            "classical_tfidf_lr",
            "TF-IDF + Logistic Regression",
            Pipeline([
                ("vect", TfidfVectorizer(token_pattern=WORD_TOKENS, sublinear_tf=True)),
                ("clf", LogisticRegression(max_iter=3000)),
            ]),
            {"vect__ngram_range": ngram_grid, **_lr_strength_grid([10, 30, 100, 300])},
        ),
        ClassicalSpec(
            "classical_tfidf_svm",
            "TF-IDF + Linear SVM",
            Pipeline([
                ("vect", TfidfVectorizer(token_pattern=WORD_TOKENS, sublinear_tf=True)),
                ("clf", LinearSVC(random_state=seed)),
            ]),
            {"vect__ngram_range": ngram_grid, "clf__C": [0.3, 1, 3, 10, 30]},
        ),
        ClassicalSpec(
            "classical_tfidf_wordchar_svm",
            "TF-IDF từ + ký tự + Linear SVM",
            Pipeline([
                ("vect", FeatureUnion([
                    ("word", TfidfVectorizer(token_pattern=WORD_TOKENS, sublinear_tf=True,
                                             ngram_range=(1, 2))),
                    ("char", TfidfVectorizer(analyzer="char_wb", sublinear_tf=True)),
                ])),
                ("clf", LinearSVC(random_state=seed)),
            ]),
            {"vect__char__ngram_range": [(2, 4), (2, 5)], "clf__C": [0.3, 1, 3]},
        ),
    ]


def grid_search(
    spec: ClassicalSpec, texts: list[str], labels: list[str], seed: int = SEED, n_jobs: int = -1
) -> GridSearchCV:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    gs = GridSearchCV(spec.pipeline, spec.param_grid, cv=cv, scoring="accuracy", n_jobs=n_jobs)
    gs.fit(texts, labels)
    return gs


def cv_results_table(gs: GridSearchCV) -> pd.DataFrame:
    """Kết quả GridSearch: mỗi tổ hợp siêu tham số và accuracy CV trung bình."""
    cols = [c for c in gs.cv_results_ if c.startswith("param_")]
    df = pd.DataFrame(gs.cv_results_)[cols + ["mean_test_score", "std_test_score", "rank_test_score"]]
    df.columns = [c.removeprefix("param_") for c in df.columns]
    return df.sort_values("rank_test_score").reset_index(drop=True)


def run(spec: ClassicalSpec, splits, seed: int = SEED) -> tuple[GridSearchCV, MethodResult]:
    """GridSearch trên train -> đo trên val -> dự đoán test -> MethodResult."""
    t0 = time.perf_counter()
    gs = grid_search(spec, splits.train["text"].tolist(), splits.train["label"].tolist(), seed)
    search_time = time.perf_counter() - t0
    model = gs.best_estimator_

    val_acc = float(np.mean(model.predict(splits.val["text"]) == splits.val["label"]))
    t0 = time.perf_counter()
    y_pred = model.predict(splits.test["text"].tolist())
    infer_time = time.perf_counter() - t0

    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(splits.test["text"].tolist())
        order = [list(model.classes_).index(label) for label in LABELS]
        proba = np.round(proba[:, order], 4).tolist()

    result = MethodResult(
        method_id=spec.method_id,
        name=spec.name,
        family=FAMILY_CLASSICAL,
        texts=splits.test["text"].tolist(),
        y_true=splits.test["label"].tolist(),
        y_pred=list(y_pred),
        proba=proba,
        train_time_s=round(gs.refit_time_, 3),
        infer_time_s=round(infer_time, 4),
        n_params=_count_params(model),
        n_trainable_params=_count_params(model),
        params={
            "best_params": {k: _fmt(v) for k, v in gs.best_params_.items()},
            "cv_accuracy": round(float(gs.best_score_), 4),
            "val_accuracy": round(val_acc, 4),
            "grid_search_time_s": round(search_time, 1),
        },
    )
    return gs, result


def _fmt(value) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _count_params(model: Pipeline) -> int:
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        return int(clf.coef_.size + np.size(clf.intercept_))
    if hasattr(clf, "feature_log_prob_"):
        return int(clf.feature_log_prob_.size + clf.class_log_prior_.size)
    return 0


def top_features(model: Pipeline, n: int = 8) -> pd.DataFrame:
    """Các n-gram có trọng số lớn nhất cho từng nhãn (mô hình tuyến tính trên 1 vectorizer)."""
    vect, clf = model.named_steps["vect"], model.named_steps["clf"]
    names = vect.get_feature_names_out()
    weights = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    rows = {}
    for label, w in zip(clf.classes_, weights):
        rows[label] = [names[i] for i in np.argsort(w)[::-1][:n]]
    return pd.DataFrame(rows).T.rename(columns=lambda i: f"top{i + 1}")
