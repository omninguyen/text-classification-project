import pandas as pd
import pytest

from textclf.config import LABELS
from textclf.data import load_trec, sample_few_shot
from textclf.evaluation import MethodResult, compute_metrics, load_results, results_table
from textclf.prompts import SYSTEM_PROMPT, build_turns, label_as_json, parse_label


@pytest.fixture(scope="module")
def splits():
    return load_trec()


def test_split_sizes_and_labels(splits):
    assert (len(splits.train), len(splits.val), len(splits.test)) == (4906, 546, 500)
    for df in (splits.train, splits.val, splits.test):
        assert set(df["label"]) == set(LABELS)
    # tỉ lệ nhãn giữ nguyên khi tách val (stratified)
    ratio = splits.val["label"].value_counts(normalize=True) - splits.train["label"].value_counts(
        normalize=True)
    assert ratio.abs().max() < 0.01


def test_bad_byte_is_cleaned(splits):
    assert any("sister city" in t for t in splits.train["text"].tolist() + splits.val["text"].tolist())


def test_few_shot_is_balanced(splits):
    shots = sample_few_shot(splits.train, k_per_label=3)
    assert shots["label"].value_counts().to_dict() == {label: 3 for label in LABELS}


def test_metrics_treat_invalid_as_wrong():
    m = compute_metrics(["HUM", "LOC", "NUM", "DESC"], ["HUM", None, "NUM", "XXX"])
    assert m["accuracy"] == 0.5


def test_method_result_roundtrip(tmp_path):
    r = MethodResult(method_id="dummy", name="Dummy", family="1. Truyền thống",
                     texts=["a", "b"], y_true=["HUM", "LOC"], y_pred=["HUM", "HUM"],
                     infer_time_s=0.5)
    loaded = MethodResult.load(r.save(tmp_path))
    assert loaded.y_pred == r.y_pred and loaded.metrics["accuracy"] == 0.5
    table = results_table(load_results(tmp_path))
    assert table.loc[0, "infer_ms_per_q"] == pytest.approx(250)


def test_prompt_building():
    few = pd.DataFrame({"text": ["Who wrote Hamlet ?"], "label": ["HUM"]})
    turns = build_turns("Where is Rome ?", few, label_as_json)
    assert turns == [
        {"role": "user", "content": "Who wrote Hamlet ?"},
        {"role": "assistant", "content": '{"label": "HUM"}'},
        {"role": "user", "content": "Where is Rome ?"},
    ]
    assert all(label in SYSTEM_PROMPT for label in LABELS)


@pytest.mark.parametrize("text,label", [("HUM", "HUM"), (" loc\n", "LOC"),
                                        ("The answer is NUM.", "NUM"), ("no idea", None)])
def test_parse_label(text, label):
    assert parse_label(text) == label
