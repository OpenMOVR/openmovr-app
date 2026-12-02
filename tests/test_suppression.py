"""Small-cell pooling (utils/suppression.py). The app repo is public: these pin the rule."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.suppression import POOL_LABEL, pool_small, pool_small_rows  # noqa: E402


def test_small_pool_folds_in_next_smallest_and_names_it():
    out = pool_small({"Male": 2254, "Female": 1184, "Unspecified": 4, "Non-binary": 2})
    assert out == {"Male": 2254, "Female (incl. categories under 11)": 1190}


def test_pool_of_small_categories_reaching_11_is_published_anonymously():
    out = pool_small({"A": 100, "B": 6, "C": 7})
    assert out == {"A": 100, POOL_LABEL: 13}


def test_existing_bucket_of_11_or_more_is_left_alone():
    out = pool_small({"A": 100, "Suppressed (n<11)": 14})
    assert out == {"A": 100, POOL_LABEL: 14}


def test_existing_small_bucket_is_repaired():
    out = pool_small({"Yes": 493, "No": 14, "Unknown": 12, "Suppressed (n<11)": 2})
    assert out == {"Yes": 493, "No": 14, "Unknown (incl. categories under 11)": 14}


def test_everything_small_is_withheld():
    assert pool_small({"Suppressed (n<11)": 3}) == {POOL_LABEL: None}


def test_no_small_categories_is_unchanged():
    d = {"A": 20, "B": 0, "C": 11}
    assert pool_small(d) == d


def test_rows_keep_percentages_summed():
    rows = [{"label": "Male", "count": 2254, "pct": 65.4},
            {"label": "Female", "count": 1184, "pct": 34.4},
            {"label": "Suppressed (n<11)", "count": 6, "pct": 0.2}]
    out = pool_small_rows(rows)
    assert out[-1]["label"] == "Female (incl. categories under 11)"
    assert out[-1]["count"] == 1190 and out[-1]["pct"] == 34.6


def test_no_published_count_is_between_1_and_10():
    import itertools
    for a, b, c in itertools.product([0, 1, 5, 10, 11, 40], repeat=3):
        out = pool_small({"a": a, "b": b, "c": c, "big": 500})
        assert all(v is None or v == 0 or v >= 11 for v in out.values()), (a, b, c, out)


from utils.suppression import enforce_min_cell  # noqa: E402


def _no_small(obj):
    import json
    bad = []
    def walk(o, p=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if isinstance(v, int) and not isinstance(v, bool) and 0 < v < 11 and \
                        o.get("label") != "No ambulation data" and k not in ("mean", "median", "records"):
                    bad.append((p, k, v))
                walk(v, f"{p}.{k}")
        elif isinstance(o, list):
            for v in o:
                walk(v, p)
    walk(obj)
    return bad


def test_enforce_covers_every_shape():
    snap = {
        "education_level": [{"label": "A", "count": 50}, {"label": "B", "count": 6}, {"label": "C", "count": 3}],
        "age_at_enrollment": [{"label": "0-4", "count": 5}, {"label": "5-9", "count": 40},
                              {"label": "70-79", "count": 30}, {"label": "80+", "count": 2}],
        "site_locations": [{"facility_id": "1", "patient_count": 300, "by_disease": {"ALS": 300}},
                           {"facility_id": "2", "patient_count": 4, "by_disease": {"ALS": 4}},
                           {"facility_id": "3", "patient_count": 20, "by_disease": {"DMD": 20}}],
        "measures": {"uninsured": {"count": 1, "pct_of_responders": 0.1}},
        "distribution": {"Yes": 400, "No": 3},
        "summary": {"mean": 4, "median": 3},
        "ambulatory": [{"label": "Ambulatory", "count": 150}, {"label": "No ambulation data", "count": 2}],
    }
    out = enforce_min_cell(snap)
    assert not _no_small(out), _no_small(out)
    assert out["summary"] == {"mean": 4, "median": 3}
    assert out["ambulatory"][1]["count"] == 2
    assert [r["label"] for r in out["age_at_enrollment"]] == ["0-4 to 5-9", "70-79 to 80+"]
    assert out["site_locations"][1]["patient_count"] is None
    assert out["site_locations"][2]["patient_count"] is None  # complement hidden too
