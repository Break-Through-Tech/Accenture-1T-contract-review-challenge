from src.cuad_data import build_categories, build_contracts, build_grid, build_spans


def _raw():
    context = "This Agreement is governed by New York law."
    qas = [
        {"id": "Doc__Governing Law", "question": "q", "is_impossible": False,
         "answers": [{"text": "governed by New York law", "answer_start": 18}]},
        {"id": "Doc__Price Restrictions", "question": "q", "is_impossible": True, "answers": []},
    ]
    return {"data": [{"title": "Doc", "paragraphs": [{"context": context, "qas": qas}]}]}


def test_grid_keeps_categories_with_no_highlights():
    raw = _raw()
    grid = build_grid(build_contracts(raw), build_spans(raw), build_categories(raw))
    assert set(grid["category"]) == {"Governing Law", "Price Restrictions"}
    row = grid.set_index("category").loc["Price Restrictions"]
    assert row["n_spans"] == 0 and not row["has_clause"]


def test_build_categories_strips_train_answer_slot_suffix():
    raw = _raw()
    raw["data"][0]["paragraphs"][0]["qas"][0]["id"] = "Doc__Governing Law_0"
    assert build_categories(raw) == ["Governing Law", "Price Restrictions"]
