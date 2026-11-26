from scripts.judge_answers import pair_rows, win_rate


def test_pair_rows_match_two_models_on_the_same_questions():
    rows = [
        {"model": "ncm", "question_id": 1, "question": "q1", "reference": "r1", "text": "a"},
        {"model": "ar", "question_id": 1, "question": "q1", "reference": "r1", "text": "b"},
        {"model": "ncm", "question_id": 2, "question": "q2", "reference": "r2", "text": "c"},
    ]
    pairs = pair_rows(rows, rows, "ncm", "ar")
    assert pairs == [{"question_id": 1, "question": "q1", "reference": "r1", "x": "a", "y": "b"}]


def test_win_rate_averages_both_orders_and_counts_agreeing_verdicts():
    # Per question: P(x better) with x shown first, and P(x better) with x shown second.
    verdicts = [(0.9, 0.8), (0.2, 0.6), (0.1, 0.3)]
    report = win_rate(verdicts)
    assert abs(report["x_preferred"] - (0.85 + 0.4 + 0.2) / 3) < 1e-9
    # Decisive only when both orders agree: question 1 for x, question 3 for y.
    assert all(abs(report[k] - 1 / 3) < 1e-9 for k in ("x_wins", "y_wins", "split"))
    low, high = report["x_preferred_95"]
    assert low < report["x_preferred"] < high
