import torch

from smolncm.ar import build_ar
from smolncm.ar.model import ar_config
from smolncm.bench import Answer, ar_answer, regions_needed, rouge_l, summarize


def test_rouge_l_scores_the_longest_common_word_subsequence():
    assert rouge_l("the cat sat on the mat", "the cat sat on the mat") == 1.0
    assert rouge_l("dog", "the cat sat") == 0.0
    # Common subsequence "the cat the mat" (4 of 6 words each way) -> F1 = 4/6.
    assert abs(rouge_l("the cat ran to the mat", "the cat sat on the mat") - 4 / 6) < 1e-9
    assert rouge_l("", "anything") == 0.0
    # Case and punctuation do not count as differences.
    assert rouge_l("The cat.", "the cat") == 1.0


def test_rouge_l_parts_give_precision_recall_and_the_same_f1():
    from smolncm.bench import rouge_l_parts

    # 4 common words; 6 in the candidate, 4 in the reference.
    p, r, f = rouge_l_parts("the cat ran to the mat", "the cat the mat")
    assert abs(p - 4 / 6) < 1e-9 and r == 1.0
    assert abs(f - rouge_l("the cat ran to the mat", "the cat the mat")) < 1e-12
    assert rouge_l_parts("", "anything") == (0.0, 0.0, 0.0)


def test_repetition_counts_doubled_words_and_repeated_bigrams():
    from smolncm.bench import repetition

    stats = repetition("we we discussed the the plan")
    assert abs(stats["doubled_words"] - 2 / 6) < 1e-9  # "we we" and "the the" over 6 words
    assert repetition("a b a b")["repeated_bigrams"] == 1 / 3  # bigrams ab, ba, ab: one repeat
    assert repetition("") == {"doubled_words": 0.0, "repeated_bigrams": 0.0}


def test_bootstrap_interval_brackets_the_mean_and_narrows_with_more_data():
    from smolncm.bench import bootstrap_interval

    low, high = bootstrap_interval([0.0, 1.0] * 50, seed=0)
    assert low < 0.5 < high
    wide = bootstrap_interval([0.0, 1.0] * 10, seed=0)
    assert (high - low) < (wide[1] - wide[0])
    assert bootstrap_interval([0.3] * 5, seed=0) == (0.3, 0.3)


def test_regions_needed_rounds_up_to_whole_regions():
    assert regions_needed(1, 32) == 1
    assert regions_needed(32, 32) == 1
    assert regions_needed(33, 32) == 2


def test_oracle_settings_force_the_true_length_and_turn_off_more():
    from smolncm.bench import oracle_settings
    from smolncm.generator.generate import GenerationSettings

    base = GenerationSettings(percentile=0.7, seed=3)
    s = oracle_settings(base, reference_tokens=40, region_size=32, max_regions=16)
    assert s.regions_override == 2 and s.max_more == 0
    assert s.seed == 3 and s.percentile == 0.7  # everything else unchanged
    # A reference longer than the canvas allows is capped, as a real answer would be.
    assert oracle_settings(base, reference_tokens=600, region_size=32, max_regions=16).regions_override == 16


def _answer(model, ref_tokens, tokens, regions, seconds, passes, **extra):
    return Answer(model=model, question_id=0, text="", reference_tokens=ref_tokens, tokens=tokens,
                  seconds=seconds, passes=passes, rouge_l=0.5, regions=regions, **extra)


def test_summary_reports_length_fit_and_cost_per_model():
    answers = [
        _answer("ncm", 64, 60, regions=2, seconds=1.0, passes=5, level0_regions=3, more_fired=0, hit_limit=False),
        _answer("ncm", 100, 90, regions=5, seconds=2.0, passes=6, level0_regions=4, more_fired=1, hit_limit=False),
        _answer("ar", 64, 70, regions=None, seconds=4.0, passes=71, hit_limit=False),
        _answer("ar", 100, 512, regions=None, seconds=9.0, passes=512, hit_limit=True),
    ]
    summary = summarize(answers, region_size=32)
    ncm, ar = summary["ncm"], summary["ar"]
    assert ncm["n"] == 2 and ar["n"] == 2
    # Needed regions: 2 and 4. NCM kept 2 and 5: exact on one, within one region on both.
    assert ncm["regions_exact"] == 0.5 and ncm["regions_within_1"] == 1.0
    assert ncm["more_fired"] == 0.5
    assert ar["hit_limit"] == 0.5
    assert ncm["mean_seconds"] == 1.5 and ar["mean_passes"] == 291.5
    assert abs(ncm["length_ratio"] - (60 / 64 + 90 / 100) / 2) < 1e-9


def test_ar_answer_stops_at_im_end_and_counts_its_steps():
    torch.manual_seed(0)
    model = build_ar(ar_config(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2)).eval()
    tokens, passes, hit_limit = ar_answer(model, prompt=[5, 6, 7], max_new_tokens=8, device="cpu")
    assert 1 <= passes <= 8 and len(tokens) <= passes
    assert hit_limit == (passes == 8 and 2 not in tokens)
    assert 2 not in tokens  # IM_END is the stop marker, never part of the answer


def test_ar_loop_guard_blocks_repeated_ngrams():
    torch.manual_seed(0)
    model = build_ar(ar_config(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2)).eval()
    plain, _, _ = ar_answer(model, prompt=[5, 6, 7], max_new_tokens=40, device="cpu")
    guarded, _, _ = ar_answer(model, prompt=[5, 6, 7], max_new_tokens=40, device="cpu", no_repeat_ngram=2)
    repeats = lambda seq: len(list(zip(seq, seq[1:]))) - len(set(zip(seq, seq[1:])))  # noqa: E731
    assert repeats([5, 6, 7, *plain]) > 0, "a tiny random model loops without the guard"
    assert repeats([5, 6, 7, *guarded]) == 0, "no token pair repeats, prompt included"


def test_ar_sampling_is_off_by_default_and_repeats_under_a_seed():
    torch.manual_seed(0)
    model = build_ar(ar_config(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2)).eval()
    greedy = [ar_answer(model, prompt=[5, 6, 7], max_new_tokens=24, device="cpu")[0] for _ in range(2)]
    assert greedy[0] == greedy[1]
    sample = lambda seed: ar_answer(model, prompt=[5, 6, 7], max_new_tokens=24, device="cpu", temperature=1.5, top_p=0.9, seed=seed)[0]  # noqa: E731
    assert sample(3) == sample(3), "one seed, one answer: a benchmark run can be repeated"
    assert any(sample(seed) != greedy[0] for seed in range(4)), "sampling leaves the greedy path"


def test_ar_answer_lets_the_model_see_its_start_token():
    # The start token and PAD share ID 0. Left to itself, generate() takes every 0 in the input for
    # padding and hides it, so the AR would answer without the start token it was trained with.
    torch.manual_seed(0)
    model = build_ar(ar_config(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2)).eval()
    prompt = [5, 6, 7, 9, 4]
    ids = torch.tensor([[0, *prompt]])
    expected = []
    with torch.no_grad():
        for _ in range(12):  # greedy decoding by plain forward passes, every position attended
            expected.append(int(model(input_ids=ids).logits[0, -1].argmax()))
            if expected[-1] == 2:
                break
            ids = torch.cat([ids, torch.tensor([[expected[-1]]])], dim=1)
    seen = {}
    generate = model.generate
    model.generate = lambda *args, **kwargs: seen.update(kwargs) or generate(*args, **kwargs)
    tokens, _, _ = ar_answer(model, prompt, max_new_tokens=12, device="cpu")
    assert seen["attention_mask"].all(), "no position of the prompt may be hidden, the start token least of all"
    assert tokens == (expected[:-1] if expected[-1] == 2 else expected)


def test_ar_batch_answers_match_the_answers_given_alone():
    from smolncm.bench import ar_answers_batch

    torch.manual_seed(2)
    model = build_ar(ar_config(vocab_size=16, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2)).eval()
    with torch.no_grad():
        model.get_input_embeddings().weight[2].mul_(3)  # a random model never stops: make IM_END likely
    prompts = [[5, 6, 7], [9], [3, 4, 5, 6, 7, 8, 9], [11, 12], [13, 1, 4, 4], [8, 8]]
    alone = [ar_answer(model, p, max_new_tokens=24, device="cpu") for p in prompts]
    assert ar_answers_batch(model, prompts, max_new_tokens=24, device="cpu") == alone
    # Padding the prompts to a common multiple (fewer shapes for a compiled model) changes nothing.
    assert ar_answers_batch(model, prompts, max_new_tokens=24, device="cpu", pad_to=16) == alone
    assert len({steps for _, steps, _ in alone}) > 1, "rows must stop at different steps for this to test the cut"
