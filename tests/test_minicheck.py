import pytest

from ragbench.faithfulness import load_answers, score_answers
from ragbench.judges import MiniCheck


class StubMiniCheck(MiniCheck):
    """Supported = 0.9 when every claim word is in the chunk, else 0.1."""

    def __init__(self, **kwargs):
        super().__init__(model="stub", **kwargs)
        self.calls = []

    def _predict(self, pairs):
        self.calls.append(list(pairs))
        return [0.9 if set(c.lower().split()) <= set(d.lower().split()) else 0.1 for d, c in pairs]


def test_chunks_join_contexts_and_split_at_sentences():
    judge = MiniCheck(chunk_words=5)
    assert judge.chunks(["a b. c d.", "e f g."]) == ["a b. c d.", "e f g."]
    assert MiniCheck(chunk_words=500).chunks(["a b. c d.", "e f g."]) == ["a b. c d. e f g."]
    # One sentence longer than the limit is a chunk of its own.
    assert judge.chunks(["one two three four five six seven."]) == [
        "one two three four five six seven."
    ]
    assert judge.chunks([]) == [""]


def test_a_claim_can_draw_on_two_passages():
    judge = StubMiniCheck()
    items = [("a c", ["a b.", "c d."], "q"), ("z", ["a b.", "c d."], "q")]
    assert judge.support_batch(items) == [0.9, 0.1]
    # Both claims share the one chunk, in one model call.
    assert judge.calls == [[("a b. c d.", "a c"), ("a b. c d.", "z")]]


def test_support_is_the_best_chunk():
    judge = StubMiniCheck(chunk_words=2)
    assert judge.support("c", ["a b.", "c d."]) == 0.9
    assert len(judge.calls[0]) == 2


def test_minicheck_scores_answers_end_to_end():
    records = load_answers("tests/fixtures/faithfulness/answers.jsonl")
    result = score_answers(StubMiniCheck(), records, judge_spec="stub", rounds=100)
    assert result.agreement["labelled"] == len(records)
    assert "kappa" in result.agreement


def test_minicheck_is_lazy_and_checks_params():
    judge = MiniCheck(batch_size="4", chunk_words="300", label_ids=[3, 209])
    assert judge._loaded is None
    assert (judge.batch_size, judge.chunk_words, judge.label_ids) == (4, 300, (3, 209))
    with pytest.raises(ValueError):
        MiniCheck(chunk_words=0)
    with pytest.raises(ValueError):
        MiniCheck(label_ids=[1])


def test_predict_reads_the_two_answer_tokens():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    config = transformers.T5Config(
        vocab_size=300, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=2
    )
    torch.manual_seed(0)
    model = transformers.T5ForConditionalGeneration(config).eval()
    seen = []

    class Tokenizer:
        eos_token = "</s>"

        def __call__(self, texts, **kwargs):
            seen.extend(texts)
            ids = [[(ord(ch) % 290) + 5 for ch in t[:12]] for t in texts]
            width = max(map(len, ids))
            pad = [row + [0] * (width - len(row)) for row in ids]
            mask = [[1] * len(row) + [0] * (width - len(row)) for row in ids]
            return transformers.BatchEncoding(
                {"input_ids": torch.tensor(pad), "attention_mask": torch.tensor(mask)}
            )

    judge = MiniCheck(batch_size=2)
    judge._loaded = (Tokenizer(), model)
    pairs = [("doc one", "claim"), ("a longer document", "another claim"), ("d", "c")]
    probs = judge._predict(pairs)
    assert all(s.startswith("predict: ") and "</s>" in s for s in seen)

    # The same numbers by hand: softmax over logits for tokens 3 and 209 at the first step.
    enc = Tokenizer()([f"predict: {d}</s>{c}" for d, c in pairs])
    start = torch.zeros((len(pairs), 1), dtype=torch.long)
    with torch.inference_mode():
        logits = model(**enc, decoder_input_ids=start).logits[:, 0, :]
    expected = torch.softmax(logits[:, [3, 209]], dim=-1)[:, 1].tolist()
    assert probs == pytest.approx(expected, abs=1e-5)
    assert all(0.0 <= p <= 1.0 for p in probs)
