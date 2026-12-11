import json
import math

import numpy as np
import pytest
from conftest import PHASE2_NOTEBOOK, notebook_function

from fakenews.config import CLIP_MODEL_ID
from fakenews.fusion import Fusion, combine, fused_prob


def sig(z):
    return 1 / (1 + math.exp(-z))


SIMPLE = {"features": ["prob_fake_bert", "clip_similarity"], "coef": [2.0, -3.0], "intercept": 0.5,
          "embedding_classifier": None, "clip_model": CLIP_MODEL_ID,
          "similarity_quantiles": list(np.linspace(0.10, 0.40, 101))}
WITH_EMBEDDINGS = {"features": ["prob_fake_bert", "clip_similarity", "prob_fake_clip_embeddings"],
                   "coef": [1.5, -2.0, 3.0], "intercept": -1.0, "clip_model": CLIP_MODEL_ID,
                   "embedding_classifier": {"coef": [0.5, -0.5, 1.0, 2.0], "intercept": 0.1}}


def test_simple_fusion_is_a_logistic_regression():
    assert Fusion(SIMPLE).prob_fake(0.8, 0.2) == pytest.approx(sig(2.0 * 0.8 - 3.0 * 0.2 + 0.5))


def test_fusion_with_embedding_classifier():
    image_emb, text_emb = np.array([1.0, 0.0]), np.array([0.6, 0.8])
    p_emb = sig(0.5 * 1.0 - 0.5 * 0.0 + 1.0 * 0.6 + 2.0 * 0.8 + 0.1)
    expected = sig(1.5 * 0.3 - 2.0 * 0.25 + 3.0 * p_emb - 1.0)
    fusion = Fusion(WITH_EMBEDDINGS)
    assert fusion.prob_fake(0.3, 0.25, image_emb, text_emb) == pytest.approx(expected)
    assert combine(0.3, 0.25, fusion, image_emb, text_emb) == pytest.approx(expected)


def test_a_higher_text_score_gives_a_higher_final_score():
    fusion = Fusion(SIMPLE)
    assert fusion.prob_fake(0.9, 0.25) > fusion.prob_fake(0.1, 0.25)


def test_similarity_percentile_and_usual_range():
    fusion = Fusion(SIMPLE)
    assert fusion.similarity_percentile(0.25) == pytest.approx(50, abs=1)
    assert fusion.similarity_percentile(0.0) == 0
    assert fusion.similarity_percentile(0.9) == 100
    assert fusion.usual_similarity == pytest.approx((0.13, 0.37))
    assert Fusion({**SIMPLE, "similarity_quantiles": []}).similarity_percentile(0.25) is None


def test_load_from_file(tmp_path):
    path = tmp_path / "fusion.json"
    path.write_text(json.dumps({**SIMPLE, "name": "Fusion A", "quick_test": True,
                                "test_results": [{"model": "BERT (text only)", "f1": 0.9}]}))
    fusion = Fusion.load(path)
    assert fusion.name == "Fusion A" and fusion.quick_test
    assert fusion.test_results[0]["f1"] == 0.9
    assert fusion.prob_fake(0.8, 0.2) == pytest.approx(sig(1.5))


@pytest.mark.parametrize("broken", [
    {**SIMPLE, "features": ["prob_fake_bert", "something_else"]},           # unknown input
    {**SIMPLE, "coef": [2.0]},                                              # one weight is missing
    {**WITH_EMBEDDINGS, "embedding_classifier": None},                      # classifier is missing
    {**SIMPLE, "clip_model": "openai/clip-vit-large-patch14"},              # made with another CLIP
    {**SIMPLE, "features": []},
    ["not", "a", "dict"],
])
def test_broken_files_are_rejected(broken):
    with pytest.raises(ValueError):
        Fusion(broken)


def notebook_namespace():
    ns = {"np": np}
    exec("\n\n".join(notebook_function(PHASE2_NOTEBOOK, name)
                     for name in ("sigmoid", "fused_prob", "plain_weights")), ns)
    return ns


def test_matches_notebook():
    """The app must combine the scores exactly like the notebook's own check does."""
    theirs = notebook_namespace()["fused_prob"]
    rng = np.random.default_rng(1)
    for _ in range(50):
        p, s = rng.uniform(0, 1), rng.uniform(0.05, 0.45)
        image_emb, text_emb = rng.normal(size=2), rng.normal(size=2)
        for spec in (SIMPLE, WITH_EMBEDDINGS):
            assert fused_prob(spec, p, s, image_emb, text_emb) == theirs(spec, p, s, image_emb, text_emb)


def test_exported_weights_match_scikit_learn():
    """Notebook: (scale, then Logistic Regression) -> plain weights. The app's maths must give the same answers."""
    pytest.importorskip("sklearn")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(2)
    n, dim = 400, 6
    emb = rng.normal(size=(n, 2 * dim))                                # image + headline embeddings
    p_text, sim = rng.uniform(0, 1, n), rng.uniform(0.1, 0.4, n)
    y = (p_text + 3 * sim + 0.3 * emb[:, 0] + rng.normal(0, 0.3, n) > 1.25).astype(int)

    plain_weights = notebook_namespace()["plain_weights"]
    emb_model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(emb, y)
    p_emb = emb_model.predict_proba(emb)[:, 1]
    X = np.column_stack([p_text, sim, p_emb])
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y)

    (coef, intercept), (emb_coef, emb_intercept) = plain_weights(model), plain_weights(emb_model)
    spec = json.loads(json.dumps({                                     # through JSON, like the real file
        "features": ["prob_fake_bert", "clip_similarity", "prob_fake_clip_embeddings"],
        "coef": coef, "intercept": intercept, "clip_model": CLIP_MODEL_ID,
        "embedding_classifier": {"coef": emb_coef, "intercept": emb_intercept}}))
    fusion = Fusion(spec)
    ours = [fusion.prob_fake(p_text[i], sim[i], emb[i, :dim], emb[i, dim:]) for i in range(n)]
    assert np.allclose(ours, model.predict_proba(X)[:, 1], atol=1e-9)
