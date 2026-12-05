import pytest

from triage import config
from triage.vectorstore import retrieve


def test_returns_k_results_sorted_by_score(index_dir):
    results = retrieve("there is a pothole on my street", k=5, chroma_dir=index_dir)
    assert len(results) == 5
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_results_are_real_catalogue_types(index_dir, catalog):
    names = {e.request_type for e in catalog}
    for r in retrieve("tree fell on the road", k=5, chroma_dir=index_dir):
        assert r.request_type in names
        assert r.division


@pytest.mark.parametrize("query, expected", [
    ("huge pothole on Bloor, almost wrecked my car", "Road Pothole / Road Damage"),
    ("no heat in my apartment and it's freezing", "Adequate Heat"),
    ("neighbour's dog barks all night", "Animal Noise"),
    ("water gushing out of the road", "Watermain-Possible Break"),
    ("my recycling wasn't picked up", "Res / Recycle / Not Picked Up"),
    # non-English: needs a multilingual embedding model
    ("hay un bache enorme en mi calle", "Road Pothole / Road Damage"),
    ("il n'y a pas de chauffage dans mon appartement", "Adequate Heat"),
])
def test_obvious_queries_land_in_top3(index_dir, query, expected):
    top3 = [r.request_type for r in retrieve(query, k=3, chroma_dir=index_dir)]
    assert expected in top3


def test_refuses_index_built_with_another_model(index_dir, monkeypatch):
    """Vectors from different models aren't comparable, so this must fail loudly."""
    monkeypatch.setattr(config, "EMBED_MODEL", "some/other-model")
    with pytest.raises(RuntimeError, match="Rebuild"):
        retrieve("pothole", chroma_dir=index_dir)
