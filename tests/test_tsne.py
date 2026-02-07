import math
from ml_masterclass.unsupervised.tsne import tsne_embed

def test_tsne_embedding_is_finite_and_has_requested_dimension():
    embedding = tsne_embed([[0.], [.2], [1.], [4.], [4.1], [5.]], n_components=2, perplexity=2., n_iter=20)
    assert len(embedding) == 6
    assert all(len(row) == 2 and all(map(math.isfinite, row)) for row in embedding)
