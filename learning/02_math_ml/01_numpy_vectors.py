"""Vectors, shapes, dot product, cosine similarity, statistics, softmax."""

import numpy as np

# Toy 4-dimensional "embeddings" for three EDI policies and one query.
docs = np.array(
    [
        [0.9, 0.1, 0.0, 0.2],  # 101 annual leave
        [0.1, 0.8, 0.3, 0.0],  # 102 customer refunds
        [0.0, 0.2, 0.9, 0.1],  # 103 MFA security
    ]
)
doc_ids = [101, 102, 103]
query = np.array([0.8, 0.2, 0.1, 0.1])  # "how many vacation days?"

print("docs.shape :", docs.shape)  # (3, 4): 3 vectors, 4 dimensions each
print("query.shape:", query.shape)  # (4,)

# Dot product: sum of element-wise products. Large when vectors point the same way.
print("dot(query, doc101):", np.dot(query, docs[0]))


# Cosine similarity = dot(a, b) / (|a| * |b|), range [-1, 1], ignores length.
def cosine_scores(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    norms = np.where(norms == 0, 1e-12, norms)  # guard zero-length vectors
    return (matrix @ vector) / norms  # (3, 4) @ (4,) -> (3,)


scores = cosine_scores(docs, query)
print("cosine scores:", np.round(scores, 3))

top_k = np.argsort(scores)[::-1][:2]  # indices of highest scores first
print("top-2 doc ids:", [doc_ids[i] for i in top_k])

# Statistics on one feature column.
lengths = np.array([120, 95, 300, 110, 105])
print("mean:", lengths.mean(), "std:", round(lengths.std(), 1))
print("z-scores:", np.round((lengths - lengths.mean()) / lengths.std(), 2))

# Softmax turns raw scores (logits) into probabilities that sum to 1.
logits = np.array([2.0, 1.0, 0.1])
probs = np.exp(logits - logits.max()) / np.exp(logits - logits.max()).sum()
print("softmax:", np.round(probs, 3), "sum:", probs.sum())
