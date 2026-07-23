import numpy as np

names = ["Page A", "Page B", "Page C", "Page D"]
N = len(names)

adj_matrix = np.array(
    [
        [0, 1, 1, 0],
        [0, 0, 1, 0],
        [1, 0, 0, 0],
        [0, 0, 1, 0],
    ],
    dtype=float,
)

out_degrees = adj_matrix.sum(axis=1)

M = np.zeros((N, N))
for i in range(N):
    if out_degrees[i] > 0:
        M[:, i] = adj_matrix[i, :] / out_degrees[i]
    else:
        M[:, i] = 1.0 / N

d = 0.85
Google_Matrix = d * M + (1 - d) / N * np.ones((N, N))

v = np.ones(N) / N

for _ in range(100):
    v = Google_Matrix @ v

for name, score in sorted(zip(names, v), key=lambda x: x[1], reverse=True):
    print(f"{name}: {score:.4f}")