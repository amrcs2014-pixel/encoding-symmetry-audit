"""5-nearest-neighbour prediction with directly accumulated squared differences.

The shortcut |a|^2 + |b|^2 - 2ab loses the small distances to cancellation in single precision when a standardised
column has large outliers, and then picks wrong neighbours. Here the squared differences are summed column by column
in double precision (single precision is available for the inner loop of a search). Ties: lowest training index, then lowest class label."""
import numpy as np
import numba as nb


@nb.njit(fastmath=True)
def _acc(d, col, x):
    for j in range(d.size):
        t = col[j] - x
        d[j] += t * t


@nb.njit
def _predict(BT, ytr, A, C, K):
    n = BT.shape[1]
    d = np.empty(n, BT.dtype); bd = np.empty(K, BT.dtype); bi = np.zeros(K, np.int64); vote = np.zeros(C, np.int64); out = np.empty(A.shape[0], np.int64)
    for i in range(A.shape[0]):
        d[:] = 0
        for k in range(BT.shape[0]): _acc(d, BT[k], A[i, k])
        bd[:] = np.inf
        for j in range(n):
            v = d[j]
            if v < bd[K - 1]:
                k = K - 1
                while k > 0 and bd[k - 1] > v:
                    bd[k] = bd[k - 1]; bi[k] = bi[k - 1]; k -= 1
                bd[k] = v; bi[k] = j
        vote[:] = 0
        for k in range(K): vote[ytr[bi[k]]] += 1
        out[i] = vote.argmax()
    return out


def predict(Xtr, ytr, Xq, n_classes, k=5, dtype=np.float64):
    """Xtr, Xq: rows x selected columns."""
    return _predict(np.ascontiguousarray(Xtr.T).astype(dtype), np.asarray(ytr, np.int64), np.ascontiguousarray(Xq).astype(dtype), n_classes, k)
