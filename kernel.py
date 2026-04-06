import numpy as np
def rbf_kernel(X):
    return rbf_kernel(X, gamma='scale')

def weighted_centered_kernel(K, p):
    N = K.shape[0]
    w = p / np.sum(p)+1e-8
    w = w.reshape(-1, 1)
    one = np.ones((N, 1))
    K_centered = (np.eye(N) - one @ w.T) @ K @ (np.eye(N) - w @ one.T)
    return K_centered



