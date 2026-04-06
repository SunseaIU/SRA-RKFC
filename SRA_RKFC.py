import numpy as np
from kernel import rbf_kernel,weighted_centered_kernel
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_array
from scipy.optimize import linear_sum_assignment

class RobustKernelCluster(BaseEstimator, ClusterMixin):
    def __init__(self,n_clusters,q_ratio,kernel,d, lam, rho, max_iter=50, tol=1e-5):
        self.n_clusters = n_clusters
        self.d = d
        self.lam = lam
        self.rho = rho
        self.q_ratio = q_ratio
        self.max_iter = max_iter
        self.tol = tol

        # 原有迭代变量初始化
        self.M = self.n_clusters
        self.Y = None
        self.p = None
        self.A = None
        self.K = None
        self.K_tilde = None
        self.loss_history = []
        self.acc_history = []
        self.ari_history = []
        self.labels_ = None

    def _init_params(self, N):
        self.Y = np.random.rand(N, self.M)
        self.Y /= self.Y.sum(axis=1, keepdims=True)
        q = int(self.q_ratio * N)
        self.p = np.zeros(N)
        self.p[np.random.choice(N, q, replace=False)] = 1
        self.A = np.random.randn(N, self.d)

    def _compute_kernel_matrix(self, X):
        X = check_array(X)
        return rbf_kernel(X)

    def _compute_dist_to_mu(self, k):
        N = self.K.shape[0]
        omega = self.p * self.Y[:, k]
        sum_omega = np.sum(omega)
        sum_omega = max(sum_omega, 1e-8)
        K_diag = np.diag(self.K)
        term1 = K_diag
        term2 = 2 * (omega @ self.K) / sum_omega
        term3 = (omega.T @ self.K @ omega) / (sum_omega ** 2)
        return term1 - term2 + term3

    def _update_Y(self, X):
        N = X.shape[0]
        dists = np.zeros((N, self.M))
        for k in range(self.M):
            dists[:, k] = self._compute_dist_to_mu(k)
        logits = -self.p.reshape(-1, 1) * dists / self.lam
        exp_logits = np.exp(logits)
        self.Y = exp_logits / (exp_logits.sum(axis=1, keepdims=True) + 1e-8)

    def _update_A(self):
        self.K_tilde = weighted_centered_kernel(self.K, self.p)
        W = np.diag(self.p / (np.sum(self.p) + 1e-8))
        M_mat = self.K_tilde @ W @ self.K_tilde
        eig_vals, eig_vecs = np.linalg.eigh(M_mat)
        idx = np.argsort(eig_vals)[::-1][:self.d]
        self.A = eig_vecs[:, idx]

    def _update_p(self):
        N = self.K.shape[0]
        q = int(self.q_ratio * N)
        L = np.zeros(N)
        all_dists = np.zeros((N, self.M))
        for k in range(self.M):
            all_dists[:, k] = self._compute_dist_to_mu(k)
        for i in range(N):
            cluster_loss = np.sum(self.Y[i] * all_dists[i])
            recon_loss = self.K_tilde[i, i] - self.K_tilde[i, :] @ self.A @ self.A.T @ self.K_tilde[:, i]
            L[i] = cluster_loss + self.rho * recon_loss
        threshold = np.sort(L)[q - 1] if q > 0 else 0
        self.p = (L <= threshold).astype(float)

    def _compute_loss(self):
        N = self.K.shape[0]
        loss_cluster = 0
        for k in range(self.M):
            dist = self._compute_dist_to_mu(k)
            loss_cluster += np.sum(self.p * self.Y[:, k] * dist)
        loss_entropy = self.lam * np.sum(self.Y * np.log(self.Y + 1e-8))
        loss_recon = 0
        for i in range(N):
            recon = self.K_tilde[i, i] - self.K_tilde[i, :] @ self.A @ self.A.T @ self.K_tilde[:, i]
            loss_recon += self.p[i] * recon
        loss_recon *= self.rho
        total_loss = loss_cluster + loss_entropy + loss_recon
        return total_loss

    def _calculate_accuracy(self, y_pred, y_true):
        y_true = np.ravel(y_true)
        y_pred = np.ravel(y_pred)
        y_true_min = np.min(y_true)
        y_true_0based = y_true - y_true_min
        n_clusters = len(np.unique(y_true_0based))
        confusion_matrix = np.zeros((n_clusters, n_clusters), dtype=int)
        for t, p in zip(y_true_0based, y_pred):
            confusion_matrix[t, p] += 1
        row_ind, col_ind = linear_sum_assignment(-confusion_matrix)
        correct = sum(confusion_matrix[r, c] for r, c in zip(row_ind, col_ind))
        accuracy = correct / len(y_true)
        return round(accuracy, 4)

    def fit(self, X, y_true, q_true):
        N, _ = X.shape
        self._init_params(N)
        self.K = self._compute_kernel_matrix(X)
        self._update_A()
        initial_loss = self._compute_loss()
        self.loss_history.append(initial_loss)
        initial_labels = np.argmax(self.Y, axis=1)
        initial_acc = None
        initial_ari = None
        if y_true is not None:
            initial_acc = self._calculate_accuracy(initial_labels, y_true)
            initial_ari = adjusted_rand_score(y_true, initial_labels)
            self.acc_history.append(initial_acc)
            self.ari_history.append(initial_ari)

        print("开始迭代训练...")
        print("-" * 80)
        print(f"{'迭代次数':<8} {'损失值':<15} {'准确率':<10} {'ARI':<10}")
        print("-" * 80)
        if y_true is not None:
            print(f"{0:<8} {initial_loss:<15.6f} {initial_acc:<10.4f} {initial_ari:<10.4f}")
        else:
            print(f"{0:<8} {initial_loss:<15.6f} {'-':<10} {'-':<10}")

        for iter in range(self.max_iter):
            old_loss = self._compute_loss()
            self._update_Y(X)
            self._update_A()
            self._update_p()
            new_loss = self._compute_loss()
            current_labels = np.argmax(self.Y, axis=1)
            self.loss_history.append(new_loss)
            acc = None
            ari = None
            if y_true is not None:
                acc = self._calculate_accuracy(current_labels, y_true)
                ari = adjusted_rand_score(y_true, current_labels)
                self.acc_history.append(acc)
                self.ari_history.append(ari)
                print(f"{iter + 1:<8} {new_loss:<15.6f} {acc:<10.4f} {ari:<10.4f}")
            else:
                print(f"{iter + 1:<8} {new_loss:<15.6f} {'-':<10} {'-':<10}")

            if abs(old_loss - new_loss) < self.tol:
                print("-" * 80)
                print(f"收敛于第{iter + 1}轮迭代")
                break
        self.labels_ = np.argmax(self.Y, axis=1)
        if y_true is not None:
            final_acc = self._calculate_accuracy(self.labels_, y_true)
            final_ari = adjusted_rand_score(self.labels_, y_true)
            print("-" * 80)
            print(f"最终结果 | 损失值: {self.loss_history[-1]:.6f} | 准确率: {final_acc:.4f} | ARI: {final_ari:.4f}")
        else:
            print("-" * 80)
            print(f"最终结果 | 损失值: {self.loss_history[-1]:.6f}")
        return self


