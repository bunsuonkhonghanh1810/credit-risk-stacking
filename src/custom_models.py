import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def _to_float_array(X):
    return np.asarray(X, dtype=np.float64)


def _sigmoid(z):
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def _compute_bin_edges(X, n_bins=32):
    n_features = X.shape[1]
    edges_list = []
    X_binned = np.empty(X.shape, dtype=np.int32)
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    for j in range(n_features):
        col = X[:, j]
        edges = np.unique(np.quantile(col, quantiles))
        edges_list.append(edges)
        X_binned[:, j] = np.searchsorted(edges, col, side="right")
    return edges_list, X_binned


def _entropy(w0, w1):
    total = w0 + w1
    result = np.zeros_like(total, dtype=np.float64)
    valid = total > 0.0
    if not np.any(valid):
        return result
    p0 = np.zeros_like(total, dtype=np.float64)
    p1 = np.zeros_like(total, dtype=np.float64)
    p0[valid] = w0[valid] / total[valid]
    p1[valid] = w1[valid] / total[valid]
    m0 = p0 > 0.0
    m1 = p1 > 0.0
    result[m0] -= p0[m0] * np.log2(p0[m0])
    result[m1] -= p1[m1] * np.log2(p1[m1])
    return result


class CustomDecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        max_depth=6,
        min_samples_leaf=50,
        class_weight=None,
        n_bins=32,
        random_state=42,
    ):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.n_bins = n_bins
        self.random_state = random_state

    def _build_tree(self, X_binned, edges_list, w0_arr, w1_arr, idx, depth):
        w0_total = float(w0_arr[idx].sum())
        w1_total = float(w1_arr[idx].sum())
        total_w = w0_total + w1_total
        prob_1 = w1_total / total_w if total_w > 0.0 else 0.0

        if (
            depth >= self.max_depth
            or len(idx) < 2 * self.min_samples_leaf
            or w0_total <= 0.0
            or w1_total <= 0.0
        ):
            return {"leaf": True, "prob": prob_1}

        parent_entropy = float(_entropy(np.array([w0_total]), np.array([w1_total]))[0])
        best_gain = 0.0
        best_feature = -1
        best_bin = -1

        n_samples_node = len(idx)
        for j, edges in enumerate(edges_list):
            n_b = len(edges) + 1
            if n_b <= 1:
                continue
            bins_node = X_binned[idx, j]
            cnt_hist = np.bincount(bins_node, minlength=n_b)
            w0_hist = np.bincount(bins_node, weights=w0_arr[idx], minlength=n_b)
            w1_hist = np.bincount(bins_node, weights=w1_arr[idx], minlength=n_b)

            left_cnt = np.cumsum(cnt_hist)[:-1]
            right_cnt = n_samples_node - left_cnt
            valid = (left_cnt >= self.min_samples_leaf) & (
                right_cnt >= self.min_samples_leaf
            )
            if not np.any(valid):
                continue

            left_w0 = np.cumsum(w0_hist)[:-1]
            left_w1 = np.cumsum(w1_hist)[:-1]
            right_w0 = w0_total - left_w0
            right_w1 = w1_total - left_w1

            left_w = left_w0 + left_w1
            right_w = right_w0 + right_w1

            left_ent = _entropy(left_w0, left_w1)
            right_ent = _entropy(right_w0, right_w1)

            child_ent = (left_w * left_ent + right_w * right_ent) / total_w
            gains = np.where(valid, parent_entropy - child_ent, -1.0)
            local_best = int(np.argmax(gains))
            if gains[local_best] > best_gain:
                best_gain = float(gains[local_best])
                best_feature = j
                best_bin = local_best

        if best_feature == -1 or best_gain <= 1e-7:
            return {"leaf": True, "prob": prob_1}

        threshold = float(edges_list[best_feature][best_bin])
        left_mask = X_binned[idx, best_feature] <= best_bin
        left_idx = idx[left_mask]
        right_idx = idx[~left_mask]

        return {
            "leaf": False,
            "feature": best_feature,
            "threshold": threshold,
            "left": self._build_tree(
                X_binned, edges_list, w0_arr, w1_arr, left_idx, depth + 1
            ),
            "right": self._build_tree(
                X_binned, edges_list, w0_arr, w1_arr, right_idx, depth + 1
            ),
        }

    def _predict_node(self, node, X, idx, out):
        if node["leaf"]:
            out[idx] = node["prob"]
            return
        mask = X[idx, node["feature"]] <= node["threshold"]
        if np.any(mask):
            self._predict_node(node["left"], X, idx[mask], out)
        if np.any(~mask):
            self._predict_node(node["right"], X, idx[~mask], out)

    def fit(self, X, y):
        X_arr = _to_float_array(X)
        y_arr = np.asarray(y, dtype=np.int32)
        self.classes_ = np.array([0, 1])

        n_samples = len(y_arr)
        if self.class_weight == "balanced":
            n0 = max(int(np.sum(y_arr == 0)), 1)
            n1 = max(int(np.sum(y_arr == 1)), 1)
            w0_val = n_samples / (2.0 * n0)
            w1_val = n_samples / (2.0 * n1)
        else:
            w0_val = 1.0
            w1_val = 1.0

        w0_arr = np.where(y_arr == 0, w0_val, 0.0)
        w1_arr = np.where(y_arr == 1, w1_val, 0.0)

        edges_list, X_binned = _compute_bin_edges(X_arr, n_bins=self.n_bins)
        all_idx = np.arange(n_samples, dtype=np.int32)
        self.tree_ = self._build_tree(X_binned, edges_list, w0_arr, w1_arr, all_idx, 0)
        return self

    def predict_proba(self, X):
        X_arr = _to_float_array(X)
        out = np.zeros(X_arr.shape[0], dtype=np.float64)
        idx = np.arange(X_arr.shape[0], dtype=np.int32)
        self._predict_node(self.tree_, X_arr, idx, out)
        return np.column_stack([1.0 - out, out])

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


class CustomGaussianNB(ClassifierMixin, BaseEstimator):
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X_arr = _to_float_array(X)
        y_arr = np.asarray(y, dtype=np.int32)
        self.classes_ = np.array([0, 1])

        eps = self.var_smoothing * float(np.var(X_arr, axis=0).max())
        self.priors_ = np.zeros(2, dtype=np.float64)
        self.means_ = np.zeros((2, X_arr.shape[1]), dtype=np.float64)
        self.vars_ = np.zeros((2, X_arr.shape[1]), dtype=np.float64)

        for c in (0, 1):
            X_c = X_arr[y_arr == c]
            self.priors_[c] = len(X_c) / float(len(y_arr))
            self.means_[c] = np.mean(X_c, axis=0)
            self.vars_[c] = np.var(X_c, axis=0) + eps

        return self

    def predict_proba(self, X):
        X_arr = _to_float_array(X)
        log_posts = np.zeros((X_arr.shape[0], 2), dtype=np.float64)
        for c in (0, 1):
            log_prior = np.log(self.priors_[c])
            log_det = -0.5 * np.sum(np.log(2.0 * np.pi * self.vars_[c]))
            log_dist = -0.5 * np.sum(
                ((X_arr - self.means_[c]) ** 2) / self.vars_[c], axis=1
            )
            log_posts[:, c] = log_prior + log_det + log_dist

        max_log = np.max(log_posts, axis=1, keepdims=True)
        exp_posts = np.exp(log_posts - max_log)
        return exp_posts / np.sum(exp_posts, axis=1, keepdims=True)

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


class CustomLinearSVM(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        C=1.0,
        class_weight=None,
        max_iter=2000,
        lr=0.01,
        batch_size=512,
        random_state=42,
    ):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.lr = lr
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X, y):
        X_arr = _to_float_array(X)
        y_arr = np.asarray(y, dtype=np.int32)
        self.classes_ = np.array([0, 1])

        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X_arr.shape
        y_signed = np.where(y_arr == 1, 1.0, -1.0)

        if self.class_weight == "balanced":
            n0 = max(int(np.sum(y_arr == 0)), 1)
            n1 = max(int(np.sum(y_arr == 1)), 1)
            sw = np.where(
                y_arr == 1,
                n_samples / (2.0 * n1),
                n_samples / (2.0 * n0),
            )
        else:
            sw = np.ones(n_samples, dtype=np.float64)

        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        b_size = min(self.batch_size, n_samples)

        for step in range(self.max_iter):
            batch_idx = rng.integers(0, n_samples, size=b_size)
            X_b = X_arr[batch_idx]
            y_b = y_signed[batch_idx]
            sw_b = sw[batch_idx]

            margins = y_b * (X_b @ w + b)
            active = margins < 1.0

            grad_w = w / float(n_samples)
            grad_b = 0.0
            if np.any(active):
                weighted_y = sw_b[active] * y_b[active]
                grad_w -= self.C * (weighted_y @ X_b[active]) / float(b_size)
                grad_b = -self.C * float(np.sum(weighted_y)) / float(b_size)

            step_lr = self.lr / (1.0 + 0.001 * step)
            w -= step_lr * grad_w
            b -= step_lr * grad_b

        self.coef_ = w
        self.intercept_ = b

        scores = X_arr @ self.coef_ + self.intercept_
        self.platt_a_, self.platt_b_ = self._fit_platt_scaling(scores, y_arr)
        return self

    def _fit_platt_scaling(self, scores, y):
        a = 1.0
        b = 0.0
        y_float = y.astype(np.float64)
        n = float(len(y))
        for _ in range(300):
            p = _sigmoid(a * scores + b)
            err = p - y_float
            grad_a = float(np.dot(err, scores)) / n
            grad_b = float(np.sum(err)) / n
            a -= 0.1 * grad_a
            b -= 0.1 * grad_b
        return float(a), float(b)

    def decision_function(self, X):
        X_arr = _to_float_array(X)
        return X_arr @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        scores = self.decision_function(X)
        p1 = _sigmoid(self.platt_a_ * scores + self.platt_b_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


class CustomXGBoost(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=1.0,
        reg_lambda=1.0,
        gamma=0.0,
        min_child_weight=1.0,
        n_bins=32,
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight = scale_pos_weight
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.n_bins = n_bins
        self.random_state = random_state

    def _build_xgb_tree(
        self, X_binned, edges_list, g_arr, h_arr, idx, feat_subset, depth
    ):
        g_sum = float(g_arr[idx].sum())
        h_sum = float(h_arr[idx].sum())
        leaf_weight = -g_sum / (h_sum + self.reg_lambda)

        if depth >= self.max_depth or len(idx) < 2 or h_sum <= 0.0:
            return {"leaf": True, "weight": leaf_weight}

        parent_score = (g_sum * g_sum) / (h_sum + self.reg_lambda)
        best_gain = 0.0
        best_feature = -1
        best_bin = -1

        for j in feat_subset:
            edges = edges_list[j]
            n_b = len(edges) + 1
            if n_b <= 1:
                continue
            bins_node = X_binned[idx, j]
            g_hist = np.bincount(bins_node, weights=g_arr[idx], minlength=n_b)
            h_hist = np.bincount(bins_node, weights=h_arr[idx], minlength=n_b)

            g_left = np.cumsum(g_hist)[:-1]
            h_left = np.cumsum(h_hist)[:-1]
            g_right = g_sum - g_left
            h_right = h_sum - h_left

            valid = (h_left >= self.min_child_weight) & (
                h_right >= self.min_child_weight
            )
            if not np.any(valid):
                continue

            scores = (
                (g_left * g_left) / (h_left + self.reg_lambda)
                + (g_right * g_right) / (h_right + self.reg_lambda)
                - parent_score
            ) * 0.5 - self.gamma

            gains = np.where(valid, scores, -1.0)
            local_best = int(np.argmax(gains))
            if gains[local_best] > best_gain:
                best_gain = float(gains[local_best])
                best_feature = int(j)
                best_bin = local_best

        if best_feature == -1 or best_gain <= 0.0:
            return {"leaf": True, "weight": leaf_weight}

        threshold = float(edges_list[best_feature][best_bin])
        left_mask = X_binned[idx, best_feature] <= best_bin
        left_idx = idx[left_mask]
        right_idx = idx[~left_mask]

        return {
            "leaf": False,
            "feature": best_feature,
            "threshold": threshold,
            "left": self._build_xgb_tree(
                X_binned, edges_list, g_arr, h_arr, left_idx, feat_subset, depth + 1
            ),
            "right": self._build_xgb_tree(
                X_binned, edges_list, g_arr, h_arr, right_idx, feat_subset, depth + 1
            ),
        }

    def _predict_tree_node(self, node, X, idx, out):
        if node["leaf"]:
            out[idx] = node["weight"]
            return
        mask = X[idx, node["feature"]] <= node["threshold"]
        if np.any(mask):
            self._predict_tree_node(node["left"], X, idx[mask], out)
        if np.any(~mask):
            self._predict_tree_node(node["right"], X, idx[~mask], out)

    def fit(self, X, y):
        X_arr = _to_float_array(X)
        y_arr = np.asarray(y, dtype=np.float64)
        self.classes_ = np.array([0, 1])

        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X_arr.shape

        sample_w = np.where(y_arr == 1.0, self.scale_pos_weight, 1.0)
        pos_w = float(sample_w[y_arr == 1.0].sum())
        neg_w = max(float(sample_w[y_arr == 0.0].sum()), 1e-12)
        self.base_score_ = float(np.log(max(pos_w, 1e-12) / neg_w))

        edges_list, X_binned = _compute_bin_edges(X_arr, n_bins=self.n_bins)
        raw_preds = np.full(n_samples, self.base_score_, dtype=np.float64)

        n_sub_rows = max(int(self.subsample * n_samples), 1)
        n_sub_cols = max(int(self.colsample_bytree * n_features), 1)
        all_idx = np.arange(n_samples, dtype=np.int32)

        self.trees_ = []
        for _ in range(self.n_estimators):
            probs = _sigmoid(raw_preds)
            g_arr = sample_w * (probs - y_arr)
            h_arr = np.maximum(sample_w * probs * (1.0 - probs), 1e-12)

            row_idx = rng.choice(n_samples, size=n_sub_rows, replace=False).astype(
                np.int32
            )
            col_idx = rng.choice(n_features, size=n_sub_cols, replace=False)

            tree = self._build_xgb_tree(
                X_binned, edges_list, g_arr, h_arr, row_idx, col_idx, 0
            )
            self.trees_.append(tree)

            tree_preds = np.zeros(n_samples, dtype=np.float64)
            self._predict_tree_node(tree, X_arr, all_idx, tree_preds)
            raw_preds += self.learning_rate * tree_preds

        return self

    def predict_proba(self, X):
        X_arr = _to_float_array(X)
        n_samples = X_arr.shape[0]
        raw_preds = np.full(n_samples, self.base_score_, dtype=np.float64)
        all_idx = np.arange(n_samples, dtype=np.int32)
        tree_preds = np.empty(n_samples, dtype=np.float64)

        for tree in self.trees_:
            self._predict_tree_node(tree, X_arr, all_idx, tree_preds)
            raw_preds += self.learning_rate * tree_preds

        p1 = _sigmoid(raw_preds)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


class CustomMLP(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        hidden_layer_sizes=(16, 8),
        max_iter=300,
        lr=0.05,
        batch_size=256,
        momentum=0.9,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=42,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.lr = lr
        self.batch_size = batch_size
        self.momentum = momentum
        self.early_stopping = early_stopping
        self.validation_fraction = validation_fraction
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

    def _init_weights(self, layer_dims, rng):
        weights = []
        biases = []
        for i in range(len(layer_dims) - 1):
            in_dim = layer_dims[i]
            out_dim = layer_dims[i + 1]
            scale = np.sqrt(2.0 / in_dim) if i < len(layer_dims) - 2 else np.sqrt(1.0 / in_dim)
            weights.append(rng.normal(0.0, scale, size=(in_dim, out_dim)))
            biases.append(np.zeros((1, out_dim), dtype=np.float64))
        return weights, biases

    def _forward(self, X, weights, biases):
        activations = [X]
        pre_activations = []
        a = X
        for i in range(len(weights) - 1):
            z = a @ weights[i] + biases[i]
            pre_activations.append(z)
            a = np.maximum(0.0, z)
            activations.append(a)
        z_out = a @ weights[-1] + biases[-1]
        pre_activations.append(z_out)
        p_out = _sigmoid(z_out)
        activations.append(p_out)
        return activations, pre_activations

    def _bce_loss(self, y_true, y_pred):
        p = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))

    def fit(self, X, y):
        X_arr = _to_float_array(X)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        self.classes_ = np.array([0, 1])

        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X_arr.shape

        if self.early_stopping and n_samples >= 20:
            perm = rng.permutation(n_samples)
            val_n = max(int(n_samples * self.validation_fraction), 1)
            val_idx = perm[:val_n]
            tr_idx = perm[val_n:]
            X_tr, y_tr = X_arr[tr_idx], y_arr[tr_idx]
            X_val, y_val = X_arr[val_idx], y_arr[val_idx]
        else:
            X_tr, y_tr = X_arr, y_arr
            X_val, y_val = None, None

        layer_dims = [n_features] + list(self.hidden_layer_sizes) + [1]
        weights, biases = self._init_weights(layer_dims, rng)
        v_w = [np.zeros_like(w) for w in weights]
        v_b = [np.zeros_like(b) for b in biases]

        best_val_loss = float("inf")
        best_weights = [w.copy() for w in weights]
        best_biases = [b.copy() for b in biases]
        no_improve = 0

        n_tr = X_tr.shape[0]
        b_size = min(self.batch_size, n_tr)
        n_layers = len(weights)

        for _ in range(self.max_iter):
            order = rng.permutation(n_tr)
            for start in range(0, n_tr, b_size):
                batch = order[start : start + b_size]
                X_b = X_tr[batch]
                y_b = y_tr[batch]
                m = float(len(batch))

                activations, pre_activations = self._forward(X_b, weights, biases)
                delta = (activations[-1] - y_b) / m

                grad_w = [None] * n_layers
                grad_b = [None] * n_layers

                for l in range(n_layers - 1, -1, -1):
                    grad_w[l] = activations[l].T @ delta
                    grad_b[l] = np.sum(delta, axis=0, keepdims=True)
                    if l > 0:
                        delta = (delta @ weights[l].T) * (
                            pre_activations[l - 1] > 0.0
                        )

                for l in range(n_layers):
                    v_w[l] = self.momentum * v_w[l] - self.lr * grad_w[l]
                    v_b[l] = self.momentum * v_b[l] - self.lr * grad_b[l]
                    weights[l] += v_w[l]
                    biases[l] += v_b[l]

            if X_val is not None:
                val_acts, _ = self._forward(X_val, weights, biases)
                val_loss = self._bce_loss(y_val, val_acts[-1])
                if val_loss < best_val_loss - 1e-4:
                    best_val_loss = val_loss
                    best_weights = [w.copy() for w in weights]
                    best_biases = [b.copy() for b in biases]
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= self.n_iter_no_change:
                        break

        if X_val is not None:
            self.weights_ = best_weights
            self.biases_ = best_biases
        else:
            self.weights_ = weights
            self.biases_ = biases
        return self

    def predict_proba(self, X):
        X_arr = _to_float_array(X)
        acts, _ = self._forward(X_arr, self.weights_, self.biases_)
        p1 = acts[-1].ravel()
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)
