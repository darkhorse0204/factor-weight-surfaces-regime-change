"""Bayesian Additive Regression Trees (BART) -- a self-contained NumPy implementation.

Implements the model and Metropolis-within-Gibbs (Bayesian backfitting) sampler of
Chipman, George & McCulloch (2010, Annals of Applied Statistics 4(1):266-298), with
the grow / prune / change proposal scheme and transition ratios described by
Kapelner & Bleich (2016, Journal of Statistical Software 70(4)).

Model
-----
    y_i = sum_{j=1}^m g(x_i; T_j, M_j) + e_i,   e_i ~ N(0, sigma^2)

Priors (defaults follow Chipman et al., 2010):
  * tree depth prior   P(node at depth d is internal) = alpha (1 + d)^(-beta), alpha=0.95, beta=2
  * splitting rule     predictor uniform over predictors with >=2 distinct values in the node;
                       cut-point uniform over the node's distinct values (excluding the maximum)
  * leaf values        mu ~ N(0, sigma_mu^2), sigma_mu = 0.5 / (k sqrt(m)), k = 2
                       (y is min-max rescaled to [-0.5, 0.5])
  * noise              sigma^2 ~ nu lambda / chi^2_nu, nu = 3, lambda set so that
                       P(sigma < sigma_hat) = q = 0.90, sigma_hat = residual SD of a linear fit.

The leaf values are integrated out in the Metropolis-Hastings step for each tree,
then drawn from their Gaussian full conditional; sigma^2 is drawn from its inverse-gamma
full conditional. Predictions for test inputs are accumulated during sampling, so no
tree structures need to be stored.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

P_GROW, P_PRUNE, P_CHANGE = 2.5 / 9, 2.5 / 9, 4.0 / 9


@dataclass
class BARTResult:
    train_draws: np.ndarray          # (n_draws, n_train) posterior draws of f(x), original y scale
    test_draws: np.ndarray           # (n_draws, n_test)
    sigma_draws: np.ndarray          # (n_draws,) original y scale
    accept_rate: dict = field(default_factory=dict)
    var_counts: np.ndarray | None = None   # (p,) average number of splitting rules using each predictor

    @property
    def train_mean(self):
        return self.train_draws.mean(0)

    @property
    def test_mean(self):
        return self.test_draws.mean(0)

    def predictive_interval(self, level=0.9, which="test", rng=None):
        """Posterior predictive interval (includes observation noise)."""
        rng = np.random.default_rng(rng)
        f = self.test_draws if which == "test" else self.train_draws
        ysim = f + rng.standard_normal(f.shape) * self.sigma_draws[:, None]
        a = (1 - level) / 2
        return np.quantile(ysim, a, axis=0), np.quantile(ysim, 1 - a, axis=0)


class _Tree:
    """A single regression tree stored as parallel dictionaries keyed by node id."""

    __slots__ = ("var", "cut", "left", "right", "parent", "depth", "leaves", "next_id",
                 "train_leaf", "test_leaf", "mu")

    def __init__(self, n, n_test):
        self.var, self.cut, self.left, self.right = {}, {}, {}, {}
        self.parent, self.depth = {0: -1}, {0: 0}
        self.leaves = {0}
        self.next_id = 1
        self.train_leaf = np.zeros(n, dtype=np.int64)
        self.test_leaf = np.zeros(n_test, dtype=np.int64)
        self.mu = {0: 0.0}

    def singly_internal(self):
        return [v for v in self.var if self.left[v] in self.leaves and self.right[v] in self.leaves]


class BART:
    def __init__(self, m=50, alpha=0.95, beta=2.0, k=2.0, nu=3.0, q=0.90,
                 n_burn=1000, n_draws=1000, thin=1, seed=0, prior_only=False):
        self.m, self.alpha, self.beta, self.k = m, alpha, beta, k
        self.nu, self.q = nu, q
        self.n_burn, self.n_draws, self.thin = n_burn, n_draws, thin
        self.seed = seed
        self.prior_only = prior_only  # testing hook: drop the likelihood from MH ratios

    # ---------------------------------------------------------------- helpers
    def _psplit(self, depth, idx):
        """Prior probability that a node at `depth` holding training rows `idx` splits.
        A node with no admissible splitting rule is a leaf with probability one."""
        if idx.size < 2:
            return 0.0
        sub = self.X[idx]
        if not (sub.max(0) > sub.min(0)).any():
            return 0.0
        return self.alpha * (1.0 + depth) ** (-self.beta)

    def _rules(self, idx):
        """Admissible (variable -> candidate cut-points) for a node holding rows `idx`."""
        out = {}
        sub = self.codes[idx]
        for v in np.flatnonzero(sub.max(0) > sub.min(0)):
            present = np.flatnonzero(np.bincount(sub[:, v], minlength=self.levels[v].size))
            out[int(v)] = self.levels[v][present[:-1]]   # x <= c goes left; excluding max keeps both children non-empty
        return out

    def _log_ml(self, r_sum, n, s2):
        """Log marginal likelihood contribution of one leaf (terms common to all leaves dropped)."""
        if self.prior_only:
            return 0.0
        s2mu = self.s2mu
        return 0.5 * np.log(s2 / (s2 + n * s2mu)) + (s2mu * r_sum ** 2) / (2 * s2 * (s2 + n * s2mu))

    # -------------------------------------------------------------- MH moves
    def _grow(self, t, R, s2, rng, p_grow_T):
        leaves = list(t.leaves)
        b = len(leaves)
        eta = leaves[rng.integers(b)]
        idx = np.flatnonzero(t.train_leaf == eta)
        rules = self._rules(idx)
        if not rules:
            return False
        v = list(rules)[rng.integers(len(rules))]
        c = rules[v][rng.integers(rules[v].size)]
        go_left = self.X[idx, v] <= c
        il, ir = idx[go_left], idx[~go_left]
        d = t.depth[eta]
        p_eta = self.alpha * (1.0 + d) ** (-self.beta)
        pl, pr = self._psplit(d + 1, il), self._psplit(d + 1, ir)
        # w2 of the proposed tree: singly-internal nodes after the split
        w2_new = len(t.singly_internal()) + 1
        par = t.parent[eta]
        if par >= 0 and t.left[par] in t.leaves and t.right[par] in t.leaves:
            w2_new -= 1   # parent stops being singly internal
        p_prune_Tstar = P_PRUNE
        log_trans = np.log(p_prune_Tstar / p_grow_T) + np.log(b) - np.log(w2_new)
        log_prior = np.log(p_eta) + np.log1p(-pl) + np.log1p(-pr) - np.log1p(-p_eta)
        log_lik = (self._log_ml(R[il].sum(), il.size, s2) + self._log_ml(R[ir].sum(), ir.size, s2)
                   - self._log_ml(R[idx].sum(), idx.size, s2))
        if np.log(rng.random()) < log_trans + log_prior + log_lik:
            L, Rn = t.next_id, t.next_id + 1
            t.next_id += 2
            t.var[eta], t.cut[eta], t.left[eta], t.right[eta] = v, c, L, Rn
            for node in (L, Rn):
                t.parent[node], t.depth[node] = eta, d + 1
                t.mu[node] = 0.0
            t.leaves.discard(eta)
            t.leaves.update((L, Rn))
            del t.mu[eta]
            t.train_leaf[il], t.train_leaf[ir] = L, Rn
            tidx = np.flatnonzero(t.test_leaf == eta)
            if tidx.size:
                tl = self.Xt[tidx, v] <= c
                t.test_leaf[tidx[tl]], t.test_leaf[tidx[~tl]] = L, Rn
            return True
        return False

    def _prune(self, t, R, s2, rng):
        cands = t.singly_internal()
        w2 = len(cands)
        eta = cands[rng.integers(w2)]
        L, Rn = t.left[eta], t.right[eta]
        il = np.flatnonzero(t.train_leaf == L)
        ir = np.flatnonzero(t.train_leaf == Rn)
        idx = np.concatenate([il, ir])
        d = t.depth[eta]
        p_eta = self.alpha * (1.0 + d) ** (-self.beta)
        pl, pr = self._psplit(d + 1, il), self._psplit(d + 1, ir)
        b_new = len(t.leaves) - 1
        p_grow_Tstar = 1.0 if b_new == 1 else P_GROW
        log_trans = np.log(p_grow_Tstar / P_PRUNE) + np.log(w2) - np.log(b_new)
        log_prior = -(np.log(p_eta) + np.log1p(-pl) + np.log1p(-pr) - np.log1p(-p_eta))
        log_lik = (self._log_ml(R[idx].sum(), idx.size, s2)
                   - self._log_ml(R[il].sum(), il.size, s2) - self._log_ml(R[ir].sum(), ir.size, s2))
        if np.log(rng.random()) < log_trans + log_prior + log_lik:
            for node in (L, Rn):
                t.leaves.discard(node)
                del t.mu[node], t.parent[node], t.depth[node]
            for dct in (t.var, t.cut, t.left, t.right):
                del dct[eta]
            t.leaves.add(eta)
            t.mu[eta] = 0.0
            t.train_leaf[idx] = eta
            t.test_leaf[(t.test_leaf == L) | (t.test_leaf == Rn)] = eta
            return True
        return False

    def _change(self, t, R, s2, rng):
        cands = t.singly_internal()
        eta = cands[rng.integers(len(cands))]
        L, Rn = t.left[eta], t.right[eta]
        idx = np.flatnonzero((t.train_leaf == L) | (t.train_leaf == Rn))
        rules = self._rules(idx)
        v = list(rules)[rng.integers(len(rules))]
        c = rules[v][rng.integers(rules[v].size)]
        go_left = self.X[idx, v] <= c
        il_new, ir_new = idx[go_left], idx[~go_left]
        il_old = np.flatnonzero(t.train_leaf == L)
        ir_old = np.flatnonzero(t.train_leaf == Rn)
        d = t.depth[eta]
        # proposal and splitting-rule prior cancel; only the children's split probabilities change
        log_prior = (np.log1p(-self._psplit(d + 1, il_new)) + np.log1p(-self._psplit(d + 1, ir_new))
                     - np.log1p(-self._psplit(d + 1, il_old)) - np.log1p(-self._psplit(d + 1, ir_old)))
        log_lik = (self._log_ml(R[il_new].sum(), il_new.size, s2) + self._log_ml(R[ir_new].sum(), ir_new.size, s2)
                   - self._log_ml(R[il_old].sum(), il_old.size, s2) - self._log_ml(R[ir_old].sum(), ir_old.size, s2))
        if np.log(rng.random()) < log_prior + log_lik:
            t.var[eta], t.cut[eta] = v, c
            t.train_leaf[il_new], t.train_leaf[ir_new] = L, Rn
            tidx = np.flatnonzero((t.test_leaf == L) | (t.test_leaf == Rn))
            if tidx.size:
                tl = self.Xt[tidx, v] <= c
                t.test_leaf[tidx[tl]], t.test_leaf[tidx[~tl]] = L, Rn
            return True
        return False

    # -------------------------------------------------------------------- fit
    def fit(self, X, y, X_test=None) -> BARTResult:
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        Xt = np.zeros((0, X.shape[1])) if X_test is None else np.asarray(X_test, float)
        self.X, self.Xt = X, Xt
        n, self.p = X.shape
        # integer codes of each predictor's distinct training values (fast rule enumeration)
        self.levels, cols = [], []
        for v in range(self.p):
            lev, inv = np.unique(X[:, v], return_inverse=True)
            self.levels.append(lev)
            cols.append(inv)
        self.codes = np.column_stack(cols).astype(np.int64)
        nt = Xt.shape[0]

        # rescale y to [-0.5, 0.5]
        ymin, ymax = y.min(), y.max()
        span = ymax - ymin if ymax > ymin else 1.0
        z = (y - ymin) / span - 0.5

        # sigma prior calibration from a least-squares fit (Chipman et al., 2010)
        A = np.column_stack([np.ones(n), X])
        coef, *_ = np.linalg.lstsq(A, z, rcond=None)
        resid = z - A @ coef
        dof = max(n - np.linalg.matrix_rank(A), 1)
        sig_hat = np.sqrt(resid @ resid / dof)
        if not np.isfinite(sig_hat) or sig_hat <= 1e-8:
            sig_hat = z.std() if z.std() > 0 else 0.1
        lam = sig_hat ** 2 * stats.chi2.ppf(1 - self.q, self.nu) / self.nu
        self.s2mu = (0.5 / (self.k * np.sqrt(self.m))) ** 2

        trees = [_Tree(n, nt) for _ in range(self.m)]
        fit_tree = np.zeros((self.m, n))
        test_tree = np.zeros((self.m, nt))
        total = np.zeros(n)
        s2 = sig_hat ** 2

        n_iter = self.n_burn + self.n_draws * self.thin
        tr_draws = np.empty((self.n_draws, n))
        te_draws = np.empty((self.n_draws, nt))
        sg_draws = np.empty(self.n_draws)
        var_counts = np.zeros(self.p)
        acc = {"grow": [0, 0], "prune": [0, 0], "change": [0, 0]}
        self.n_leaves_trace = []
        k_out = 0
        for it in range(n_iter):
            for j, t in enumerate(trees):
                R = z - (total - fit_tree[j])
                stump = len(t.leaves) == 1
                u = rng.random()
                if stump or u < P_GROW:
                    ok = self._grow(t, R, s2, rng, 1.0 if stump else P_GROW)
                    acc["grow"][0] += ok; acc["grow"][1] += 1
                elif u < P_GROW + P_PRUNE:
                    ok = self._prune(t, R, s2, rng)
                    acc["prune"][0] += ok; acc["prune"][1] += 1
                else:
                    ok = self._change(t, R, s2, rng)
                    acc["change"][0] += ok; acc["change"][1] += 1
                # draw leaf values from their Gaussian full conditional
                cnt = np.bincount(t.train_leaf, minlength=t.next_id).astype(float)
                rsum = np.bincount(t.train_leaf, weights=R, minlength=t.next_id)
                prec = cnt / s2 + 1.0 / self.s2mu
                mu_all = (rsum / s2) / prec + rng.standard_normal(t.next_id) / np.sqrt(prec)
                for leaf in t.leaves:
                    t.mu[leaf] = mu_all[leaf]
                new_fit = mu_all[t.train_leaf]
                new_test = mu_all[t.test_leaf]
                total += new_fit - fit_tree[j]
                fit_tree[j] = new_fit
                test_tree[j] = new_test
            # sigma^2 | rest ~ Inv-Gamma((nu + n)/2, (nu*lam + SSE)/2)
            sse = np.sum((z - total) ** 2)
            s2 = 1.0 / rng.gamma((self.nu + n) / 2.0, 2.0 / (self.nu * lam + sse))
            if it >= self.n_burn and (it - self.n_burn) % self.thin == 0:
                tr_draws[k_out] = total
                te_draws[k_out] = test_tree.sum(0)
                sg_draws[k_out] = np.sqrt(s2)
                for t in trees:
                    for v in t.var.values():
                        var_counts[v] += 1
                k_out += 1
                self.n_leaves_trace.append([len(t.leaves) for t in trees])

        back = lambda a: (a + 0.5) * span + ymin
        return BARTResult(
            train_draws=back(tr_draws),
            test_draws=back(te_draws),
            sigma_draws=sg_draws * span,
            accept_rate={k: (a / b if b else np.nan) for k, (a, b) in acc.items()},
            var_counts=var_counts / max(k_out, 1),
        )
