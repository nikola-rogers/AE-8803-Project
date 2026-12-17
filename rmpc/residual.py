"""Learned residual models: Gaussian process and small neural network.

Both map velocity and effective command history to body-frame residual velocity.

Training uses scikit-learn (offline, on a laptop). Prediction is plain numpy so
the exported .npz can be embedded in a Robotarium upload without sklearn.
CasADi expressions are also provided for the NMPC backend.
"""
import io

import numpy as np



class _Standardizer:
    def __init__(self, zm, zs, ym, ys):
        self.zm, self.zs, self.ym, self.ys = (np.asarray(a, float) for a in (zm, zs, ym, ys))

    @classmethod
    def fit(cls, Z, Y):
        zs = Z.std(0)
        ys = Y.std(0)
        return cls(Z.mean(0), np.where(zs > 1e-9, zs, 1.0), Y.mean(0), np.where(ys > 1e-12, ys, 1.0))


class ResidualModel:
    kind = "base"
    delay_steps = 0
    command_history = 1

    def predict(self, Z):
        """Return mean (n,3) and optional variance (n,3) for a feature batch."""
        raise NotImplementedError

    def mean(self, Z):
        return self.predict(np.atleast_2d(Z))[0]

    def _arrays(self):
        raise NotImplementedError

    def to_bytes(self):
        buf = io.BytesIO()
        np.savez(buf, kind=np.array(self.kind), delay_steps=self.delay_steps,
                 command_history=self.command_history, **self._arrays())
        return buf.getvalue()

    def save(self, path):
        with open(path, "wb") as fh:
            fh.write(self.to_bytes())


def load_residual(src):
    """src: path to .npz, raw bytes, or None (-> None)."""
    if src is None:
        return None
    with np.load(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src) as data:
        kind = str(data["kind"])
        if kind == "gp":
            model = GPResidual.from_arrays(data)
        elif kind == "nn":
            model = NNResidual.from_arrays(data)
        else:
            raise ValueError(f"unknown residual kind {kind!r}")
        model.delay_steps = int(data.get("delay_steps", 0))
        model.command_history = int(data.get("command_history", 1))
    return model


# ===================================================================== GP

class GPResidual(ResidualModel):
    """Sparse GP per output (ARD squared-exponential kernel).

    fit():
      1. hyperparameters (length scales, signal/noise variance) by maximizing
         the marginal likelihood of an exact GP on `n_hyper` random samples
      2. mean weights with the subset-of-regressors / DTC solve using ALL
         training samples and `max_points` random inducing points:
             alpha = (sn2 Kmm + Kmn Knm)^-1 Kmn y
         (method="exact" instead uses an exact GP on the inducing points only)
    Prediction: mean = k(z, X_m) alpha  -> cost O(max_points) per query.

    Variance (unused by the MPC) needs an (m,m) matrix per output (~9 MB at
    m=600), so it is only stored with keep_variance=True:
        var = sf2 - k Vm k^T,  Vm = Kmm^-1 - sn2 Sigma^-1 (DTC)  or (K + sn2 I)^-1 (exact)
    """
    kind = "gp"

    def __init__(self, std, X, alpha, ell, sf2, sn2, Kinv=None):
        self.std = std
        self.X = np.asarray(X, float)            # (m,6) standardized inducing inputs
        self.alpha = np.asarray(alpha, float)    # (3,m)
        self.ell = np.asarray(ell, float)        # (3,6)
        self.sf2 = np.asarray(sf2, float)        # (3,)
        self.sn2 = np.asarray(sn2, float)        # (3,)
        self.Kinv = None if Kinv is None else np.asarray(Kinv, float)  # (3,m,m) "Vm" above

    @classmethod
    def fit(cls, Z, Y, max_points=600, seed=0, n_restarts=1, keep_variance=False,
            method="sor", n_hyper=600, max_data=40000):
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel

        rng = np.random.default_rng(seed)
        std = _Standardizer.fit(Z, Y)
        Zs_all = (Z - std.zm) / std.zs
        Ys_all = (Y - std.ym) / std.ys
        if len(Zs_all) > max_data:
            keep = rng.choice(len(Zs_all), size=max_data, replace=False)
            Zs_all, Ys_all = Zs_all[keep], Ys_all[keep]
        ind = rng.choice(len(Zs_all), size=min(max_points, len(Zs_all)), replace=False)
        hyp = rng.choice(len(Zs_all), size=min(n_hyper, len(Zs_all)), replace=False)
        Xm = Zs_all[ind]
        alpha, ell, sf2, sn2, Vm = [], [], [], [], []
        for j in range(Y.shape[1]):
            kernel = (ConstantKernel(1.0, (1e-3, 1e2)) * RBF(np.ones(Z.shape[1]), (5e-2, 1e3))
                      + WhiteKernel(1e-1, (1e-6, 1e1)))
            gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=False,
                                           n_restarts_optimizer=n_restarts, random_state=seed)
            with warnings.catch_warnings():
                # ARD drives irrelevant inputs' length scales to the upper bound; expected.
                warnings.simplefilter("ignore", ConvergenceWarning)
                gpr.fit(Zs_all[hyp], Ys_all[hyp, j])
            k = gpr.kernel_
            sf2_j = float(k.k1.k1.constant_value)
            ell_j = np.broadcast_to(k.k1.k2.length_scale, (Z.shape[1],)).astype(float)
            sn2_j = float(k.k2.noise_level)
            Kmm = sf2_j * _se(Xm, Xm, ell_j) + 1e-8 * sf2_j * np.eye(len(Xm))
            if method == "exact":
                Kinv_j = np.linalg.inv(Kmm + sn2_j * np.eye(len(Xm)))
                a_j = Kinv_j @ Ys_all[ind, j]
                V_j = Kinv_j
            elif method == "sor":
                Kmn = sf2_j * _se(Xm, Zs_all, ell_j)
                Sigma = sn2_j * Kmm + Kmn @ Kmn.T
                a_j = np.linalg.solve(Sigma, Kmn @ Ys_all[:, j])
                V_j = (np.linalg.inv(Kmm) - sn2_j * np.linalg.inv(Sigma)) if keep_variance else None
            else:
                raise ValueError(method)
            alpha.append(a_j)
            ell.append(ell_j)
            sf2.append(sf2_j)
            sn2.append(sn2_j)
            Vm.append(V_j)
        return cls(std, Xm, np.array(alpha), np.array(ell), np.array(sf2), np.array(sn2),
                   np.array(Vm) if keep_variance else None)

    def predict(self, Z):
        if not hasattr(self, "_Xl"):
            # per-output scaled inducing points, cached: (3,m,6) and (3,m)
            self._Xl = self.X[None] / self.ell[:, None, :]
            self._Xn = (self._Xl ** 2).sum(-1)
            self._inv_ell = 1.0 / self.ell[:, None, :]
        Zs = (np.atleast_2d(Z) - self.std.zm) / self.std.zs
        Zl = Zs[None] * self._inv_ell                                    # (3,n,6)
        d2 = (Zl ** 2).sum(-1)[:, :, None] + self._Xn[:, None, :] - 2.0 * np.matmul(Zl, self._Xl.transpose(0, 2, 1))
        Ks = self.sf2[:, None, None] * np.exp(-0.5 * np.maximum(d2, 0.0))  # (3,n,m)
        mean = np.einsum("jnm,jm->nj", Ks, self.alpha) * self.std.ys + self.std.ym
        if self.Kinv is None:
            return mean, None
        var = np.maximum(self.sf2[None, :] - np.einsum("jnm,jmk,jnk->nj", Ks, self.Kinv, Ks), 0.0)
        return mean, var * self.std.ys ** 2

    def casadi_mean(self, z):
        """z: casadi SX/MX column (6,1) -> (3,1) expression of the GP mean."""
        import casadi as ca
        zs = (z - ca.DM(self.std.zm)) / ca.DM(self.std.zs)
        out = []
        for j in range(3):
            diff = (ca.repmat(zs.T, self.X.shape[0], 1) - ca.DM(self.X)) / ca.repmat(ca.DM(self.ell[j]).T, self.X.shape[0], 1)
            ks = self.sf2[j] * ca.exp(-0.5 * ca.sum2(diff ** 2))
            out.append(ca.dot(ks, ca.DM(self.alpha[j])) * self.std.ys[j] + self.std.ym[j])
        return ca.vertcat(*out)

    def _arrays(self):
        s = self.std
        d = dict(zm=s.zm, zs=s.zs, ym=s.ym, ys=s.ys, X=self.X, alpha=self.alpha,
                 ell=self.ell, sf2=self.sf2, sn2=self.sn2)
        if self.Kinv is not None:
            d["Kinv"] = self.Kinv
        return d

    @classmethod
    def from_arrays(cls, d):
        std = _Standardizer(d["zm"], d["zs"], d["ym"], d["ys"])
        return cls(std, d["X"], d["alpha"], d["ell"], d["sf2"], d["sn2"], d["Kinv"] if "Kinv" in d else None)


def _se(A, B, ell):
    """Squared-exponential correlation exp(-0.5 * ||(a-b)/ell||^2), (na,nb)."""
    A = A / ell
    B = B / ell
    d2 = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T
    return np.exp(-0.5 * np.maximum(d2, 0.0))


# ===================================================================== NN

class NNResidual(ResidualModel):
    """Small tanh MLP (default 2x32), multi-output."""
    kind = "nn"

    def __init__(self, std, Ws, bs):
        self.std = std
        self.Ws = [np.asarray(W, float) for W in Ws]
        self.bs = [np.asarray(b, float) for b in bs]

    @classmethod
    def fit(cls, Z, Y, hidden=(32, 32), seed=0, alpha=1e-4, max_iter=3000):
        from sklearn.neural_network import MLPRegressor

        std = _Standardizer.fit(Z, Y)
        mlp = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh", alpha=alpha,
                           learning_rate_init=1e-3, max_iter=max_iter, early_stopping=True,
                           validation_fraction=0.15, n_iter_no_change=50, random_state=seed)
        mlp.fit((Z - std.zm) / std.zs, (Y - std.ym) / std.ys)
        return cls(std, mlp.coefs_, mlp.intercepts_)

    def predict(self, Z):
        h = (np.atleast_2d(Z) - self.std.zm) / self.std.zs
        for W, b in zip(self.Ws[:-1], self.bs[:-1]):
            h = np.tanh(h @ W + b)
        out = h @ self.Ws[-1] + self.bs[-1]
        return out * self.std.ys + self.std.ym, None

    def casadi_mean(self, z):
        import casadi as ca
        h = ((z - ca.DM(self.std.zm)) / ca.DM(self.std.zs)).T
        for W, b in zip(self.Ws[:-1], self.bs[:-1]):
            h = ca.tanh(ca.mtimes(h, ca.DM(W)) + ca.DM(b).T)
        out = ca.mtimes(h, ca.DM(self.Ws[-1])) + ca.DM(self.bs[-1]).T
        return (out * ca.DM(self.std.ys).T + ca.DM(self.std.ym).T).T

    def _arrays(self):
        s = self.std
        d = dict(zm=s.zm, zs=s.zs, ym=s.ym, ys=s.ys, n_layers=np.array(len(self.Ws)))
        for i, (W, b) in enumerate(zip(self.Ws, self.bs)):
            d[f"W{i}"] = W
            d[f"b{i}"] = b
        return d

    @classmethod
    def from_arrays(cls, d):
        std = _Standardizer(d["zm"], d["zs"], d["ym"], d["ys"])
        n = int(d["n_layers"])
        return cls(std, [d[f"W{i}"] for i in range(n)], [d[f"b{i}"] for i in range(n)])

