import functools
import inspect
import warnings

from mne_connectivity import envelope_correlation
import numpy as np
from scipy import fft, optimize, signal, special
from scipy.linalg import cho_solve, cholesky, lapack, solve_triangular
from scipy.spatial.distance import pdist, squareform
from sklearn import linear_model
from sklearn.gaussian_process import GaussianProcessRegressor, kernels
from sklearn.metrics import mean_squared_error
from statsmodels.tools.sm_exceptions import CollinearityWarning
from statsmodels.tsa import stattools
from statsmodels.tsa.tsatools import lagmat
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from pyspi.base import (
    Directed,
    NotAppropriate,
    Undirected,
    Signed,
    Unsigned,
    parse_bivariate,
    parse_multivariate,
)
from pyspi.lib.ids.dependence import compute_IDS
from pyspi.statistics.crossfreq import _EDGE_FILTER_LENGTHS, _ENERGY_FRACTION, _ORDER
from pyspi.utils import (
    fmt_param,
    require_band,
    require_positive_float,
    singular_covariance_error,
    unit_diagonal_ratio,
)


# Johansen's eigenvalues are squared canonical correlations, dimensionless
# and in [0, 1), so they are compared with an absolute bound: an imaginary
# part, or a value below 0, within this bound is rounding error.
_JOHANSEN_EIG_ATOL = 1e-12


def _lagged_difference_condition(endog, det_order, k_ar_diff):
    """
    Condition number of the lagged differences the test regresses on.

    The ``k_ar_diff`` lags of the pair's first differences, demeaned when
    the test has deterministic terms, with unit-norm columns; 1 when there
    are none. The residuals of that regression, and so their covariances,
    are accurate to about ``eps`` times this number.
    """
    if k_ar_diff == 0:
        return 1.0
    dx = np.diff(endog, axis=0)
    z = lagmat(dx, k_ar_diff)[k_ar_diff:]
    if det_order > -1:
        z = z - z.mean(axis=0)
    norms = np.linalg.norm(z, axis=0)
    if not (norms > 0).all():
        return np.inf
    z = z / norms
    # The Gram matrix gives the condition number cheaply, and accurately
    # while its square is well within 1 / eps; beyond that, the SVD.
    eig = np.linalg.eigvalsh(z.T @ z)
    if eig[0] > 0 and eig[-1] / eig[0] <= 1e12:
        return float(np.sqrt(eig[-1] / eig[0]))
    return np.linalg.cond(z)


# Engle-Granger: a cointegrating regression whose residual sum of squares is
# at most this fraction of the regressed series' (an RMS at most 1e-12 of its
# RMS) fits exactly to rounding level.
_AEG_EXACT_FIT = 1e-24


def _aeg_fits_exactly(y0, y1, trend):
    """
    Whether statsmodels' ``coint`` regression of ``y0`` on ``y1`` fits exactly.

    The regression is that of ``coint``: ``y0`` on ``y1`` and the trend terms.
    It fits exactly when its residual sum of squares is at most
    ``_AEG_EXACT_FIT`` times the sum of squares of ``y0``, so the residual is
    rounding error in the stored values. The trend terms span the same space
    as statsmodels' ``1, t, t**2``, centred and scaled to [-1, 1] so that the
    least-squares fit is well conditioned.
    """
    if trend == "n":
        X, b = y1[:, None], y0
    else:
        u = np.linspace(-1.0, 1.0, y0.size)
        X = np.column_stack([y1 - y1.mean()]
                            + [u ** k for k in range(len(trend))])
        b = y0 - y0.mean()
    resid = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
    return resid @ resid <= _AEG_EXACT_FIT * (y0 @ y0)


def _johansen(endog, det_order, k_ar_diff, pair):
    """
    ``{"max_eig_stat", "trace_stat"}`` of the pair, or ``{"refused": reason}``.

    The statistics are statsmodels' ``coint_johansen``. The pair is refused
    when the test inverts a singular residual covariance: when
    ``coint_johansen`` itself finds one singular (``LinAlgError``), or when
    either residual covariance it returns, of the differences (``r0t``) or
    of the lagged levels (``rkt``), is singular to the precision of the
    regression on the lagged differences (``singular_covariance_error``). It
    is also refused when the test's eigenvalues are not all real and in
    [0, 1), up to ``_JOHANSEN_EIG_ATOL``, which ``-T log(1 - lambda)`` needs.
    """
    i, j = pair
    owner = "Johansen cointegration"
    try:
        # statsmodels' cast of a complex `eig` (NumPy 2.5's, even for real
        # eigenvalues) to real warns; the imaginary parts are checked below.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
            stats = coint_johansen(endog, det_order=det_order,
                                   k_ar_diff=k_ar_diff)
    except np.linalg.LinAlgError as err:
        # Raised by the inversions or the Cholesky factorisation of the
        # residual covariances inside the test. The residuals are not
        # returned, so the reason quotes the differences' conditioning.
        ratio = unit_diagonal_ratio(np.cov(np.diff(endog, axis=0).T))
        return {"refused": (
            f"{owner}: processes {i} and {j} are linearly dependent: a "
            f"residual covariance the test inverts is singular (statsmodels: "
            f"{err}; the smallest/largest eigenvalue of the correlation "
            f"matrix of their first differences is {ratio:.2g}).")}
    kappa = _lagged_difference_condition(endog, det_order, k_ar_diff)
    for name, r in (("differences", stats.r0t), ("lagged levels", stats.rkt)):
        err = singular_covariance_error(
            owner, i, j, r.T @ r / r.shape[0],
            "the test, which inverts it, is not defined",
            of=f"the residual covariance of the {name}", condition=kappa)
        if err is not None:
            return {"refused": str(err)}
    # numpy's `eig` returns a complex array whenever it finds a complex
    # pair, and on some builds for real eigenvalues too; statsmodels keeps
    # the real part.
    eig = np.asarray(stats.eig)
    real = np.real(eig)
    if not (np.isfinite(eig).all()
            and (np.abs(np.imag(eig)) <= _JOHANSEN_EIG_ATOL).all()
            and (real >= -_JOHANSEN_EIG_ATOL).all() and (real < 1).all()):
        shown = [complex(round(e.real, 6), round(e.imag, 6))
                 if np.iscomplexobj(eig) and e.imag else round(float(e.real), 6)
                 for e in eig]
        return {"refused": (
            f"{owner}: processes {i} and {j} are linearly dependent: the "
            f"test's eigenvalues {shown} are not all real and in [0, 1), so "
            f"-T log(1 - lambda) is not a valid statistic.")}
    return {"max_eig_stat": stats.max_eig_stat[0],
            "trace_stat": stats.trace_stat[0]}


class Cointegration(Directed, Unsigned):
    """
    Cointegration test statistic of a pair, Johansen [1]_ or Engle-Granger [2]_.

    ``method='johansen'`` fits a vector error-correction model (VECM) to the
    pair with statsmodels' ``coint_johansen`` and reports its trace or
    maximum-eigenvalue statistic for the null of no cointegrating relation
    (rank 0). Swapping the pair leaves both unchanged, so the result is
    symmetric (undirected) and non-negative, and ``(j, i)`` is served from the
    ``(i, j)`` fit. On stationary input these statistics mainly measure how
    quickly the two processes revert to their means: they fall steeply as the
    processes become more persistent, with or without coupling, so compare
    them only across pairs whose processes have similar autocorrelation.

    ``method='aeg'`` is statsmodels' augmented Engle-Granger test, ``coint``:
    ``A[i, j]`` regresses process ``j`` on process ``i`` (regressor on the row,
    as for ``lmfit``) and is the unit-root t-statistic of the residuals. It is
    not symmetric, and each orientation is reported as computed (directed).
    It is unsigned, a strength on an inverted scale: more negative is
    stronger evidence of cointegration. statsmodels declines to compute the
    statistic when the regression's R^2 is within ``100 sqrt(eps)`` of 1
    (near-collinear series): that orientation raises ``RuntimeError``, which
    the Calculator records as an error for that pair. Where the regression
    fits exactly to rounding level (its residual RMS is at most 1e-12 of
    that of the regressed process), the residual is rounding error and has
    no unit-root test, so that orientation raises ``NotAppropriate``
    instead, with the reason.

    Johansen's test inverts two residual covariances: of the differences and
    of the lagged levels, each regressed on the lagged differences. Neither
    exists when the two series are linearly dependent at zero lag (an affine
    copy, with or without a linear trend). A pair whose residual covariances
    are singular to the precision the regression allows, or whose
    eigenproblem gives an eigenvalue outside [0, 1) (a statistic that would
    be negative or not finite), raises ``NotAppropriate``, which the
    Calculator records as NaN for that pair, in both orientations, with the
    reason. A copy delayed by one sample is refused by some settings and not
    others: with ``det_order=1`` each series is detrended separately before
    the test, which leaves a residual between the copy and the lagged
    original, so with ``k_ar_diff=1`` the residual covariances stay well
    conditioned and the test returns a finite statistic for it.

    References
    ----------
    .. [1] S. Johansen, "Estimation and hypothesis testing of cointegration
           vectors in Gaussian vector autoregressive models", Econometrica
           59(6), 1551-1580 (1991).
    .. [2] R. F. Engle, C. W. J. Granger, "Co-integration and error
           correction: representation, estimation, and testing", Econometrica
           55(2), 251-276 (1987).

    Parameters
    ----------
    method : str, optional
        ``'johansen'`` or ``'aeg'``. Default: ``'johansen'``.
    statistic : str, optional
        ``'trace_stat'`` or ``'max_eig_stat'`` for ``'johansen'``;
        ``'tstat'`` for ``'aeg'``. Default: ``'trace_stat'``.
    det_order : int, optional
        Deterministic terms of the Johansen VECM: -1 for none, 0 for a
        constant, 1 for a linear trend. Default: 1.
    k_ar_diff : int, optional
        Number of lagged differences in the Johansen VECM. A series with
        ``T < k_ar_diff + 2`` is not appropriate (``NotAppropriate``, NaN in
        a Calculator table). Default: 1.
    autolag : str or None, optional
        How ``'aeg'`` chooses the lag of its unit-root test: ``'aic'``,
        ``'bic'``, ``'t-stat'``, or None to use ``maxlag`` lags. Default:
        ``'aic'``.
    maxlag : int, optional
        Largest lag ``'aeg'`` considers. Its unit-root regression allows at
        most ``T // 2 - 1`` lags, so a series with ``T < 2 (maxlag + 1)`` is
        not appropriate. Default: 10.
    trend : str, optional
        Deterministic terms of the ``'aeg'`` regression: ``'c'`` (constant),
        ``'ct'`` (constant and linear trend), ``'ctt'`` (and quadratic trend)
        or ``'n'`` (none). Default: ``'c'``.
    """

    name = "Cointegration"
    identifier = "coint"
    # Johansen fits a VECM and Engle-Granger an OLS regression.
    labels = ["misc", "temporal", "undirected", "linear"]
    _cache_namespace = "coint"

    @property
    def _cache_subkey(self):
        # The same key as self.key, which _from_cache looks up.
        if self._method == "johansen":
            return (self._method, self._det_order, self._k_ar_diff)
        return (self._method, self._autolag, self._maxlag, self._trend)

    def __init__(
        self,
        method="johansen",
        statistic="trace_stat",
        det_order=1,
        k_ar_diff=1,
        autolag="aic",
        maxlag=10,
        trend="c",
    ):
        self._method = method
        self._statistic = statistic
        # The structural label follows the method: johansen is symmetric,
        # aeg is not.
        if method == "aeg":
            self.labels = [l for l in self.labels if l != "undirected"] + ["directed"]
            # More negative is stronger evidence of cointegration.
            if statistic == "tstat":
                self.labels.append("inverted")
        if method == "johansen":
            self.identifier += (
                f"_{method}_{statistic}_order-{fmt_param(det_order)}"
                f"_ardiff-{fmt_param(k_ar_diff)}"
            )
            self._det_order = det_order
            self._k_ar_diff = k_ar_diff
        else:
            self._autolag = autolag
            self._maxlag = maxlag
            self._trend = trend
            self.identifier += (
                f"_{method}_{statistic}_trend-{trend}_autolag-{autolag}"
                f"_maxlag-{fmt_param(maxlag)}"
            )

    @property
    def key(self):
        key = (self._method,)
        if self._method == "johansen":
            return key + (self._det_order, self._k_ar_diff)
        else:
            return key + (self._autolag, self._maxlag, self._trend)

    def _from_cache(self, data, i, j):
        idx = (i, j)
        try:
            ci = data.coint[self.key][idx]
        except (KeyError, AttributeError):
            z = data.to_numpy(squeeze=True)

            if self._method == "aeg":
                # The unit-root regression on the T residuals (no trend term)
                # allows at most T // 2 - 1 lags.
                T = z.shape[-1]
                if self._maxlag is not None and self._maxlag > T // 2 - 1:
                    raise NotAppropriate(
                        f"The Engle-Granger unit-root regression on T = {T} "
                        f"residuals allows at most T // 2 - 1 = {T // 2 - 1} "
                        f"lags, fewer than maxlag = {self._maxlag}, so it "
                        f"needs T >= {2 * (self._maxlag + 1)}.")
                # statsmodels regresses its first argument on its second.
                # When that regression's R^2 is within 100 sqrt(eps) of 1 it
                # warns (CollinearityWarning) and returns a t-statistic of
                # -inf instead of computing it.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", CollinearityWarning)
                    stats = stattools.coint(
                        z[j],
                        z[i],
                        autolag=self._autolag,
                        maxlag=self._maxlag,
                        trend=self._trend,
                    )

                if not np.isneginf(stats[0]):
                    ci = {"tstat": stats[0]}
                elif _aeg_fits_exactly(z[j], z[i], self._trend):
                    ci = {"refused": (
                        f"Engle-Granger cointegration: the regression of "
                        f"process {j} on process {i} fits exactly to rounding "
                        f"level (its residual RMS is at most 1e-12 of process "
                        f"{j}'s), so the residual is rounding error and has "
                        f"no unit-root test.")}
                else:
                    ci = {"error": (
                        f"statsmodels declines to compute the Engle-Granger "
                        f"statistic when the regression's R^2 is within "
                        f"100 sqrt(eps) of 1 (near-collinear series), as it "
                        f"is for the regression of process {j} on process "
                        f"{i}. This is a limitation of the library; the "
                        f"statistic was not computed.")}
            else:
                # The VECM lags the T - 1 differences k_ar_diff times.
                T = z.shape[-1]
                if self._k_ar_diff >= T - 1:
                    raise NotAppropriate(
                        f"Johansen's test lags the T - 1 = {T - 1} differences "
                        f"k_ar_diff = {self._k_ar_diff} times and needs more "
                        f"differences than lags, so T >= {self._k_ar_diff + 2}; "
                        f"got T = {T}.")
                ci = _johansen(z[[i, j]].T, self._det_order,
                               self._k_ar_diff, (i, j))

            try:
                data.coint[self.key][idx] = ci
            except AttributeError:
                data.coint = {self.key: {idx: ci}}
            except KeyError:
                data.coint[self.key] = {idx: ci}
            if self._method == "johansen":
                # Johansen's statistics do not depend on the orientation; aeg's
                # do, so only johansen serves (j, i) from this fit.
                data.coint[self.key][(j, i)] = ci

        return ci

    @parse_bivariate
    def bivariate(self, data, i=None, j=None, verbose=False):
        ci = self._from_cache(data, i, j)
        if "refused" in ci:
            raise NotAppropriate(ci["refused"])
        if "error" in ci:
            raise RuntimeError(ci["error"])
        return ci[self._statistic]


class LinearModel(Directed, Unsigned):
    """
    Mean squared error of a linear regression of the column on the row.

    ``A[i, j]`` fits process ``j`` on process ``i`` with the scikit-learn
    linear model ``model`` and returns the in-sample mean squared error of the
    prediction of ``x_j``, so lower means the row predicts the column better.
    On z-scored data an uninformative regressor gives about ``(T - 1) / T``.
    Directed and unsigned. Models that take a ``random_state`` get a fixed
    seed.

    Parameters
    ----------
    model : str
        Name of a class in ``sklearn.linear_model``, such as
        ``'LinearRegression'``, ``'Ridge'`` or ``'Lasso'``. Required.
    """

    name = "Linear model regression"
    identifier = "lmfit"
    labels = ["misc", "unordered", "normal", "linear", "directed", "inverted"]

    def __init__(self, model):
        self.identifier += f"_{model}"
        self._model = getattr(linear_model, model)
        # Checked once here rather than for every pair.
        self._has_random_state = "random_state" in inspect.signature(self._model).parameters

    @parse_bivariate
    def bivariate(self, data, i=None, j=None):
        z = data.to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self._has_random_state:
                mdl = self._model(random_state=42).fit(z[i], np.ravel(z[j]))
            else:
                mdl = self._model().fit(z[i], np.ravel(z[j]))
        y_predict = mdl.predict(z[i])
        return mean_squared_error(y_predict, np.ravel(z[j]))


def _dot_product_gp_loo_mse(kernel, X, y, alpha=1e-10):
    """
    ``GPModel`` with ``C() + W() + DotProduct()``, without forming the T x T
    kernel.

    The fit is ``GaussianProcessRegressor(kernel).fit(X, y)`` (jitter
    ``alpha``, L-BFGS-B from ``kernel.theta`` within ``kernel.bounds``, no
    restarts): the same objective, gradient, start, bounds and
    ``scipy.optimize.minimize`` call. With ``s = noise + alpha`` and
    ``a = c + sigma_0^2``, the kernel matrix is ``K = s I + U U'``,
    ``U = [sqrt(a) 1, X]``, a low-rank update of a multiple of the identity.
    With ``[1, X] = Q R`` (thin QR, once) and the SVD ``R diag(sqrt(a), 1, ..)
    = W S V'``, ``K^-1 = (I - QQ')/s + QW (S^2 + s)^-1 W'Q'``, so the log
    marginal likelihood and its gradient cost O(r^3), r = 1 + X's columns,
    per evaluation instead of sklearn's O(T^3), and the leave-one-out
    residuals ``[K^-1 y]_t / [K^-1]_tt`` cost O(T r^2).
    """
    T = y.shape[0]
    Q, R0 = np.linalg.qr(np.column_stack([np.ones(T), X]))
    r = Q.shape[1]
    V = np.column_stack([y, np.ones(T)])
    B = Q.T @ V                      # components in span(Q)
    P = V - Q @ B                    # and orthogonal to it
    G = P.T @ P

    def parts(theta):
        c, noise, sigma_0 = np.exp(theta)
        s = noise + alpha
        R = R0.copy()
        R[:, 0] *= np.sqrt(c + sigma_0 ** 2)
        W, S, _ = np.linalg.svd(R)
        return c, noise, sigma_0, s, W, S ** 2

    def neg_lml(theta):
        c, noise, sigma_0, s, W, lam = parts(theta)
        inv = 1.0 / (lam + s)
        Bw = W.T @ B
        quad = G / s + (Bw * inv[:, None]).T @ Bw     # V' K^-1 V
        y_k_y, one_k_y, one_k_one = quad[0, 0], quad[1, 0], quad[1, 1]
        a_a = G[0, 0] / s ** 2 + np.sum((Bw[:, 0] * inv) ** 2)   # y' K^-2 y
        tr_k_inv = (T - r) / s + inv.sum()
        logdet = (T - r) * np.log(s) + np.log(lam + s).sum()
        lml = -0.5 * y_k_y - 0.5 * logdet - 0.5 * T * np.log(2 * np.pi)
        # 0.5 tr((K^-1 y y' K^-1 - K^-1) dK/dtheta) for the log-parameters.
        ones = one_k_y ** 2 - one_k_one
        grad = 0.5 * np.array([c * ones, noise * (a_a - tr_k_inv),
                               2 * sigma_0 ** 2 * ones])
        return -lml, -grad

    res = optimize.minimize(neg_lml, kernel.theta, method="L-BFGS-B",
                            jac=True, bounds=kernel.bounds)
    _, _, _, s, W, lam = parts(res.x)
    QW = Q @ W
    inv = 1.0 / (lam + s)
    k_inv_y = P[:, 0] / s + QW @ (inv * (W.T @ B[:, 0]))
    k_inv_diag = (1.0 - np.sum(Q ** 2, axis=1)) / s + (QW ** 2) @ inv
    return float(np.mean((k_inv_y / k_inv_diag) ** 2))


def _rbf_gp_loo_mse(kernel, X, y, alpha=1e-10):
    """
    ``GPModel`` with ``C() + W() + RBF()``, with a cheaper likelihood gradient.

    The fit is ``GaussianProcessRegressor(kernel).fit(X, y)``: the same
    kernel matrix (built as sklearn builds it), Cholesky factor and log
    marginal likelihood, and the same start, bounds and
    ``scipy.optimize.minimize`` call. Only the gradient
    ``0.5 tr((a a' - K^-1) dK/dtheta)``, ``a = K^-1 y``, is computed
    differently: sklearn forms ``K^-1`` by ``cho_solve(L, I)`` (two
    triangular solves against the identity) and contracts a (T, T, 3)
    gradient tensor; here ``K^-1`` comes from LAPACK ``potri`` (lower
    triangle only, a third of the flops) and each term is a sum over that
    triangle. The gradient agrees to rounding, so the optimizer takes the
    same path except where the likelihood is flat near the optimum.
    """
    T = y.shape[0]
    Y = y[:, np.newaxis]
    log_2pi = np.log(2 * np.pi)

    def parts(theta):
        c, noise, length_scale = np.exp(theta)
        dists = pdist(X / length_scale, metric="sqeuclidean")
        R = squareform(np.exp(-0.5 * dists))
        np.fill_diagonal(R, 1)
        # (ConstantKernel + WhiteKernel) + RBF, then the jitter, in sklearn's
        # order.
        K = np.full((T, T), c) + noise * np.eye(T)
        K += R
        K[np.diag_indices_from(K)] += alpha
        return K, R, dists, c, noise

    def neg_lml(theta):
        K, R, dists, c, noise = parts(theta)
        try:
            L = cholesky(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return np.inf, np.zeros_like(theta)
        a = cho_solve((L, True), Y, check_finite=False)
        lml = -0.5 * np.einsum("ik,ik->k", Y, a)
        lml -= np.log(np.diag(L)).sum()
        lml -= T / 2 * log_2pi
        lml = lml.sum(axis=-1)
        # Lower triangle of K^-1; the strict upper triangle stays zero.
        k_inv, _ = lapack.dpotri(L, lower=1)
        tr_k_inv = np.trace(k_inv)
        a = a[:, 0]
        dK_dlength = R * squareform(dists)        # zero diagonal
        grad = 0.5 * np.array([
            c * (a.sum() ** 2 - (2 * k_inv.sum() - tr_k_inv)),
            noise * (a @ a - tr_k_inv),
            a @ dK_dlength @ a - 2 * np.sum(k_inv * dK_dlength),
        ])
        return -lml, -grad

    res = optimize.minimize(neg_lml, kernel.theta, method="L-BFGS-B",
                            jac=True, bounds=kernel.bounds)
    L = cholesky(parts(res.x)[0], lower=True, check_finite=False)
    return _loo_mse(L, cho_solve((L, True), y, check_finite=False))


def _loo_mse(L, k_inv_y):
    """
    Mean squared leave-one-out residual ``[K^-1 y]_t / [K^-1]_tt`` (eq. 5.12
    of the reference in ``GPModel``), from the lower Cholesky factor ``L`` of
    ``K``.
    """
    L_inv = solve_triangular(L, np.eye(len(k_inv_y)), lower=True,
                             check_finite=False)
    resid = k_inv_y / np.einsum("ij,ij->j", L_inv, L_inv)
    return float(np.mean(resid ** 2))


class GPModel(Directed, Unsigned):
    """
    Gaussian process regression of the column on the row [1]_.

    ``A[i, j]`` is the leave-one-out mean squared error of a Gaussian process
    that predicts ``x_j`` from ``x_i`` (lower is better; about 1 for an
    unrelated pair of z-scored series). The kernel is
    ``ConstantKernel() + WhiteKernel() + K()``, with ``K`` named by ``kernel``
    and the hyperparameters maximising the log marginal likelihood;
    ``DotProduct`` makes it Bayesian linear regression. The error is
    leave-one-out at the fitted hyperparameters ([1]_, eq. 5.12), because the
    RBF fit can interpolate the data and drive the in-sample error to zero on
    unrelated pairs. Directed and unsigned.

    With ``DotProduct`` the kernel matrix is a multiple of the identity plus
    a rank-2 term, so the same fit (objective, start, bounds and optimizer
    as sklearn's) is done in O(T) rather than O(T^3)
    (`_dot_product_gp_loo_mse`). On z-scored data its value agrees with
    sklearn's to about 1e-12 relative on most pairs, and to about 1e-6 on
    pairs it fits almost exactly, whose values are near zero. Without
    z-scoring, on badly scaled data, it differs from sklearn's by up to about
    10% and has a value where sklearn's Cholesky factorisation fails; there
    the closed form is the more accurate, since it never forms the
    ill-conditioned T x T matrix. With ``RBF`` the fit is sklearn's with a
    cheaper gradient (`_rbf_gp_loo_mse`); its value agrees with sklearn's to
    about 1e-12 relative on most pairs, and to about 5e-5 on
    near-interpolating pairs, where the likelihood is flat near its optimum.

    References
    ----------
    .. [1] C. E. Rasmussen, C. K. I. Williams, "Gaussian Processes for Machine
           Learning", MIT Press (2006).

    Parameters
    ----------
    kernel : str, optional
        Name of a kernel in ``sklearn.gaussian_process.kernels`` that takes no
        required arguments, such as ``'RBF'`` or ``'DotProduct'``.
        Default: ``'RBF'``.
    """

    name = "Gaussian process regression"
    identifier = "gpfit"
    labels = ["misc", "unordered", "normal", "nonlinear", "directed", "inverted"]

    def __init__(self, kernel="RBF"):
        self.identifier += f"_{kernel}"
        if kernel == "DotProduct":
            # Bayesian linear regression.
            self.labels = [l for l in self.labels if l != "nonlinear"] + ["linear"]
        self._kernel = kernels.ConstantKernel() + kernels.WhiteKernel()
        self._kernel += getattr(kernels, kernel)()
        self._fast_fit = {"DotProduct": _dot_product_gp_loo_mse,
                          "RBF": _rbf_gp_loo_mse}.get(kernel)

    @parse_bivariate
    def bivariate(self, data, i=None, j=None):
        z = data.to_numpy()
        if self._fast_fit is not None:
            return self._fast_fit(self._kernel, z[i], np.ravel(z[j]))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp = GaussianProcessRegressor(kernel=self._kernel).fit(z[i], np.ravel(z[j]))
        # Leave-one-out residuals y_t - mu_{-t} = [K^-1 y]_t / [K^-1]_tt, from
        # the lower Cholesky factor of K (noise included) the fit already holds.
        return _loo_mse(gp.L_, gp.alpha_)


# A band-limited series that varies by no more than this fraction of the input's
# largest value holds only rounding error, so it has no envelope to correlate.
_BAND_RTOL = 1e-12


@functools.lru_cache(maxsize=None)
def _envelope_band_filter(low, high):
    """
    Butterworth filter of a band in cycles per sample, and its two lengths.

    Returns ``(sos, pad, length)``: the order-``_ORDER`` second-order sections
    (low-pass for ``low = 0``, high-pass for ``high = 0.5``, band-pass
    otherwise), the samples ``scipy.signal.sosfiltfilt`` pads at each end by
    default, and the samples holding ``_ENERGY_FRACTION`` of the energy of the
    one-pass impulse response.
    """
    if low == 0:
        edges, btype, scale = high, "lowpass", min(high, 0.5 - high)
    elif high == 0.5:
        edges, btype, scale = low, "highpass", min(low, 0.5 - low)
    else:
        edges, btype, scale = (low, high), "bandpass", min(low, high - low, 0.5 - high)
    sos = signal.butter(_ORDER, edges, btype=btype, fs=1.0, output="sos")
    ntaps = 2 * sos.shape[0] + 1
    ntaps -= min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    # The response rings for a time set by the nearest or narrowest edge;
    # its energy has converged long before 100 times that.
    impulse = np.zeros(int(np.ceil(100.0 / scale)))
    impulse[0] = 1.0
    energy = np.cumsum(signal.sosfilt(sos, impulse) ** 2)
    length = int(np.searchsorted(energy, _ENERGY_FRACTION * energy[-1])) + 1
    return sos, 3 * ntaps, length


class PowerEnvelopeCorrelation(Undirected, Unsigned):
    """
    Correlation of the amplitude envelopes of a pair, broadband or in a band [1]_ [2]_.

    The envelope of each series is the modulus of its analytic signal
    (Hilbert transform), and ``A[i, j]`` is the Pearson correlation of the
    envelopes of ``x_i`` and ``x_j``, from mne-connectivity's
    ``envelope_correlation`` on the record as one epoch. With ``orth=True``
    each signal is first orthogonalised to the other, which removes
    zero-lag coupling such as field spread [1]_, and the two orientations are
    averaged. Undirected. Signed, in ``[-1, 1]``, except for the
    orthogonalised variant with ``absolute=True``, which is unsigned.

    By default the envelope is that of the whole series. With ``fmin`` or
    ``fmax`` given, each series is first restricted to the band
    ``[fmin, fmax]``, so ``A[i, j]`` is the correlation of the amplitudes of
    the two series' fluctuations in that band [1]_ [2]_; ``orth``, ``log`` and
    ``absolute`` then apply to the band-limited signals. The filter is an
    order-4 Butterworth filter applied forwards and backwards
    (``scipy.signal.sosfiltfilt``), which has zero phase and -6 dB at the band
    edges: a low-pass for ``fmin = 0``, which keeps the series' mean, a
    high-pass for ``fmax = fs / 2``, and a band-pass otherwise. The band
    ``[0, fs / 2]`` needs no filter and gives the broadband value.

    Filter transients and the end effects of the Hilbert transform are
    confined to the ends of the record, so ``2 L`` samples of the analytic
    signal are discarded at each end, where ``L`` is the filter's length: the
    number of samples holding 99% of the energy of its one-pass impulse
    response. At least half of the record must remain, so a series with
    ``T < 8 L``, or one no longer than the filter's padding (15 samples for a
    low-pass or high-pass, 27 for a band-pass), is not appropriate
    (``NotAppropriate``, NaN in a Calculator table). Nothing is discarded
    without a filter.

    An envelope cannot vary faster than the width of its band, so a narrow
    band leaves few independent samples and a noisier correlation. NaN for a
    series with a non-finite sample and, with a filter, for one that does not
    vary in the band.

    References
    ----------
    .. [1] J. F. Hipp, D. J. Hawellek, M. Corbetta, M. Siegel, A. K. Engel,
           "Large-scale cortical correlation structure of spontaneous
           oscillatory activity", Nature Neuroscience 15(6), 884-890 (2012).
    .. [2] M. J. Brookes, M. Woolrich, H. Luckhoo, D. Price, J. R. Hale,
           M. C. Stephenson, G. R. Barnes, S. M. Smith, P. G. Morris,
           "Investigating the electrophysiological basis of resting state
           networks using magnetoencephalography", Proceedings of the National
           Academy of Sciences 108(40), 16783-16788 (2011).

    Parameters
    ----------
    orth : bool, optional
        Orthogonalise each pair before taking envelopes. Default: False.
    log : bool, optional
        Correlate the logarithms of the squared envelopes (log power).
        Default: False.
    absolute : bool, optional
        Report ``|r|``. mne-connectivity applies it only with ``orth=True``;
        otherwise it changes the identifier but not the value.
        Default: False.
    fs : float, optional
        Sampling frequency, which sets the units of ``fmin`` and ``fmax``;
        at 1 they are in cycles per sample. Without a band it has no effect.
        Default: 1.
    fmin : float, optional
        Lower edge of the band, with ``0 <= fmin < fmax <= fs / 2``. None
        means 0 when ``fmax`` is given. Default: None.
    fmax : float, optional
        Upper edge of the band. None means ``fs / 2`` when ``fmin`` is given.
        With either edge given, both are appended to the identifier
        (``pec_orth_fs-1_fmin-0-25_fmax-0-5``). Default: None.
    """

    name = "Power envelope correlation"
    identifier = "pec"
    labels = ["misc", "undirected"]

    def __init__(self, orth=False, log=False, absolute=False,
                 fs=1, fmin=None, fmax=None):
        self._orth = False
        if orth:
            self._orth = "pairwise"
            self.identifier += "_orth"
        self._log = log
        if log:
            self.identifier += "_log"
        self._absolute = absolute
        if absolute:
            self.identifier += "_abs"
        # Only the orthogonalised variant with `absolute` is non-negative
        # (MNE ignores `absolute` otherwise).
        if not (self._orth and absolute):
            self.labels = self.labels + ["signed"]
            self.issigned = lambda: True

        require_positive_float("fs", fs)
        # The band in cycles per sample, or None where no filter is needed.
        self._band = None
        if fmin is not None or fmax is not None:
            fmin = 0 if fmin is None else fmin
            fmax = fs / 2 if fmax is None else fmax
            require_band(fs, fmin, fmax, strict=True)
            self.identifier += (
                f"_fs-{fmt_param(fs)}_fmin-{fmt_param(fmin)}"
                f"_fmax-{fmt_param(fmax)}").replace(".", "-")
            low, high = float(fmin / fs), float(fmax / fs)
            # `require_band` accepts an edge at Nyquist up to rounding error.
            if high > 0.5 or np.isclose(high, 0.5, rtol=1e-9, atol=0):
                high = 0.5
            if (low, high) != (0, 0.5):
                self._band = (low, high)

    def _band_analytic(self, z):
        """Analytic signal of each row of ``z`` in the band, ends discarded."""
        sos, pad, length = _envelope_band_filter(*self._band)
        T = z.shape[1]
        edge = _EDGE_FILTER_LENGTHS * length
        shortest = max(4 * edge, pad + 1)
        if T < shortest:
            raise NotAppropriate(
                f"The band-limited envelope needs T >= {shortest} for the band "
                f"[{self._band[0]:g}, {self._band[1]:g}] cycles per sample: the "
                f"zero-phase filter pads {pad} samples, and {edge} samples are "
                f"discarded at each end, which must leave at least half of the "
                f"series; got T = {T}.")
        analytic = np.full((z.shape[0], T - 2 * edge), np.nan, dtype=complex)
        for x, out in zip(z, analytic):
            if not np.isfinite(x).all():
                continue
            # The mean is outside any band above 0; removing it first keeps
            # its rounding error out of the band.
            y = signal.sosfiltfilt(sos, x - x.mean() if self._band[0] > 0 else x)
            if np.ptp(y) <= _BAND_RTOL * np.abs(x).max():
                continue
            # Zero-padded to a fast length, as in mne-connectivity.
            out[:] = signal.hilbert(y, N=fft.next_fast_len(T))[edge:T - edge]
        return analytic

    @parse_multivariate
    def multivariate(self, data):
        z = np.moveaxis(data.to_numpy(), 2, 0)
        if self._band is not None:
            z = self._band_analytic(z[0])[None]
        ec = envelope_correlation(
            z, orthogonalize=self._orth, log=self._log, absolute=self._absolute
        )
        adj = np.squeeze(ec.get_data(output="dense"))
        np.fill_diagonal(adj, np.nan)
        return adj

class InterDependenceScore(Undirected, Unsigned):
    """
    Interdependence score (IDS) of a pair, from correlations of kernel features.

    Each series is mapped to the first ``terms`` terms of the Taylor expansion
    of a Gaussian kernel, ``exp(-b x^2) x^k / sqrt(k!)`` for
    ``k = 0, ..., terms - 1`` with ``b = bandwidth``, and the
    ``terms x terms`` absolute Pearson correlations between the two sets of
    features are reduced to one number by ``pnorm``. Undirected and unsigned,
    in ``[0, 1]``, and sensitive to nonlinear as well as linear dependence. A
    constant feature contributes a correlation of 0. Adapted from
    A. Radhakrishnan's ``interdependence_scores`` package (see
    ``pyspi.lib.ids``).

    Parameters
    ----------
    terms : int, optional
        Number of terms of the expansion. Default: 6.
    pnorm : str or int, optional
        ``'max'`` takes the largest correlation (IDS-max), ``1`` their mean
        and ``2`` their root mean square. Default: ``'max'``.
    bandwidth : float, optional
        The constant ``b`` in the Gaussian kernel. Default: 0.5.
    """

    name = "Interdependence score"
    identifier = "ids"
    labels = ["misc", "undirected", "nonlinear"]

    def __init__(
            self,
            terms=6,
            pnorm='max',
            bandwidth=0.5
    ):
        self._num_terms = terms
        self._p_norm = pnorm
        self._bandwidth_term = bandwidth
        # Every parameter reaches the identifier, but only when it is not the
        # default, so the default SPI is `ids`.
        for tag, value, default in (("terms", terms, 6), ("pnorm", pnorm, "max"),
                                    ("bw", bandwidth, 0.5)):
            if value != default:
                self.identifier += f"_{tag}-{fmt_param(value)}".replace(".", "-")


    @parse_multivariate
    def multivariate(self, data):
        # compute_IDS takes (observations, processes).
        z = np.squeeze(data.to_numpy(), axis=2).T
        ids = compute_IDS(z, num_terms=self._num_terms, p_norm=self._p_norm,
                           bandwidth_term=self._bandwidth_term)
        return ids


# Edge time series: coupling nonstationarity.

# Quadrature grid over x ~ N(0, 1) for the Gaussian topshare null.
_EDGE_X = np.linspace(-9.0, 9.0, 4001)
_EDGE_W = np.exp(-0.5 * _EDGE_X**2) / np.sqrt(2 * np.pi) * (_EDGE_X[1] - _EDGE_X[0])
# frac -> CubicSpline of the null share over theta = arcsin(|r|).
_EDGE_TOPSHARE_NULL = {}


def _edge_gauss_topshare_point(rho, frac):
    """
    Gaussian topshare null at one correlation ``rho`` in [0, 1].

    For ``e = x y`` with ``(x, y)`` standard bivariate Gaussian of correlation
    ``rho``, returns ``E[e 1{|e| > q}] / E|e|`` where ``P(|e| > q) = frac``.
    Conditioning on ``x``, ``y | x ~ N(rho x, 1 - rho^2)``, so both the tail
    probability and the truncated first moment are one-dimensional integrals
    over ``x`` of normal cdfs and pdfs. ``E|e| = (2/pi)(sqrt(1-rho^2) + rho
    arcsin(rho))`` in closed form.
    """
    rho = float(rho)
    if rho >= 1.0:
        # y = x, e = x^2 ~ chi2(1); E[x^2 1{x^2 > q}] = P(chi2(3) > q); E|e| = 1.
        q = special.chdtri(1, frac)
        return float(special.chdtrc(3, q))
    s = np.sqrt(1.0 - rho**2)
    m = rho * _EDGE_X
    ax = np.maximum(np.abs(_EDGE_X), 1e-12)

    def bounds(q):
        a = np.minimum(q / ax, 1e6)
        return (a - m) / s, (-a - m) / s

    def tail(q):
        up, lo = bounds(q)
        return np.sum(_EDGE_W * (special.ndtr(-up) + special.ndtr(lo)))

    q = optimize.brentq(lambda q: tail(q) - frac, 1e-12, 500.0, xtol=1e-13)
    up, lo = bounds(q)
    phi = lambda u: np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi)
    # E[y 1{|y| > a} | x] for y ~ N(m, s^2).
    ey = m * (special.ndtr(-up) + special.ndtr(lo)) + s * (phi(up) - phi(lo))
    num = np.sum(_EDGE_W * _EDGE_X * ey)
    den = 2.0 / np.pi * (s + rho * np.arcsin(rho))
    return float(num / den)


def _edge_gauss_topshare(r, frac):
    """
    Gaussian topshare null, vectorised over ``r`` (odd in ``r``).

    Tabulated once per process and ``frac`` on 129 nodes uniform in
    ``theta = arcsin|r|`` (smooth through ``|r| -> 1``, where the null has a
    ``sqrt(1 - r^2)`` term), then interpolated with a cubic spline.
    """
    from scipy.interpolate import CubicSpline

    key = float(np.round(frac, 12))
    spline = _EDGE_TOPSHARE_NULL.get(key)
    if spline is None:
        theta = np.linspace(0.0, np.pi / 2, 129)
        vals = [_edge_gauss_topshare_point(np.sin(t), key) for t in theta]
        spline = CubicSpline(theta, vals)
        _EDGE_TOPSHARE_NULL[key] = spline
    r = np.asarray(r, dtype=float)
    theta = np.arcsin(np.clip(np.abs(r), 0.0, 1.0))
    return np.sign(r) * spline(theta)


class EdgeTimeSeries(Undirected, Signed):
    r"""
    Coupling nonstationarity from the edge time series of a pair [1]_ [2]_.

    The edge time series of a pair is the frame-wise product of the z-scored
    series, ``e_t = z_x(t) z_y(t)``. Its mean is ``c r`` (below), so it
    resolves Pearson's ``r`` into per-frame contributions. Each statistic is
    referenced to its value for a serially independent Gaussian pair with the
    same ``r``, so it is ~0 in expectation for Gaussian iid data at any
    correlation. This separates nonstationary coupling from the sampling
    spread that windowed correlations show even when the coupling is
    stationary [3]_. For strongly autocorrelated series the finite-sample
    corrections act on the effective sample size rather than ``T``. The
    statistics describe the co-fluctuation structure of the pair's edge time
    series, not coupling strength.

    Conventions: each series is z-scored with ``ddof=1`` (a no-op on data
    z-scored by ``Data``), so ``mean(z^2) = c := (T-1)/T``,
    ``r = sum_t e_t / (T-1)`` and ``m := mean(e) = c r``. Variances are
    ``ddof=0`` over the ``T`` frames. All three statistics are symmetric in
    ``x`` and ``y`` (undirected) and signed; ``excessvar`` and ``topshare``
    are also invariant to permuting time.

    References
    ----------
    .. [1] J. Faskowitz, F. Z. Esfahlani, Y. Jo, O. Sporns, R. F. Betzel,
           "Edge-centric functional network representations of human cerebral
           cortex reveal overlapping system-level architecture", Nature
           Neuroscience 23(12), 1644-1654 (2020).
    .. [2] F. Z. Esfahlani, Y. Jo, J. Faskowitz, L. Byrge, D. P. Kennedy,
           O. Sporns, R. F. Betzel, "High-amplitude cofluctuations in cortical
           activity drive functional connectivity", Proceedings of the
           National Academy of Sciences 117(45), 28393-28401 (2020).
    .. [3] R. Hindriks, M. H. Adhikari, Y. Murayama, M. Ganzetti, D. Mantini,
           N. K. Logothetis, G. Deco, "Can sliding-window correlations reveal
           dynamic functional connectivity in resting-state fMRI?",
           NeuroImage 127, 242-256 (2016).

    Parameters
    ----------
    statistic : str, optional
        One of three, with identifiers in brackets. Default: ``'excessvar'``.

        ``excessvar`` (``edge_excessvar``)
            The excess variance ``var(e) - c^2 g(r)``,
            ``g(r) = 1 + r^2 - (2 + 4 r^2) / (T - 1)``. Isserlis' theorem gives
            ``var(xy) = 1 + rho^2`` for a Gaussian pair; the ``1/(T - 1)`` term
            reduces the plug-in's finite-sample bias to ``O(T^-2)``. Positive =
            burstier than Gaussian (heavy-tailed ``e``: the correlation comes and
            goes, or rides on shared high-amplitude events); negative = steadier
            (sub-Gaussian ``e``). It is the standardised cokurtosis
            ``cum(x, x, y, y)``, so a shared variance modulation with unchanged
            coupling also makes it positive.

        ``topshare`` (``edge_topshare_f-<frac>``)
            The excess share of the cofluctuation carried by the top ``frac`` of
            frames. With ``k = max(1, round(frac T))`` and ``top`` the ``k`` frames
            of largest ``|e_t|``, ``S = sum_{t in top} e_t / sum_t |e_t|`` and
            ``topshare = S - S0(r, k/T)``. ``S`` lies in [-1, 1]; it is a share of
            ``sum |e|`` because ``sum e`` vanishes as ``r -> 0``.
            ``S0(rho, f) = E[e 1{|e| > q}] / E|e|`` for ``e = x y``, ``(x, y)``
            standard bivariate Gaussian with correlation ``rho`` and ``q`` the
            ``(1 - f)`` quantile of ``|e|``, by one-dimensional quadrature
            (``y | x`` is normal). It responds to coupling carried by
            high-amplitude frames (the cofluctuation events of [2]_), not to
            coupling that switches on at ordinary amplitude. Odd under ``y -> -y``,
            like ``r``: for a positively correlated pair, positive = more
            event-driven than a Gaussian pair of the same ``r``, negative =
            coupling spread more evenly over frames; the signs swap for an
            anticorrelated pair.

        ``acf1`` (``edge_acf1``)
            The lag-1 autocorrelation of ``e`` beyond its Gaussian value,
            ``rho_e(1) - [rho_x(1) rho_y(1) + r_xy(1) r_yx(1)] / (1 + r^2)``, with
            ``rho_e(1) = sum_{t<T} (e_t - m)(e_{t+1} - m) / sum_t (e_t - m)^2``,
            ``rho_x(1) = sum_{t<T} z_x(t) z_x(t+1) / (T - 1)`` and the lagged
            cross-correlations ``r_xy(1) = sum_{t<T} z_x(t) z_y(t+1) / (T - 1)``
            and ``r_yx(1)`` (``x`` and ``y`` swapped). The bracket is
            ``corr(e_t, e_{t+1})`` for a stationary jointly Gaussian pair
            (Isserlis) at the sample values, so autocorrelated Gaussian series give
            ~0. Positive = coupling episodes persist longer than that implies;
            negative = they alternate faster.

    frac : float, optional
        Fraction of frames in the top set, ``0 < frac < 1``, for
        ``topshare`` only (identifier suffix ``_f-0-05``). Default: None,
        which ``topshare`` reads as 0.05.
    """

    name = "Edge time series (coupling nonstationarity)"
    identifier = "edge"
    # Each statistic describes how the co-fluctuation is spread over time.
    labels = ["misc", "undirected", "nonlinear", "signed", "profile"]

    _STATISTICS = ("excessvar", "topshare", "acf1")

    def __init__(self, statistic="excessvar", frac=None):
        if statistic not in self._STATISTICS:
            raise ValueError(
                f"statistic must be one of {self._STATISTICS}, got {statistic!r}."
            )
        self._statistic = statistic
        self.identifier = f"{self.identifier}_{statistic}"
        if statistic == "topshare":
            frac = 0.05 if frac is None else float(frac)
            if not 0.0 < frac < 1.0:
                raise ValueError(f"frac must lie in (0, 1), got {frac!r}.")
            self._frac = frac
            self.identifier += "_f-" + fmt_param(frac).replace(".", "-")
        elif frac is not None:
            raise ValueError(
                f"frac applies only to statistic='topshare', not {statistic!r}."
            )

    @staticmethod
    def _zscore(Z):
        Z = np.asarray(Z, dtype=float)
        Z = Z - Z.mean(axis=1, keepdims=True)
        return Z / Z.std(axis=1, ddof=1, keepdims=True)

    def _excessvar(self, Z):
        T = Z.shape[1]
        c = (T - 1) / T
        m = Z @ Z.T / T
        Z2 = Z**2
        var = Z2 @ Z2.T / T - m**2
        ref = c**2 + m**2 - (2 * c**2 + 4 * m**2) / (T - 1)
        return var - ref

    def _topshare(self, Z):
        M, T = Z.shape
        k = max(1, int(round(self._frac * T)))
        A = np.full((M, M), np.nan)
        for i in range(M - 1):
            E = Z[i] * Z[i + 1:]
            absE = np.abs(E)
            if k < T:
                idx = np.argpartition(-absE, k - 1, axis=1)[:, :k]
                top = np.take_along_axis(E, idx, axis=1).sum(axis=1)
            else:
                top = E.sum(axis=1)
            share = top / absE.sum(axis=1)
            r = E.sum(axis=1) / (T - 1)
            A[i, i + 1:] = share - _edge_gauss_topshare(r, k / T)
        li = np.tril_indices(M, -1)
        A[li] = A.T[li]
        return A

    def _acf1(self, Z):
        T = Z.shape[1]
        m = Z @ Z.T / T
        Z2 = Z**2
        den = Z2 @ Z2.T - T * m**2
        a, b = Z[:, :-1], Z[:, 1:]
        P = a * b
        num = P @ P.T - m * (a @ a.T + b @ b.T) + (T - 1) * m**2
        acf_e = num / den
        C = a @ b.T / (T - 1)  # C[i, j] = sum_t z_i(t) z_j(t+1) / (T-1)
        rho = np.diag(C)
        r = Z @ Z.T / (T - 1)
        ref = (np.outer(rho, rho) + C * C.T) / (1 + r**2)
        return acf_e - ref

    def _matrix(self, Z):
        Z = self._zscore(Z)
        if Z.shape[1] < 3:
            raise NotAppropriate(
                f"EdgeTimeSeries needs at least 3 observations; got {Z.shape[1]}.")
        with np.errstate(invalid="ignore", divide="ignore"):
            A = getattr(self, "_" + self._statistic)(Z)
        A = 0.5 * (A + A.T)  # symmetric by construction; remove BLAS round-off
        np.fill_diagonal(A, np.nan)
        return A

    @parse_bivariate
    def bivariate(self, data, i=None, j=None):
        Z = data.to_numpy(squeeze=True)[[i, j]]
        return self._matrix(Z)[0, 1]

    @parse_multivariate
    def multivariate(self, data):
        return self._matrix(data.to_numpy(squeeze=True))
