"""
Integrated information (phi) for Gaussian systems, in Python.

Gaussian phi* [1]_ and geometric phi [2]_, used by
``pyspi.statistics.infotheory.IntegratedInformation``. phi* is a Python port
of the PhiToolbox MATLAB implementation; phi_G minimises the same objective
as PhiToolbox, by iterated generalised least squares (`phi_g_gauss`).

Author: Lipeng Lin (https://github.com/ErronLLP)

References
----------
.. [1] M. Oizumi, S. Amari, T. Yanagawa, N. Fujii, N. Tsuchiya, "Measuring
       integrated information from the decoding perspective", PLoS Comput.
       Biol. 12(1), e1004654 (2016).
.. [2] M. Oizumi, N. Tsuchiya, S. Amari, "Unified framework for information
       integration based on information geometry", Proc. Natl. Acad. Sci.
       USA 113(51), 14817-14822 (2016).
"""

import warnings

import numpy as np
from scipy.linalg import solve, inv, det, LinAlgError
from scipy.optimize import minimize


def logdet(X):
    """
    Log-determinant of a real symmetric matrix, computed stably.

    Uses a Cholesky factorisation, falling back to the eigenvalues above
    1e-12 when ``X`` is not positive definite.

    Parameters
    ----------
    X : ndarray
        Real symmetric matrix, such as a covariance.

    Returns
    -------
    float
        ``ln|X|``, or -inf when no eigenvalue exceeds 1e-12.
    """
    n = X.shape[0]

    try:
        # Use Cholesky decomposition for positive definite matrices
        L = np.linalg.cholesky(X)
        return 2 * np.sum(np.log(np.diag(L)))
    except LinAlgError:
        # Fallback to eigenvalue decomposition for general case
        # eigvalsh gives real eigenvalues for a symmetric matrix, where
        # eigvals can return a complex array.
        eigenvals = np.linalg.eigvalsh(X)
        eigenvals = eigenvals[eigenvals > 1e-12]  # Filter out numerical zeros
        if len(eigenvals) == 0:
            return -np.inf
        return np.sum(np.log(eigenvals))


def cov_comp(X, tau, isjoint=True):
    """
    Covariance matrices of the past and present states.

    Parameters
    ----------
    X : ndarray
        Time series, units x time.
    tau : int
        Lag between past and present states, in samples.
    isjoint : bool, optional
        Compute the past, present and lagged covariances; otherwise only the
        equal-time covariance of all samples. Default: True.

    Returns
    -------
    dict
        ``'Cov_X'`` (past), ``'Cov_Y'`` (present) and ``'Cov_XY'`` (past
        against present), or only ``'Cov_X'`` when ``isjoint`` is False.
    """
    T = X.shape[1]

    if isjoint:
        t_range1 = np.arange(T - tau)
        t_range2 = np.arange(tau, T)

        X1 = X[:, t_range1]
        X1 = X1 - X1.mean(axis=1, keepdims=True)  # subtract mean
        X2 = X[:, t_range2]
        X2 = X2 - X2.mean(axis=1, keepdims=True)  # subtract mean

        Cov_X = X1 @ X1.T / (T - tau - 1)  # equal-time covariance at "PAST"
        Cov_Y = X2 @ X2.T / (T - tau - 1)  # equal-time covariance at "PRESENT"
        Cov_XY = X1 @ X2.T / (T - tau - 1)  # time-lagged covariance

        return {
            'Cov_X': Cov_X,
            'Cov_Y': Cov_Y,
            'Cov_XY': Cov_XY
        }
    else:
        X_centered = X - X.mean(axis=1, keepdims=True)
        Cov_X = X_centered @ X_centered.T / (T - 1)
        return {'Cov_X': Cov_X}


def cov_cond(Cov_X, Cov_XY, Cov_Y):
    """
    Conditional covariance of X given Y.

    Parameters
    ----------
    Cov_X : ndarray
        Covariance of X.
    Cov_XY : ndarray
        Cross-covariance of X and Y.
    Cov_Y : ndarray
        Covariance of Y; a pseudo-inverse is used when it is singular.

    Returns
    -------
    ndarray
        ``Cov_X - Cov_XY Cov_Y^-1 Cov_XY'``.
    """
    try:
        return Cov_X - Cov_XY @ solve(Cov_Y, Cov_XY.T)
    except LinAlgError:
        # Fallback for singular matrices
        Cov_Y_inv = np.linalg.pinv(Cov_Y)
        return Cov_X - Cov_XY @ Cov_Y_inv @ Cov_XY.T


def h_gauss(Cov_X):
    """
    Entropy of a Gaussian with covariance ``Cov_X``, in nats.

    Parameters
    ----------
    Cov_X : ndarray
        Covariance matrix.

    Returns
    -------
    float
        ``0.5 ln|Cov_X| + 0.5 n ln(2 pi e)``.
    """
    n = Cov_X.shape[0]
    return 0.5 * logdet(Cov_X) + 0.5 * n * np.log(2 * np.pi * np.e)


def i_s_objective(beta, C_D_beta1_inv, Cov_X_inv, Cov_X, Cov_Y, C_D_cond, S_left, S_right, I_s_d_Const_part):
    """
    Negative mismatched-decoding information ``-I*(beta)``, minimised over beta.

    Parameters
    ----------
    beta : float
        Inverse temperature of the mismatched decoder.
    C_D_beta1_inv, Cov_X_inv, Cov_X, Cov_Y, C_D_cond, S_left, S_right : ndarray
        Matrices precomputed by `phi_star_gauss`.
    I_s_d_Const_part : float
        Constant term of ``I*``.

    Returns
    -------
    float
        ``-I*(beta)``, or inf when a matrix is singular.
    """
    C_D_beta_inv = beta * C_D_beta1_inv
    Q_inv = Cov_X_inv + C_D_beta_inv

    try:
        norm_t = 0.5 * logdet(Q_inv) + 0.5 * logdet(Cov_X)

        # Compute R term
        C_D_cond_inv = inv(C_D_cond)
        Q_inv_S_right = solve(Q_inv, S_right)
        R = beta * C_D_cond_inv - beta**2 * S_left @ Q_inv_S_right

        trace_t = 0.5 * np.trace(Cov_Y @ R)
        I_s = norm_t + trace_t - beta * I_s_d_Const_part

        return -I_s  # Return negative for minimization
    except LinAlgError:
        return np.inf


def phi_star_gauss(Cov_X, Cov_XY, Cov_Y, Z, beta_init=1.0, normalization=0):
    """
    Integrated information phi* from mismatched decoding [1]_.

    ``phi* = I - I*``: the mutual information between past and present less
    the mismatched-decoding information of the partitioned model, maximised
    over ``beta`` with L-BFGS-B.

    Parameters
    ----------
    Cov_X : ndarray
        Covariance of the past states.
    Cov_XY : ndarray
        Cross-covariance of past and present.
    Cov_Y : ndarray
        Covariance of the present states.
    Z : ndarray
        Partition: the group (1, 2, ...) of each unit.
    beta_init : float, optional
        Starting value of ``beta``. Default: 1.0.
    normalization : int, optional
        1 divides phi* by ``(N_c - 1)`` times the smallest Gaussian entropy of
        the parts' past states (by that entropy for one part); 0 does not.
        Default: 0.

    Returns
    -------
    tuple
        ``(phi_star, I, beta_opt)``; NaN entries where the computation fails.
    """
    N = Cov_X.shape[0]

    # Compute conditional covariance and entropy
    Cov_Y_X = cov_cond(Cov_Y, Cov_XY.T, Cov_X)
    H_cond = h_gauss(Cov_Y_X)

    if np.isinf(H_cond):
        warnings.warn("Infinite entropy detected")
        return np.nan, np.nan, np.nan

    if np.iscomplex(H_cond):
        warnings.warn("Complex entropy detected")
        return np.nan, np.nan, np.nan

    H = h_gauss(Cov_Y)
    I = H - H_cond  # mutual information

    # Setup partition matrices
    N_c = int(np.max(Z))
    M_cells = []
    for i in range(1, N_c + 1):
        M_cells.append(np.where(Z == i)[0])

    # Initialize decomposed matrices
    X_D = np.zeros((N, N))
    YX_D = np.zeros((N, N))
    C_D_cond = np.zeros((N, N))

    for i, M in enumerate(M_cells):
        Cov_X_p = Cov_X[np.ix_(M, M)]
        Cov_Y_p = Cov_Y[np.ix_(M, M)]
        Cov_YX_p = Cov_XY[np.ix_(M, M)].T
        Cov_Y_X_p = cov_cond(Cov_Y_p, Cov_YX_p, Cov_X_p)

        X_D[np.ix_(M, M)] = Cov_X_p
        YX_D[np.ix_(M, M)] = Cov_YX_p
        C_D_cond[np.ix_(M, M)] = Cov_Y_X_p

    # Compute optimization matrices
    try:
        Cov_X_inv = inv(Cov_X)

        # Precompute terms for optimization
        X_D_inv_YX_D_T = solve(X_D, YX_D.T)
        C_D_cond_inv_YX_D = solve(C_D_cond, YX_D)
        X_D_inv = solve(X_D, np.eye(N))

        C_D_beta1_inv = X_D_inv_YX_D_T @ C_D_cond_inv_YX_D @ X_D_inv
        S_left = solve(C_D_cond.T, YX_D) @ X_D_inv
        S_right = X_D_inv_YX_D_T @ solve(C_D_cond, np.eye(N))

        I_s_d_Const_part = 0.5 * N

        # Optimize beta
        result = minimize(
            i_s_objective,
            beta_init,
            args=(C_D_beta1_inv, Cov_X_inv, Cov_X, Cov_Y, C_D_cond, S_left, S_right, I_s_d_Const_part),
            method='L-BFGS-B'
        )

        beta_opt = result.x[0] if hasattr(result.x, '__len__') else result.x
        I_s = -result.fun

    except (LinAlgError, np.linalg.LinAlgError):
        warnings.warn("Matrix inversion failed in phi_star computation")
        return np.nan, I, np.nan

    # Compute phi_star
    phi_star = I - I_s

    # Apply normalization if requested
    if normalization == 1:
        H_p = np.zeros(N_c)
        for i, M in enumerate(M_cells):
            Cov_X_p = Cov_X[np.ix_(M, M)]
            H_p[i] = h_gauss(Cov_X_p)

        if N_c == 1:
            phi_star = phi_star / H_p[0]
        else:
            phi_star = phi_star / ((N_c - 1) * np.min(H_p))

    return phi_star, I, beta_opt


def phi_g_gauss(Cov_X, Cov_XY, Cov_Y, Z, method=None, normalization=0,
                maxiter=1000):
    """
    Geometric integrated information phi_G [2]_.

    ``phi_G = 0.5 (ln|Cov_E_p| - ln|Cov_E|)`` at its minimum over the
    disconnected models ``Y = A_p X + E_p``, whose ``A_p`` is block-diagonal
    over the partition. ``Cov_E`` is the residual covariance of the full
    autoregressive model and ``Cov_E_p = Cov_Y - A_p Cov_XY - Cov_XY' A_p' +
    A_p Cov_X A_p'`` that of the disconnected one.

    Minimising ``ln|Cov_E_p|`` over ``A_p`` is Gaussian maximum likelihood
    for a block-restricted regression, solved by iterated generalised least
    squares. With ``W = Cov_E_p^-1`` held fixed, the block entries of
    ``A_p`` solve the linear equations ``[W (A_p Cov_X - Cov_XY')]_blocks =
    0``, and each such step lowers ``ln|Cov_E_p|``. The iteration starts
    from each part regressed on its own past and stops when no entry of
    ``A_p`` moves by more than 1e-13 of the largest, or when
    ``ln|Cov_E_p|`` stops decreasing (its rounding floor).

    The full model's coefficients ``Cov_XY' Cov_X^-1`` are never formed:
    they are ill-conditioned when the parts' pasts are nearly collinear.
    Everything comes from the Cholesky factor ``R`` of the joint covariance
    ``J = R' R`` of past and present. ``ln|Cov_E|`` is twice the log of the
    product of the diagonal of its present block, and ``Cov_E_p = B' B`` for
    ``B = R [-A_p'; I]``, so ``ln|Cov_E_p|`` comes from the QR factorisation
    of ``B`` without the cancellation of forming ``Cov_E_p``, whose smallest
    eigenvalue can be ``1e-11`` of its largest for a pair just above the
    1e-12 floor of ``IntegratedInformation``.

    Parameters
    ----------
    Cov_X : ndarray
        Covariance of the past states.
    Cov_XY : ndarray
        Cross-covariance of past and present.
    Cov_Y : ndarray
        Covariance of the present states.
    Z : ndarray
        Partition: the group (1, 2, ...) of each unit.
    method : None, optional
        Not used; part of PhiToolbox's interface. Default: None.
    normalization : int, optional
        1 normalises by entropy as in `phi_star_gauss`; 0 does not.
        Default: 0.
    maxiter : int, optional
        Maximum number of iterations; a warning is issued if it is reached.
        Default: 1000.

    Returns
    -------
    tuple
        ``(phi_G, Cov_E_p, A_p)``, or ``(nan, None, None)`` when the joint
        covariance of past and present is not positive definite.
    """
    Z = np.asarray(Z)
    n = Cov_X.shape[0]
    J = np.block([[Cov_X, Cov_XY], [Cov_XY.T, Cov_Y]])
    try:
        R = np.linalg.cholesky(J).T          # J = R' R, R upper triangular
    except np.linalg.LinAlgError:
        warnings.warn("Singular covariance matrix in phi_G computation")
        return np.nan, None, None
    # |Cov_E| = |J| / |Cov_X|: the lower-right block of R.
    logdet_E = 2 * np.sum(np.log(np.abs(np.diag(R)[n:])))

    blocks = np.flatnonzero((Z[:, None] == Z[None, :]).ravel())
    groups = [np.flatnonzero(Z == g) for g in np.unique(Z)]

    def factor(A_p):
        """Cov_E_p = B' B for B = R [-A_p'; I], and the R factor of B's QR."""
        B = R @ np.vstack([-A_p.T, np.eye(n)])
        Rb = np.linalg.qr(B, mode="r")
        return Rb, 2 * np.sum(np.log(np.abs(np.diag(Rb))))

    A_p = np.zeros_like(Cov_X, dtype=float)
    for M in groups:
        A_p[np.ix_(M, M)] = solve(Cov_X[np.ix_(M, M)],
                                  Cov_XY[np.ix_(M, M)]).T
    Rb, logdet_E_p = factor(A_p)

    converged = False
    for _ in range(maxiter):
        Rb_inv = inv(Rb)
        W = Rb_inv @ Rb_inv.T                # Cov_E_p^-1
        K = np.kron(W, Cov_X)[np.ix_(blocks, blocks)]
        rhs = (W @ Cov_XY.T).ravel()[blocks]
        A_next = np.zeros_like(A_p)
        A_next.flat[blocks] = solve(K, rhs, assume_a="sym")
        Rb_next, logdet_next = factor(A_next)
        if logdet_next >= logdet_E_p:
            converged = True  # the rounding floor of ln|Cov_E_p|
            break
        step = np.max(np.abs(A_next - A_p))
        A_p, Rb, logdet_E_p = A_next, Rb_next, logdet_next
        if step <= 1e-13 * max(1.0, np.max(np.abs(A_p))):
            converged = True
            break
    if not converged:
        warnings.warn(f"phi_G did not converge in {maxiter} iterations")

    phi_G = 0.5 * (logdet_E_p - logdet_E)

    if normalization == 1:
        H_p = np.array([h_gauss(Cov_X[np.ix_(M, M)]) for M in groups])
        if len(groups) == 1:
            phi_G = phi_G / H_p[0]
        else:
            phi_G = phi_G / ((len(groups) - 1) * np.min(H_p))

    return phi_G, Rb.T @ Rb, A_p


def phi_comp(X, Z, params, options):
    """
    Integrated information of a multivariate time series.

    Same interface as PhiToolbox's MATLAB ``phi_comp``.

    Parameters
    ----------
    X : ndarray
        Time series, units x time.
    Z : ndarray
        Partition: the group (1, 2, ...) of each unit.
    params : dict
        ``'tau'``, the lag between past and present states (default 1).
    options : dict
        ``'type_of_phi'`` (``'star'`` or ``'Geo'``; default ``'star'``),
        ``'type_of_dist'`` (only ``'Gauss'``), ``'normalization'`` (0 or 1;
        default 0) and, optionally, ``'phi_G_OptimMethod'`` (not used).

    Returns
    -------
    float
        phi* or phi_G.
    """
    # Extract parameters
    tau = params.get('tau', 1)
    phi_type = options.get('type_of_phi', 'star')
    dist_type = options.get('type_of_dist', 'Gauss')
    normalization = options.get('normalization', 0)
    phi_g_method = options.get('phi_G_OptimMethod', None)

    # Only Gaussian distributions are supported.
    if dist_type != 'Gauss':
        raise NotImplementedError("Only Gaussian distributions are currently supported")

    # Compute probability distributions (covariances for Gaussian case)
    isjoint = phi_type != 'MI1'
    probs = cov_comp(X, tau, isjoint)

    # Compute phi based on type
    if phi_type == 'star':
        phi, _, _ = phi_star_gauss(
            probs['Cov_X'],
            probs['Cov_XY'],
            probs['Cov_Y'],
            Z,
            beta_init=1.0,
            normalization=normalization
        )
        return phi
    elif phi_type == 'Geo':
        phi, _, _ = phi_g_gauss(
            probs['Cov_X'],
            probs['Cov_XY'],
            probs['Cov_Y'],
            Z,
            method=phi_g_method,
            normalization=normalization
        )
        return phi
    else:
        raise NotImplementedError(f"Phi type '{phi_type}' is not yet implemented")
