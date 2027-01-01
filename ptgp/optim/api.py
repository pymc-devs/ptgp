from typing import Any, NamedTuple

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import scipy.optimize

from ptgp.optim.training import (
    compile_predict,
    compile_scipy_objective,
    get_trained_params,
)


class FitResult(NamedTuple):
    result: Any
    params: dict
    shared_params: dict
    shared_extras: tuple
    model: Any


def _default_objective(gp_model):
    objective = getattr(gp_model, "default_objective", None)
    if objective is None:
        raise ValueError(
            f"{type(gp_model).__name__} has no default_objective; pass objective= explicitly."
        )
    return objective


def _as_2d(X):
    X = np.asarray(X, dtype=pytensor.config.floatX)
    if X.ndim == 1:
        X = X[:, None]
    return X


def fit(
    gp_model,
    X,
    y,
    *,
    model=None,
    objective=None,
    method="L-BFGS-B",
    init="prior_median",
    init_rng=None,
    compile_kwargs=None,
    **scipy_kwargs,
):
    """Estimation method for GP models.

    Estimation uses reasonable defaults based on the provided approximation. For
    fine-grained control, use the low-level API.

    Parameters
    ----------
    gp_model : Unapproximated, VFE, or SVGP
        The PTGP model whose hyperparameters are PyMC RVs. Must expose a
        ``default_objective`` attribute or be passed ``objective=``.
    X : ndarray, shape (N,) or (N, D)
        Training inputs. 1D inputs are reshaped to ``(N, 1)``.
    y : ndarray, shape (N,) or (N, 1)
        Training targets. Column vectors are squeezed to 1D for the caller.
    model : pm.Model, optional
        Defaults to the enclosing ``with pm.Model()`` context.
    objective : callable, optional
        ``(gp_model, X_var, y_var) -> scalar | namedtuple``. Defaults to
        ``gp_model.default_objective``.
    method : str
        Optimization method passed to :func:`scipy.optimize.minimize`. Must
        accept a Jacobian; ``fit`` always supplies one (``jac=True``).
        Default ``"L-BFGS-B"``.
    init : str
        Strategy for the initial parameter vector. One of:

        - ``"prior_median"`` (default): median of each prior via
          ``pm.icdf(rv, 0.5)``. An RV with no ``icdf``, or with another free
          RV among its parameters, starts at its support point and is named
          in a ``UserWarning``.
        - ``"prior_draw"``: one draw from each prior. Stochastic; pin with
          ``init_rng`` for reproducibility. Raises ``NotImplementedError``
          for an unpinned ``HalfFlat`` or ``Flat``, which cannot be sampled.
        - ``"unconstrained_zero"``: PyMC's ``model.initial_point()`` (0 in
          unconstrained space unless ``initval=`` was set on the RV).
    init_rng : int or numpy.random.Generator, optional
        Seed for ``"prior_draw"``. No effect under the other strategies.
    compile_kwargs : dict, optional
        Forwarded as ``**compile_kwargs`` to ``pytensor.function`` when
        compiling the loss+grad. Use to set ``mode`` (e.g. ``"NUMBA"``,
        ``"JAX"``) or other compile-time options.
    **scipy_kwargs
        Additional keyword arguments forwarded to
        :func:`scipy.optimize.minimize` (e.g. ``tol``, ``options``,
        ``bounds``). Do not pass ``jac``; it is set internally.

    Returns
    -------
    FitResult
        Namedtuple with the scipy result, trained parameters in constrained
        space, shared variables for prediction handoff, and the PyMC model.
    """
    model = pm.modelcontext(model)
    if objective is None:
        objective = _default_objective(gp_model)

    X = _as_2d(X)
    y = np.asarray(y, dtype=pytensor.config.floatX)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1:
        raise ValueError(f"y must be 1D or a column vector; got shape {y.shape}.")
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X and y disagree on number of observations: "
            f"X.shape[0]={X.shape[0]} vs y.shape[0]={y.shape[0]}."
        )
    D = X.shape[1]

    X_var = pt.matrix("X", shape=(None, D))
    y_var = pt.vector("y", shape=(None,))

    fun, theta0, unpack, shared_params, shared_extras = compile_scipy_objective(
        objective,
        gp_model,
        X_var,
        y_var,
        model=model,
        init=init,
        init_rng=init_rng,
        compile_kwargs=compile_kwargs,
    )

    result = scipy.optimize.minimize(
        fun, theta0, args=(X, y), jac=True, method=method, **scipy_kwargs
    )
    unpack(result.x)

    return FitResult(
        result=result,
        params=get_trained_params(model, shared_params),
        shared_params=shared_params,
        shared_extras=tuple(shared_extras),
        model=model,
    )


def predict(
    gp_model,
    X_new,
    fit_result,
    *,
    X_train=None,
    y_train=None,
    latent=True,
    observed=False,
    compile_kwargs=None,
):
    """Predictive mean and variance at ``X_new``.

    ``X_train`` / ``y_train`` are required by ``Unapproximated`` and ``VFE``
    and ignored by ``SVGP``.

    Parameters
    ----------
    gp_model : Unapproximated, VFE, or SVGP
        The same PTGP model used to produce ``fit_result``.
    X_new : ndarray, shape (M,) or (M, D)
        Prediction inputs. 1D arrays are reshaped to ``(M, 1)``.
    fit_result : FitResult
        Output of :func:`fit`.
    X_train, y_train : ndarray, optional
        Training data, for models whose posterior conditions on it.
    latent : bool
        Return the posterior mean and variance of the latent function.
    observed : bool
        Return the predictive mean and variance of the observations.
    compile_kwargs : dict, optional
        Forwarded as ``**compile_kwargs`` to ``pytensor.function`` when
        compiling the predict graph.

    Returns
    -------
    moments : tuple of ndarray
        ``(f_mean, f_var)`` when only ``latent`` is set, ``(y_mean, y_var)`` when only
        ``observed`` is set, and ``(f_mean, f_var, y_mean, y_var)`` when both are. Each has
        shape (M,).
    """
    X_new = _as_2d(X_new)
    D = X_new.shape[1]
    X_new_var = pt.matrix("X_new", shape=(None, D))

    if X_train is not None:
        X_train = _as_2d(X_train)
    if y_train is not None:
        y_train = np.asarray(y_train, dtype=pytensor.config.floatX)

    pred = compile_predict(
        gp_model,
        X_new_var,
        fit_result.model,
        fit_result.shared_params,
        shared_extras=fit_result.shared_extras,
        latent=latent,
        observed=observed,
        compile_kwargs=compile_kwargs,
        X_train=X_train,
        y_train=y_train,
    )
    return pred(X_new)
