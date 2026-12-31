"""Tests for ptgp.optim.training — native PyTensor training and prediction."""

from unittest.mock import patch

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest

from pytensor_ml.optim import adam
from scipy import stats

import ptgp as pg

from ptgp.optim.training import _make_initial_point


@pytest.fixture
def gp_data():
    rng = np.random.default_rng(42)
    X = np.sort(rng.uniform(0, 5, 40))[:, None]
    y = np.sin(X[:, 0]) + rng.normal(0, 0.1, 40)
    return X, y


@pytest.fixture
def svgp_data():
    rng = np.random.default_rng(42)
    X = np.sort(rng.uniform(0, 5, 80))[:, None]
    y = np.sin(X[:, 0]) + rng.normal(0, 0.1, 80)
    return X, y


def test_compile_training_step_gp(gp_data):
    """GP trains under the default optimizer and loss decreases."""
    X, y = gp_data

    with pm.Model() as model:
        ls = pm.InverseGamma("ls", alpha=2.0, beta=1.0)
        eta = pm.Exponential("eta", lam=1.0)
        sigma = pm.Exponential("sigma", lam=1.0)

        kernel = eta**2 * pg.kernels.Matern52(input_dim=1, ls=ls)
        gp = pg.gp.Unapproximated(kernel=kernel, sigma=sigma)

    X_var = pt.matrix("X")
    y_var = pt.vector("y")

    train_step, shared_params, shared_extras = pg.optim.compile_training_step(
        lambda gp, X, y: pg.objectives.marginal_log_likelihood(gp, X, y).mll,
        gp,
        X_var,
        y_var,
        model=model,
    )

    losses = []
    for i in range(100):
        loss = train_step(X, y)
        losses.append(float(loss))

    assert losses[-1] < losses[0], "Loss should decrease during training"


def test_compile_predict_gp(gp_data):
    """GP prediction returns reasonable shapes and values after training."""
    X, y = gp_data

    with pm.Model() as model:
        ls = pm.InverseGamma("ls", alpha=2.0, beta=1.0)
        eta = pm.Exponential("eta", lam=1.0)
        sigma = pm.Exponential("sigma", lam=1.0)

        kernel = eta**2 * pg.kernels.Matern52(input_dim=1, ls=ls)
        gp = pg.gp.Unapproximated(kernel=kernel, sigma=sigma)

    X_var = pt.matrix("X")
    y_var = pt.vector("y")

    train_step, shared_params, shared_extras = pg.optim.compile_training_step(
        lambda gp, X, y: pg.objectives.marginal_log_likelihood(gp, X, y).mll,
        gp,
        X_var,
        y_var,
        model=model,
        optimizer=adam(1e-2),
    )

    for _ in range(200):
        train_step(X, y)

    X_new_var = pt.matrix("X_new")
    predict_fn = pg.optim.compile_predict(
        gp,
        X_new_var,
        model,
        shared_params,
        X_train=X,
        y_train=y,
    )

    X_test = np.linspace(0, 5, 20)[:, None]
    fmean, fvar = predict_fn(X_test)

    assert fmean.shape == (20,)
    assert fvar.shape == (20,)
    assert np.all(fvar >= 0), "Predictive variance should be non-negative"
    # Predictions should roughly follow sin(x) after training
    assert np.corrcoef(fmean, np.sin(X_test[:, 0]))[0, 1] > 0.9


def test_compile_training_step_svgp(svgp_data):
    """SVGP trains with variational parameters as extra_vars."""
    X, y = svgp_data
    M = 15

    rng = np.random.default_rng(0)
    Z_init = rng.choice(X[:, 0], M, replace=False)
    Z_init = np.sort(Z_init)[:, None]

    vp = pg.gp.init_variational_params(M)

    with pm.Model() as model:
        ls = pm.InverseGamma("ls", alpha=2.0, beta=1.0)
        eta = pm.Exponential("eta", lam=1.0)

        kernel = eta**2 * pg.kernels.Matern52(input_dim=1, ls=ls)
        svgp = pg.gp.SVGP(
            kernel=kernel,
            likelihood=pg.likelihoods.Gaussian(sigma=0.1),
            inducing_variable=pg.inducing.Points(pt.as_tensor_variable(Z_init)),
            variational_params=vp,
        )

    X_var = pt.matrix("X")
    y_var = pt.vector("y")

    train_step, shared_params, shared_extras = pg.optim.compile_training_step(
        lambda gp, X, y: pg.objectives.elbo(gp, X, y).elbo,
        svgp,
        X_var,
        y_var,
        model=model,
        extra_vars=vp.extra_vars,
        extra_init=vp.extra_init,
        optimizer=adam(1e-2),
    )

    losses = []
    for i in range(100):
        loss = train_step(X, y)
        losses.append(float(loss))

    assert losses[-1] < losses[0], "SVGP loss should decrease during training"


def test_prior_shifts_optimum(gp_data):
    """Training with include_prior=True converges to a different point
    than include_prior=False when the prior is strong enough to pull
    the optimum away from the MLE.
    """
    X, y = gp_data

    def build():
        with pm.Model() as model:
            # Tight prior on ls, far from whatever the MLE would pick.
            ls = pm.Normal("ls", mu=5.0, sigma=0.01)
            eta = pm.Exponential("eta", lam=1.0)
            sigma = pm.Exponential("sigma", lam=1.0)
            kernel = eta**2 * pg.kernels.Matern52(input_dim=1, ls=ls)
            gp = pg.gp.Unapproximated(kernel=kernel, sigma=sigma)
        return model, gp

    def train(include_prior):
        model, gp = build()
        X_var = pt.matrix("X")
        y_var = pt.vector("y")
        train_step, shared_params, _ = pg.optim.compile_training_step(
            lambda gp, X, y: pg.objectives.marginal_log_likelihood(gp, X, y).mll,
            gp,
            X_var,
            y_var,
            model=model,
            optimizer=adam(1e-2),
            include_prior=include_prior,
        )
        for _ in range(500):
            train_step(X, y)
        return pg.optim.get_trained_params(model, shared_params)

    mle = train(include_prior=False)
    map_ = train(include_prior=True)

    # The tight prior should pin ls near 5.0 in constrained space.
    assert abs(map_["ls"] - 5.0) < 0.1
    # The MLE is free to wander far from the prior mean.
    assert abs(mle["ls"] - 5.0) > 0.5


def test_tracked_minimize_interrupts_gracefully():
    """KeyboardInterrupt during scipy optimization returns a synthesized
    OptimizeResult carrying the last theta seen by the callback."""
    n_calls = [0]
    raise_after = 10

    def fun(theta, *args):
        n_calls[0] += 1
        if n_calls[0] >= raise_after:
            raise KeyboardInterrupt
        # Rosenbrock — slow to converge, scipy will keep iterating.
        x = np.asarray(theta)
        f = float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))
        g = np.zeros_like(x)
        g[:-1] += -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1 - x[:-1])
        g[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
        return f, g

    theta0 = np.array([0.0, 0.0, 0.0])

    # diag_fn appends one entry per callback so we can count iterations seen.
    from collections import namedtuple

    Term = namedtuple("Term", ["loss"])

    def diag_fn(theta, *args):
        return Term(loss=float(theta @ theta))

    # Disable convergence so scipy runs until we raise.
    result, history = pg.optim.tracked_minimize(
        fun,
        theta0,
        args=(),
        diag_fn=diag_fn,
        options={"maxiter": 100, "ftol": 0, "gtol": 0},
    )

    assert result.status == 99
    assert result.success is False
    assert "KeyboardInterrupt" in result.message
    # last_theta is updated inside the callback before fun is called next, so
    # the returned x reflects the last completed iteration's iterate.
    assert result.x.shape == theta0.shape
    # history grew, but stopped before raise_after.
    assert len(history) >= 1
    assert len(history) < raise_after


def test_minimize_staged_vfe_interrupts_in_phase1(gp_data):
    """KeyboardInterrupt during phase 1 returns from minimize_staged_vfe with
    only phase1 labels in the history and no later phases."""
    X, y = gp_data
    M = 10
    rng = np.random.default_rng(0)
    Z_init = np.sort(rng.choice(X[:, 0], M, replace=False))[:, None]

    with pm.Model() as model:
        ls = pm.InverseGamma("ls", alpha=2.0, beta=1.0)
        eta = pm.Exponential("eta", lam=1.0)
        sigma = pm.Exponential("sigma", lam=1.0)
        kernel = eta**2 * pg.kernels.Matern52(input_dim=1, ls=ls)
        vfe = pg.gp.VFE(
            kernel=kernel,
            sigma=sigma,
            inducing_variable=pg.inducing.Points(pt.matrix("Z", shape=(M, 1))),
        )

    Z_var = vfe.inducing_variable.Z
    X_var = pt.matrix("X", shape=(None, 1))
    y_var = pt.vector("y", shape=(None,))

    # Patch tracked_minimize to raise KeyboardInterrupt on the 2nd phase-1
    # callback. We do this by patching the diag_fn passed inside the staged
    # routine, but simplest: monkey-patch tracked_minimize directly to inject
    # an interrupt after a few iters.
    import ptgp.optim.training as training_mod

    orig = training_mod.tracked_minimize
    state = {"calls": 0}

    def raising_tracked_minimize(fun, theta0, args, diag_fn=None, print_every=None, **kwargs):
        # On the first call (phase 1), wrap fun to raise after a few invocations.
        state["calls"] += 1
        if state["calls"] == 1:
            inner_count = [0]

            def f_wrapped(theta, *a):
                inner_count[0] += 1
                if inner_count[0] >= 4:
                    raise KeyboardInterrupt
                return fun(theta, *a)

            return orig(
                f_wrapped, theta0, args=args, diag_fn=diag_fn, print_every=print_every, **kwargs
            )
        return orig(fun, theta0, args=args, diag_fn=diag_fn, print_every=print_every, **kwargs)

    training_mod.tracked_minimize = raising_tracked_minimize
    try:
        result, history, phase_labels, unpack, sp, se = pg.optim.minimize_staged_vfe(
            lambda gp_, X_, y_: pg.objectives.collapsed_elbo(gp_, X_, y_).elbo,
            vfe,
            X_var,
            y_var,
            X,
            y,
            model,
            sigma_init=0.1,
            Z_var=Z_var,
            Z_init=Z_init,
            phase1_freeze_Z=False,
            phase1_maxiter=20,
            phase2_cycles=1,
            phase2_maxiter_Z=5,
            phase2_maxiter_hyper=5,
            phase3_maxiter=5,
        )
    finally:
        training_mod.tracked_minimize = orig

    assert result.status == 99
    # Only phase1 labels should appear; phases 2a/2b/3 must not have run.
    assert set(phase_labels) <= {"phase1"}
    assert callable(unpack)
    assert isinstance(sp, dict) and len(sp) > 0
    assert len(se) == 1  # Z's shared var


def _dims_only_categorical_svgp():
    """SVGP whose categorical W / kappa are declared with ``dims`` only, so their type shape is unknown."""
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(0, 10, 60), rng.integers(0, 4, 60)]).astype(np.float64)
    y = rng.normal(size=60)
    with pm.Model(coords={"level": list("abcd"), "rank": [0, 1]}) as model:
        W = pm.Normal("W", dims=("level", "rank"))
        kappa = pm.LogNormal("kappa", dims="level")
        pm.Potential("trace_pen", -pt.square(pt.log(pt.trace(W @ W.T + pt.diag(kappa)))))
        kernel = pg.kernels.ExpQuad(input_dim=2, ls=1.0, active_dims=[0]) * (
            pg.kernels.LowRankCategorical(
                input_dim=2, num_levels=4, W=W, kappa=kappa, active_dims=[1]
            )
        )
        svgp = pg.gp.SVGP(
            kernel=kernel,
            likelihood=pg.likelihoods.Gaussian(1.0),
            inducing_variable=pg.inducing.Points(pt.as_tensor_variable(X[:8])),
            variational_params=pg.gp.init_variational_params(8),
        )
    return model, svgp, X, y


def _compile_dims_only(compile_kwargs=None):
    model, svgp, X, y = _dims_only_categorical_svgp()
    train_step, shared_params, shared_extras = pg.optim.compile_training_step(
        lambda gp, X_, y_: pg.objectives.elbo(gp, X_, y_, n_data=len(y)),
        svgp,
        pt.matrix("X", shape=(None, 2)),
        pt.vector("y"),
        model=model,
        compile_kwargs=compile_kwargs,
    )
    return train_step, shared_params, shared_extras, X, y


def test_shared_params_have_static_shape():
    """Shared slots take the init value's shape, even for RVs declared with ``dims`` only."""
    _, shared_params, shared_extras, _, _ = _compile_dims_only()
    shapes = {sv.name: sv.type.shape for sv in [*shared_params.values(), *shared_extras]}
    assert shapes["W"] == (4, 2)
    assert shapes["kappa_log__"] == (4,)
    assert all(None not in shape for shape in shapes.values())


def test_dims_only_rv_compiles_under_jax():
    """A trace penalty on a ``dims``-only RV lowers to arange, which JAX needs static."""
    pytest.importorskip("jax")
    train_step, _, _, X, y = _compile_dims_only({"mode": "JAX"})
    assert np.isfinite(train_step(X, y))


def test_prior_median_initial_point():
    with pm.Model() as model:
        pm.Normal("mu", mu=1.0, sigma=2.0, shape=3)
        pm.Gamma("shape", alpha=2.0, beta=3.0)
        pm.Uniform("bounded", lower=0.0, upper=4.0)
        pm.LogNormal("pinned", mu=0.0, sigma=1.0, initval=2.5)

    ip = _make_initial_point(model, init="prior_median")

    np.testing.assert_allclose(ip["mu"], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(ip["shape_log__"], np.log(stats.gamma(a=2.0, scale=1 / 3).median()))
    np.testing.assert_allclose(ip["bounded_interval__"], 0.0, atol=1e-12)
    np.testing.assert_allclose(ip["pinned_log__"], np.log(2.5))


def test_prior_median_without_median_starts_at_support_point():
    with pm.Model() as model:
        parent = pm.HalfNormal("parent", sigma=1.0)
        pm.Normal("child", mu=parent, sigma=0.001)
        pm.HalfFlat("improper")

    with pytest.warns(
        UserWarning, match=r"No prior median is available for \['child', 'improper'\]"
    ):
        ip = _make_initial_point(model, init="prior_median")

    parent_median = stats.halfnorm(scale=1.0).median()
    np.testing.assert_allclose(ip["parent_log__"], np.log(parent_median))
    np.testing.assert_allclose(ip["child"], parent_median)
    np.testing.assert_allclose(ip["improper_log__"], 0.0)


def test_prior_draw_is_seeded():
    with pm.Model() as model:
        pm.Normal("mu", mu=1.0, sigma=2.0, shape=3)

    first = _make_initial_point(model, init="prior_draw", rng=7)
    second = _make_initial_point(model, init="prior_draw", rng=7)
    other = _make_initial_point(model, init="prior_draw", rng=8)

    np.testing.assert_array_equal(first["mu"], second["mu"])
    assert not np.array_equal(first["mu"], other["mu"])


def test_prior_draw_advances_a_shared_generator():
    with pm.Model() as model:
        pm.Normal("mu", mu=1.0, sigma=2.0, shape=3)

    rng = np.random.default_rng(7)
    first = _make_initial_point(model, init="prior_draw", rng=rng)
    second = _make_initial_point(model, init="prior_draw", rng=rng)

    assert not np.array_equal(first["mu"], second["mu"])


def test_prior_draw_improper_prior_raises():
    with pm.Model() as model:
        pm.HalfFlat("improper")

    with pytest.raises(NotImplementedError, match="Cannot sample"):
        _make_initial_point(model, init="prior_draw", rng=7)


def test_prior_draw_keeps_pinned_improper_prior():
    with pm.Model() as model:
        pm.HalfFlat("improper", initval=2.0)

    ip = _make_initial_point(model, init="prior_draw", rng=7)

    np.testing.assert_allclose(ip["improper_log__"], np.log(2.0))


@pytest.mark.parametrize("init", ["prior_median", "prior_draw"])
@pytest.mark.filterwarnings("ignore:No prior median is available")
def test_initial_point_compiles_once(init):
    with pm.Model() as model:
        parent = pm.Uniform("parent", lower=0.0, upper=4.0)
        pm.Normal("child", mu=parent, sigma=2.0, shape=3)

    n_compiles = [0]
    orig_function = pytensor.function

    def counting_function(*args, **kwargs):
        n_compiles[0] += 1
        return orig_function(*args, **kwargs)

    with patch("pytensor.function", counting_function):
        _make_initial_point(model, init=init, rng=0)

    assert n_compiles[0] == 1


def test_get_trained_params_reads_bounds_from_trained_values():
    with pm.Model() as model:
        upper = pm.Gamma("upper", alpha=2.0, beta=3.0)
        pm.Uniform("bounded", lower=0.0, upper=upper)
        pm.Normal("mu", mu=1.0, sigma=2.0, shape=3)

    trained = {"upper_log__": np.log(4.0), "bounded_interval__": 0.0, "mu": np.ones(3)}
    shared_params = {
        vv: pytensor.shared(np.asarray(trained[vv.name]), name=vv.name) for vv in model.value_vars
    }

    params = pg.optim.get_trained_params(model, shared_params)

    assert list(params) == ["upper", "bounded", "mu"]
    assert params["upper"] == pytest.approx(4.0)
    assert params["bounded"] == pytest.approx(2.0)
    np.testing.assert_allclose(params["mu"], [1.0, 1.0, 1.0])


def test_get_trained_params_compiles_once():
    with pm.Model() as model:
        pm.Gamma("shape", alpha=2.0, beta=3.0)
        pm.Uniform("bounded", lower=0.0, upper=4.0)

    shared_params = {vv: pytensor.shared(np.array(0.0), name=vv.name) for vv in model.value_vars}

    n_compiles = [0]
    orig_function = pytensor.function

    def counting_function(*args, **kwargs):
        n_compiles[0] += 1
        return orig_function(*args, **kwargs)

    with patch("pytensor.function", counting_function):
        pg.optim.get_trained_params(model, shared_params)

    assert n_compiles[0] == 1


def test_minimize_staged_vfe_freezes_bounded_sigma_at_sigma_init(gp_data):
    X, y = gp_data
    M = 5
    Z_init = np.linspace(X.min(), X.max(), M)[:, None]

    with pm.Model() as model:
        ls = pm.InverseGamma("ls", alpha=2.0, beta=1.0)
        eta = pm.Exponential("eta", lam=1.0)
        sigma = pm.Uniform("sigma", lower=0.01, upper=2.0)
        vfe = pg.gp.VFE(
            kernel=eta**2 * pg.kernels.Matern52(input_dim=1, ls=ls),
            sigma=sigma,
            inducing_variable=pg.inducing.Points(pt.matrix("Z", shape=(M, 1))),
        )

    _, history, phase_labels, *_ = pg.optim.minimize_staged_vfe(
        lambda gp_, X_, y_: pg.objectives.collapsed_elbo(gp_, X_, y_).elbo,
        vfe,
        pt.matrix("X", shape=(None, 1)),
        pt.vector("y", shape=(None,)),
        X,
        y,
        model,
        sigma_init=0.1,
        Z_var=vfe.inducing_variable.Z,
        Z_init=Z_init,
        phase1_maxiter=2,
        phase2_cycles=1,
        phase2_maxiter_Z=1,
        phase2_maxiter_hyper=1,
        phase3_maxiter=1,
        print_every=None,
        compile_kwargs={"mode": "FAST_COMPILE"},
    )

    phase1_sigma = [
        diagnostics.sigma for diagnostics, label in zip(history, phase_labels) if label == "phase1"
    ]
    assert phase1_sigma
    np.testing.assert_allclose(phase1_sigma, 0.1)
