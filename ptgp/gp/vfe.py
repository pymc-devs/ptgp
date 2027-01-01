import pytensor.assumptions as pta
import pytensor.tensor as pt

from ptgp.gp.base import predictive_moments, training_data_predict_spec
from ptgp.likelihoods import Gaussian
from ptgp.mean import Zero
from ptgp.objectives import _DEFAULT_JITTER, collapsed_elbo


class VFE:
    """Variational Free Energy (SGPR) sparse Gaussian Process.

    Uses Titsias' collapsed bound; inducing variables are analytically
    integrated out. The observation model is Gaussian; parameterize the noise
    via ``sigma``.

    Parameters
    ----------
    kernel : Kernel
        Covariance function.
    mean : callable, optional
        Mean function (default: ``Zero()``).
    sigma : tensor or PyMC random variable
        Observation noise standard deviation.
    inducing_variable : InducingVariables
        Inducing point locations.
    """

    default_objective = staticmethod(collapsed_elbo)

    def __init__(self, kernel, mean=None, sigma=None, inducing_variable=None):
        """Store the kernel, mean, and inducing variable; build a Gaussian likelihood from sigma."""
        if not hasattr(inducing_variable, "Z"):
            raise TypeError(
                f"VFE requires inducing variables with a .Z attribute "
                f"(got {type(inducing_variable).__name__}). "
                f"Use SVGP for structured inducing variables like FourierFeatures1D."
            )
        self.kernel = kernel
        self.mean = mean if mean is not None else Zero()
        self.likelihood = Gaussian(sigma)
        self.inducing_variable = inducing_variable

    @property
    def extra_vars(self):
        return tuple(self.inducing_variable.extra_vars)

    @property
    def extra_init(self):
        return tuple(self.inducing_variable.extra_init)

    def predict_spec(self, X_new, *, latent=True, observed=False, X_train=None, y_train=None):
        """Prediction spec for :func:`ptgp.optim.compile_predict`.

        ``X_train`` and ``y_train`` are required and embedded as constants.
        """
        return training_data_predict_spec(
            self,
            X_new,
            X_train=X_train,
            y_train=y_train,
            latent=latent,
            observed=observed,
        )

    def predict_marginal(self, X_new, X_train, y_train, *, latent=True, observed=False):
        """Marginal mean and variance of the latent function, the observations, or both.

        Moments are per point in ``X_new``; correlations between test points
        are discarded.

        Parameters
        ----------
        X_new : tensor, shape (N*, D)
        X_train : tensor, shape (N, D)
        y_train : tensor, shape (N,)
        latent : bool
            Return the posterior mean and variance of the latent function.
        observed : bool
            Return the predictive mean and variance of the observations.

        Returns
        -------
        moments : tuple of tensor
            ``(f_mean, f_var)`` when only ``latent`` is set, ``(y_mean, y_var)`` when only
            ``observed`` is set, and ``(f_mean, f_var, y_mean, y_var)`` when both are. Each has
            shape (N*,).
        """
        Z = self.inducing_variable.Z
        M = Z.shape[0]
        sigma_vec = self.likelihood.sigma * pt.ones(X_train.shape[0])  # (N,); scalar broadcasts

        Kuu = self.kernel(Z)  # (M, M)
        Kuu = pta.assume(
            Kuu + _DEFAULT_JITTER * pt.eye(M, dtype=Kuu.dtype),
            positive_definite=True,
            symmetric=True,
        )
        Kuf = self.kernel(Z, X_train)  # (M, N)
        Kus = self.kernel(Z, X_new)  # (M, N*)
        Kss_diag = self.kernel.diag(X_new)

        # Same factored form as collapsed_elbo: forming Kuu + Kuf Λ⁻¹ Kfu directly
        # and differencing inv(Kuu) - inv(Sigma) cancels catastrophically.
        Lu = pt.linalg.cholesky(Kuu)
        B = pt.linalg.solve_triangular(Lu, Kuf, lower=True) / sigma_vec[None, :]  # (M, N)
        Aus = pt.linalg.solve_triangular(Lu, Kus, lower=True)  # (M, N*)
        inner = pt.eye(M, dtype=Kuu.dtype) + B @ B.T  # eigenvalues ≥ 1
        inner = pta.assume(inner, positive_definite=True, symmetric=True)
        inner_inv = pt.linalg.inv(inner)

        w = (y_train - self.mean(X_train)) / sigma_vec
        fmean = self.mean(X_new) + Aus.T @ (inner_inv @ (B @ w))
        fvar = Kss_diag - pt.sum(Aus * Aus, axis=0) + pt.sum(Aus * (inner_inv @ Aus), axis=0)

        def add_noise(mean, var):
            return mean, var + self.likelihood.sigma_at(X_train, X_new) ** 2

        return predictive_moments(fmean, fvar, observe=add_noise, latent=latent, observed=observed)
