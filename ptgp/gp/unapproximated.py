import pytensor.assumptions as pta
import pytensor.tensor as pt

from ptgp.gp.base import predictive_moments, training_data_predict_spec
from ptgp.likelihoods import Gaussian
from ptgp.mean import Zero
from ptgp.objectives import marginal_log_likelihood


class Unapproximated:
    """Exact (unapproximated) Gaussian process.

    The observation model is Gaussian; parameterize the noise via ``sigma``.

    Parameters
    ----------
    kernel : Kernel
        Covariance function.
    mean : callable, optional
        Mean function (default: ``Zero()``).
    sigma : tensor or PyMC random variable
        Observation noise standard deviation.
    """

    extra_vars = ()
    extra_init = ()
    default_objective = staticmethod(marginal_log_likelihood)

    def __init__(self, kernel, mean=None, sigma=None):
        """Store the kernel and mean; build a Gaussian likelihood from sigma."""
        self.kernel = kernel
        self.mean = mean if mean is not None else Zero()
        self.likelihood = Gaussian(sigma)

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
        Knn = self.kernel(X_train)
        sigma = self.likelihood.sigma
        sigma2_train = sigma**2 * pt.ones(X_train.shape[0])  # (N,); scalar broadcasts
        Knn_noisy = pta.assume(Knn + pt.diag(sigma2_train), positive_definite=True, symmetric=True)
        Kns = self.kernel(X_train, X_new)  # (N, N*)
        Kss_diag = self.kernel.diag(X_new)

        Knn_inv = pt.linalg.inv(Knn_noisy)

        mu_train = self.mean(X_train)
        fmean = self.mean(X_new) + Kns.T @ Knn_inv @ (y_train - mu_train)
        fvar = Kss_diag - pt.sum(Kns * (Knn_inv @ Kns), axis=0)

        def add_noise(mean, var):
            return mean, var + self.likelihood.sigma_at(X_train, X_new) ** 2

        return predictive_moments(fmean, fvar, observe=add_noise, latent=latent, observed=observed)
