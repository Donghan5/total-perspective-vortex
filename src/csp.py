"""Common Spatial Patterns: a supervised spatial filter for two classes."""

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

DEFAULT_CSP_REG = 1e-2


class CSP(BaseEstimator, TransformerMixin):
    """Project the channels onto the directions whose variance differs most between the classes.

    n_components: number of filters to keep, an even number
    eps: added to the variances to avoid log(0)
    reg: strength of the covariance regularization, 0 disables it
    """

    def __init__(self, n_components=4, eps=1e-10, reg=DEFAULT_CSP_REG):
        self.n_components = n_components
        self.eps = eps
        self.reg = reg

    def fit(self, X, y):
        """X has the shape (epochs, channels, samples), y holds the class of each epoch."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self._validate_parameters()
        self._validate_training_data(X, y)

        self.classes_ = np.unique(y)
        self.n_channels_in_ = X.shape[1]
        cov_0, cov_1 = (self._class_covariance(X[y == label]) for label in self.classes_)

        # Eigenvalues are the share of class 0 in the variance, in ascending order.
        # The filters at both ends separate the classes best.
        eigenvalues, eigenvectors = eigh(cov_0, cov_0 + cov_1)
        half = self.n_components // 2
        selected = [*range(half), *range(-half, 0)]
        self.filters_ = eigenvectors[:, selected]
        self.eigenvalues_ = eigenvalues[selected]
        return self

    def transform(self, X):
        """Return the log-variance of each filtered epoch, one column per filter."""
        check_is_fitted(self)
        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError("Input X must be a 3D array of shape (n_epochs, n_channels, n_samples).")
        if X.shape[1] != self.n_channels_in_:
            raise ValueError(
                f"Input X must have {self.n_channels_in_} channels, but got {X.shape[1]}."
            )
        if X.shape[2] == 0:
            raise ValueError("Each epoch must contain at least one sample.")
        projected = np.array([self.filters_.T @ epoch for epoch in X])
        return np.log(np.var(projected, axis=2) + self.eps)

    def _class_covariance(self, epochs):
        """Average the normalized covariances of the epochs of one class."""
        covariances = [
            self.normalize_covariance_trace(self.estimate_covariance(epoch)) for epoch in epochs
        ]
        return self.regularize_covariance(np.mean(covariances, axis=0))

    @staticmethod
    def estimate_covariance(epoch: np.ndarray) -> np.ndarray:
        """Covariance between the channels of one epoch."""
        epoch = np.asarray(epoch, dtype=float)
        if epoch.ndim != 2:
            raise ValueError("Input epoch must be a 2D array.")
        n_samples = epoch.shape[1]
        if n_samples < 2:
            raise ValueError("Each epoch must have at least two samples to compute covariance.")
        centered = epoch - epoch.mean(axis=1, keepdims=True)
        return (centered @ centered.T) / (n_samples - 1)

    @staticmethod
    def normalize_covariance_trace(cov: np.ndarray) -> np.ndarray:
        """Divide by the total variance, so that loud epochs do not dominate the average."""
        cov = np.asarray(cov, dtype=float)
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
            raise ValueError("Input covariance must be a square matrix.")
        trace = np.trace(cov)
        if not np.isfinite(trace) or trace <= 0:
            raise ValueError("Epoch covariance trace must be finite and positive.")
        return cov / trace

    def regularize_covariance(self, cov: np.ndarray) -> np.ndarray:
        """Add a small value to the diagonal, which keeps the eigenvalue problem stable."""
        self._validate_regularization()
        n_channels = cov.shape[0]
        mean_variance = np.trace(cov) / n_channels
        return cov + self.reg * mean_variance * np.eye(n_channels)

    def _validate_parameters(self):
        if not is_integer(self.n_components):
            raise ValueError("Number of components must be an integer.")
        if self.n_components <= 0:
            raise ValueError("Number of components must be a positive integer.")
        if self.n_components % 2 != 0:
            raise ValueError("Number of components must be an even integer.")
        if not is_number(self.eps):
            raise ValueError("Epsilon must be a number.")
        if not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("Epsilon must be finite and positive.")
        self._validate_regularization()

    def _validate_regularization(self):
        if not is_number(self.reg):
            raise ValueError("Regularization parameter must be a number.")
        if not np.isfinite(self.reg) or self.reg < 0:
            raise ValueError("Regularization parameter must be finite and non-negative.")

    def _validate_training_data(self, X, y):
        if X.ndim != 3:
            raise ValueError("Input X must be a 3D array of shape (n_epochs, n_channels, n_samples).")
        if y.ndim != 1:
            raise ValueError("Input y must be a 1D array of shape (n_epochs,).")
        if X.shape[0] != y.shape[0]:
            raise ValueError("Number of epochs in X and y must match.")
        if self.n_components > X.shape[1]:
            raise ValueError("Number of components cannot exceed the number of channels.")
        if len(np.unique(y)) != 2:
            raise ValueError("CSP only supports binary classification.")


def is_integer(value) -> bool:
    """bool is a subclass of int in Python, but True is not a count."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def is_number(value) -> bool:
    return is_integer(value) or isinstance(value, (float, np.floating))
