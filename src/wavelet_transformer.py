"""The wavelet features as a step of a scikit-learn pipeline."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from src.wavelet_features import (
    DEFAULT_BANDS,
    DEFAULT_W0,
    DEFAULT_WIDTH,
    wavelet_features_epochs,
)

DEFAULT_FREQUENCIES = np.arange(8.0, 31.0)      # 8 to 30 Hz


class MorletWaveletTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, sfreq=160.0, freqs=None, bands=None,
                 w0=DEFAULT_W0, width=DEFAULT_WIDTH, eps=1e-10):
        self.sfreq = sfreq
        self.freqs = freqs
        self.bands = bands
        self.w0 = w0
        self.width = width
        self.eps = eps

    def fit(self, X, y=None):
        """Only checks the input: the wavelets do not depend on the data."""
        self._validate_epochs(X)
        freqs = DEFAULT_FREQUENCIES if self.freqs is None else np.asarray(self.freqs, dtype=float)
        if np.any(freqs <= 0):
            raise ValueError("Frequencies must be positive.")
        if freqs.ndim != 1:
            raise ValueError("Frequencies must be a 1D array.")
        self.freqs_ = freqs
        return self

    def transform(self, X):
        if not hasattr(self, "freqs_"):
            raise RuntimeError(
                "The transformer has not been fitted yet. Call 'fit' before 'transform'."
            )
        self._validate_epochs(X)
        return wavelet_features_epochs(
            X,
            self.freqs_,
            self.sfreq,
            w0=self.w0,
            width=self.width,
            bands=DEFAULT_BANDS if self.bands is None else self.bands,
            eps=self.eps,
        )

    @staticmethod
    def _validate_epochs(X):
        if np.ndim(X) != 3:
            raise ValueError("Input data must be a 3D array (epochs x channels x time).")
