"""Band-power features from a Morlet continuous wavelet transform (CWT).

The transform compares the signal with a short oscillation (the wavelet) at every
moment and for every frequency. The squared result is the power of that frequency
at that moment.
"""

import numpy as np

# (name, lowest frequency, first frequency above the band) in Hz
DEFAULT_BANDS = (
    ("mu", 8.0, 13.0),
    ("low_beta", 13.0, 20.0),
    ("high_beta", 20.0, 31.0),
)
DEFAULT_W0 = 6.0        # oscillations in the wavelet: more give a sharper frequency
DEFAULT_WIDTH = 5.0     # the wavelet is cut off after this many standard deviations


def mother_morlet(eta: np.ndarray, w0: float = DEFAULT_W0) -> np.ndarray:
    """A complex wave inside a Gaussian window, corrected to have a mean of 0."""
    wave = np.exp(1j * w0 * eta) - np.exp(-0.5 * w0 ** 2)
    window = np.exp(-0.5 * eta ** 2)
    return np.pi ** -0.25 * wave * window


def frequency_to_scale(
        frequency: float,
        sampling_frequency: float,
        w0: float = DEFAULT_W0,
) -> float:
    """Return how far the mother wavelet is stretched, in samples, to match the frequency."""
    if frequency <= 0:
        raise ValueError("Frequency must be positive.")
    if sampling_frequency <= 0:
        raise ValueError("Sampling frequency must be positive.")
    return (w0 * sampling_frequency) / (2 * np.pi * frequency)


def morlet_wavelet_for_frequency(
        frequency: float,
        sampling_frequency: float,
        w0: float = DEFAULT_W0,
        width: float = DEFAULT_WIDTH,
) -> np.ndarray:
    """Return the sampled wavelet with an energy of 1."""
    scale = frequency_to_scale(frequency, sampling_frequency, w0)
    half_width = int(np.ceil(width * scale))
    samples = np.arange(-half_width, half_width + 1)
    wavelet = mother_morlet(samples / scale, w0) / np.sqrt(scale)
    return wavelet / np.sqrt(np.sum(np.abs(wavelet) ** 2))


def cwt_single_frequency(
        signal: np.ndarray,
        frequency: float,
        sampling_frequency: float,
        w0: float = DEFAULT_W0,
        width: float = DEFAULT_WIDTH,
) -> np.ndarray:
    """Return one complex coefficient per sample of the signal."""
    signal = np.asarray(signal)
    if signal.ndim != 1:
        raise ValueError("Input signal must be a 1D array.")
    wavelet = morlet_wavelet_for_frequency(frequency, sampling_frequency, w0, width)
    return np.convolve(signal, np.conj(wavelet[::-1]), mode="same")


def cwt_frequencies(
        signal: np.ndarray,
        freqs: np.ndarray,
        sfreq: float,
        w0: float = DEFAULT_W0,
        width: float = DEFAULT_WIDTH,
) -> np.ndarray:
    """Return the coefficients as an array of frequencies x samples."""
    return np.array([cwt_single_frequency(signal, freq, sfreq, w0, width) for freq in freqs])


def wavelet_power(coeffs: np.ndarray) -> np.ndarray:
    return np.abs(coeffs) ** 2


def band_power_features(
        power: np.ndarray,
        freqs: np.ndarray,
        bands=DEFAULT_BANDS,
        eps: float = 1e-10,
) -> np.ndarray:
    """Return the logarithm of the mean power in each band."""
    features = []
    for _, low, high in bands:
        in_band = (freqs >= low) & (freqs < high)
        if not np.any(in_band):
            raise ValueError(f"No frequencies found in the band {low}-{high} Hz.")
        features.append(np.log(np.mean(power[in_band]) + eps))
    return np.array(features)


def wavelet_features_epoch(
        epoch: np.ndarray,
        freqs: np.ndarray,
        sfreq: float,
        w0: float = DEFAULT_W0,
        width: float = DEFAULT_WIDTH,
        bands=DEFAULT_BANDS,
        eps: float = 1e-10,
) -> np.ndarray:
    """Return the band powers of all channels, one channel after the other."""
    epoch = np.asarray(epoch, dtype=float)
    if epoch.ndim != 2:
        raise ValueError("Input epoch must be a 2D array (channels x time).")
    return np.concatenate([
        band_power_features(
            wavelet_power(cwt_frequencies(channel, freqs, sfreq, w0, width)), freqs, bands, eps
        )
        for channel in epoch
    ])


def wavelet_features_epochs(epochs: np.ndarray, freqs: np.ndarray, sfreq: float, **options) -> np.ndarray:
    """Return one row of features per epoch. The options are those of wavelet_features_epoch."""
    epochs = np.asarray(epochs, dtype=float)
    if epochs.ndim != 3:
        raise ValueError("Input epochs must be a 3D array (epochs x channels x time).")
    return np.array([wavelet_features_epoch(epoch, freqs, sfreq, **options) for epoch in epochs])
