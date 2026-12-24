"""The optional pipelines, based on wavelet features."""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.wavelet_transformer import MorletWaveletTransformer


def create_wavelet_pipeline(sfreq: float = 160.0) -> Pipeline:
    """Wavelet band powers, scaled to the same range, then LDA.

    There are more features than epochs, so LDA needs shrinkage.
    """
    return Pipeline([
        ("wavelet", MorletWaveletTransformer(sfreq=sfreq)),
        ("scaler", StandardScaler()),
        ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


def create_wavelet_select_pipeline(k: int = 20, sfreq: float = 160.0) -> Pipeline:
    """The same, but LDA only receives the k features that separate the classes best.

    An experiment from the notebooks; the command line does not offer it.
    """
    pipeline = create_wavelet_pipeline(sfreq)
    pipeline.steps.insert(2, ("feature_selection", SelectKBest(score_func=f_classif, k=k)))
    return pipeline
