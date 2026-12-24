"""The pipeline required by the subject."""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline

from src.csp import CSP


def create_pipeline() -> Pipeline:
    """CSP reduces an epoch to four features, LDA draws the line between the classes."""
    return Pipeline([
        ("csp", CSP(n_components=4)),
        ("lda", LinearDiscriminantAnalysis()),
    ])
