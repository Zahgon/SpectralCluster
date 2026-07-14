import numpy as np
import typing


class NaiveCentroid:

  def __init__(self, embedding: np.ndarray):
    """Create a new centroid."""
    self.embedding = embedding
    self.count = 1

  def merge(self, embedding: np.ndarray):
    pass

  def cosine(self, embedding: np.ndarray) -> float:
    pass


class NaiveClusterer:

  def __init__(self,
               threshold: float,
               adaptation_threshold: typing.Optional[float] = None):
    """Initialized the clusterer.

    Note that since this is online clustering, fit_predict and predict
    are the same.

    Args:
      threshold: if cosine similarity is larger than this threshold, the
        embedding will be considered to belong to the cluster
      adaptation_threshold: if cosine similarity is larger than
        adaptation_threshold, the embedding will be merged to the cluster.
        If None, we use threshold as adaptation_threshold

    Raises:
      ValueError: if adaptation_threshold is smaller than threshold
    """
    self.threshold = threshold
    if adaptation_threshold is None:
      self.adaptation_threshold = threshold
    elif adaptation_threshold < threshold:
      raise ValueError("adaptation_threshold cannot be smaller than threshold")
    else:
      self.adaptation_threshold = adaptation_threshold
    self.centroids = []

  def reset(self):
    pass

  def predict_next(self, embedding: np.ndarray) -> int:
    pass

  def predict(self, embeddings: np.ndarray) -> np.ndarray:
    pass

  def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
    pass
