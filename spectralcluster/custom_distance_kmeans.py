
from dataclasses import dataclass
import numpy as np
from scipy.spatial import distance
from sklearn.cluster import KMeans
import typing


def run_kmeans(spectral_embeddings: np.ndarray,
               n_clusters: int,
               custom_dist: typing.Union[str, typing.Callable],
               max_iter: int) -> np.ndarray:
  pass


@dataclass
class CustomKMeans:

  n_clusters: typing.Optional[int] = None

  centroids: typing.Optional[np.ndarray] = None

  max_iter: int = 10

  tol: float = 0.001

  custom_dist: typing.Union[str, typing.Callable] = "cosine"

  def _init_centroids(self, embeddings: np.ndarray):
    pass

  def predict(self, embeddings: np.ndarray) -> np.ndarray:
    pass
