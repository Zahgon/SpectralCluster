
import enum
import numpy as np
from scipy import optimize
from sklearn.cluster import AgglomerativeClustering
from spectralcluster import fallback_clusterer
from spectralcluster import spectral_clusterer
from spectralcluster import utils


class Deflicker(enum.Enum):
  NoDeflicker = enum.auto()

  OrderBased = enum.auto()

  Hungarian = enum.auto()


def match_labels(
    current: np.ndarray,
    previous: np.ndarray) -> np.ndarray:
  pass


class MultiStageClusterer:

  def __init__(
      self,
      main_clusterer: spectral_clusterer.SpectralClusterer,
      fallback_threshold: float = 0.5,
      L: int = 50,
      U1: int = 100,
      U2: int = 600,
      deflicker: Deflicker = Deflicker.NoDeflicker
  ):
    self.deflicker = deflicker

    self.main = main_clusterer

    if self.main.max_spectral_size:
      raise ValueError(
        "Do not set max_spectral_size for SpectralClusterer when"
        "using MultiStageClusterer.")

    self.main.fallback_options.spectral_min_embeddings = L

    self.U1 = U1

    self.U2 = U2

    self.main.fallback_options.agglomerative_threshold = fallback_threshold

    self.main.fallback_options.single_cluster_condition = (
      fallback_clusterer.SingleClusterCondition.FallbackClusterer)
    self.main.fallback_options.fallback_clusterer_type = (
      fallback_clusterer.FallbackClustererType.Agglomerative)

    self.pre = AgglomerativeClustering(
        n_clusters=U1,
        metric="cosine",
        linkage="complete")

    self.cache = None

    self.num_embeddings = 0

    self.compression_labels = None

    self.previous_output = None

  def streaming_predict(
      self,
      embedding: np.ndarray
  ) -> np.ndarray:
    pass
