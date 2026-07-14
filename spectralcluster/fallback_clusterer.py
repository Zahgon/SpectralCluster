
from dataclasses import dataclass
import enum
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from spectralcluster import naive_clusterer
import typing


class SingleClusterCondition(enum.Enum):

  AffinityGmmBic = enum.auto()

  AllAffinity = enum.auto()

  NeighborAffinity = enum.auto()

  AffinityStd = enum.auto()

  FallbackClusterer = enum.auto()


class FallbackClustererType(enum.Enum):

  Agglomerative = enum.auto()

  Naive = enum.auto()


@dataclass
class FallbackOptions:

  spectral_min_embeddings: int = 1

  single_cluster_condition: SingleClusterCondition = (
      SingleClusterCondition.AffinityGmmBic)

  single_cluster_affinity_threshold: float = 0.75

  single_cluster_affinity_diagonal_offset: int = 1

  fallback_clusterer_type: FallbackClustererType = (
      FallbackClustererType.Naive)

  agglomerative_threshold: float = 0.5

  naive_threshold: float = 0.5

  naive_adaptation_threshold: typing.Optional[float] = None


class FallbackClusterer:

  def __init__(self, options: FallbackOptions):
    """Initilization of the fallback clusterer.

    Args:
      options: an object of FallbackOptions
    """
    self.options = options
    if options.fallback_clusterer_type == FallbackClustererType.Agglomerative:
      self.clusterer = AgglomerativeClustering(
          n_clusters=None,
          metric="cosine",
          linkage="average",
          distance_threshold=options.agglomerative_threshold)
    elif options.fallback_clusterer_type == FallbackClustererType.Naive:
      self.clusterer = naive_clusterer.NaiveClusterer(
          threshold=options.naive_threshold,
          adaptation_threshold=options.naive_adaptation_threshold)
    else:
      ValueError("Unsupported fallback_clusterer_type")

  def predict(self, embeddings: np.ndarray) -> np.ndarray:
    pass


def check_single_cluster(fallback_options: FallbackOptions,
                         embeddings: typing.Optional[np.ndarray],
                         affinity: np.ndarray) -> bool:
  pass
