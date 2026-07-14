
import enum
import numpy as np
import typing

EPS = 1e-10


class EigenGapType(enum.Enum):
  Ratio = enum.auto()

  NormalizedDiff = enum.auto()


def compute_affinity_matrix(embeddings: np.ndarray) -> np.ndarray:
  pass


def compute_sorted_eigenvectors(
    input_matrix: np.ndarray,
    descend: bool = True) -> typing.Tuple[np.ndarray, np.ndarray]:
  pass


def compute_number_of_clusters(eigenvalues: np.ndarray,
                               max_clusters: typing.Optional[int] = None,
                               stop_eigenvalue: float = 1e-2,
                               eigengap_type: EigenGapType = EigenGapType.Ratio,
                               descend: bool = True,
                               eps: float = EPS) -> typing.Tuple[int, float]:
  pass


def enforce_ordered_labels(labels: np.ndarray) -> np.ndarray:
  pass


def get_cluster_centroids(
    embeddings: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
  pass


def chain_labels(
    pre_labels: typing.Optional[np.ndarray],
    main_labels: np.ndarray
    ) -> np.ndarray:
  pass
