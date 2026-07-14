
import enum
import numpy as np

EPS = 1e-10


class LaplacianType(enum.Enum):
  Affinity = enum.auto()

  Unnormalized = enum.auto()

  RandomWalk = enum.auto()

  GraphCut = enum.auto()


def compute_laplacian(affinity: np.ndarray,
                      laplacian_type: LaplacianType = LaplacianType.GraphCut,
                      eps: float = EPS) -> np.ndarray:
  pass
