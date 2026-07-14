
import abc
from dataclasses import dataclass
import enum
import numpy as np
from scipy.ndimage import gaussian_filter
import typing


class RefinementName(enum.Enum):
  CropDiagonal = enum.auto()
  GaussianBlur = enum.auto()
  RowWiseThreshold = enum.auto()
  Symmetrize = enum.auto()
  Diffuse = enum.auto()
  RowWiseNormalize = enum.auto()


class ThresholdType(enum.Enum):
  RowMax = enum.auto()

  Percentile = enum.auto()


class SymmetrizeType(enum.Enum):
  Max = enum.auto()

  Average = enum.auto()


class AffinityRefinementOperation(metaclass=abc.ABCMeta):

  def check_input(self, affinity: np.ndarray):
    pass

  @abc.abstractmethod
  def refine(self, affinity: np.ndarray) -> np.ndarray:
    """An abstract method to perform the refinement operation.

    Args:
        affinity: the affinity matrix, of size (n_samples, n_samples)

    Returns:
        a matrix of the same size as affinity
    """
    pass


@dataclass
class RefinementOptions:

  gaussian_blur_sigma: int = 1

  p_percentile: float = 0.95

  thresholding_soft_multiplier: float = 0.01

  thresholding_type: ThresholdType = ThresholdType.RowMax

  thresholding_with_binarization: bool = False

  thresholding_preserve_diagonal: bool = False

  symmetrize_type: SymmetrizeType = SymmetrizeType.Max

  refinement_sequence: typing.Optional[typing.Sequence[RefinementName]] = None

  def get_refinement_operator(self, name: RefinementName) -> (
      AffinityRefinementOperation):
    pass


class CropDiagonal(AffinityRefinementOperation):

  def refine(self, affinity: np.ndarray) -> np.ndarray:
    pass


class GaussianBlur(AffinityRefinementOperation):

  def __init__(self, sigma: int = 1):
    self.sigma = sigma

  def refine(self, affinity: np.ndarray) -> np.ndarray:
    pass


class RowWiseThreshold(AffinityRefinementOperation):

  def __init__(self,
               p_percentile: float = 0.95,
               thresholding_soft_multiplier: float = 0.01,
               thresholding_type: ThresholdType = ThresholdType.RowMax,
               thresholding_with_binarization: bool = False,
               thresholding_preserve_diagonal: bool = False):
    self.p_percentile = p_percentile
    self.multiplier = thresholding_soft_multiplier
    if not isinstance(thresholding_type, ThresholdType):
      raise TypeError("thresholding_type must be a ThresholdType")
    self.thresholding_type = thresholding_type
    self.thresholding_with_binarization = thresholding_with_binarization
    self.thresholding_preserve_diagonal = thresholding_preserve_diagonal

  def refine(self, affinity: np.ndarray) -> np.ndarray:
    pass


class Symmetrize(AffinityRefinementOperation):

  def __init__(self, symmetrize_type: SymmetrizeType = SymmetrizeType.Max):
    self.symmetrize_type = symmetrize_type

  def refine(self, affinity: np.ndarray) -> np.ndarray:
    pass


class Diffuse(AffinityRefinementOperation):

  def refine(self, affinity: np.ndarray) -> np.ndarray:
    pass


class RowWiseNormalize(AffinityRefinementOperation):

  def refine(self, affinity: np.ndarray) -> np.ndarray:
    pass
