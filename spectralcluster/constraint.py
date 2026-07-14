import abc
from dataclasses import dataclass
import enum
import numpy as np
import typing

EPS = 1e-10


class ConstraintName(enum.Enum):
  AffinityIntegration = enum.auto()

  ConstraintPropagation = enum.auto()


class IntegrationType(enum.Enum):
  Max = enum.auto()
  Average = enum.auto()


@dataclass
class ConstraintOptions:

  constraint_name: ConstraintName

  apply_before_refinement: bool

  integration_type: typing.Optional[IntegrationType] = None

  constraint_propagation_alpha: float = 0.6

  def __post_init__(self):
    if self.constraint_name == ConstraintName.AffinityIntegration:
      self.constraint_operator = AffinityIntegration(self.integration_type)
    elif self.constraint_name == ConstraintName.ConstraintPropagation:
      self.constraint_operator = ConstraintPropagation(
          self.constraint_propagation_alpha)


class ConstraintOperation(metaclass=abc.ABCMeta):

  def check_input(self, affinity: np.ndarray, constraint_matrix: np.ndarray):
    pass

  @abc.abstractmethod
  def adjust_affinity(self,
                      affinity: np.ndarray,
                      constraint_matrix: np.ndarray):
    """An abstract method to perform the constraint operation.

    Args:
      affinity: the affinity matrix, of size (n_samples, n_samples)
      constraint_matrix: numpy array of shape (n_samples, n_samples). The
        constraint matrix with prior information

    Returns:
      a matrix of the same size as affinity
    """
    pass


class AffinityIntegration(ConstraintOperation):

  def __init__(self, integration_type: IntegrationType = IntegrationType.Max):
    self.integration_type = integration_type

  def adjust_affinity(self,
                      affinity: np.ndarray,
                      constraint_matrix: np.ndarray) -> np.ndarray:
    pass


class ConstraintPropagation(ConstraintOperation):

  def __init__(self, alpha: float = 0.6):
    self.alpha = alpha

  def adjust_affinity(self,
                      affinity: np.ndarray,
                      constraint_matrix: np.ndarray) -> np.ndarray:
    pass


class ConstraintMatrix:

  def __init__(self,
               speaker_turn_scores: typing.Sequence[float],
               threshold: float = 1):
    """Initialization of the constraint matrix arguments.

    Args:
      speaker_turn_scores: A list of speaker turn confidence scores. All score
        values are larger or equal to 0. If score is 0, there is no speaker
        turn. speaker_turn_scores[i+1] means the speaker turn confidence score
        between turn i+1 and turn i. The first score speaker_turn_scores[0] is
        not used.
      threshold: A threshold value for the speaker turn confidence score.
    """
    if any(score < 0 for score in speaker_turn_scores):
      raise ValueError("Speaker turn score must be larger or equal to 0.")
    self.speaker_turn_scores = speaker_turn_scores
    self.threshold = threshold

  def compute_diagonals(self) -> np.ndarray:
    pass
