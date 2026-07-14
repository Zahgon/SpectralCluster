
import enum
import numpy as np
import typing

MIN_SEARCH_STEP = 1e-04


class AutoTuneProxy(enum.Enum):

  PercentileOverNME = enum.auto()

  PercentileSqrtOverNME = enum.auto()


class AutoTune:

  def __init__(self,
               p_percentile_min: float = 0.60,
               p_percentile_max: float = 0.95,
               init_search_step: float = 0.01,
               search_level: int = 1,
               proxy: AutoTuneProxy = AutoTuneProxy.PercentileSqrtOverNME):
    """Initialization of the autotune arguments.

    Args:
      p_percentile_min: minimum value of p_percentile
      p_percentile_max: maximum value of p_percentile
      init_search_step: initial search step size for auto-tuning
      search_level: hierarchical search level for auto-tuning
      proxy: which proxy to minimize for auto-tuning
    """
    self.p_percentile_min = p_percentile_min
    self.p_percentile_max = p_percentile_max
    self.search_step = init_search_step
    self.search_level = search_level
    if not isinstance(proxy, AutoTuneProxy):
      raise TypeError("proxy must be an instance of AutoTuneProxy")
    self.proxy = proxy

  def get_percentile_range(self) -> typing.Sequence[float]:
    pass

  def update_percentile_range(self,
                              p_percentile_min: float,
                              p_percentile_max: float,
                              search_step: float) -> typing.Sequence[float]:
    pass

  def tune(self, p_percentile_to_ratio: typing.Callable) -> (
      typing.Tuple[np.ndarray, int, float]):
    pass
