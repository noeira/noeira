"""NablaPOMetrics: what `flush_metrics` drains, a field name a metric name.

  reward_mean         mean reward a control step, over the updates since the flush
  critic_loss         mean squared error on the TD(lambda) targets, first epoch
  explained_variance  1 - that error over the targets' variance, last update
  grad_size_median    median size of an action's gradient, last update
  grad_cut_frac       part of them cut at `clip` medians, last update
  action_step         the targets' root-mean-square step, as scheduled
  lr                  the policy's
  physics_residual    the worst force left over in a backward pass
  bad_worlds          windows without a whole gradient, since the flush
  dead_worlds         worlds that died, since the flush
  episode_return      mean return of the episodes that ended since the flush,
                      with the noise; `episodes` counts them
"""

from noeira.nn.constants import DT
from noeira.nn.core.metric import LogScalar


@fieldwise_init
struct NablaPOMetrics(Copyable, Deinitable, Movable):
    var reward_mean: LogScalar[DT]
    var critic_loss: LogScalar[DT]
    var explained_variance: LogScalar[DT]
    var grad_size_median: LogScalar[DT]
    var grad_cut_frac: LogScalar[DT]
    var action_step: LogScalar[DT]
    var lr: LogScalar[DT]
    var physics_residual: LogScalar[DT]
    var bad_worlds: LogScalar[DT]
    var dead_worlds: LogScalar[DT]
    var episode_return: LogScalar[DT]
    var episodes: LogScalar[DT]
