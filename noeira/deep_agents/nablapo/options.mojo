"""`NablaPOConfig`: the run-time options, and the schedules they define."""

from std.math import cos, pi


struct NablaPOConfig(Copyable, Movable):
    """The defaults are the published ones for HalfCheetah, with 512 worlds and
    a window of 8 control steps."""

    var total_steps: Int
    """Env steps, over all the worlds. It sets the length of the schedules."""
    var seed: Int
    var gamma: Float64
    var lam: Float64
    """TD(lambda), for the critic's targets."""
    var noise: Float64
    """Standard deviation of what is added to the policy's action."""
    var bound: Float64
    """Actions are clamped to [-bound, bound]; the gradient ignores the clamp."""
    var clip: Float64
    """An action's gradient is cut at `clip` times the median size."""
    var step: Float64
    """The root-mean-square distance from an action to its target."""
    var step_floor: Float64
    """The part of `step` left at the end; `lr_floor`, of both rates."""
    var lr_actor: Float64
    var lr_critic: Float64
    var lr_floor: Float64
    var beta2: Float64
    var ema: Float64
    """Of the policy that is evaluated and saved, once warm."""
    var regressions: Int
    """Adam steps of the policy towards its targets, in an update."""
    var epochs: Int
    """The critic's, in an update."""
    var max_grad_norm: Float64
    """The critic's."""
    var obs_clip: Float64

    def __init__(
        out self,
        total_steps: Int,
        seed: Int = 1,
        gamma: Float64 = 0.99,
        lam: Float64 = 0.95,
        noise: Float64 = 0.2,
        bound: Float64 = 1.0 - 1e-4,
        clip: Float64 = 3.0,
        step: Float64 = 0.1,
        step_floor: Float64 = 0.3,
        lr_actor: Float64 = 6e-4,
        lr_critic: Float64 = 2e-4,
        lr_floor: Float64 = 0.1,
        beta2: Float64 = 0.95,
        ema: Float64 = 0.999,
        regressions: Int = 8,
        epochs: Int = 5,
        max_grad_norm: Float64 = 1.0,
        obs_clip: Float64 = 10.0,
    ):
        self.total_steps = total_steps
        self.seed = seed
        self.gamma = gamma
        self.lam = lam
        self.noise = noise
        self.bound = bound
        self.clip = clip
        self.step = step
        self.step_floor = step_floor
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.lr_floor = lr_floor
        self.beta2 = beta2
        self.ema = ema
        self.regressions = regressions
        self.epochs = epochs
        self.max_grad_norm = max_grad_norm
        self.obs_clip = obs_clip

    def take(mut self, arg: String) raises:
        """`name=value`, from a command line."""
        var cut = arg.split("=")
        if len(cut) != 2:
            raise Error("not name=value: " + arg)
        var k = String(cut[0])
        var x = Float64(String(cut[1]))
        if k == "gamma": self.gamma = x
        elif k == "lam": self.lam = x
        elif k == "noise": self.noise = x
        elif k == "clip": self.clip = x
        elif k == "step": self.step = x
        elif k == "step_floor": self.step_floor = x
        elif k == "lr_actor": self.lr_actor = x
        elif k == "lr_critic": self.lr_critic = x
        elif k == "lr_floor": self.lr_floor = x
        elif k == "beta2": self.beta2 = x
        elif k == "ema": self.ema = x
        elif k == "regressions": self.regressions = Int(x)
        elif k == "epochs": self.epochs = Int(x)
        elif k == "max_grad_norm": self.max_grad_norm = x
        else: raise Error("no setting named " + k)

    @staticmethod
    def cosine(floor: Float64, updates: Int, total: Int) -> Float64:
        """What is left of a rate after `updates` of `total`: 1 down to `floor`."""
        var f = min(1.0, Float64(updates) / Float64(max(total, 1)))
        return floor + (1 - floor) * 0.5 * (1 + cos(pi * f))

    def follow(self, updates: Int) -> Float64:
        """How far the averaged policy goes to the trained one in an update."""
        var n = Float64(updates)
        return 1 - min(self.ema, (1 + n) / (10 + n))
