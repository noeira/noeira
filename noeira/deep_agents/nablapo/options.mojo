"""`NablaPOConfig`: the run-time options, and the schedules they define."""

from std.math import cos, pi


struct NablaPOConfig(Copyable, Movable):
    """The defaults are the published ones for HalfCheetah, with 512 worlds and
    a window of 8 control steps; `for_humanoid` has those of the G1's tasks."""

    var total_steps: Int
    """Env steps, over all the worlds. It sets the length of the schedules."""
    var seed: Int
    var gamma: Float64
    var lam: Float64
    """TD(lambda), for the critic's targets."""
    var noise: Float64
    """Standard deviation of what is added to the policy's action."""
    var bound: Float64
    """Actions are clamped to [-bound, bound]; the gradient ignores the clamp. 0:
    no bound, for an env that limits what the action sets."""
    var clip: Float64
    """An action's gradient is cut at `clip` times the median size."""
    var clip_back: Float64
    """And what flows back through the policy's answer at each step, at this many
    times that step's. 0: not cut."""
    var step: Float64
    """The root-mean-square distance from an action to its target, in the env's
    own unit (`action_scale`)."""
    var step_floor: Float64
    """The part of `step` left at the end; `lr_floor`, of both rates."""
    var lr_actor: Float64
    var lr_critic: Float64
    var lr_floor: Float64
    var critic_floor: Float64
    """The critic's rate at the end. Negative: `lr_floor`."""
    var warmup: Int
    """Updates in which both rates rise from 0."""
    var hold: Int
    """Updates before the rates and the step begin to go down."""
    var decay_end: Int
    """The update at which they have reached their floors. 0: the run's last."""
    var boost: Float64
    """The policy's rate is this many times larger for `boost_hold` updates,
    and back to 1 time over the `boost_decay` after them. Not the critic's, nor
    the step."""
    var boost_hold: Int
    var boost_decay: Int
    var drop_at: Int
    """From this update on the policy's rate is `drop_to` of `lr_actor` at
    most. 0: never."""
    var drop_to: Float64
    var muon: Float64
    """The root-mean-square of a Muon step of rate 1, for the policy's matrices
    that the agent was given as hidden (`NablaPOTrainer.muon`); Adam for the
    rest of it. 0: Adam for all."""
    var muon_debias: Bool
    """Muon's two terms each corrected for its bias, as optax has them
    (`Muon.debias`); else torch's."""
    var nesterov: Bool
    """Nesterov's momentum in the policy's Adam (optax's `nesterov=True`)."""
    var critic_last: Float64
    """The step of the critic's last matrix is this many times Adam's (muP's
    multiplier of an output matrix, base / fan_in)."""
    var most_return: Float64
    """The most that an episode can be worth: what an env that WEIGHS its
    restarts is told the returns as parts of. 0: it is told nothing, and its
    episodes begin where they did."""
    var beta2: Float64
    var beta2_critic: Float64
    var ema: Float64
    """Of the policy that is evaluated and saved, once warm."""
    var regressions: Int
    """Adam steps of the policy towards its targets, in an update."""
    var max_grad_actor: Float64
    """The policy's gradient is cut at this norm, 0: not; then each number of it
    at `max_grad_entry`."""
    var max_grad_entry: Float64
    var mirror: Float64
    """Weight of the distance between the policy's answer and the mirror image of
    its answer to the mirrored observation, for an env that MIRRORS."""
    var epochs: Int
    """The critic's, in an update."""
    var max_grad_norm: Float64
    """The critic's."""
    var most_value: Float64
    """No state is worth more, nor less than minus this. 0: not known."""
    var obs_clip: Float64
    var obs_eps: Float64
    var norm_policy: Bool
    """The policy sees normalised observations. Off only for an env whose critic
    has its own: they share the statistics otherwise."""
    var norm_rate: Float64
    """For a critic with its own observation, how far its statistics go to an
    update's. 0: they are those of all that it has seen."""

    def __init__(
        out self,
        total_steps: Int,
        seed: Int = 1,
        gamma: Float64 = 0.99,
        lam: Float64 = 0.95,
        noise: Float64 = 0.2,
        bound: Float64 = 1.0 - 1e-4,
        clip: Float64 = 3.0,
        clip_back: Float64 = 0.0,
        step: Float64 = 0.1,
        step_floor: Float64 = 0.3,
        lr_actor: Float64 = 6e-4,
        lr_critic: Float64 = 2e-4,
        lr_floor: Float64 = 0.1,
        critic_floor: Float64 = -1.0,
        warmup: Int = 0,
        hold: Int = 0,
        decay_end: Int = 0,
        boost: Float64 = 1.0,
        boost_hold: Int = 0,
        boost_decay: Int = 0,
        drop_at: Int = 0,
        drop_to: Float64 = 1.0,
        muon: Float64 = 0.0,
        muon_debias: Bool = False,
        nesterov: Bool = False,
        critic_last: Float64 = 1.0,
        most_return: Float64 = 0.0,
        beta2: Float64 = 0.95,
        beta2_critic: Float64 = 0.95,
        ema: Float64 = 0.999,
        regressions: Int = 8,
        max_grad_actor: Float64 = 0.0,
        max_grad_entry: Float64 = 0.0,
        mirror: Float64 = 0.1,
        epochs: Int = 5,
        max_grad_norm: Float64 = 1.0,
        most_value: Float64 = 0.0,
        obs_clip: Float64 = 10.0,
        obs_eps: Float64 = 1e-8,
        norm_policy: Bool = True,
        norm_rate: Float64 = 0.0,
    ):
        self.total_steps = total_steps
        self.seed = seed
        self.gamma = gamma
        self.lam = lam
        self.noise = noise
        self.bound = bound
        self.clip = clip
        self.clip_back = clip_back
        self.step = step
        self.step_floor = step_floor
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.lr_floor = lr_floor
        self.critic_floor = critic_floor
        self.warmup = warmup
        self.hold = hold
        self.decay_end = decay_end
        self.boost = boost
        self.boost_hold = boost_hold
        self.boost_decay = boost_decay
        self.drop_at = drop_at
        self.drop_to = drop_to
        self.muon = muon
        self.muon_debias = muon_debias
        self.nesterov = nesterov
        self.critic_last = critic_last
        self.most_return = most_return
        self.beta2 = beta2
        self.beta2_critic = beta2_critic
        self.ema = ema
        self.regressions = regressions
        self.max_grad_actor = max_grad_actor
        self.max_grad_entry = max_grad_entry
        self.mirror = mirror
        self.epochs = epochs
        self.max_grad_norm = max_grad_norm
        self.most_value = most_value
        self.obs_clip = obs_clip
        self.obs_eps = obs_eps
        self.norm_policy = norm_policy
        self.norm_rate = norm_rate

    @staticmethod
    def for_humanoid(total_steps: Int, most_reward: Float64, seed: Int = 1) -> Self:
        """The published ones for the G1 (`configs/demos/joystick_early.toml`):
        1,536 worlds, a window of 64 steps, episodes of 1,000, starts from a
        replay. `most_reward`: the largest reward of a step."""
        return Self(
            total_steps,
            seed,
            noise=0.05,
            bound=0,
            clip_back=3.0,
            step=0.03,
            step_floor=1,
            lr_floor=1,
            warmup=100,
            beta2_critic=0.999,
            max_grad_actor=1.0,
            max_grad_entry=0.1,
            most_value=most_reward * (1 - 0.99**1000) / (1 - 0.99),
            obs_eps=1e-5,
            norm_policy=False,
            norm_rate=0.01,
        )

    @staticmethod
    def for_tracking(total_steps: Int, most_reward: Float64, seed: Int = 1) -> Self:
        """The published ones for the G1 following a clip, with an object or
        without (`configs/demos/hoi_box.toml`, and the techniques it names):
        `for_humanoid`, and

        - the value is not bounded, and an episode is 500 steps at most (the
          env's MAX_STEPS), which `most_return` counts;
        - Muon on the policy's hidden matrices (`muon_actor`), with optax's
          weights of its two terms, and Nesterov's momentum in the Adam of the
          rest of the policy (the original's optimizer is optax's);
        - the critic's last matrix at twice Adam's step (`mup_silu_layernorm`:
          256 / its 128 inputs; the policy's multipliers are all 1);
        - the policy's rate three times larger for 500 updates (`lr_boost`),
          the rates and the step held for 1,000 and then down to their floors at
          update 16,000 (`lr_hold_cosine`), where the policy's drops
          (`late_lr_drop`);
        - restarts that follow the returns (`return_resets`), for an env that
          WEIGHS them.

        With `NablaPOTracker`'s networks (`mup_silu_layernorm`). Not here: the
        matrix products in bfloat16."""
        var c = Self.for_humanoid(total_steps, most_reward, seed)
        c.noise = 0.1
        c.most_value = 0
        c.most_return = most_reward * (1 - 0.99**500) / (1 - 0.99)
        c.muon = 0.1
        c.muon_debias = True
        c.nesterov = True
        c.critic_last = 2
        c.boost = 3
        c.boost_hold = 500
        c.boost_decay = 300
        c.hold = 1000
        c.decay_end = 16000
        c.lr_floor = 0.1
        c.critic_floor = 0.1
        c.step_floor = 0.3
        c.drop_at = 16000
        c.drop_to = 0.02
        return c^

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
        elif k == "clip_back": self.clip_back = x
        elif k == "mirror": self.mirror = x
        elif k == "warmup": self.warmup = Int(x)
        elif k == "step": self.step = x
        elif k == "step_floor": self.step_floor = x
        elif k == "lr_actor": self.lr_actor = x
        elif k == "lr_critic": self.lr_critic = x
        elif k == "lr_floor": self.lr_floor = x
        elif k == "critic_floor": self.critic_floor = x
        elif k == "hold": self.hold = Int(x)
        elif k == "decay_end": self.decay_end = Int(x)
        elif k == "boost": self.boost = x
        elif k == "boost_hold": self.boost_hold = Int(x)
        elif k == "boost_decay": self.boost_decay = Int(x)
        elif k == "drop_at": self.drop_at = Int(x)
        elif k == "drop_to": self.drop_to = x
        elif k == "muon": self.muon = x
        elif k == "muon_debias": self.muon_debias = x != 0
        elif k == "nesterov": self.nesterov = x != 0
        elif k == "critic_last": self.critic_last = x
        elif k == "most_return": self.most_return = x
        elif k == "most_value": self.most_value = x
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

    def left(self, floor: Float64, updates: Int, total: Int) -> Float64:
        """What is left of a rate, or of the step: all of it for `hold`
        updates, then a cosine down to `floor` at `decay_end` (the run's last
        update, `total`, if that is 0)."""
        var end = self.decay_end if self.decay_end > 0 else max(total, 1)
        if end <= self.hold:
            return 1.0 if updates < self.hold else floor
        var f = min(
            1.0, max(0.0, Float64(updates - self.hold) / Float64(end - self.hold))
        )
        return floor + (1 - floor) * 0.5 * (1 + cos(pi * f))

    def boosted(self, updates: Int) -> Float64:
        """The early factor of the policy's rate."""
        var past = Float64(updates) + 0.5 - Float64(self.boost_hold)
        var part = min(
            1.0, max(0.0, 1 - past / Float64(max(self.boost_decay, 1)))
        )
        return 1 + (self.boost - 1) * part

    def policy_rate(self, updates: Int, total: Int) -> Float64:
        """The policy's rate in an update, as a part of `lr_actor`."""
        var r = self.left(self.lr_floor, updates, total) * self.rise(updates)
        if self.drop_at > 0 and updates >= self.drop_at:
            r = min(r, self.drop_to)
        return r * self.boosted(updates)

    def critic_rate(self, updates: Int, total: Int) -> Float64:
        """The critic's, as a part of `lr_critic`."""
        var floor = self.critic_floor if self.critic_floor >= 0 else self.lr_floor
        return self.left(floor, updates, total) * self.rise(updates)

    def rise(self, updates: Int) -> Float64:
        """The part of a rate that the warmup gives to the update."""
        if updates >= self.warmup:
            return 1
        return (Float64(updates) + 0.5) / Float64(self.warmup)

    def follow(self, updates: Int) -> Float64:
        """How far the averaged policy goes to the trained one in an update."""
        var n = Float64(updates)
        return 1 - min(self.ema, (1 + n) / (10 + n))
