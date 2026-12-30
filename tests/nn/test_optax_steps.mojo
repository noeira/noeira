"""`Adam.nesterov` and `Muon.debias` against optax's own steps.

    pixi run mojo run -I . tests/nn/test_optax_steps.mojo                # Muon, host
    pixi run -e apple mojo build -I . -D OPTAX_GPU=1 \\
        tests/nn/test_optax_steps.mojo -o /tmp/t && /tmp/t               # both, device

The tables are what `tools/nablapo/dump_optimizer_reference.py` prints: one
[6, 4] matrix, four gradients, and where optax leaves the matrix after each
step, in float64. A step is held to 1e-4 of the largest move it makes.

  Muon   `debias`, half of torch's size (`rms` 0.1): optax's
         `contrib.muon(lr, beta=0.95, consistent_rms=0.1)`. The first step has
         one term, so torch's weights give it too; from the second on they do
         not, by more than a hundredth of the move. On the device the steps are
         prepared, with the rate given before each: on NVIDIA the power of the
         momentum is on the device, as under a captured graph.
  Adam   (device only: the arena and its rate on the device) `nesterov` is
         optax's `adam(nesterov=True)`, and without it optax's `adam`; the two
         tables differ, by a tenth of a move at the second step. A step on the
         host, or without `push_lr_device`, raises.
  Both   (device only) once more as a CUDA graph: the first step is captured
         and the three others are its replays, which no host counter sees. On
         NVIDIA only; elsewhere they are ordinary steps.
"""

from std.math import abs
from std.sys.defines import get_defined_int

from max.gpu.host import DeviceContext, default_accelerator

from noeira.cuda import CUDAGraph, maybe_capture_replay
from noeira.nn.combinators.sequential import Sequential
from noeira.nn.constants import DT
from noeira.nn.core.initializer import Kaiming
from noeira.nn.core.module import Module
from noeira.nn.core.param import ParamVisitor
from noeira.nn.core.tensor import Tensor
from noeira.nn.optimizer.adam import Adam
from noeira.nn.optimizer.muon import Muon
from noeira.nn.primitives.linear import Linear

comptime LR = 0.01
comptime GPU = get_defined_int["OPTAX_GPU", 0]() != 0
comptime TARGET: StaticString = "gpu" if GPU else "cpu"
comptime Model = Sequential[Linear[6, 4], Linear[4, 2]]
comptime NAME = "0.weight"


struct Put(ParamVisitor):
    """Writes `vals` into the first matrix (its value, or its gradient); every
    other gradient is zero."""

    var vals: List[Float64]
    var into_grad: Bool
    var hit: Int

    def __init__(out self, vals: List[Float64], into_grad: Bool):
        self.vals = vals.copy()
        self.into_grad = into_grad
        self.hit = 0

    def visit[target: StaticString, N: Int](
        mut self, name: String, mut param: Tensor, mut grad: Tensor,
        mut m: Tensor, mut v: Tensor, apply_decay: Bool,
        ctx: Optional[DeviceContext[]],
    ) raises:
        grad.ensure(N)
        var mine = name == String(NAME)
        if mine:
            self.hit += 1
        if self.into_grad:
            for i in range(N):
                grad.data[i] = Scalar[DT](self.vals[i]) if mine else 0
            comptime if target == "gpu":
                grad.upload_resident(ctx.value())
        elif mine:
            for i in range(N):
                param.data[i] = Scalar[DT](self.vals[i])
            param.version += 1
            comptime if target == "gpu":
                param.upload_resident(ctx.value())


struct Get(ParamVisitor):
    var out: List[Float64]

    def __init__(out self):
        self.out = List[Float64]()

    def visit[target: StaticString, N: Int](
        mut self, name: String, mut param: Tensor, mut grad: Tensor,
        mut m: Tensor, mut v: Tensor, apply_decay: Bool,
        ctx: Optional[DeviceContext[]],
    ) raises:
        if name != String(NAME):
            return
        comptime if target == "gpu":
            param.download(ctx.value())
        for i in range(N):
            self.out.append(Float64(param.data[i]))


def put[M: Module](
    mut model: M, vals: List[Float64], into_grad: Bool,
    ctx: Optional[DeviceContext[]],
) raises:
    var p = Put(vals, into_grad)
    model.for_each_param[TARGET](p, ctx)
    if p.hit != 1:
        raise Error("the first matrix was not found")


def get[M: Module](
    mut model: M, ctx: Optional[DeviceContext[]]
) raises -> List[Float64]:
    var g = Get()
    model.for_each_param[TARGET](g, ctx)
    return g.out.copy()


def off(a: List[Float64], b: List[Float64]) -> Float64:
    var m = 0.0
    for i in range(len(b)):
        m = max(m, abs(a[i] - b[i]))
    return m


def muon_steps(
    w0: List[Float64], grads: List[List[Float64]], debias: Bool,
    ctx: Optional[DeviceContext[]], captured: Bool = False,
) raises -> List[List[Float64]]:
    """`captured`: the first step is run and then recorded as a CUDA graph, and
    the others are its replays (on Metal they are steps like the rest)."""
    var model = Model.make[TARGET, Kaiming](ctx)
    put(model, w0, False, ctx)
    # on the device, built with another rate: the one that counts is pushed
    var muon = Muon(Scalar[DT](0.37 * LR if GPU else LR), 0.95, True, 0.0)
    muon.rms = 0.1
    muon.debias = debias
    muon.add(String(NAME), 6, 4)
    comptime if GPU:
        muon.prepare[TARGET](model, ctx)
    var res = List[List[Float64]]()
    var graph: Optional[CUDAGraph] = None
    for k in range(len(grads)):
        put(model, grads[k], True, ctx)
        comptime if GPU:
            muon.push_lr_device(Scalar[DT](LR))
        if captured:
            var c = ctx.value()

            def body() raises {mut muon, mut model, imm ctx}:
                muon.step[TARGET](model, ctx)

            maybe_capture_replay(graph, c, body)
            c.synchronize()
        else:
            muon.step[TARGET](model, ctx)
        res.append(get(model, ctx))
    if captured:
        must_be_captured(graph)
    return res^


def must_be_captured(graph: Optional[CUDAGraph]) raises:
    """On NVIDIA, steps that were run because there was no graph are not what
    the leg says it holds."""
    comptime if default_accelerator().is_nvidia_gpu():
        if not graph or graph.value().is_disabled():
            raise Error("no CUDA graph: the replays were ordinary steps")


def adam_steps(
    w0: List[Float64], grads: List[List[Float64]], nesterov: Bool,
    ctx: DeviceContext[], captured: Bool = False,
) raises -> List[List[Float64]]:
    var model = Model.make["gpu", Kaiming](Optional(ctx))
    put(model, w0, False, Optional(ctx))
    var opt = Adam(Scalar[DT](0.37 * LR), 0.9, 0.95, 1e-8)
    opt.nesterov = nesterov
    opt.adopt["gpu"](model, Optional(ctx))
    var res = List[List[Float64]]()
    var graph: Optional[CUDAGraph] = None
    for k in range(len(grads)):
        put(model, grads[k], True, Optional(ctx))
        opt.push_lr_device["gpu"](Scalar[DT](LR), Optional(ctx))
        if captured:

            def body() raises {mut opt, imm ctx}:
                opt.step_captured(ctx)

            maybe_capture_replay(graph, ctx, body)
        else:
            opt.step_captured(ctx)
        ctx.synchronize()
        res.append(get(model, Optional(ctx)))
    if captured:
        must_be_captured(graph)
    return res^


def main() raises:
    var w0: List[Float64] = [
        0.000615076678741, 0.149372768754, -0.137068927681, -0.445295919379,
        -0.227335392586, -0.495823277498, 0.0300718012987, 0.670107622777,
        -0.246103259276, -0.31023744991, 0.244921025093, 0.17844350408,
        0.0527071244989, -0.465234022354, -0.0146259112316, 0.347651597229,
        -0.672107273643, -0.22880788052, -0.9506113699, -0.644768869892,
        -0.920867518896, -0.117545565537, -0.633723240722, 0.135632179411,
    ]
    var g1: List[Float64] = [
        0.156751086624, -0.18693094463, -2.51675971082, -0.538692895847,
        -0.0485009454011, 0.113308986003, -1.53013576551, -0.477753276034,
        -0.978519078057, -0.808837239426, 1.06089862339, -0.807534675332,
        -0.0325217049455, 0.884389867383, -0.583600432743, -0.111701949584,
        0.110464143249, 0.0637817742551, -1.22505582642, 0.076140230377,
        1.35882342174, -1.54714467813, 0.859382688022, 0.119354025697,
    ]
    var g2: List[Float64] = [
        -0.192441118232, 0.600124963903, 0.228677913625, -0.359786670632,
        0.0223548686314, 0.173006875101, -0.0566346376052, 0.204873080159,
        -0.0199551960448, 0.20017426825, 0.431556777497, -0.202698675302,
        0.0609415831169, -0.138992272962, 0.0381805233677, -0.356158358355,
        -0.173790478951, -0.0588587918413, 0.26962916163, 0.343566602236,
        -0.397058337745, -0.238392709796, 0.194071026772, -0.597725935252,
    ]
    var g3: List[Float64] = [
        -0.926339729905, -0.19457385134, 2.51402995457, 1.37880780114,
        -0.654426840444, -0.7371517882, -0.500390801036, 3.04705880091,
        -0.856049885146, -0.607360776729, 0.705178134571, -0.241540890173,
        -0.394568455931, -2.2281342863, -0.0230429360771, -0.887162445949,
        2.33225555238, 1.3061770054, -0.0482872260199, 1.33676204653,
        -0.679739103426, 2.10425271685, -0.0107991213433, 1.16676470836,
    ]
    var g4: List[Float64] = [
        -0.903625271726, 0.242676034215, -1.18174288216, -1.42473026146,
        -0.213133814398, -0.629949325319, 0.114836956999, 1.57132963854,
        -0.582206226988, -0.436760510511, 0.143782762245, 0.345109303989,
        -0.123484246134, -0.144151231177, 0.491724068584, 0.363935345924,
        -0.723573082452, -0.0554269230311, 0.024700794063, -0.738139235434,
        0.181887370472, -0.600569534024, 0.680446695542, 0.134922138824,
    ]
    var adam1: List[Float64] = [
        -0.0093849226833, 0.159372768219, -0.127068927721, -0.435295919564,
        -0.217335394648, -0.505823276616, 0.0400718012334, 0.680107622568,
        -0.236103259378, -0.300237450034, 0.234921025187, 0.188443503956,
        0.0627071214241, -0.475234022241, -0.00462591140299, 0.357651596334,
        -0.682107272737, -0.238807878952, -0.940611369982, -0.654768868579,
        -0.930867518822, -0.107545565602, -0.643723240605, 0.125632180249,
    ]
    var adam2: List[Float64] = [
        -0.00784853718722, 0.154311648892, -0.120993938286, -0.425543228395,
        -0.214342267967, -0.515669855169, 0.0471322859674, 0.683359686633,
        -0.229164524628, -0.295468464989, 0.225827380848, 0.196848481924,
        0.0593184405626, -0.480763988785, 0.00165311780484, 0.366664060846,
        -0.679433567184, -0.238682950746, -0.935610445965, -0.663385654376,
        -0.935257554918, -0.0996946999512, -0.651993488454, 0.13154993132,
    ]
    var adam3: List[Float64] = [
        -0.00151358417766, 0.1524257466, -0.122215199515, -0.428093334129,
        -0.207946878729, -0.511674511052, 0.054387209312, 0.677617363043,
        -0.2209462923, -0.288714096851, 0.216465027057, 0.20496106946,
        0.0650189487429, -0.476486912717, 0.00682358367863, 0.375104467783,
        -0.685464960352, -0.244896267238, -0.931445912838, -0.671097768947,
        -0.935519976963, -0.101233903445, -0.6583882338, 0.128095965822,
    ]
    var adam4: List[Float64] = [
        0.00615914433583, 0.148940347621, -0.121327795316, -0.425721787035,
        -0.201141728327, -0.505525777704, 0.0599622130217, 0.670800939108,
        -0.212387349935, -0.281307548853, 0.208113987153, 0.208949391839,
        0.0712191066298, -0.472597882375, 0.00623840228553, 0.379597927642,
        -0.68854258236, -0.249804236276, -0.928109712605, -0.674013561248,
        -0.936423319321, -0.101173817, -0.666050128327, 0.124656706428,
    ]
    var nadam1: List[Float64] = [
        -0.0141217644864, 0.164109610071, -0.122332085634, -0.430559077547,
        -0.212598553519, -0.510560118303, 0.0448086433077, 0.684844464574,
        -0.231366417321, -0.295500607987, 0.230184183126, 0.193180346003,
        0.0674439620728, -0.479970864293, 0.00011093062111, 0.362388438015,
        -0.686844114414, -0.243544720315, -0.935874527915, -0.659505710062,
        -0.935604360893, -0.102808723527, -0.648460082656, 0.12089533854,
    ]
    var nadam2: List[Float64] = [
        -0.00739619418441, 0.153883428329, -0.119180979825, -0.420250718816,
        -0.213851853618, -0.52296825101, 0.0495426783893, 0.683936727243,
        -0.226834358933, -0.294300160001, 0.221615399033, 0.200316792905,
        0.0587854069303, -0.482290281624, 0.00358076306499, 0.375103809512,
        -0.67890923623, -0.23841287535, -0.934337838114, -0.672126785352,
        -0.936263866769, -0.0967072214711, -0.655337482787, 0.131843654917,
    ]
    var nadam3: List[Float64] = [
        0.00313050394576, 0.154436180066, -0.124553866464, -0.427742734203,
        -0.203102714569, -0.514120012397, 0.0567152237129, 0.673712853818,
        -0.216784568726, -0.285719670143, 0.211594784867, 0.207887999681,
        0.0689727072812, -0.473434882556, 0.00750597127213, 0.386857965152,
        -0.689396415832, -0.24903902268, -0.93113225346, -0.683633474719,
        -0.933643317581, -0.102887322713, -0.659792447127, 0.123839208595,
    ]
    var nadam4: List[Float64] = [
        0.0128270202837, 0.14977542971, -0.122038850647, -0.422057381421,
        -0.196189188217, -0.505854964873, 0.0605011364638, 0.665968381684,
        -0.207922444425, -0.277828953601, 0.204651520091, 0.208700695345,
        0.0753491547686, -0.470148906458, 0.00330065251032, 0.388221243545,
        -0.690029328715, -0.252505379463, -0.928729574694, -0.683142683406,
        -0.935013293344, -0.10153956904, -0.669167961013, 0.120650819729,
    ]
    var muon1: List[Float64] = [
        0.000567521748727, 0.149983460707, -0.135057040724, -0.444634943585,
        -0.2273803346, -0.495856218687, 0.0311945333117, 0.671028753388,
        -0.244628504639, -0.309113593189, 0.24414884377, 0.179949464898,
        0.0521969987576, -0.466631396056, -0.0144336103772, 0.348400834174,
        -0.671972482387, -0.228543140734, -0.949542313581, -0.645396812402,
        -0.922659914091, -0.116022774396, -0.634299546823, 0.135792537776,
    ]
    var muon2: List[Float64] = [
        0.00102082897228, 0.149249484039, -0.133790840644, -0.443710773927,
        -0.227205985832, -0.495757399288, 0.032537622746, 0.671029185926,
        -0.243111070216, -0.309536418272, 0.242394003848, 0.180556739715,
        0.0516770052238, -0.467046633966, -0.0142081730725, 0.349119266226,
        -0.670913578892, -0.228109588445, -0.94897095787, -0.646091115968,
        -0.923218251992, -0.113704096005, -0.634465406894, 0.136915953234,
    ]
    var muon3: List[Float64] = [
        0.00130249580299, 0.149125762602, -0.135527160866, -0.444323562023,
        -0.226987785403, -0.495144228628, 0.0337474340495, 0.669312994254,
        -0.242496786455, -0.30909840397, 0.241223850637, 0.180977022331,
        0.0515888714097, -0.465306756388, -0.0138679694199, 0.349692544164,
        -0.672678933727, -0.228551729267, -0.949109308852, -0.647234451673,
        -0.922697856882, -0.115145848289, -0.634839841419, 0.136454190283,
    ]
    var muon4: List[Float64] = [
        0.00285102079833, 0.148759692956, -0.134345439702, -0.44336184231,
        -0.226344419112, -0.494459631759, 0.0345416746132, 0.667006117278,
        -0.241155530727, -0.30868790503, 0.240250814178, 0.180969351107,
        0.0513753754195, -0.463763474566, -0.0136405113639, 0.350151888744,
        -0.672694896918, -0.229249763242, -0.948946658678, -0.647319285622,
        -0.923001063459, -0.115092429538, -0.636119632941, 0.136003114786,
    ]

    var grads: List[List[Float64]] = [g1.copy(), g2.copy(), g3.copy(), g4.copy()]
    var adam: List[List[Float64]] = [adam1.copy(), adam2.copy(), adam3.copy(), adam4.copy()]
    var nadam: List[List[Float64]] = [nadam1.copy(), nadam2.copy(), nadam3.copy(), nadam4.copy()]
    var muon: List[List[Float64]] = [muon1.copy(), muon2.copy(), muon3.copy(), muon4.copy()]
    var fails = 0
    var ctx: Optional[DeviceContext[]] = None
    comptime if GPU:
        ctx = Optional(DeviceContext())

    print("[1] Muon, each term corrected for its bias, against optax")
    var ours = muon_steps(w0, grads, True, ctx)
    var plain = muon_steps(w0, grads, False, ctx)
    var before = w0.copy()
    var apart = 0.0
    for k in range(4):
        var move = off(muon[k], before)
        var e = off(ours[k], muon[k])
        var t = off(plain[k], muon[k])
        var ok = e <= 1e-4 * move and move > 1e-4
        if k == 0:
            ok = ok and t <= 1e-4 * move
        else:
            apart = max(apart, t / move)
        if not ok:
            fails += 1
        print(
            "  ok  " if ok else "  FAIL", "step", k + 1, "|", e / move,
            "of the largest move (", move, ") | torch's weights:", t / move,
        )
        before = muon[k].copy()
    if apart < 0.01:
        fails += 1
        print("  FAIL torch's weights are never apart from optax's:", apart)

    comptime if GPU:
        var dev = ctx.value()
        print("[2] Adam with Nesterov's momentum, against optax")
        var kinds = [True, False]
        for which in range(2):
            var got = adam_steps(w0, grads, kinds[which], dev)
            before = w0.copy()
            for k in range(4):
                var want = nadam[k].copy() if kinds[which] else adam[k].copy()
                var move = off(want, before)
                var e = off(got[k], want)
                var ok = e <= 1e-4 * move and move > 1e-4
                if not ok:
                    fails += 1
                print(
                    "  ok  " if ok else "  FAIL",
                    "nesterov" if kinds[which] else "plain   ", "step", k + 1,
                    "|", e / move, "of the largest move (", move, ")",
                )
                before = want.copy()
        var tell = off(nadam[1], adam[1]) / off(adam[1], adam[0])
        if tell < 0.1:
            fails += 1
            print("  FAIL the two tables do not differ:", tell)
        print("[3] one step captured, and its replays, against optax")
        var again = [
            muon_steps(w0, grads, True, ctx, captured=True),
            adam_steps(w0, grads, True, dev, captured=True),
        ]
        for which in range(2):
            before = w0.copy()
            for k in range(4):
                var want = muon[k].copy() if which == 0 else nadam[k].copy()
                var move = off(want, before)
                var e = off(again[which][k], want)
                var ok = e <= 1e-4 * move and move > 1e-4
                if not ok:
                    fails += 1
                print(
                    "  ok  " if ok else "  FAIL",
                    "Muon    " if which == 0 else "nesterov",
                    "captured at" if k == 0 else "replayed as", "step", k + 1,
                    "|", e / move, "of the largest move",
                )
                before = want.copy()
        # where it cannot be: loud
        var refused = 0
        var model = Model.make["gpu", Kaiming](ctx)
        var cold = Adam(Scalar[DT](LR))
        cold.nesterov = True
        try:
            cold.step["gpu"](model, ctx)  # not adopted
        except e:
            refused += 1
            print("   ", e)
        cold.adopt["gpu"](model, ctx)
        try:
            cold.step_captured(dev)  # no rate on the device
        except e:
            refused += 1
            print("   ", e)
        var ok = refused == 2
        if not ok:
            fails += 1
        print("  ok  " if ok else "  FAIL", "refused where it has no kernel:", refused, "of 2")
    if fails > 0:
        raise Error(String(fails) + " failures")
    print("ALL PASS")
