"""MuJoCo's constraint islands (`engine_island.c`, MuJoCo 4.0.1): the trees a
step's constraint rows (and the metric's couplings) connect, each solved as
its own problem.

`mj_island` joins the kinematic trees by a union-find: every constraint row
activates the trees it touches and unions them (a contact through its
bodies, flex sides included, so that a vertex of zero barycentric weight
still joins; a dof row through its dof; a dense row through the dofs its
Jacobian touches); under `discrete` a flex's metric couples its vertices
with no row, and is unioned too. The islands are numbered in ascending
order of their smallest tree; a tree no row reaches is in no island, and
its dofs take `qacc_smooth`.

`mj_fwdConstraint` then solves each island with its own Newton
(`mj_solNewton_island`): its own exit scale (the inverse trace of `d->M`
over the island's dofs), its own line search, its own exit tests and
iteration count. The islands are decoupled, so the answer is the
monolithic one in exact arithmetic; the iterates and the exits are not,
and at a loose tolerance neither is the answer (D0's fold releases the
towel at 1e-6 with islands and not without: D4 notes, step 8).

Here: `IslandDsu` is the union-find (`mj_dsuMerge`, `mj_dsuRoot`,
`mj_dsuAssign`); the Newton solve builds the edges and runs its loop once
per island (`solver/newton_solve.mojo`).
"""


struct IslandDsu(Movable):
    """`parent[tree]`: -1 an inactive tree (no row reaches it), else its
    parent in the union-find, a root its own."""

    var parent: List[Int]

    def __init__(out self, ntree: Int):
        self.parent = List[Int](length=ntree, fill=-1)

    def root(mut self, tree: Int) -> Int:
        """`mj_dsuRoot`: the canonical root, compressing the path."""
        var r = tree
        while self.parent[r] != r:
            r = self.parent[r]
        var t = tree
        while self.parent[t] != t:
            var nxt = self.parent[t]
            self.parent[t] = r
            t = nxt
        return r

    def merge(mut self, tree1_in: Int, tree2_in: Int) raises:
        """`mj_dsuMerge`: activate and union two trees; -1 is a static
        endpoint (the other tree is activated alone)."""
        var tree1 = tree1_in
        var tree2 = tree2_in
        if tree1 == -1 and tree2 == -1:
            raise Error("islands: self-incidence of the static tree")
        if tree1 == -1:
            tree1 = tree2
        if tree2 == -1:
            tree2 = tree1
        if self.parent[tree1] == -1:
            self.parent[tree1] = tree1
        if self.parent[tree2] == -1:
            self.parent[tree2] = tree2
        if self.parent[tree1] == self.parent[tree2]:
            return
        var r1 = self.root(tree1)
        var r2 = self.root(tree2)
        if r1 < r2:
            self.parent[r2] = r1
        elif r2 < r1:
            self.parent[r1] = r2

    def merge_group(mut self, trees: List[Int]) raises:
        """Activate and union every non-static tree of `trees` (a row's,
        in the order met: the first activated, the others unioned with it,
        as `unionContactTrees` does)."""
        var t1 = -1
        for k in range(len(trees)):
            var t2 = trees[k]
            if t2 < 0 or t2 == t1:
                continue
            if t1 < 0:
                t1 = t2
                self.merge(t1, -1)
            else:
                self.merge(t1, t2)

    def assign(mut self, mut tree_island: List[Int]) -> Int:
        """`mj_dsuAssign`: island ids in ascending order of canonical root;
        -1 for an inactive tree. Returns the number of islands."""
        var n = len(self.parent)
        tree_island = List[Int](length=n, fill=-1)
        var nisland = 0
        for t in range(n):
            if self.parent[t] == -1:
                continue
            if self.parent[t] == t:
                tree_island[t] = nisland
                nisland += 1
            else:
                # union links the larger root to the smaller: the
                # predecessor is already compressed and assigned
                self.parent[t] = self.parent[self.parent[t]]
                tree_island[t] = tree_island[self.parent[t]]
        return nisland
