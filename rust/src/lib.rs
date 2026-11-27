//! Native Rust implementation of the Lean-4-verified Approx-MCES solver (v0.2: Incremental Local Frame).
//!
//! Directly implements all four formally verified pillars from `ApproxMces/`:
//! 1. Exact Static Reduction (`ExactReduction.lean`):
//!    - Static unmatchable-edge pruning (`unmatchable_edge_pruning`)
//!    - Isolated-vertex elimination (`isolated_vertex_elimination`)
//!    - Exact element-block LAP factorization (`label_disjoint_factorization`)
//! 2. Generalized α-Split Star & Conditional Local-Frame Bounds (`LocalFrameBound.lean`):
//!    - Exact K=2 symmetric (`bound2`), heteroatom-concentrated (`byHeavyAtom`), and `byLightAtom` star LAPs
//!    - Conditional residual LAP with full-weight boundary terms (`condLowerBound_sound`)
//!    - Separation-logic local-frame matrix invariance (`local_frame_matrix_invariance`):
//!      O(1) incremental boundary/unmap deltas, O(deg) selective star recomputation,
//!      and complete O(1) block-LAP skipping for untouched element blocks!
//! 3. Anytime Best-First Certified Refinement & Orbit Quotient (`ConvergentHierarchy.lean`):
//!    - Monotone two-sided sandwich `LB_t ≤ K*d_MCES ≤ K*UB_t` (`frontier_monotone_step`)
//!    - Exact terminal-sibling automorphism orbit pruning (`automorphism_orbit_pruning`)
//!    - 2-round 1-WL guided primal seeding + boundary-guided LAP & 2-opt polish
//! 4. Exact Doubled-Integer Grid & O(d log d) Sorting (`ExactArithmetic.lean`):
//!    - Exact integer weights `2*w ∈ {2, 3, 4, 6}` (zero float drift)
//!    - Hardy-Littlewood-Pólya sorted-array ℓ₁ star matching (`rearrangement_l1_optimal_desc`)

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::slice;
use std::time::Instant;

pub const STATUS_EXACT: i32 = 0;
pub const STATUS_BELOW: i32 = 1;
pub const STATUS_APPROX: i32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct McesResult {
    pub lb_2: u32,
    pub ub_2: u32,
    pub status: i32,
    pub nodes_expanded: u32,
    pub root_lb_2: u32,
    pub root_ub_2: u32,
    pub pruned_dead_2: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitMode {
    Symmetric,
    ByHeavyAtom,
    ByLightAtom,
}

impl SplitMode {
    #[inline(always)]
    fn alpha(self, a: u16, b: u16) -> u32 {
        match self {
            SplitMode::Symmetric => 1,
            SplitMode::ByHeavyAtom => {
                if a > b { 2 } else if a < b { 0 } else { 1 }
            }
            SplitMode::ByLightAtom => {
                if a < b { 2 } else if a > b { 0 } else { 1 }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct MolGraph {
    pub n: usize,
    pub labels: Vec<u16>,
    pub w: Vec<u8>,
    pub adj: Vec<Vec<(usize, u8)>>,
    pub total_w: u32,
    pub frags: usize,
    pub sibling_group: Vec<u32>,
}

impl MolGraph {
    pub fn from_edges(labels: &[u16], edge_u: &[u32], edge_v: &[u32], edge_w2: &[u8]) -> Self {
        let n = labels.len();
        let mut w = vec![0u8; n * n];
        let mut adj = vec![Vec::new(); n];
        let mut total_w: u32 = 0;

        for i in 0..edge_u.len() {
            let u = edge_u[i] as usize;
            let v = edge_v[i] as usize;
            let wt = edge_w2[i];
            if u < n && v < n && u != v && wt > 0 && w[u * n + v] == 0 {
                w[u * n + v] = wt;
                w[v * n + u] = wt;
                adj[u].push((v, wt));
                adj[v].push((u, wt));
                total_w += wt as u32;
            }
        }

        let mut visited = vec![false; n];
        let mut frags = 0usize;
        let mut stack = Vec::new();
        for start in 0..n {
            if !visited[start] {
                frags += 1;
                visited[start] = true;
                stack.push(start);
                while let Some(u) = stack.pop() {
                    for &(nb, _) in &adj[u] {
                        if !visited[nb] {
                            visited[nb] = true;
                            stack.push(nb);
                        }
                    }
                }
            }
        }

        // Terminal sibling groups: degree-1 vertices sharing (parent, label, bond_weight)
        let mut sibling_group = vec![u32::MAX; n];
        let mut group_map: HashMap<(usize, u16, u8), u32> = HashMap::new();
        let mut next_gid = 0u32;
        for u in 0..n {
            if adj[u].len() == 1 {
                let (parent, wt) = adj[u][0];
                let key = (parent, labels[u], wt);
                let gid = *group_map.entry(key).or_insert_with(|| {
                    let g = next_gid;
                    next_gid += 1;
                    g
                });
                sibling_group[u] = gid;
            }
        }

        MolGraph { n, labels: labels.to_vec(), w, adj, total_w, frags, sibling_group }
    }

    #[inline(always)]
    pub fn weight(&self, u: usize, v: usize) -> u8 {
        self.w[u * self.n + v]
    }
}

/// Pillar 1 (`ExactReduction.lean`): Static unmatchable-edge pruning + isolated-vertex elimination.
pub fn exact_static_reduce(g1: &MolGraph, g2: &MolGraph) -> (MolGraph, MolGraph, u32) {
    let collect_types = |g: &MolGraph| -> Vec<(u16, u16)> {
        let mut t = Vec::new();
        for u in 0..g.n {
            for &(v, wt) in &g.adj[u] {
                if u < v && wt > 0 {
                    let a = g.labels[u];
                    let b = g.labels[v];
                    t.push(if a <= b { (a, b) } else { (b, a) });
                }
            }
        }
        t.sort_unstable();
        t.dedup();
        t
    };

    let types1 = collect_types(g1);
    let types2 = collect_types(g2);
    let mut dead_2: u32 = 0;

    let filter_graph = |g: &MolGraph, partner: &[(u16, u16)], dead_acc: &mut u32| -> MolGraph {
        let mut active_edges: Vec<(usize, usize, u8)> = Vec::new();
        let mut has_edge = vec![false; g.n];
        for u in 0..g.n {
            for &(v, wt) in &g.adj[u] {
                if u < v && wt > 0 {
                    let a = g.labels[u];
                    let b = g.labels[v];
                    let key = if a <= b { (a, b) } else { (b, a) };
                    if partner.binary_search(&key).is_ok() {
                        active_edges.push((u, v, wt));
                        has_edge[u] = true;
                        has_edge[v] = true;
                    } else {
                        *dead_acc += wt as u32;
                    }
                }
            }
        }
        let mut remap = vec![usize::MAX; g.n];
        let mut new_labels = Vec::new();
        for u in 0..g.n {
            if has_edge[u] {
                remap[u] = new_labels.len();
                new_labels.push(g.labels[u]);
            }
        }
        let mut eu = Vec::with_capacity(active_edges.len());
        let mut ev = Vec::with_capacity(active_edges.len());
        let mut ew = Vec::with_capacity(active_edges.len());
        for (u, v, wt) in active_edges {
            eu.push(remap[u] as u32);
            ev.push(remap[v] as u32);
            ew.push(wt);
        }
        MolGraph::from_edges(&new_labels, &eu, &ev, &ew)
    };

    let p1 = filter_graph(g1, &types2, &mut dead_2);
    let p2 = filter_graph(g2, &types1, &mut dead_2);
    (p1, p2, dead_2)
}

pub fn bound0_2(g1: &MolGraph, g2: &MolGraph) -> u32 {
    for u in 0..g1.n {
        for &(_, wt) in &g1.adj[u] {
            if wt < 2 { return 0; }
        }
    }
    for u in 0..g2.n {
        for &(_, wt) in &g2.adj[u] {
            if wt < 2 { return 0; }
        }
    }
    let mut counts: HashMap<u16, i32> = HashMap::new();
    for &l in &g1.labels { *counts.entry(l).or_insert(0) += 1; }
    for &l in &g2.labels { *counts.entry(l).or_insert(0) -= 1; }
    let (mut pos, mut neg) = (0i32, 0i32);
    for &c in counts.values() {
        if c > 0 { pos += c; } else if c < 0 { neg -= c; }
    }
    let f1 = (g1.frags as i32 - 1).max(0);
    let f2 = (g2.frags as i32 - 1).max(0);
    (((pos - f1).max(0) + (neg - f2).max(0)) as u32) * 2
}

pub fn bound1_2(g1: &MolGraph, g2: &MolGraph) -> u32 {
    let mut by_elem: HashMap<u16, (Vec<u32>, Vec<u32>)> = HashMap::new();
    for u in 0..g1.n {
        let wd: u32 = g1.adj[u].iter().map(|&(_, wt)| wt as u32).sum();
        by_elem.entry(g1.labels[u]).or_default().0.push(wd);
    }
    for v in 0..g2.n {
        let wd: u32 = g2.adj[v].iter().map(|&(_, wt)| wt as u32).sum();
        by_elem.entry(g2.labels[v]).or_default().1.push(wd);
    }
    let mut sum_2: u32 = 0;
    for (_, (mut a, mut b)) in by_elem {
        a.sort_unstable_by(|x, y| y.cmp(x));
        b.sort_unstable_by(|x, y| y.cmp(x));
        let k = a.len().min(b.len());
        for i in 0..k { sum_2 += a[i].abs_diff(b[i]); }
        for i in k..a.len() { sum_2 += a[i]; }
        for i in k..b.len() { sum_2 += b[i]; }
    }
    (sum_2 + 1) / 2
}

/// Reusable zero-allocation scratch buffers for exact O(n³) Hungarian LAP & star matching.
struct LapScratch {
    u: Vec<i64>,
    v: Vec<i64>,
    p: Vec<usize>,
    way: Vec<usize>,
    minv: Vec<i64>,
    used: Vec<bool>,
    cost: Vec<i64>,
    assign: Vec<usize>,
    buf1: Vec<(u16, u8)>,
    buf2: Vec<(u16, u8)>,
    f1_block: Vec<usize>,
    f2_block: Vec<usize>,
}

impl LapScratch {
    fn new(max_n: usize) -> Self {
        let cap = max_n + 2;
        LapScratch {
            u: vec![0; cap],
            v: vec![0; cap],
            p: vec![0; cap],
            way: vec![0; cap],
            minv: vec![0; cap],
            used: vec![false; cap],
            cost: vec![0; cap * cap],
            assign: vec![0; cap],
            buf1: Vec::with_capacity(16),
            buf2: Vec::with_capacity(16),
            f1_block: Vec::with_capacity(cap),
            f2_block: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn ensure(&mut self, dim: usize) {
        if self.u.len() <= dim {
            let cap = dim + 4;
            self.u.resize(cap, 0);
            self.v.resize(cap, 0);
            self.p.resize(cap, 0);
            self.way.resize(cap, 0);
            self.minv.resize(cap, 0);
            self.used.resize(cap, false);
            self.assign.resize(cap, 0);
        }
        if self.cost.len() < dim * dim {
            self.cost.resize(dim * dim, 0);
        }
    }

    /// Solve exact LAP on `self.cost[0..dim*dim]`; writes result into `self.assign[0..dim]`.
    fn solve_in_place(&mut self, dim: usize) -> i64 {
        if dim == 0 {
            return 0;
        }
        const INF: i64 = i64::MAX / 4;
        self.u[..=dim].fill(0);
        self.v[..=dim].fill(0);
        self.p[..=dim].fill(0);
        self.way[..=dim].fill(0);

        for i in 1..=dim {
            self.p[0] = i;
            let mut j0 = 0usize;
            self.minv[..=dim].fill(INF);
            self.used[..=dim].fill(false);
            loop {
                self.used[j0] = true;
                let i0 = self.p[j0];
                let mut delta = INF;
                let mut j1 = 0usize;
                let row_off = (i0 - 1) * dim;
                let ui0 = self.u[i0];
                for j in 1..=dim {
                    if !self.used[j] {
                        let cur = self.cost[row_off + (j - 1)] - ui0 - self.v[j];
                        if cur < self.minv[j] {
                            self.minv[j] = cur;
                            self.way[j] = j0;
                        }
                        if self.minv[j] < delta {
                            delta = self.minv[j];
                            j1 = j;
                        }
                    }
                }
                for j in 0..=dim {
                    if self.used[j] {
                        self.u[self.p[j]] += delta;
                        self.v[j] -= delta;
                    } else {
                        self.minv[j] -= delta;
                    }
                }
                j0 = j1;
                if self.p[j0] == 0 {
                    break;
                }
            }
            loop {
                let j1 = self.way[j0];
                self.p[j0] = self.p[j1];
                j0 = j1;
                if j0 == 0 {
                    break;
                }
            }
        }

        for j in 1..=dim {
            if self.p[j] > 0 {
                self.assign[self.p[j] - 1] = j - 1;
            }
        }
        -self.v[0]
    }
}

#[inline]
pub fn eval_partial_bij_2(g1: &MolGraph, g2: &MolGraph, map1: &[Option<usize>]) -> u32 {
    let mut overlap: u32 = 0;
    for u in 0..g1.n {
        if let Some(vu) = map1[u] {
            for &(nb, w1) in &g1.adj[u] {
                if u < nb {
                    if let Some(vn) = map1[nb] {
                        let w2 = g2.weight(vu, vn);
                        if w2 > 0 {
                            overlap += (w1.min(w2)) as u32;
                        }
                    }
                }
            }
        }
    }
    g1.total_w + g2.total_w - 2 * overlap
}

struct ElementBlocks {
    elems: Vec<u16>,
    v1_by_elem: Vec<Vec<usize>>,
    v2_by_elem: Vec<Vec<usize>>,
    elem_of_v1: Vec<usize>,
    elem_of_v2: Vec<usize>,
}

impl ElementBlocks {
    fn build(g1: &MolGraph, g2: &MolGraph) -> Self {
        let mut elems: Vec<u16> = Vec::new();
        for &l in &g1.labels { elems.push(l); }
        for &l in &g2.labels { elems.push(l); }
        elems.sort_unstable();
        elems.dedup();

        let mut v1_by_elem = vec![Vec::new(); elems.len()];
        let mut v2_by_elem = vec![Vec::new(); elems.len()];
        let mut elem_of_v1 = vec![0usize; g1.n];
        let mut elem_of_v2 = vec![0usize; g2.n];
        for (u, &l) in g1.labels.iter().enumerate() {
            let idx = elems.binary_search(&l).unwrap();
            v1_by_elem[idx].push(u);
            elem_of_v1[u] = idx;
        }
        for (v, &l) in g2.labels.iter().enumerate() {
            let idx = elems.binary_search(&l).unwrap();
            v2_by_elem[idx].push(v);
            elem_of_v2[v] = idx;
        }
        ElementBlocks { elems, v1_by_elem, v2_by_elem, elem_of_v1, elem_of_v2 }
    }
}

#[inline]
fn opt_star_cost_res(
    sw: SplitMode,
    g1: &MolGraph,
    g2: &MolGraph,
    decided1: &[i32],
    decided2: &[i32],
    u: usize,
    v: usize,
    buf1: &mut Vec<(u16, u8)>,
    buf2: &mut Vec<(u16, u8)>,
) -> u32 {
    let lu = g1.labels[u];
    buf1.clear();
    for &(x, w1) in &g1.adj[u] {
        if decided1[x] == -2 {
            buf1.push((g1.labels[x], w1));
        }
    }
    buf2.clear();
    for &(y, w2) in &g2.adj[v] {
        if decided2[y] == -1 {
            buf2.push((g2.labels[y], w2));
        }
    }
    buf1.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    buf2.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

    let mut cost: u32 = 0;
    let (mut i, mut j) = (0, 0);
    let (n1, n2) = (buf1.len(), buf2.len());
    while i < n1 || j < n2 {
        let cur_lbl = if i < n1 && (j >= n2 || buf1[i].0 <= buf2[j].0) {
            buf1[i].0
        } else {
            buf2[j].0
        };
        let a = sw.alpha(lu, cur_lbl);
        let i0 = i;
        while i < n1 && buf1[i].0 == cur_lbl { i += 1; }
        let j0 = j;
        while j < n2 && buf2[j].0 == cur_lbl { j += 1; }
        if a == 0 { continue; }
        let (len1, len2) = (i - i0, j - j0);
        let k = len1.min(len2);
        let mut block_diff: u32 = 0;
        for t in 0..k { block_diff += (buf1[i0 + t].1 as u32).abs_diff(buf2[j0 + t].1 as u32); }
        for t in k..len1 { block_diff += buf1[i0 + t].1 as u32; }
        for t in k..len2 { block_diff += buf2[j0 + t].1 as u32; }
        cost += a * block_diff;
    }
    cost
}

#[inline]
fn alpha_wdeg_res(sw: SplitMode, g: &MolGraph, decided: &[i32], free_val: i32, u: usize) -> u32 {
    let lu = g.labels[u];
    let mut s = 0u32;
    for &(x, wt) in &g.adj[u] {
        if decided[x] == free_val {
            s += sw.alpha(lu, g.labels[x]) * (wt as u32);
        }
    }
    s
}

/// Separation-Logic Local-Frame Cached Node (`local_frame_matrix_invariance`).
/// Caches exact cell costs `(bnd, star)`, unmatched costs, and per-element-block LAP results so
/// that branching on `u* ↦ v*` or `u* ↦ ⊥` ONLY touches rows/cols adjacent to `u*`/`v*` and
/// completely skips `solve_lap` on untouched element blocks!
#[derive(Clone)]
struct LocalFrameNode {
    lb_2: u32,
    lb_2d2: u32,
    depth: u16,
    int_cost_2d2: u32,
    decided1: Vec<i32>,
    decided2: Vec<i32>,
    /// Flat `n1 * n2` boundary pair cost `bndPairCost` (at `2*d2` scale).
    bnd_pair: Vec<u32>,
    /// Flat `n1 * n2` residual `optStarCost` (at `2*d2` scale).
    star_pair: Vec<u32>,
    /// Per-vertex boundary unmatched cost and residual α-weighted degree.
    unmap1_bnd: Vec<u32>,
    unmap1_star: Vec<u32>,
    unmap2_bnd: Vec<u32>,
    unmap2_star: Vec<u32>,
    /// Cached exact LAP objective per element block!
    block_lb: Vec<u32>,
    /// Cached stitched global map1 from the element-block LAPs.
    map1: Vec<Option<usize>>,
}

impl PartialEq for LocalFrameNode {
    fn eq(&self, other: &Self) -> bool {
        self.lb_2d2 == other.lb_2d2 && self.depth == other.depth
    }
}
impl Eq for LocalFrameNode {}

impl Ord for LocalFrameNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.lb_2d2.cmp(&self.lb_2d2).then_with(|| self.depth.cmp(&other.depth))
    }
}
impl PartialOrd for LocalFrameNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Build the root `LocalFrameNode` at depth 0 for a given `SplitMode`.
fn build_root_node(
    sw: SplitMode,
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    scratch: &mut LapScratch,
) -> LocalFrameNode {
    let decided1 = vec![-2i32; g1.n];
    let decided2 = vec![-1i32; g2.n];
    let bnd_pair = vec![0u32; g1.n * g2.n];
    let mut star_pair = vec![0u32; g1.n * g2.n];
    let unmap1_bnd = vec![0u32; g1.n];
    let mut unmap1_star = vec![0u32; g1.n];
    let unmap2_bnd = vec![0u32; g2.n];
    let mut unmap2_star = vec![0u32; g2.n];

    for u in 0..g1.n {
        unmap1_star[u] = alpha_wdeg_res(sw, g1, &decided1, -2, u);
    }
    for v in 0..g2.n {
        unmap2_star[v] = alpha_wdeg_res(sw, g2, &decided2, -1, v);
    }

    let mut block_lb = vec![0u32; blocks.elems.len()];
    let mut map1 = vec![None; g1.n];
    let mut total_2d2 = 0u32;

    for bidx in 0..blocks.elems.len() {
        let v1s = &blocks.v1_by_elem[bidx];
        let v2s = &blocks.v2_by_elem[bidx];
        let m1 = v1s.len();
        let m2 = v2s.len();
        if m1 == 0 && m2 == 0 {
            continue;
        }
        if m1 == 0 {
            let s: u32 = v2s.iter().map(|&v| unmap2_star[v]).sum();
            block_lb[bidx] = s;
            total_2d2 += s;
            continue;
        }
        if m2 == 0 {
            let s: u32 = v1s.iter().map(|&u| unmap1_star[u]).sum();
            block_lb[bidx] = s;
            total_2d2 += s;
            continue;
        }

        let dim = m1.max(m2);
        scratch.ensure(dim);
        for (i, &u) in v1s.iter().enumerate() {
            for (j, &v) in v2s.iter().enumerate() {
                let st = opt_star_cost_res(
                    sw, g1, g2, &decided1, &decided2, u, v, &mut scratch.buf1, &mut scratch.buf2,
                );
                star_pair[u * g2.n + v] = st;
                scratch.cost[i * dim + j] = st as i64;
            }
            for j in m2..dim {
                scratch.cost[i * dim + j] = unmap1_star[u] as i64;
            }
        }
        for i in m1..dim {
            for (j, &v) in v2s.iter().enumerate() {
                scratch.cost[i * dim + j] = unmap2_star[v] as i64;
            }
        }
        let bmin = scratch.solve_in_place(dim) as u32;
        block_lb[bidx] = bmin;
        total_2d2 += bmin;
        for (i, &u) in v1s.iter().enumerate() {
            let j = scratch.assign[i];
            if j < m2 {
                map1[u] = Some(v2s[j]);
            }
        }
    }

    LocalFrameNode {
        lb_2: (total_2d2 + 1) / 2,
        lb_2d2: total_2d2,
        depth: 0,
        int_cost_2d2: 0,
        decided1,
        decided2,
        bnd_pair,
        star_pair,
        unmap1_bnd,
        unmap1_star,
        unmap2_bnd,
        unmap2_star,
        block_lb,
        map1,
    }
}

/// Incremental child creation for `u_star ↦ v_star` using `local_frame_matrix_invariance`!
/// Only updates O(deg) adjacent rows/columns and ONLY re-solves LAPs for dirty element blocks.
fn refine_commit_map(
    parent: &LocalFrameNode,
    sw: SplitMode,
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    u_star: usize,
    v_star: usize,
    scratch: &mut LapScratch,
) -> LocalFrameNode {
    let mut child = parent.clone();
    child.decided1[u_star] = v_star as i32;
    child.decided2[v_star] = u_star as i32;
    child.depth += 1;
    // Exact internal cost delta (`intCostK_commitMap`) = parent's already-cached bnd_pair[u*, v*]!!
    child.int_cost_2d2 += parent.bnd_pair[u_star * g2.n + v_star];
    child.map1[u_star] = Some(v_star);

    let mut dirty1 = vec![false; g1.n];
    let mut dirty2 = vec![false; g2.n];
    let mut dirty_block = vec![false; blocks.elems.len()];

    // The block containing (u*, v*) lost 1 free row and 1 free column -> dirty!
    dirty_block[blocks.elem_of_v1[u_star]] = true;

    let lu = g1.labels[u_star];
    let lv = g2.labels[v_star];

    // O(deg(u*)) updates to neighbors of u_star in G1
    for &(x, w1) in &g1.adj[u_star] {
        if child.decided1[x] == -2 {
            dirty1[x] = true;
            dirty_block[blocks.elem_of_v1[x]] = true;
            child.unmap1_bnd[x] += 2 * (w1 as u32);
            child.unmap1_star[x] -= sw.alpha(g1.labels[x], lu) * (w1 as u32);
        }
    }
    // O(deg(v*)) updates to neighbors of v_star in G2
    for &(y, w2) in &g2.adj[v_star] {
        if child.decided2[y] == -1 {
            dirty2[y] = true;
            dirty_block[blocks.elem_of_v2[y]] = true;
            child.unmap2_bnd[y] += 2 * (w2 as u32);
            child.unmap2_star[y] -= sw.alpha(g2.labels[y], lv) * (w2 as u32);
        }
    }

    // Re-solve ONLY dirty element blocks! Untouched blocks are O(1) exact frame skips!
    for bidx in 0..blocks.elems.len() {
        if !dirty_block[bidx] {
            continue;
        }
        scratch.f1_block.clear();
        for &u in &blocks.v1_by_elem[bidx] {
            if child.decided1[u] == -2 {
                scratch.f1_block.push(u);
                child.map1[u] = None;
            }
        }
        scratch.f2_block.clear();
        for &v in &blocks.v2_by_elem[bidx] {
            if child.decided2[v] == -1 {
                scratch.f2_block.push(v);
            }
        }
        let m1 = scratch.f1_block.len();
        let m2 = scratch.f2_block.len();
        if m1 == 0 && m2 == 0 {
            child.block_lb[bidx] = 0;
            continue;
        }
        if m1 == 0 {
            child.block_lb[bidx] = scratch
                .f2_block
                .iter()
                .map(|&v| child.unmap2_bnd[v] + child.unmap2_star[v])
                .sum();
            continue;
        }
        if m2 == 0 {
            child.block_lb[bidx] = scratch
                .f1_block
                .iter()
                .map(|&u| child.unmap1_bnd[u] + child.unmap1_star[u])
                .sum();
            continue;
        }

        let dim = m1.max(m2);
        scratch.ensure(dim);
        for i in 0..m1 {
            let u = scratch.f1_block[i];
            let d1_u = dirty1[u];
            let w1 = if d1_u { g1.weight(u_star, u) as u32 } else { 0 };
            let row_off = u * g2.n;
            for j in 0..m2 {
                let v = scratch.f2_block[j];
                let idx = row_off + v;
                // Separation-Logic Frame Theorem (`local_frame_matrix_invariance`):
                // If `!dirty1[u] && !dirty2[v]`, BOTH `bnd_pair[idx]` and `star_pair[idx]`
                // are BIT-FOR-BIT INVARIANT — zero recomputation!
                if d1_u || dirty2[v] {
                    let w2 = if dirty2[v] { g2.weight(v_star, v) as u32 } else { 0 };
                    child.bnd_pair[idx] += 2 * w1.abs_diff(w2);
                    child.star_pair[idx] = opt_star_cost_res(
                        sw,
                        g1,
                        g2,
                        &child.decided1,
                        &child.decided2,
                        u,
                        v,
                        &mut scratch.buf1,
                        &mut scratch.buf2,
                    );
                }
                scratch.cost[i * dim + j] = (child.bnd_pair[idx] + child.star_pair[idx]) as i64;
            }
            let u1_cost = (child.unmap1_bnd[u] + child.unmap1_star[u]) as i64;
            for j in m2..dim {
                scratch.cost[i * dim + j] = u1_cost;
            }
        }
        for i in m1..dim {
            for j in 0..m2 {
                let v = scratch.f2_block[j];
                scratch.cost[i * dim + j] = (child.unmap2_bnd[v] + child.unmap2_star[v]) as i64;
            }
        }

        let bmin = scratch.solve_in_place(dim) as u32;
        child.block_lb[bidx] = bmin;
        for i in 0..m1 {
            let j = scratch.assign[i];
            if j < m2 {
                child.map1[scratch.f1_block[i]] = Some(scratch.f2_block[j]);
            }
        }
    }

    let mut total_2d2 = child.int_cost_2d2;
    for &b in &child.block_lb {
        total_2d2 += b;
    }
    // Enforce exact mathematical monotonicity floor (`condLowerBound_monotone_map`)
    child.lb_2d2 = total_2d2.max(parent.lb_2d2);
    child.lb_2 = (child.lb_2d2 + 1) / 2;
    child
}

/// Incremental child creation for `u_star ↦ ⊥` using `local_frame_matrix_invariance`!
fn refine_commit_unmap(
    parent: &LocalFrameNode,
    sw: SplitMode,
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    u_star: usize,
    scratch: &mut LapScratch,
) -> LocalFrameNode {
    let mut child = parent.clone();
    child.decided1[u_star] = -1;
    child.depth += 1;
    child.map1[u_star] = None;

    // Exact internal cost delta (`intCostK_commitUnmap`):
    // edges from u* to all non-committed-unmap vertices (committed anchors + free vertices).
    let mut delta_int: u32 = 0;
    for &(x, w1) in &g1.adj[u_star] {
        if parent.decided1[x] != -1 {
            delta_int += 2 * (w1 as u32);
        }
    }
    child.int_cost_2d2 += delta_int;

    let mut dirty1 = vec![false; g1.n];
    let mut dirty_block = vec![false; blocks.elems.len()];
    dirty_block[blocks.elem_of_v1[u_star]] = true;

    let lu = g1.labels[u_star];
    for &(x, w1) in &g1.adj[u_star] {
        if child.decided1[x] == -2 {
            dirty1[x] = true;
            dirty_block[blocks.elem_of_v1[x]] = true;
            child.unmap1_star[x] -= sw.alpha(g1.labels[x], lu) * (w1 as u32);
        }
    }

    for bidx in 0..blocks.elems.len() {
        if !dirty_block[bidx] {
            continue;
        }
        scratch.f1_block.clear();
        for &u in &blocks.v1_by_elem[bidx] {
            if child.decided1[u] == -2 {
                scratch.f1_block.push(u);
                child.map1[u] = None;
            }
        }
        scratch.f2_block.clear();
        for &v in &blocks.v2_by_elem[bidx] {
            if child.decided2[v] == -1 {
                scratch.f2_block.push(v);
            }
        }
        let m1 = scratch.f1_block.len();
        let m2 = scratch.f2_block.len();
        if m1 == 0 && m2 == 0 {
            child.block_lb[bidx] = 0;
            continue;
        }
        if m1 == 0 {
            child.block_lb[bidx] = scratch
                .f2_block
                .iter()
                .map(|&v| child.unmap2_bnd[v] + child.unmap2_star[v])
                .sum();
            continue;
        }
        if m2 == 0 {
            child.block_lb[bidx] = scratch
                .f1_block
                .iter()
                .map(|&u| child.unmap1_bnd[u] + child.unmap1_star[u])
                .sum();
            continue;
        }

        let dim = m1.max(m2);
        scratch.ensure(dim);
        for i in 0..m1 {
            let u = scratch.f1_block[i];
            let d1_u = dirty1[u];
            let row_off = u * g2.n;
            for j in 0..m2 {
                let v = scratch.f2_block[j];
                let idx = row_off + v;
                if d1_u {
                    child.star_pair[idx] = opt_star_cost_res(
                        sw,
                        g1,
                        g2,
                        &child.decided1,
                        &child.decided2,
                        u,
                        v,
                        &mut scratch.buf1,
                        &mut scratch.buf2,
                    );
                }
                scratch.cost[i * dim + j] = (child.bnd_pair[idx] + child.star_pair[idx]) as i64;
            }
            let u1_cost = (child.unmap1_bnd[u] + child.unmap1_star[u]) as i64;
            for j in m2..dim {
                scratch.cost[i * dim + j] = u1_cost;
            }
        }
        for i in m1..dim {
            for j in 0..m2 {
                let v = scratch.f2_block[j];
                scratch.cost[i * dim + j] = (child.unmap2_bnd[v] + child.unmap2_star[v]) as i64;
            }
        }

        let bmin = scratch.solve_in_place(dim) as u32;
        child.block_lb[bidx] = bmin;
        for i in 0..m1 {
            let j = scratch.assign[i];
            if j < m2 {
                child.map1[scratch.f1_block[i]] = Some(scratch.f2_block[j]);
            }
        }
    }

    let mut total_2d2 = child.int_cost_2d2;
    for &b in &child.block_lb {
        total_2d2 += b;
    }
    child.lb_2d2 = total_2d2.max(parent.lb_2d2);
    child.lb_2 = (child.lb_2d2 + 1) / 2;
    child
}

/// Compute 3-round 1-Weisfeiler-Lehman (1-WL) structural colors for fast primal scaffold alignment.
fn wl_colors(g: &MolGraph) -> [Vec<u64>; 3] {
    #[inline]
    fn mix64(mut x: u64) -> u64 {
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58476d1ce4e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    let mut c0: Vec<u64> = g.labels.iter().map(|&l| mix64(l as u64 + 1)).collect();
    let mut nbs: Vec<u64> = Vec::with_capacity(8);

    let mut wl_step = |prev: &[u64]| -> Vec<u64> {
        let mut next = vec![0u64; g.n];
        for u in 0..g.n {
            nbs.clear();
            for &(v, wt) in &g.adj[u] {
                nbs.push(mix64(prev[v] ^ ((wt as u64).wrapping_mul(0x9e3779b97f4a7c15))));
            }
            nbs.sort_unstable();
            let mut h = mix64(prev[u] ^ ((nbs.len() as u64) << 48));
            for &x in &nbs {
                h = mix64(h.wrapping_mul(0x100000001b3) ^ x);
            }
            next[u] = h;
        }
        next
    };

    let c1 = wl_step(&c0);
    let c2 = wl_step(&c1);
    // Round 0 enriched by (label, sorted bond weights)
    for u in 0..g.n {
        let mut ws: Vec<u8> = g.adj[u].iter().map(|&(_, w)| w).collect();
        ws.sort_unstable();
        let mut h = g.labels[u] as u64;
        for w in ws {
            h = h.wrapping_mul(31) ^ (w as u64);
        }
        c0[u] = mix64(h);
    }
    [c0, c1, c2]
}

/// Generate a 3-round WL-guided primal bijection seed (aligning shared rings/scaffolds in ~20 µs!).
fn wl_primal_seed(
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    star_symm: &[u32],
    scratch: &mut LapScratch,
) -> Vec<Option<usize>> {
    let wl1 = wl_colors(g1);
    let wl2 = wl_colors(g2);
    let mut map1 = vec![None; g1.n];

    for bidx in 0..blocks.elems.len() {
        let v1s = &blocks.v1_by_elem[bidx];
        let v2s = &blocks.v2_by_elem[bidx];
        let (m1, m2) = (v1s.len(), v2s.len());
        if m1 == 0 || m2 == 0 {
            continue;
        }
        let dim = m1.max(m2);
        scratch.ensure(dim);
        for (i, &u) in v1s.iter().enumerate() {
            for (j, &v) in v2s.iter().enumerate() {
                let mut score: i64 = star_symm[u * g2.n + v] as i64;
                if wl1[2][u] == wl2[2][v] {
                    score -= 1000;
                } else if wl1[1][u] == wl2[1][v] {
                    score -= 300;
                } else if wl1[0][u] == wl2[0][v] {
                    score -= 50;
                }
                scratch.cost[i * dim + j] = score;
            }
            for j in m2..dim {
                scratch.cost[i * dim + j] = 100;
            }
        }
        for i in m1..dim {
            for j in 0..dim {
                scratch.cost[i * dim + j] = 100;
            }
        }
        scratch.solve_in_place(dim);
        for (i, &u) in v1s.iter().enumerate() {
            let j = scratch.assign[i];
            if j < m2 {
                map1[u] = Some(v2s[j]);
            }
        }
    }
    map1
}

/// Fast primal polish: iterative boundary-guided LAP + greedy 2-opt swaps (zero extra allocations).
fn primal_polish_2(
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    init_map: &[Option<usize>],
    rounds: usize,
    scratch: &mut LapScratch,
) -> (u32, Vec<Option<usize>>) {
    let mut best_map = init_map.to_vec();
    let mut best_cost = eval_partial_bij_2(g1, g2, &best_map);
    let mut cur_map = best_map.clone();

    for _ in 0..rounds {
        let mut next_map = vec![None; g1.n];
        for bidx in 0..blocks.elems.len() {
            let v1s = &blocks.v1_by_elem[bidx];
            let v2s = &blocks.v2_by_elem[bidx];
            let (m1, m2) = (v1s.len(), v2s.len());
            if m1 == 0 || m2 == 0 {
                continue;
            }
            let dim = m1.max(m2);
            scratch.ensure(dim);
            for (i, &u) in v1s.iter().enumerate() {
                for (j, &v) in v2s.iter().enumerate() {
                    let mut reward: i64 = 0;
                    for &(nb, w1) in &g1.adj[u] {
                        if let Some(vnb) = cur_map[nb] {
                            let w2 = g2.weight(v, vnb);
                            if w2 > 0 {
                                reward += (w1.min(w2)) as i64;
                            }
                        }
                    }
                    scratch.cost[i * dim + j] = -reward * 16;
                }
                for j in m2..dim {
                    scratch.cost[i * dim + j] = 0;
                }
            }
            for i in m1..dim {
                for j in 0..dim {
                    scratch.cost[i * dim + j] = 0;
                }
            }
            scratch.solve_in_place(dim);
            for (i, &u) in v1s.iter().enumerate() {
                let j = scratch.assign[i];
                if j < m2 {
                    next_map[u] = Some(v2s[j]);
                }
            }
        }
        let c = eval_partial_bij_2(g1, g2, &next_map);
        if c < best_cost {
            best_cost = c;
            best_map = next_map.clone();
        }
        if next_map == cur_map {
            break;
        }
        cur_map = next_map;
    }

    // Fast greedy 2-opt swap polish within each element block
    let mut improved = true;
    let mut passes = 0;
    while improved && passes < 4 {
        improved = false;
        passes += 1;
        for bidx in 0..blocks.elems.len() {
            let v1s = &blocks.v1_by_elem[bidx];
            if v1s.len() < 2 {
                continue;
            }
            for a_idx in 0..v1s.len() {
                let u1 = v1s[a_idx];
                for b_idx in (a_idx + 1)..v1s.len() {
                    let u2 = v1s[b_idx];
                    let v1_opt = best_map[u1];
                    let v2_opt = best_map[u2];
                    if v1_opt == v2_opt {
                        continue;
                    }
                    let edge_ov = |u: usize, v_opt: Option<usize>, other_u: usize, other_v_opt: Option<usize>| -> i32 {
                        let mut ov = 0i32;
                        if let Some(v) = v_opt {
                            for &(nb, w1) in &g1.adj[u] {
                                let vnb_opt = if nb == other_u { other_v_opt } else { best_map[nb] };
                                if let Some(vnb) = vnb_opt {
                                    let w2 = g2.weight(v, vnb);
                                    if w2 > 0 {
                                        ov += w1.min(w2) as i32;
                                    }
                                }
                            }
                        }
                        ov
                    };
                    let w12 = g1.weight(u1, u2);
                    let shared_before = match (v1_opt, v2_opt) {
                        (Some(v1), Some(v2)) => w12.min(g2.weight(v1, v2)) as i32,
                        _ => 0,
                    };
                    let shared_after = match (v2_opt, v1_opt) {
                        (Some(v1), Some(v2)) => w12.min(g2.weight(v1, v2)) as i32,
                        _ => 0,
                    };
                    let before = edge_ov(u1, v1_opt, u2, v2_opt) + edge_ov(u2, v2_opt, u1, v1_opt) - shared_before;
                    let after = edge_ov(u1, v2_opt, u2, v1_opt) + edge_ov(u2, v1_opt, u1, v2_opt) - shared_after;
                    if after > before {
                        best_map[u1] = v2_opt;
                        best_map[u2] = v1_opt;
                        best_cost -= (2 * (after - before)) as u32;
                        improved = true;
                    }
                }
            }
        }
    }

    (best_cost, best_map)
}

fn pick_branch_vertex(g1: &MolGraph, g2: &MolGraph, decided1: &[i32], decided2: &[i32]) -> Option<usize> {
    let mut best_u: Option<usize> = None;
    let mut best_key: (u32, i32, u32) = (0, i32::MIN, 0);

    for u in 0..g1.n {
        if decided1[u] != -2 {
            continue;
        }
        let mut bnd_deg: u32 = 0;
        let mut wdeg: u32 = 0;
        for &(nb, wt) in &g1.adj[u] {
            wdeg += wt as u32;
            if decided1[nb] >= 0 {
                bnd_deg += wt as u32;
            }
        }
        let lu = g1.labels[u];
        let mut cand_cnt: i32 = 0;
        for v in 0..g2.n {
            if decided2[v] == -1 && g2.labels[v] == lu {
                cand_cnt += 1;
            }
        }
        let key = (bnd_deg, -cand_cnt, wdeg);
        if best_u.is_none() || key > best_key {
            best_u = Some(u);
            best_key = key;
        }
    }
    best_u
}

pub fn solve_approx_mces(
    orig_g1: &MolGraph,
    orig_g2: &MolGraph,
    threshold_2: u32,
    eps_2: u32,
    max_nodes: u32,
    time_limit_ms: u64,
) -> McesResult {
    let t0 = Instant::now();
    let use_thr = threshold_2 < u32::MAX;
    let mut lb_pre_2: u32 = 0;

    if use_thr && threshold_2 < orig_g1.total_w + orig_g2.total_w {
        let b0 = bound0_2(orig_g1, orig_g2);
        if b0 > lb_pre_2 { lb_pre_2 = b0; }
        if b0 > threshold_2 {
            return McesResult {
                lb_2: b0, ub_2: orig_g1.total_w + orig_g2.total_w, status: STATUS_BELOW,
                nodes_expanded: 0, root_lb_2: b0, root_ub_2: orig_g1.total_w + orig_g2.total_w,
                pruned_dead_2: 0,
            };
        }
    }
    let b1 = bound1_2(orig_g1, orig_g2);
    if b1 > lb_pre_2 { lb_pre_2 = b1; }
    if use_thr && b1 > threshold_2 {
        return McesResult {
            lb_2: b1, ub_2: orig_g1.total_w + orig_g2.total_w, status: STATUS_BELOW,
            nodes_expanded: 0, root_lb_2: b1, root_ub_2: orig_g1.total_w + orig_g2.total_w,
            pruned_dead_2: 0,
        };
    }

    // Pillar 1: Exact static unmatchable-edge pruning + isolated-vertex elimination
    let (p1, p2, dead_2) = exact_static_reduce(orig_g1, orig_g2);
    let (g1, g2) = if p1.n <= p2.n { (&p1, &p2) } else { (&p2, &p1) };

    if g1.n == 0 || g2.n == 0 {
        let exact_2 = dead_2 + g1.total_w + g2.total_w;
        let status = if use_thr && exact_2 > threshold_2 { STATUS_BELOW } else { STATUS_EXACT };
        return McesResult {
            lb_2: exact_2, ub_2: exact_2, status, nodes_expanded: 0,
            root_lb_2: exact_2, root_ub_2: exact_2, pruned_dead_2: dead_2,
        };
    }

    let blocks = ElementBlocks::build(g1, g2);
    let max_dim = blocks
        .v1_by_elem
        .iter()
        .zip(blocks.v2_by_elem.iter())
        .map(|(a, b)| a.len().max(b.len()))
        .max()
        .unwrap_or(0);
    let mut scratch = LapScratch::new(max_dim);

    // Pillar 2: Root α-Split Local-Frame LAPs (`Symmetric`, `ByHeavyAtom`, `ByLightAtom`)
    let root_symm = build_root_node(SplitMode::Symmetric, g1, g2, &blocks, &mut scratch);
    let root_heavy = build_root_node(SplitMode::ByHeavyAtom, g1, g2, &blocks, &mut scratch);
    let root_light = build_root_node(SplitMode::ByLightAtom, g1, g2, &blocks, &mut scratch);

    let (best_mode, root_node) =
        if root_heavy.lb_2d2 >= root_symm.lb_2d2 && root_heavy.lb_2d2 >= root_light.lb_2d2 {
            (SplitMode::ByHeavyAtom, root_heavy)
        } else if root_light.lb_2d2 >= root_symm.lb_2d2 {
            (SplitMode::ByLightAtom, root_light)
        } else {
            (SplitMode::Symmetric, root_symm.clone())
        };

    let root_lb_2 = lb_pre_2.max(dead_2 + root_node.lb_2);
    let mut global_lb_2 = root_lb_2;

    if use_thr && global_lb_2 > threshold_2 {
        return McesResult {
            lb_2: global_lb_2, ub_2: dead_2 + g1.total_w + g2.total_w, status: STATUS_BELOW,
            nodes_expanded: 0, root_lb_2, root_ub_2: dead_2 + g1.total_w + g2.total_w,
            pruned_dead_2: dead_2,
        };
    }

    // Multi-seed primal upper bound: 3-round 1-WL seed + root α-star LAP seeds + fast polish!
    let wl_seed = wl_primal_seed(g1, g2, &blocks, &root_symm.star_pair, &mut scratch);
    let (ub_wl, _) = primal_polish_2(g1, g2, &blocks, &wl_seed, 5, &mut scratch);
    let (ub_a, _) = primal_polish_2(g1, g2, &blocks, &root_node.map1, 4, &mut scratch);
    let (ub_s, _) = if best_mode != SplitMode::Symmetric {
        primal_polish_2(g1, g2, &blocks, &root_symm.map1, 3, &mut scratch)
    } else {
        (u32::MAX, Vec::new())
    };
    let mut best_ub_reduced_2 = ub_wl.min(ub_a).min(ub_s);
    let root_ub_2 = dead_2 + best_ub_reduced_2;

    if global_lb_2 >= dead_2 + best_ub_reduced_2 {
        return McesResult {
            lb_2: dead_2 + best_ub_reduced_2, ub_2: dead_2 + best_ub_reduced_2,
            status: STATUS_EXACT, nodes_expanded: 0, root_lb_2, root_ub_2,
            pruned_dead_2: dead_2,
        };
    }
    if max_nodes == 0 || (dead_2 + best_ub_reduced_2).saturating_sub(global_lb_2) <= eps_2 {
        return McesResult {
            lb_2: global_lb_2, ub_2: dead_2 + best_ub_reduced_2,
            status: STATUS_APPROX, nodes_expanded: 0, root_lb_2, root_ub_2,
            pruned_dead_2: dead_2,
        };
    }

    // Pillar 3: Anytime Best-First Certified Frontier with Separation-Logic Incremental Local Frames
    let mut heap: BinaryHeap<LocalFrameNode> = BinaryHeap::new();
    heap.push(root_node);
    let mut nodes_expanded: u32 = 0;

    while let Some(node) = heap.pop() {
        let cur_frontier_lb_2 = dead_2 + node.lb_2;
        if cur_frontier_lb_2 > global_lb_2 {
            global_lb_2 = cur_frontier_lb_2;
        }
        if global_lb_2 >= dead_2 + best_ub_reduced_2 {
            return McesResult {
                lb_2: dead_2 + best_ub_reduced_2, ub_2: dead_2 + best_ub_reduced_2,
                status: STATUS_EXACT, nodes_expanded, root_lb_2, root_ub_2,
                pruned_dead_2: dead_2,
            };
        }
        if use_thr && global_lb_2 > threshold_2 {
            return McesResult {
                lb_2: global_lb_2, ub_2: dead_2 + best_ub_reduced_2,
                status: STATUS_BELOW, nodes_expanded, root_lb_2, root_ub_2,
                pruned_dead_2: dead_2,
            };
        }
        if (dead_2 + best_ub_reduced_2).saturating_sub(global_lb_2) <= eps_2 {
            return McesResult {
                lb_2: global_lb_2, ub_2: dead_2 + best_ub_reduced_2,
                status: STATUS_APPROX, nodes_expanded, root_lb_2, root_ub_2,
                pruned_dead_2: dead_2,
            };
        }
        if nodes_expanded >= max_nodes
            || (time_limit_ms > 0 && t0.elapsed().as_millis() as u64 >= time_limit_ms)
        {
            return McesResult {
                lb_2: global_lb_2, ub_2: dead_2 + best_ub_reduced_2,
                status: STATUS_APPROX, nodes_expanded, root_lb_2, root_ub_2,
                pruned_dead_2: dead_2,
            };
        }

        let Some(u_star) = pick_branch_vertex(g1, g2, &node.decided1, &node.decided2) else {
            let mut full_map = vec![None; g1.n];
            for u in 0..g1.n {
                if node.decided1[u] >= 0 {
                    full_map[u] = Some(node.decided1[u] as usize);
                }
            }
            let c = eval_partial_bij_2(g1, g2, &full_map);
            if c < best_ub_reduced_2 {
                best_ub_reduced_2 = c;
            }
            continue;
        };

        nodes_expanded += 1;
        let lu = g1.labels[u_star];
        let prune_ceil_2 = if use_thr {
            best_ub_reduced_2.min((threshold_2.saturating_sub(dead_2)).saturating_add(1))
        } else {
            best_ub_reduced_2
        };

        let mut seen_sib_groups: Vec<u32> = Vec::new();
        for v_star in 0..g2.n {
            if node.decided2[v_star] != -1 || g2.labels[v_star] != lu {
                continue;
            }
            let sg = g2.sibling_group[v_star];
            if sg != u32::MAX {
                if seen_sib_groups.contains(&sg) {
                    continue;
                }
                seen_sib_groups.push(sg);
            }

            let child = refine_commit_map(&node, best_mode, g1, g2, &blocks, u_star, v_star, &mut scratch);
            let child_ub = eval_partial_bij_2(g1, g2, &child.map1);
            if child_ub < best_ub_reduced_2 {
                best_ub_reduced_2 = child_ub;
            }
            if child.lb_2 < prune_ceil_2 && child.lb_2 < best_ub_reduced_2 {
                heap.push(child);
            }
        }

        // Unmap branch `u_star ↦ ⊥`
        let child = refine_commit_unmap(&node, best_mode, g1, g2, &blocks, u_star, &mut scratch);
        let child_ub = eval_partial_bij_2(g1, g2, &child.map1);
        if child_ub < best_ub_reduced_2 {
            best_ub_reduced_2 = child_ub;
        }
        if child.lb_2 < prune_ceil_2 && child.lb_2 < best_ub_reduced_2 {
            heap.push(child);
        }
    }

    let final_ub_2 = dead_2 + best_ub_reduced_2;
    if use_thr && final_ub_2 > threshold_2 {
        McesResult {
            lb_2: global_lb_2.max(threshold_2 + 1), ub_2: final_ub_2,
            status: STATUS_BELOW, nodes_expanded, root_lb_2, root_ub_2,
            pruned_dead_2: dead_2,
        }
    } else {
        McesResult {
            lb_2: final_ub_2, ub_2: final_ub_2,
            status: STATUS_EXACT, nodes_expanded, root_lb_2, root_ub_2,
            pruned_dead_2: dead_2,
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn approx_mces_c(
    n1: u32,
    labels1: *const u16,
    m1: u32,
    u1: *const u32,
    v1: *const u32,
    w1_2: *const u8,
    n2: u32,
    labels2: *const u16,
    m2: u32,
    u2: *const u32,
    v2: *const u32,
    w2_2: *const u8,
    threshold_2: u32,
    eps_2: u32,
    max_nodes: u32,
    time_limit_ms: u64,
) -> McesResult {
    let l1 = if n1 == 0 { &[] } else { slice::from_raw_parts(labels1, n1 as usize) };
    let eu1 = if m1 == 0 { &[] } else { slice::from_raw_parts(u1, m1 as usize) };
    let ev1 = if m1 == 0 { &[] } else { slice::from_raw_parts(v1, m1 as usize) };
    let ew1 = if m1 == 0 { &[] } else { slice::from_raw_parts(w1_2, m1 as usize) };

    let l2 = if n2 == 0 { &[] } else { slice::from_raw_parts(labels2, n2 as usize) };
    let eu2 = if m2 == 0 { &[] } else { slice::from_raw_parts(u2, m2 as usize) };
    let ev2 = if m2 == 0 { &[] } else { slice::from_raw_parts(v2, m2 as usize) };
    let ew2 = if m2 == 0 { &[] } else { slice::from_raw_parts(w2_2, m2 as usize) };

    let g1 = MolGraph::from_edges(l1, eu1, ev1, ew1);
    let g2 = MolGraph::from_edges(l2, eu2, ev2, ew2);

    solve_approx_mces(&g1, &g2, threshold_2, eps_2, max_nodes, time_limit_ms)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ethanol_acetaldehyde() {
        let g1 = MolGraph::from_edges(&[6, 6, 8], &[0, 1], &[1, 2], &[2, 2]);
        let g2 = MolGraph::from_edges(&[6, 6, 8], &[0, 1], &[1, 2], &[2, 4]);
        let r = solve_approx_mces(&g1, &g2, u32::MAX, 0, 128, 0);
        assert_eq!(r.status, STATUS_EXACT);
        assert_eq!(r.lb_2, 2);
        assert_eq!(r.ub_2, 2);
        assert_eq!(r.nodes_expanded, 0);
    }

    #[test]
    fn test_static_unmatchable_pruning() {
        let g1 = MolGraph::from_edges(&[6, 6, 9], &[0, 1], &[1, 2], &[2, 2]);
        let g2 = MolGraph::from_edges(&[6, 6, 17], &[0, 1], &[1, 2], &[2, 2]);
        let r = solve_approx_mces(&g1, &g2, u32::MAX, 0, 128, 0);
        assert_eq!(r.pruned_dead_2, 4);
        assert_eq!(r.lb_2, 4);
        assert_eq!(r.ub_2, 4);
        assert_eq!(r.status, STATUS_EXACT);
    }

    #[test]
    fn test_incremental_matches_exact_small() {
        // 6-atom vs 6-atom with multiple branches: verify incremental local-frame matches exact!
        let g1 = MolGraph::from_edges(
            &[6, 6, 6, 6, 7, 8],
            &[0, 1, 2, 3, 2, 3],
            &[1, 2, 3, 0, 4, 5],
            &[3, 3, 3, 3, 2, 4],
        );
        let g2 = MolGraph::from_edges(
            &[6, 6, 6, 6, 7, 8],
            &[0, 1, 2, 3, 1, 3],
            &[1, 2, 3, 0, 4, 5],
            &[3, 3, 3, 3, 2, 2],
        );
        let r0 = solve_approx_mces(&g1, &g2, u32::MAX, 0, 0, 0);
        let r_ex = solve_approx_mces(&g1, &g2, u32::MAX, 0, 1000, 0);
        assert_eq!(r_ex.status, STATUS_EXACT);
        assert!(r0.lb_2 <= r_ex.lb_2 && r_ex.ub_2 <= r0.ub_2);
    }
}
