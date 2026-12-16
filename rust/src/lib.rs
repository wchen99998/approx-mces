//! Native Rust implementation of the Lean-4-verified Approx-MCES solver (v0.3: Dual-Slack Lifting,
//! Incremental Dual-Warm-Start LAP & O(1) Reduced-Cost Variable Fixing).
//!
//! Directly implements the formally verified mechanisms from `ApproxMces/`:
//! 1. Exact Static Reduction (`ExactReduction.lean`):
//!    - Static unmatchable-edge pruning (`unmatchable_edge_pruning`)
//!    - Isolated-vertex elimination (`isolated_vertex_elimination`)
//!    - Exact element-block LAP factorization (`label_disjoint_factorization`)
//!    - Clamped `bound0` (`bound0_clamped_sound`) & degree `bound1`
//! 2. Generalized α-Split Star, Conditional Local-Frame & Antisymmetric Dual Bounds
//!    (`LocalFrameBound.lean`, `DualBounds.lean`):
//!    - Exact scaled `K_eff = 24` (`SCALE = 12 = lcm(1,2,3,4)`) integer grid (zero rounding loss)
//!    - Canonical square-LAP dual conversion (`square_dual_to_canonical`)
//!    - Monotone Dual-Slack Lifting / RLT-1 edge-consistency dual ascent (`antisym_potential_sound`,
//!      `dual_slack_lift_monotone`) at both root and internal anchor states
//!    - Exact even-parity rounding when all bond weights are integer (`w2` all even)
//!    - True O(k·n²) dual-warm-started incremental Hungarian (`incremental_dual_repair_feasible`)
//!    - O(1) Reduced-Cost / Dual-Slack Variable Fixing + domain-wipeout pruning
//! 3. Anytime Best-First Certified Refinement & Orbit Quotient (`ConvergentHierarchy.lean`):
//!    - Monotone two-sided sandwich `LB_t ≤ d_MCES ≤ UB_t` (`frontier_monotone_step`)
//!    - Exact terminal-sibling automorphism orbit pruning (`terminal_sibling_swap_is_aut`)
//!    - MRV / forced-fixing / regret-guided exact branching
//!    - Multi-seed connected oriented-edge BFS region-growing + ruin-and-recreate + 1-opt/2-opt primal UB

pub mod tanimoto_pool;
pub mod tanimoto;
pub mod smiles;
pub mod morgan;
pub mod scale_filter;

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::slice;
use std::time::Instant;

pub const STATUS_EXACT: i32 = 0;
pub const STATUS_BELOW: i32 = 1;
pub const STATUS_APPROX: i32 = 2;

/// Integer scaling factor over the `2 * d_2` grid (`K_eff = 2 * SCALE = 24`).
/// Chosen as `lcm(1, 2, 3, 4) = 12` so dividing reduced costs by `deg_res ∈ {1, 2, 3, 4}`
/// during Dual-Slack Lifting has zero truncation loss.
const SCALE: i64 = 12;
const K_EFF: i64 = 2 * SCALE; // 24 (i.e. 24 * d_2 = 48 * d)
const INF_I64: i64 = i64::MAX / 4;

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
    fn alpha(self, a: u16, b: u16) -> i64 {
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
    /// Directed edge id for each `(u, adj[u][k].0)` entry.
    pub dir_edge: Vec<Vec<usize>>,
    /// Reverse directed edge id `rev_edge[u->v] = v->u`.
    pub rev_edge: Vec<usize>,
    /// Total number of directed edges (`2 * m`).
    pub num_de: usize,
    /// True iff every edge has even doubled weight `w2 % 2 == 0` (no 0.5 / aromatic bonds).
    pub all_even: bool,
}

impl MolGraph {
    pub fn from_edges(labels: &[u16], edge_u: &[u32], edge_v: &[u32], edge_w2: &[u8]) -> Self {
        let n = labels.len();
        let mut w = vec![0u8; n * n];
        let mut adj = vec![Vec::new(); n];
        let mut dir_edge = vec![Vec::new(); n];
        let mut rev_edge = Vec::new();
        let mut total_w: u32 = 0;
        let mut all_even = true;

        for i in 0..edge_u.len() {
            let u = edge_u[i] as usize;
            let v = edge_v[i] as usize;
            let wt = edge_w2[i];
            if u < n && v < n && u != v && wt > 0 && w[u * n + v] == 0 {
                w[u * n + v] = wt;
                w[v * n + u] = wt;
                if wt % 2 != 0 {
                    all_even = false;
                }
                let id_uv = rev_edge.len();
                let id_vu = id_uv + 1;
                rev_edge.push(id_vu);
                rev_edge.push(id_uv);
                adj[u].push((v, wt));
                adj[v].push((u, wt));
                dir_edge[u].push(id_uv);
                dir_edge[v].push(id_vu);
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

        let num_de = rev_edge.len();
        MolGraph {
            n,
            labels: labels.to_vec(),
            w,
            adj,
            total_w,
            frags,
            sibling_group,
            dir_edge,
            rev_edge,
            num_de,
            all_even,
        }
    }

    #[inline(always)]
    pub fn weight(&self, u: usize, v: usize) -> u8 {
        self.w[u * self.n + v]
    }
}

/// Convert a scaled lower bound `obj_scaled` (at `K_EFF = 24` scale over `d_2`) to `d_2` units,
/// applying exact integer ceiling and optional even-parity rounding (`all_even`).
#[inline(always)]
fn scaled_to_lb2(obj_scaled: i64, all_even: bool) -> u32 {
    if obj_scaled <= 0 {
        return 0;
    }
    let mut lb = ((obj_scaled + K_EFF - 1) / K_EFF) as u32;
    if all_even && (lb & 1) == 1 {
        lb += 1;
    }
    lb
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

/// Clamped `bound0` (`bound0_clamped_sound`): unconditionally valid lower bound `≤ d_2`.
pub fn bound0_2(g1: &MolGraph, g2: &MolGraph) -> u32 {
    for u in 0..g1.n {
        for &(_, wt) in &g1.adj[u] {
            if wt < 2 {
                return 0;
            }
        }
    }
    for u in 0..g2.n {
        for &(_, wt) in &g2.adj[u] {
            if wt < 2 {
                return 0;
            }
        }
    }
    let mut counts: HashMap<u16, i32> = HashMap::new();
    for &l in &g1.labels {
        *counts.entry(l).or_insert(0) += 1;
    }
    for &l in &g2.labels {
        *counts.entry(l).or_insert(0) -= 1;
    }
    let (mut pos, mut neg) = (0i32, 0i32);
    for &c in counts.values() {
        if c > 0 {
            pos += c;
        } else if c < 0 {
            neg -= c;
        }
    }
    let f1 = (g1.frags as i32 - 1).max(0);
    let f2 = (g2.frags as i32 - 1).max(0);
    let raw = (((pos - f1).max(0) + (neg - f2).max(0)) as u32) * 2;
    raw.min(g1.total_w + g2.total_w)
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
        for i in 0..k {
            sum_2 += a[i].abs_diff(b[i]);
        }
        for i in k..a.len() {
            sum_2 += a[i];
        }
        for i in k..b.len() {
            sum_2 += b[i];
        }
    }
    (sum_2 + 1) / 2
}

/// Reusable zero-allocation scratch buffers for fresh, dual-warm-started, and incremental Hungarian LAP.
struct LapScratch {
    u: Vec<i64>,
    v: Vec<i64>,
    p: Vec<usize>,
    way: Vec<usize>,
    minv: Vec<i64>,
    used: Vec<bool>,
    row_matched: Vec<bool>,
    cost: Vec<i64>,
    assign: Vec<usize>,
    f1_block: Vec<usize>,
    f2_block: Vec<usize>,
    dirty_row: Vec<bool>,
    dirty_col: Vec<bool>,
}

impl LapScratch {
    fn new(max_n: usize) -> Self {
        let cap = max_n + 4;
        LapScratch {
            u: vec![0; cap],
            v: vec![0; cap],
            p: vec![0; cap],
            way: vec![0; cap],
            minv: vec![0; cap],
            used: vec![false; cap],
            row_matched: vec![false; cap],
            cost: vec![0; cap * cap],
            assign: vec![0; cap],
            f1_block: Vec::with_capacity(cap),
            f2_block: Vec::with_capacity(cap),
            dirty_row: vec![false; cap],
            dirty_col: vec![false; cap],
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
            self.row_matched.resize(cap, false);
            self.assign.resize(cap, 0);
            self.dirty_row.resize(cap, false);
            self.dirty_col.resize(cap, false);
        }
        if self.cost.len() < dim * dim {
            self.cost.resize(dim * dim, 0);
        }
    }

    #[inline]
    fn augment_row(&mut self, dim: usize, start_i: usize) {
        self.p[0] = start_i;
        let mut j0 = 0usize;
        self.minv[..=dim].fill(INF_I64);
        self.used[..=dim].fill(false);
        loop {
            self.used[j0] = true;
            let i0 = self.p[j0];
            let mut delta = INF_I64;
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

    /// Solve exact LAP from scratch on `self.cost[0..dim*dim]`.
    fn solve_in_place(&mut self, dim: usize) -> i64 {
        if dim == 0 {
            return 0;
        }
        self.u[..=dim].fill(0);
        self.v[..=dim].fill(0);
        self.p[..=dim].fill(0);
        self.way[..=dim].fill(0);

        for i in 1..=dim {
            self.augment_row(dim, i);
        }

        let mut obj = 0i64;
        for j in 1..=dim {
            if self.p[j] > 0 {
                self.assign[self.p[j] - 1] = j - 1;
            }
            obj += self.u[j] + self.v[j];
        }
        obj
    }

    /// Warm-started LAP when `self.u[1..=dim]` and `self.v[1..=dim]` are ALREADY dual-feasible
    /// for `self.cost[0..dim*dim]`, and `self.p[1..=dim]` holds a candidate matching.
    fn solve_warm_feasible(&mut self, dim: usize) -> i64 {
        if dim == 0 {
            return 0;
        }
        self.row_matched[..=dim].fill(false);
        for j in 1..=dim {
            let i = self.p[j];
            if i >= 1 && i <= dim && !self.row_matched[i] {
                if self.u[i] + self.v[j] == self.cost[(i - 1) * dim + (j - 1)] {
                    self.row_matched[i] = true;
                } else {
                    self.p[j] = 0;
                }
            } else {
                self.p[j] = 0;
            }
        }
        self.u[0] = 0;
        self.v[0] = 0;
        self.p[0] = 0;
        for i in 1..=dim {
            if !self.row_matched[i] {
                self.augment_row(dim, i);
            }
        }
        let mut obj = 0i64;
        for j in 1..=dim {
            if self.p[j] > 0 {
                self.assign[self.p[j] - 1] = j - 1;
            }
            obj += self.u[j] + self.v[j];
        }
        obj
    }

    /// True O(k·n²) incremental dual-warm-start LAP (`incremental_dual_repair_feasible`).
    /// Precondition: for all `(i, j)` with `!dirty_row[i] && !dirty_col[j]`,
    /// `u[i+1] + v[j+1] <= cost[i*dim + j]`, and `p[j+1] = i+1` (if clean) is tight.
    fn solve_warm_dirty(&mut self, dim: usize) -> i64 {
        if dim == 0 {
            return 0;
        }
        // Unmatch any edge touching a dirty row or dirty col
        for j in 0..dim {
            let i1 = self.p[j + 1];
            if i1 == 0 || i1 > dim || self.dirty_col[j] || self.dirty_row[i1 - 1] {
                self.p[j + 1] = 0;
            }
        }
        // Step 1: repair dirty rows `u'[i] = min_j (C'[i, j] - v[j])`
        for i in 0..dim {
            if self.dirty_row[i] {
                let row_off = i * dim;
                let mut mn = INF_I64;
                for j in 0..dim {
                    let val = self.cost[row_off + j] - self.v[j + 1];
                    if val < mn {
                        mn = val;
                    }
                }
                self.u[i + 1] = mn;
            }
        }
        // Step 2: repair dirty cols `v'[j] = min_i (C'[i, j] - u'[i])`
        for j in 0..dim {
            if self.dirty_col[j] {
                let mut mn = INF_I64;
                for i in 0..dim {
                    let val = self.cost[i * dim + j] - self.u[i + 1];
                    if val < mn {
                        mn = val;
                    }
                }
                self.v[j + 1] = mn;
            }
        }
        // Dual feasibility and tightness of clean matched pairs are now guaranteed!
        self.solve_warm_feasible(dim)
    }
}

/// Convert any dual-feasible square-LAP dual `(u_lap, v_lap)` to canonical `(alpha, beta)`
/// (`square_dual_to_canonical` with tightened audit shift):
/// `alpha[u] <= unmap1[u]`, `beta[v] <= unmap2[v]`, `alpha[u] + beta[v] <= C[u, v]`,
/// and `sum(alpha) + sum(beta) >= dual_obj` (exact equality at optimality!).
#[inline]
fn extract_canonical_duals(
    f1: &[usize],
    f2: &[usize],
    u_lap: &[i64], // 1-indexed slice `scratch.u[1..=dim]` passed as 0-indexed `0..dim`
    v_lap: &[i64], // 0-indexed `0..dim`
    unmap1_bnd: &[i64],
    unmap1_star: &[i64],
    unmap2_bnd: &[i64],
    unmap2_star: &[i64],
    alpha_d: &mut [i64],
    beta_d: &mut [i64],
) {
    let m1 = f1.len();
    let m2 = f2.len();
    let dim = m1.max(m2);
    if m1 > m2 {
        let mut s = i64::MIN;
        for d in m2..dim {
            if v_lap[d] > s {
                s = v_lap[d];
            }
        }
        for (j, &v) in f2.iter().enumerate() {
            let u2 = unmap2_bnd[v] + unmap2_star[v];
            let cand = v_lap[j] - u2;
            if cand > s {
                s = cand;
            }
        }
        for (i, &u) in f1.iter().enumerate() {
            alpha_d[u] = u_lap[i] + s;
        }
        for (j, &v) in f2.iter().enumerate() {
            beta_d[v] = v_lap[j] - s;
        }
    } else if m1 < m2 {
        let mut s = i64::MIN;
        for d in m1..dim {
            if u_lap[d] > s {
                s = u_lap[d];
            }
        }
        for (i, &u) in f1.iter().enumerate() {
            let u1 = unmap1_bnd[u] + unmap1_star[u];
            let cand = u_lap[i] - u1;
            if cand > s {
                s = cand;
            }
        }
        for (i, &u) in f1.iter().enumerate() {
            alpha_d[u] = u_lap[i] - s;
        }
        for (j, &v) in f2.iter().enumerate() {
            beta_d[v] = v_lap[j] + s;
        }
    } else {
        let mut s = i64::MIN;
        for (j, &v) in f2.iter().enumerate() {
            let u2 = unmap2_bnd[v] + unmap2_star[v];
            let cand = v_lap[j] - u2;
            if cand > s {
                s = cand;
            }
        }
        for (i, &u) in f1.iter().enumerate() {
            alpha_d[u] = u_lap[i] + s;
        }
        for (j, &v) in f2.iter().enumerate() {
            beta_d[v] = v_lap[j] - s;
        }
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
        for &l in &g1.labels {
            elems.push(l);
        }
        for &l in &g2.labels {
            elems.push(l);
        }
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
        ElementBlocks {
            elems,
            v1_by_elem,
            v2_by_elem,
            elem_of_v1,
            elem_of_v2,
        }
    }
}

/// Blazing-fast exact 3×3 min-assignment helper on stack.
#[inline(always)]
fn min_assign_3x3(m: &[[i64; 3]; 3]) -> i64 {
    let a = m[0][0] + (m[1][1] + m[2][2]).min(m[1][2] + m[2][1]);
    let b = m[0][1] + (m[1][0] + m[2][2]).min(m[1][2] + m[2][0]);
    let c = m[0][2] + (m[1][0] + m[2][1]).min(m[1][1] + m[2][0]);
    a.min(b).min(c)
}

/// Blazing-fast exact 4×4 min-assignment helper on stack (4 calls to 3×3 = 24 sums, zero heap!).
#[inline(always)]
fn min_assign_4x4(m: &[[i64; 4]; 4]) -> i64 {
    let mut best = i64::MAX;
    for j0 in 0..4 {
        let mut sub = [[0i64; 3]; 3];
        for r in 0..3 {
            let mut c_out = 0;
            for c in 0..4 {
                if c != j0 {
                    sub[r][c_out] = m[r + 1][c];
                    c_out += 1;
                }
            }
        }
        let val = m[0][j0] + min_assign_3x3(&sub);
        if val < best {
            best = val;
        }
    }
    best
}

/// Exact residual mini-star LAP cost `star_λ(u, v)` at `SCALE = 12` scale for ANY anchor state `ρ`
/// and ANY antisymmetric potential `lambda` (`lambda.is_empty()` fast-path for `λ = 0`).
/// Stack-specialized for `max(d1, d2) ≤ 4` (covers 99.9% of organic atoms with zero heap allocs!).
#[inline]
fn solve_mini_star_res(
    sw: SplitMode,
    g1: &MolGraph,
    g2: &MolGraph,
    decided1: &[i32],
    decided2: &[i32],
    u: usize,
    v: usize,
    lambda: &[i32],
    mini: &mut LapScratch,
) -> i64 {
    let lu = g1.labels[u];
    let adj1 = &g1.adj[u];
    let adj2 = &g2.adj[v];
    let de1s = &g1.dir_edge[u];
    let de2s = &g2.dir_edge[v];

    // Fast stack collection for degrees <= 8 (almost all atoms)
    let mut n1_idx = [0usize; 8];
    let mut n1_lbl = [0u16; 8];
    let mut n1_w = [0u8; 8];
    let mut n1_de = [0usize; 8];
    let mut u1 = [0i64; 8];
    let mut d1 = 0usize;

    let mut n2_lbl = [0u16; 8];
    let mut n2_w = [0u8; 8];
    let mut n2_de = [0usize; 8];
    let mut u2 = [0i64; 8];
    let mut d2 = 0usize;

    if adj1.len() <= 8 && adj2.len() <= 8 {
        for k in 0..adj1.len() {
            let (x, w1) = adj1[k];
            if decided1[x] == -2 {
                let lx = g1.labels[x];
                n1_idx[d1] = x;
                n1_lbl[d1] = lx;
                n1_w[d1] = w1;
                n1_de[d1] = de1s[k];
                u1[d1] = SCALE * sw.alpha(lu, lx) * (w1 as i64);
                d1 += 1;
            }
        }
        for k in 0..adj2.len() {
            let (y, w2) = adj2[k];
            if decided2[y] == -1 {
                let ly = g2.labels[y];
                n2_lbl[d2] = ly;
                n2_w[d2] = w2;
                n2_de[d2] = de2s[k];
                u2[d2] = SCALE * sw.alpha(lu, ly) * (w2 as i64);
                d2 += 1;
            }
        }

        if d1 == 0 && d2 == 0 {
            return 0;
        }
        if d1 == 0 {
            let mut s = 0i64;
            for j in 0..d2 {
                s += u2[j];
            }
            return s;
        }
        if d2 == 0 {
            let mut s = 0i64;
            for i in 0..d1 {
                s += u1[i];
            }
            return s;
        }

        let has_lam = !lambda.is_empty();
        let num_de2 = g2.num_de;
        let dim = d1.max(d2);

        if dim <= 3 {
            let mut m = [[0i64; 3]; 3];
            for i in 0..d1 {
                let lx = n1_lbl[i];
                let w1 = n1_w[i] as i64;
                let a = sw.alpha(lu, lx);
                let de1_off = n1_de[i] * num_de2;
                for j in 0..d2 {
                    let ub = u1[i] + u2[j];
                    if n2_lbl[j] == lx {
                        let base = SCALE * a * (w1 - n2_w[j] as i64).abs();
                        let c = if has_lam {
                            base + lambda[de1_off + n2_de[j]] as i64
                        } else {
                            base
                        };
                        m[i][j] = c.min(ub);
                    } else {
                        m[i][j] = ub;
                    }
                }
                for j in d2..dim {
                    m[i][j] = u1[i];
                }
            }
            for i in d1..dim {
                for j in 0..d2 {
                    m[i][j] = u2[j];
                }
            }
            return match dim {
                1 => m[0][0],
                2 => (m[0][0] + m[1][1]).min(m[0][1] + m[1][0]),
                3 => min_assign_3x3(&m),
                _ => unreachable!(),
            };
        }

        if dim == 4 {
            let mut m = [[0i64; 4]; 4];
            for i in 0..d1 {
                let lx = n1_lbl[i];
                let w1 = n1_w[i] as i64;
                let a = sw.alpha(lu, lx);
                let de1_off = n1_de[i] * num_de2;
                for j in 0..d2 {
                    let ub = u1[i] + u2[j];
                    if n2_lbl[j] == lx {
                        let base = SCALE * a * (w1 - n2_w[j] as i64).abs();
                        let c = if has_lam {
                            base + lambda[de1_off + n2_de[j]] as i64
                        } else {
                            base
                        };
                        m[i][j] = c.min(ub);
                    } else {
                        m[i][j] = ub;
                    }
                }
                for j in d2..4 {
                    m[i][j] = u1[i];
                }
            }
            for i in d1..4 {
                for j in 0..d2 {
                    m[i][j] = u2[j];
                }
            }
            return min_assign_4x4(&m);
        }

        // 5 <= dim <= 8
        mini.ensure(dim);
        for i in 0..d1 {
            let lx = n1_lbl[i];
            let w1 = n1_w[i] as i64;
            let a = sw.alpha(lu, lx);
            let de1_off = n1_de[i] * num_de2;
            for j in 0..d2 {
                let ub = u1[i] + u2[j];
                if n2_lbl[j] == lx {
                    let base = SCALE * a * (w1 - n2_w[j] as i64).abs();
                    let c = if has_lam {
                        base + lambda[de1_off + n2_de[j]] as i64
                    } else {
                        base
                    };
                    mini.cost[i * dim + j] = c.min(ub);
                } else {
                    mini.cost[i * dim + j] = ub;
                }
            }
            for j in d2..dim {
                mini.cost[i * dim + j] = u1[i];
            }
        }
        for i in d1..dim {
            for j in 0..d2 {
                mini.cost[i * dim + j] = u2[j];
            }
        }
        let _ = n1_idx;
        return mini.solve_in_place(dim);
    }

    // General fallback for high-degree vertices (> 8)
    let mut f1_nbs: Vec<(u16, u8, usize, i64)> = Vec::new();
    for k in 0..adj1.len() {
        let (x, w1) = adj1[k];
        if decided1[x] == -2 {
            let lx = g1.labels[x];
            f1_nbs.push((lx, w1, de1s[k], SCALE * sw.alpha(lu, lx) * (w1 as i64)));
        }
    }
    let mut f2_nbs: Vec<(u16, u8, usize, i64)> = Vec::new();
    for k in 0..adj2.len() {
        let (y, w2) = adj2[k];
        if decided2[y] == -1 {
            let ly = g2.labels[y];
            f2_nbs.push((ly, w2, de2s[k], SCALE * sw.alpha(lu, ly) * (w2 as i64)));
        }
    }
    let (fd1, fd2) = (f1_nbs.len(), f2_nbs.len());
    if fd1 == 0 && fd2 == 0 {
        return 0;
    }
    if fd1 == 0 {
        return f2_nbs.iter().map(|x| x.3).sum();
    }
    if fd2 == 0 {
        return f1_nbs.iter().map(|x| x.3).sum();
    }
    let dim = fd1.max(fd2);
    let has_lam = !lambda.is_empty();
    let num_de2 = g2.num_de;
    mini.ensure(dim);
    for i in 0..fd1 {
        let (lx, w1, de1, u1i) = f1_nbs[i];
        let a = sw.alpha(lu, lx);
        let de1_off = de1 * num_de2;
        for j in 0..fd2 {
            let (ly, w2, de2, u2j) = f2_nbs[j];
            let ub = u1i + u2j;
            if ly == lx {
                let base = SCALE * a * (w1 as i64 - w2 as i64).abs();
                let c = if has_lam {
                    base + lambda[de1_off + de2] as i64
                } else {
                    base
                };
                mini.cost[i * dim + j] = c.min(ub);
            } else {
                mini.cost[i * dim + j] = ub;
            }
        }
        for j in fd2..dim {
            mini.cost[i * dim + j] = u1i;
        }
    }
    for i in fd1..dim {
        for j in 0..fd2 {
            mini.cost[i * dim + j] = f2_nbs[j].3;
        }
    }
    mini.solve_in_place(dim)
}

#[inline]
fn alpha_wdeg_res_scaled(sw: SplitMode, g: &MolGraph, decided: &[i32], free_val: i32, u: usize) -> i64 {
    let lu = g.labels[u];
    let mut s = 0i64;
    for &(x, wt) in &g.adj[u] {
        if decided[x] == free_val {
            s += SCALE * sw.alpha(lu, g.labels[x]) * (wt as i64);
        }
    }
    s
}

/// Compact pre-sorted residual 1-hop star for O(deg) Hardy-Littlewood-Pólya merge (`λ = 0`).
#[derive(Clone)]
struct SortedStar {
    inline: [(u16, u8); 8],
    len: usize,
    overflow: Vec<(u16, u8)>,
}

impl SortedStar {
    #[inline]
    fn from_residual(g: &MolGraph, decided: &[i32], free_val: i32, u: usize) -> Self {
        let adj = &g.adj[u];
        if adj.len() <= 8 {
            let mut inline = [(0u16, 0u8); 8];
            let mut len = 0usize;
            for &(x, wt) in adj {
                if decided[x] == free_val {
                    inline[len] = (g.labels[x], wt);
                    len += 1;
                }
            }
            // Insertion sort by (label ASC, weight DESC) — ~5 instructions for organic deg <= 4!
            for i in 1..len {
                let key = inline[i];
                let mut j = i;
                while j > 0
                    && (inline[j - 1].0 > key.0
                        || (inline[j - 1].0 == key.0 && inline[j - 1].1 < key.1))
                {
                    inline[j] = inline[j - 1];
                    j -= 1;
                }
                inline[j] = key;
            }
            SortedStar {
                inline,
                len,
                overflow: Vec::new(),
            }
        } else {
            let mut ov = Vec::with_capacity(adj.len());
            for &(x, wt) in adj {
                if decided[x] == free_val {
                    ov.push((g.labels[x], wt));
                }
            }
            ov.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
            let len = ov.len();
            SortedStar {
                inline: [(0, 0); 8],
                len,
                overflow: ov,
            }
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[(u16, u8)] {
        if self.overflow.is_empty() {
            &self.inline[..self.len]
        } else {
            &self.overflow
        }
    }
}

/// Exact `λ = 0` residual star cost at `SCALE = 12` via pre-sorted Hardy-Littlewood-Pólya merge
/// (`rearrangement_l1_optimal_desc` in `ExactArithmetic.lean`).
#[inline]
fn opt_star_merged_clean(sw: SplitMode, lu: u16, s1: &[(u16, u8)], s2: &[(u16, u8)]) -> i64 {
    let (n1, n2) = (s1.len(), s2.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mut cost = 0i64;
    while i < n1 || j < n2 {
        let cur_lbl = if i < n1 && (j >= n2 || s1[i].0 <= s2[j].0) {
            s1[i].0
        } else {
            s2[j].0
        };
        let a = sw.alpha(lu, cur_lbl);
        let i0 = i;
        while i < n1 && s1[i].0 == cur_lbl {
            i += 1;
        }
        let j0 = j;
        while j < n2 && s2[j].0 == cur_lbl {
            j += 1;
        }
        if a == 0 {
            continue;
        }
        let (len1, len2) = (i - i0, j - j0);
        let k = len1.min(len2);
        let mut block_diff = 0i64;
        for t in 0..k {
            block_diff += (s1[i0 + t].1 as i64 - s2[j0 + t].1 as i64).abs();
        }
        for t in k..len1 {
            block_diff += s1[i0 + t].1 as i64;
        }
        for t in k..len2 {
            block_diff += s2[j0 + t].1 as i64;
        }
        cost += SCALE * a * block_diff;
    }
    cost
}

/// Separation-Logic Local-Frame Cached Node (`λ = 0` clean frame) with Canonical Duals
/// and Incremental LAP Warm-Start.
#[derive(Clone)]
struct LocalFrameNode {
    lb_2: u32,
    lb_scaled: i64,
    raw_lb_scaled: i64,
    depth: u16,
    int_cost_scaled: i64,
    decided1: Vec<i32>,
    decided2: Vec<i32>,
    /// Flat `n1 * n2` boundary pair cost (at `SCALE` scale).
    bnd_pair: Vec<i32>,
    /// Flat `n1 * n2` clean (`λ = 0`) residual star cost (at `SCALE` scale).
    star_pair: Vec<i32>,
    /// Per-vertex boundary & residual star unmap costs (at `SCALE` scale).
    unmap1_bnd: Vec<i64>,
    unmap1_star: Vec<i64>,
    unmap2_bnd: Vec<i64>,
    unmap2_star: Vec<i64>,
    /// Cached exact LAP objective per element block (at `SCALE` scale).
    block_lb: Vec<i64>,
    /// Cached square-LAP duals and column matching per block for O(k·n²) incremental warm-start.
    block_u: Vec<Vec<i64>>,
    block_v: Vec<Vec<i64>>,
    block_p: Vec<Vec<usize>>,
    /// Canonical partial-assignment duals `(alpha_d[u], beta_d[v])` for O(1) reduced-cost fixing!
    alpha_d: Vec<i64>,
    beta_d: Vec<i64>,
    /// Cached stitched global assignment from block LAPs.
    map1: Vec<Option<usize>>,
}

impl LocalFrameNode {
    #[inline(always)]
    fn cell_eff(&self, g2_n: usize, u: usize, v: usize) -> i64 {
        let raw = self.bnd_pair[u * g2_n + v] as i64 + self.star_pair[u * g2_n + v] as i64;
        let cap = (self.unmap1_bnd[u] + self.unmap1_star[u])
            + (self.unmap2_bnd[v] + self.unmap2_star[v]);
        raw.min(cap)
    }

    #[inline(always)]
    fn rc_map(&self, g2_n: usize, u: usize, v: usize) -> i64 {
        (self.cell_eff(g2_n, u, v) - self.alpha_d[u] - self.beta_d[v]).max(0)
    }

    #[inline(always)]
    fn rc_unmap(&self, u: usize) -> i64 {
        ((self.unmap1_bnd[u] + self.unmap1_star[u]) - self.alpha_d[u]).max(0)
    }
}

impl PartialEq for LocalFrameNode {
    fn eq(&self, other: &Self) -> bool {
        self.lb_scaled == other.lb_scaled && self.depth == other.depth
    }
}
impl Eq for LocalFrameNode {}

impl Ord for LocalFrameNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lb_scaled
            .cmp(&self.lb_scaled)
            .then_with(|| self.depth.cmp(&other.depth))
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
    all_even: bool,
    scratch: &mut LapScratch,
) -> LocalFrameNode {
    let decided1 = vec![-2i32; g1.n];
    let decided2 = vec![-1i32; g2.n];
    let bnd_pair = vec![0i32; g1.n * g2.n];
    let mut star_pair = vec![0i32; g1.n * g2.n];
    let unmap1_bnd = vec![0i64; g1.n];
    let mut unmap1_star = vec![0i64; g1.n];
    let unmap2_bnd = vec![0i64; g2.n];
    let mut unmap2_star = vec![0i64; g2.n];

    let stars1: Vec<SortedStar> = (0..g1.n)
        .map(|u| SortedStar::from_residual(g1, &decided1, -2, u))
        .collect();
    let stars2: Vec<SortedStar> = (0..g2.n)
        .map(|v| SortedStar::from_residual(g2, &decided2, -1, v))
        .collect();

    for u in 0..g1.n {
        unmap1_star[u] = alpha_wdeg_res_scaled(sw, g1, &decided1, -2, u);
    }
    for v in 0..g2.n {
        unmap2_star[v] = alpha_wdeg_res_scaled(sw, g2, &decided2, -1, v);
    }

    let nb = blocks.elems.len();
    let mut block_lb = vec![0i64; nb];
    let mut block_u = vec![Vec::new(); nb];
    let mut block_v = vec![Vec::new(); nb];
    let mut block_p = vec![Vec::new(); nb];
    let mut alpha_d = vec![0i64; g1.n];
    let mut beta_d = vec![0i64; g2.n];
    let mut map1 = vec![None; g1.n];
    let mut total_scaled = 0i64;

    for bidx in 0..nb {
        let v1s = &blocks.v1_by_elem[bidx];
        let v2s = &blocks.v2_by_elem[bidx];
        let (m1, m2) = (v1s.len(), v2s.len());
        if m1 == 0 && m2 == 0 {
            continue;
        }
        if m1 == 0 {
            let mut s = 0i64;
            for &v in v2s {
                beta_d[v] = unmap2_star[v];
                s += unmap2_star[v];
            }
            block_lb[bidx] = s;
            total_scaled += s;
            continue;
        }
        if m2 == 0 {
            let mut s = 0i64;
            for &u in v1s {
                alpha_d[u] = unmap1_star[u];
                s += unmap1_star[u];
            }
            block_lb[bidx] = s;
            total_scaled += s;
            continue;
        }

        let lu = blocks.elems[bidx];
        let dim = m1.max(m2);
        scratch.ensure(dim);
        for (i, &u) in v1s.iter().enumerate() {
            let u1 = unmap1_star[u];
            let s1 = stars1[u].as_slice();
            let row_off = u * g2.n;
            for (j, &v) in v2s.iter().enumerate() {
                let st = opt_star_merged_clean(sw, lu, s1, stars2[v].as_slice());
                star_pair[row_off + v] = st as i32;
                let cap = u1 + unmap2_star[v];
                scratch.cost[i * dim + j] = st.min(cap);
            }
            for j in m2..dim {
                scratch.cost[i * dim + j] = u1;
            }
        }
        for i in m1..dim {
            for (j, &v) in v2s.iter().enumerate() {
                scratch.cost[i * dim + j] = unmap2_star[v];
            }
        }

        let bmin = scratch.solve_in_place(dim);
        block_lb[bidx] = bmin;
        block_u[bidx] = scratch.u[1..=dim].to_vec();
        block_v[bidx] = scratch.v[1..=dim].to_vec();
        block_p[bidx] = scratch.p[1..=dim].to_vec();
        extract_canonical_duals(
            v1s,
            v2s,
            &block_u[bidx],
            &block_v[bidx],
            &unmap1_bnd,
            &unmap1_star,
            &unmap2_bnd,
            &unmap2_star,
            &mut alpha_d,
            &mut beta_d,
        );
        total_scaled += bmin;
        for (i, &u) in v1s.iter().enumerate() {
            let j = scratch.assign[i];
            if j < m2 {
                map1[u] = Some(v2s[j]);
            }
        }
    }

    LocalFrameNode {
        lb_2: scaled_to_lb2(total_scaled, all_even),
        lb_scaled: total_scaled,
        raw_lb_scaled: total_scaled,
        depth: 0,
        int_cost_scaled: 0,
        decided1,
        decided2,
        bnd_pair,
        star_pair,
        unmap1_bnd,
        unmap1_star,
        unmap2_bnd,
        unmap2_star,
        block_lb,
        block_u,
        block_v,
        block_p,
        alpha_d,
        beta_d,
        map1,
    }
}

/// Reusable zero-allocation scratch for Non-Polluting Monotone Dual-Slack Lifting Probes
/// (`antisym_potential_sound` + `dual_slack_lift_monotone`).
#[derive(Clone)]
struct LiftScratch {
    lam: Vec<i32>,
    touched_lam: Vec<usize>,
    star_pair: Vec<i32>,
    alpha_d: Vec<i64>,
    beta_d: Vec<i64>,
    block_lb: Vec<i64>,
    block_p: Vec<Vec<usize>>,
    dirty_block: Vec<bool>,
    dirty_v1: Vec<bool>,
    dirty_v2: Vec<bool>,
    map1: Vec<Option<usize>>,
    raw_lb_scaled: i64,
    lb_scaled: i64,
    lb_2: u32,
}

impl LiftScratch {
    fn new(g1: &MolGraph, g2: &MolGraph, blocks: &ElementBlocks) -> Self {
        let nb = blocks.elems.len();
        LiftScratch {
            lam: vec![0i32; g1.num_de * g2.num_de],
            touched_lam: Vec::with_capacity(256),
            star_pair: vec![0i32; g1.n * g2.n],
            alpha_d: vec![0i64; g1.n],
            beta_d: vec![0i64; g2.n],
            block_lb: vec![0i64; nb],
            block_p: vec![Vec::new(); nb],
            dirty_block: vec![false; nb],
            dirty_v1: vec![false; g1.n],
            dirty_v2: vec![false; g2.n],
            map1: vec![None; g1.n],
            raw_lb_scaled: 0,
            lb_scaled: 0,
            lb_2: 0,
        }
    }

    #[inline(always)]
    fn cell_eff(&self, base: &LocalFrameNode, g2_n: usize, u: usize, v: usize) -> i64 {
        let idx = u * g2_n + v;
        let raw = base.bnd_pair[idx] as i64 + self.star_pair[idx] as i64;
        let cap = (base.unmap1_bnd[u] + base.unmap1_star[u])
            + (base.unmap2_bnd[v] + base.unmap2_star[v]);
        raw.min(cap)
    }

    #[inline(always)]
    fn rc_map(&self, base: &LocalFrameNode, g2_n: usize, u: usize, v: usize) -> i64 {
        (self.cell_eff(base, g2_n, u, v) - self.alpha_d[u] - self.beta_d[v]).max(0)
    }

    #[inline(always)]
    fn rc_unmap(&self, base: &LocalFrameNode, u: usize) -> i64 {
        ((base.unmap1_bnd[u] + base.unmap1_star[u]) - self.alpha_d[u]).max(0)
    }

    /// Reset `self` from clean `base` node in O(n1*n2 + #touched_lam) with ZERO heap allocations
    /// and run `rounds` of monotone Dual-Slack Lifting!
    fn run_from_node(
        &mut self,
        base: &LocalFrameNode,
        sw: SplitMode,
        g1: &MolGraph,
        g2: &MolGraph,
        blocks: &ElementBlocks,
        all_even: bool,
        rounds: u32,
        stop_lb_2: u32,
        scratch: &mut LapScratch,
        mini: &mut LapScratch,
    ) {
        // Sparse O(#touched) reset of `lam`
        if self.touched_lam.len() * 4 >= self.lam.len() {
            self.lam.fill(0);
        } else {
            for &idx in &self.touched_lam {
                self.lam[idx] = 0;
            }
        }
        self.touched_lam.clear();

        self.star_pair.copy_from_slice(&base.star_pair);
        self.alpha_d.copy_from_slice(&base.alpha_d);
        self.beta_d.copy_from_slice(&base.beta_d);
        self.block_lb.copy_from_slice(&base.block_lb);
        for bidx in 0..blocks.elems.len() {
            self.block_p[bidx].clear();
            self.block_p[bidx].extend_from_slice(&base.block_p[bidx]);
        }
        self.map1.copy_from_slice(&base.map1);
        self.raw_lb_scaled = base.raw_lb_scaled;
        self.lb_scaled = base.lb_scaled;
        self.lb_2 = base.lb_2;

        self.continue_rounds(base, sw, g1, g2, blocks, all_even, rounds, stop_lb_2, scratch, mini);
    }

    /// Continue `rounds` more rounds of monotone Dual-Slack Lifting from current `self.lam` state.
    fn continue_rounds(
        &mut self,
        base: &LocalFrameNode,
        sw: SplitMode,
        g1: &MolGraph,
        g2: &MolGraph,
        blocks: &ElementBlocks,
        all_even: bool,
        rounds: u32,
        stop_lb_2: u32,
        scratch: &mut LapScratch,
        mini: &mut LapScratch,
    ) {
        if rounds == 0 || g1.num_de == 0 || g2.num_de == 0 {
            return;
        }
        let num_de2 = g2.num_de;
        let nb = blocks.elems.len();
        let decided1 = &base.decided1;
        let decided2 = &base.decided2;
        let bnd_pair = &base.bnd_pair;
        let unmap1_bnd = &base.unmap1_bnd;
        let unmap1_star = &base.unmap1_star;
        let unmap2_bnd = &base.unmap2_bnd;
        let unmap2_star = &base.unmap2_star;
        let mut stale = 0u32;

        for _round in 0..rounds {
            if self.lb_2 >= stop_lb_2 {
                break;
            }
            let prev_raw = self.raw_lb_scaled;
            self.dirty_block.fill(false);
            self.dirty_v1.fill(false);
            self.dirty_v2.fill(false);
            let mut any_push = false;

            for bidx in 0..nb {
                let v1s = &blocks.v1_by_elem[bidx];
                let v2s = &blocks.v2_by_elem[bidx];
                if v1s.is_empty() || v2s.is_empty() {
                    continue;
                }
                for &x in v1s {
                    if decided1[x] != -2 {
                        continue;
                    }
                    let adj_x = &g1.adj[x];
                    if adj_x.is_empty() {
                        continue;
                    }
                    let de_x = &g1.dir_edge[x];
                    let u1x = unmap1_bnd[x] + unmap1_star[x];
                    let ax = self.alpha_d[x];
                    for &y in v2s {
                        if decided2[y] != -1 {
                            continue;
                        }
                        let adj_y = &g2.adj[y];
                        if adj_y.is_empty() {
                            continue;
                        }
                        let idx_xy = x * g2.n + y;
                        let c_xy = (bnd_pair[idx_xy] as i64 + self.star_pair[idx_xy] as i64)
                            .min(u1x + unmap2_bnd[y] + unmap2_star[y]);
                        let rc = c_xy - ax - self.beta_d[y];
                        if rc <= 0 {
                            continue;
                        }

                        let mut c1 = 0i64;
                        for &(u, _) in adj_x {
                            if decided1[u] == -2 {
                                let lu = g1.labels[u];
                                if adj_y.iter().any(|&(v, _)| decided2[v] == -1 && g2.labels[v] == lu) {
                                    c1 += 1;
                                }
                            }
                        }
                        if c1 == 0 {
                            continue;
                        }
                        let mut c2 = 0i64;
                        for &(v, _) in adj_y {
                            if decided2[v] == -1 {
                                let lv = g2.labels[v];
                                if adj_x.iter().any(|&(u, _)| decided1[u] == -2 && g1.labels[u] == lv) {
                                    c2 += 1;
                                }
                            }
                        }
                        let k = c1.min(c2);
                        let delta = rc / k;
                        if delta <= 0 {
                            continue;
                        }

                        any_push = true;
                        self.dirty_v1[x] = true;
                        self.dirty_v2[y] = true;
                        self.dirty_block[bidx] = true;

                        let de_y = &g2.dir_edge[y];
                        for ix in 0..adj_x.len() {
                            let u = adj_x[ix].0;
                            if decided1[u] != -2 {
                                continue;
                            }
                            let lu = g1.labels[u];
                            let de_xu = de_x[ix];
                            let de_ux = g1.rev_edge[de_xu];
                            let mut touched_u = false;
                            for iy in 0..adj_y.len() {
                                let v = adj_y[iy].0;
                                if decided2[v] != -1 || g2.labels[v] != lu {
                                    continue;
                                }
                                let de_yv = de_y[iy];
                                let de_vy = g2.rev_edge[de_yv];
                                let idx_p = de_ux * num_de2 + de_vy;
                                let idx_m = de_xu * num_de2 + de_yv;
                                if self.lam[idx_p] == 0 {
                                    self.touched_lam.push(idx_p);
                                }
                                if self.lam[idx_m] == 0 {
                                    self.touched_lam.push(idx_m);
                                }
                                self.lam[idx_p] += delta as i32;
                                self.lam[idx_m] -= delta as i32;
                                self.dirty_v2[v] = true;
                                touched_u = true;
                            }
                            if touched_u {
                                self.dirty_v1[u] = true;
                                self.dirty_block[blocks.elem_of_v1[u]] = true;
                            }
                        }
                    }
                }
            }

            if !any_push {
                break;
            }

            for bidx in 0..nb {
                if !self.dirty_block[bidx] {
                    continue;
                }
                scratch.f1_block.clear();
                for &u in &blocks.v1_by_elem[bidx] {
                    if decided1[u] == -2 {
                        scratch.f1_block.push(u);
                    }
                }
                scratch.f2_block.clear();
                for &v in &blocks.v2_by_elem[bidx] {
                    if decided2[v] == -1 {
                        scratch.f2_block.push(v);
                    }
                }
                let (m1, m2) = (scratch.f1_block.len(), scratch.f2_block.len());
                if m1 == 0 || m2 == 0 {
                    continue;
                }
                let dim = m1.max(m2);
                scratch.ensure(dim);

                for i in 0..m1 {
                    let u = scratch.f1_block[i];
                    let d1_u = self.dirty_v1[u];
                    let u1 = unmap1_bnd[u] + unmap1_star[u];
                    let row_off = u * g2.n;
                    for j in 0..m2 {
                        let v = scratch.f2_block[j];
                        let idx = row_off + v;
                        if d1_u || self.dirty_v2[v] {
                            self.star_pair[idx] = solve_mini_star_res(
                                sw, g1, g2, decided1, decided2, u, v, &self.lam, mini,
                            ) as i32;
                        }
                        let u2 = unmap2_bnd[v] + unmap2_star[v];
                        scratch.cost[i * dim + j] =
                            (bnd_pair[idx] as i64 + self.star_pair[idx] as i64).min(u1 + u2);
                    }
                    for j in m2..dim {
                        scratch.cost[i * dim + j] = u1;
                    }
                }
                for i in m1..dim {
                    for j in 0..m2 {
                        let v = scratch.f2_block[j];
                        scratch.cost[i * dim + j] = unmap2_bnd[v] + unmap2_star[v];
                    }
                }

                // Warm-start from canonical `(alpha_d, beta_d)` (100% dual-feasible!)
                scratch.u[0] = 0;
                scratch.v[0] = 0;
                for i in 0..m1 {
                    scratch.u[i + 1] = self.alpha_d[scratch.f1_block[i]];
                }
                for i in m1..dim {
                    scratch.u[i + 1] = 0;
                }
                for j in 0..m2 {
                    scratch.v[j + 1] = self.beta_d[scratch.f2_block[j]];
                }
                for j in m2..dim {
                    scratch.v[j + 1] = 0;
                }
                if self.block_p[bidx].len() == dim {
                    scratch.p[1..=dim].copy_from_slice(&self.block_p[bidx]);
                } else {
                    scratch.p[1..=dim].fill(0);
                }

                let bmin = scratch.solve_warm_feasible(dim);
                self.block_lb[bidx] = bmin;
                self.block_p[bidx].resize(dim, 0);
                self.block_p[bidx].copy_from_slice(&scratch.p[1..=dim]);

                extract_canonical_duals(
                    &scratch.f1_block,
                    &scratch.f2_block,
                    &scratch.u[1..=dim],
                    &scratch.v[1..=dim],
                    unmap1_bnd,
                    unmap1_star,
                    unmap2_bnd,
                    unmap2_star,
                    &mut self.alpha_d,
                    &mut self.beta_d,
                );
                for i in 0..m1 {
                    let u = scratch.f1_block[i];
                    let j = scratch.assign[i];
                    self.map1[u] = if j < m2 { Some(scratch.f2_block[j]) } else { None };
                }
            }

            let mut total_scaled = base.int_cost_scaled;
            for &b in &self.block_lb {
                total_scaled += b;
            }
            debug_assert!(
                total_scaled >= prev_raw,
                "Dual-slack lift violated monotonicity: {} < {}",
                total_scaled,
                prev_raw
            );
            self.raw_lb_scaled = total_scaled;
            if total_scaled > self.lb_scaled {
                self.lb_scaled = total_scaled;
                self.lb_2 = scaled_to_lb2(self.lb_scaled, all_even);
                stale = 0;
            } else {
                stale += 1;
                if stale >= 2 {
                    break;
                }
            }
        }
    }
}

/// Incremental child creation for `u_star ↦ v_star` using `local_frame_matrix_invariance`
/// and true O(k·n²) dual-warm-started incremental Hungarian (`incremental_dual_repair_feasible`)!
fn refine_commit_map(
    parent: &LocalFrameNode,
    sw: SplitMode,
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    u_star: usize,
    v_star: usize,
    rc_floor_scaled: i64,
    all_even: bool,
    scratch: &mut LapScratch,
) -> LocalFrameNode {
    let mut child = parent.clone();
    child.decided1[u_star] = v_star as i32;
    child.decided2[v_star] = u_star as i32;
    child.depth += 1;
    child.int_cost_scaled += parent.bnd_pair[u_star * g2.n + v_star] as i64;
    child.map1[u_star] = Some(v_star);

    let mut dirty1 = vec![false; g1.n];
    let mut dirty2 = vec![false; g2.n];
    let mut dirty_block = vec![false; blocks.elems.len()];

    let star_bidx = blocks.elem_of_v1[u_star];
    dirty_block[star_bidx] = true;

    let lu = g1.labels[u_star];
    let lv = g2.labels[v_star];

    for &(x, w1) in &g1.adj[u_star] {
        if child.decided1[x] == -2 {
            dirty1[x] = true;
            dirty_block[blocks.elem_of_v1[x]] = true;
            child.unmap1_bnd[x] += SCALE * 2 * (w1 as i64);
            child.unmap1_star[x] -= SCALE * sw.alpha(g1.labels[x], lu) * (w1 as i64);
        }
    }
    for &(y, w2) in &g2.adj[v_star] {
        if child.decided2[y] == -1 {
            dirty2[y] = true;
            dirty_block[blocks.elem_of_v2[y]] = true;
            child.unmap2_bnd[y] += SCALE * 2 * (w2 as i64);
            child.unmap2_star[y] -= SCALE * sw.alpha(g2.labels[y], lv) * (w2 as i64);
        }
    }

    for bidx in 0..blocks.elems.len() {
        if !dirty_block[bidx] {
            continue;
        }
        // Build child free lists (and find removed positions in parent if `bidx == star_bidx`)
        scratch.f1_block.clear();
        let mut rem_i = usize::MAX;
        let mut p_idx = 0usize;
        for &u in &blocks.v1_by_elem[bidx] {
            if parent.decided1[u] == -2 {
                if u == u_star {
                    rem_i = p_idx;
                } else {
                    scratch.f1_block.push(u);
                    child.map1[u] = None;
                }
                p_idx += 1;
            }
        }
        scratch.f2_block.clear();
        let mut rem_j = usize::MAX;
        let mut q_idx = 0usize;
        for &v in &blocks.v2_by_elem[bidx] {
            if parent.decided2[v] == -1 {
                if v == v_star {
                    rem_j = q_idx;
                } else {
                    scratch.f2_block.push(v);
                }
                q_idx += 1;
            }
        }
        let m1 = scratch.f1_block.len();
        let m2 = scratch.f2_block.len();
        if m1 == 0 && m2 == 0 {
            child.block_lb[bidx] = 0;
            child.block_u[bidx].clear();
            child.block_v[bidx].clear();
            child.block_p[bidx].clear();
            continue;
        }
        if m1 == 0 {
            let mut s = 0i64;
            for &v in &scratch.f2_block {
                let u2 = child.unmap2_bnd[v] + child.unmap2_star[v];
                child.beta_d[v] = u2;
                s += u2;
            }
            child.block_lb[bidx] = s;
            child.block_u[bidx].clear();
            child.block_v[bidx].clear();
            child.block_p[bidx].clear();
            continue;
        }
        if m2 == 0 {
            let mut s = 0i64;
            for &u in &scratch.f1_block {
                let u1 = child.unmap1_bnd[u] + child.unmap1_star[u];
                child.alpha_d[u] = u1;
                s += u1;
            }
            child.block_lb[bidx] = s;
            child.block_u[bidx].clear();
            child.block_v[bidx].clear();
            child.block_p[bidx].clear();
            continue;
        }

        // Pre-sort residual stars ONCE per vertex in dirty block (O(m1+m2) instead of O(k*(m1+m2)))!
        let any_d1 = scratch.f1_block.iter().any(|&u| dirty1[u]);
        let any_d2 = scratch.f2_block.iter().any(|&v| dirty2[v]);
        let stars1: Vec<Option<SortedStar>> = if any_d1 || any_d2 {
            scratch
                .f1_block
                .iter()
                .map(|&u| {
                    if dirty1[u] || any_d2 {
                        Some(SortedStar::from_residual(g1, &child.decided1, -2, u))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let stars2: Vec<Option<SortedStar>> = if any_d1 || any_d2 {
            scratch
                .f2_block
                .iter()
                .map(|&v| {
                    if dirty2[v] || any_d1 {
                        Some(SortedStar::from_residual(g2, &child.decided2, -1, v))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let blk_lbl = blocks.elems[bidx];
        let dim = m1.max(m2);
        scratch.ensure(dim);
        for i in 0..m1 {
            let u = scratch.f1_block[i];
            let d1_u = dirty1[u];
            let w1 = if d1_u { g1.weight(u_star, u) as i64 } else { 0 };
            let u1_cost = child.unmap1_bnd[u] + child.unmap1_star[u];
            let row_off = u * g2.n;
            let s1_opt = if any_d1 || any_d2 { stars1[i].as_ref() } else { None };
            for j in 0..m2 {
                let v = scratch.f2_block[j];
                let idx = row_off + v;
                if d1_u || dirty2[v] {
                    let w2 = if dirty2[v] { g2.weight(v_star, v) as i64 } else { 0 };
                    child.bnd_pair[idx] += (SCALE * 2 * (w1 - w2).abs()) as i32;
                    let s1 = s1_opt.unwrap().as_slice();
                    let s2 = stars2[j].as_ref().unwrap().as_slice();
                    child.star_pair[idx] = opt_star_merged_clean(sw, blk_lbl, s1, s2) as i32;
                }
                let u2_cost = child.unmap2_bnd[v] + child.unmap2_star[v];
                scratch.cost[i * dim + j] =
                    (child.bnd_pair[idx] as i64 + child.star_pair[idx] as i64).min(u1_cost + u2_cost);
            }
            for j in m2..dim {
                scratch.cost[i * dim + j] = u1_cost;
            }
        }
        for i in m1..dim {
            for j in 0..m2 {
                let v = scratch.f2_block[j];
                scratch.cost[i * dim + j] = child.unmap2_bnd[v] + child.unmap2_star[v];
            }
        }

        // Solve dirty block via O(k·n²) dual-warm-started incremental Hungarian when dim > 4!
        let can_warm = dim > 4
            && ((bidx != star_bidx && parent.block_u[bidx].len() == dim)
                || (bidx == star_bidx
                    && rem_i != usize::MAX
                    && rem_j != usize::MAX
                    && parent.block_u[bidx].len() == dim + 1));

        let bmin = if can_warm {
            let pu = &parent.block_u[bidx];
            let pv = &parent.block_v[bidx];
            let pp = &parent.block_p[bidx];
            scratch.dirty_row[..dim].fill(false);
            scratch.dirty_col[..dim].fill(false);
            for i in 0..m1 {
                scratch.dirty_row[i] = dirty1[scratch.f1_block[i]];
            }
            for j in 0..m2 {
                scratch.dirty_col[j] = dirty2[scratch.f2_block[j]];
            }
            if bidx != star_bidx {
                scratch.u[1..=dim].copy_from_slice(pu);
                scratch.v[1..=dim].copy_from_slice(pv);
                scratch.p[1..=dim].copy_from_slice(pp);
            } else {
                for i in 0..dim {
                    let old_i = if i < rem_i { i } else { i + 1 };
                    scratch.u[i + 1] = pu[old_i];
                }
                for j in 0..dim {
                    let old_j = if j < rem_j { j } else { j + 1 };
                    scratch.v[j + 1] = pv[old_j];
                    let old_i1 = pp[old_j];
                    if old_i1 > 0 {
                        let old_i = old_i1 - 1;
                        if old_i != rem_i {
                            let new_i = if old_i < rem_i { old_i } else { old_i - 1 };
                            scratch.p[j + 1] = new_i + 1;
                        } else {
                            scratch.p[j + 1] = 0;
                        }
                    } else {
                        scratch.p[j + 1] = 0;
                    }
                }
            }
            scratch.solve_warm_dirty(dim)
        } else {
            scratch.solve_in_place(dim)
        };

        child.block_lb[bidx] = bmin;
        child.block_u[bidx].resize(dim, 0);
        child.block_u[bidx].copy_from_slice(&scratch.u[1..=dim]);
        child.block_v[bidx].resize(dim, 0);
        child.block_v[bidx].copy_from_slice(&scratch.v[1..=dim]);
        child.block_p[bidx].resize(dim, 0);
        child.block_p[bidx].copy_from_slice(&scratch.p[1..=dim]);

        extract_canonical_duals(
            &scratch.f1_block,
            &scratch.f2_block,
            &child.block_u[bidx],
            &child.block_v[bidx],
            &child.unmap1_bnd,
            &child.unmap1_star,
            &child.unmap2_bnd,
            &child.unmap2_star,
            &mut child.alpha_d,
            &mut child.beta_d,
        );
        for i in 0..m1 {
            let j = scratch.assign[i];
            if j < m2 {
                child.map1[scratch.f1_block[i]] = Some(scratch.f2_block[j]);
            }
        }
    }

    let mut total_scaled = child.int_cost_scaled;
    for &b in &child.block_lb {
        total_scaled += b;
    }
    debug_assert!(
        total_scaled >= parent.raw_lb_scaled,
        "Unlifted map commit violated monotonicity: {} < {}",
        total_scaled,
        parent.raw_lb_scaled
    );
    child.raw_lb_scaled = total_scaled;
    // Sound max of proven child LBs: child's own LAP bound, parent's LB, and parent's RC bound!
    child.lb_scaled = total_scaled.max(parent.lb_scaled).max(rc_floor_scaled);
    child.lb_2 = scaled_to_lb2(child.lb_scaled, all_even);
    child
}

/// Incremental child creation for `u_star ↦ ⊥` using `local_frame_matrix_invariance`
/// and true O(k·n²) dual-warm-started incremental Hungarian!
fn refine_commit_unmap(
    parent: &LocalFrameNode,
    sw: SplitMode,
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    u_star: usize,
    rc_floor_scaled: i64,
    all_even: bool,
    scratch: &mut LapScratch,
) -> LocalFrameNode {
    let mut child = parent.clone();
    child.decided1[u_star] = -1;
    child.depth += 1;
    child.map1[u_star] = None;

    let mut delta_int = 0i64;
    for &(x, w1) in &g1.adj[u_star] {
        if parent.decided1[x] != -1 {
            delta_int += SCALE * 2 * (w1 as i64);
        }
    }
    child.int_cost_scaled += delta_int;

    let mut dirty1 = vec![false; g1.n];
    let mut dirty_block = vec![false; blocks.elems.len()];
    let star_bidx = blocks.elem_of_v1[u_star];
    dirty_block[star_bidx] = true;

    let lu = g1.labels[u_star];
    for &(x, w1) in &g1.adj[u_star] {
        if child.decided1[x] == -2 {
            dirty1[x] = true;
            dirty_block[blocks.elem_of_v1[x]] = true;
            child.unmap1_star[x] -= SCALE * sw.alpha(g1.labels[x], lu) * (w1 as i64);
        }
    }

    for bidx in 0..blocks.elems.len() {
        if !dirty_block[bidx] {
            continue;
        }
        scratch.f1_block.clear();
        let mut rem_i = usize::MAX;
        let mut p_idx = 0usize;
        for &u in &blocks.v1_by_elem[bidx] {
            if parent.decided1[u] == -2 {
                if u == u_star {
                    rem_i = p_idx;
                } else {
                    scratch.f1_block.push(u);
                    child.map1[u] = None;
                }
                p_idx += 1;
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
            child.block_u[bidx].clear();
            child.block_v[bidx].clear();
            child.block_p[bidx].clear();
            continue;
        }
        if m1 == 0 {
            let mut s = 0i64;
            for &v in &scratch.f2_block {
                let u2 = child.unmap2_bnd[v] + child.unmap2_star[v];
                child.beta_d[v] = u2;
                s += u2;
            }
            child.block_lb[bidx] = s;
            child.block_u[bidx].clear();
            child.block_v[bidx].clear();
            child.block_p[bidx].clear();
            continue;
        }
        if m2 == 0 {
            let mut s = 0i64;
            for &u in &scratch.f1_block {
                let u1 = child.unmap1_bnd[u] + child.unmap1_star[u];
                child.alpha_d[u] = u1;
                s += u1;
            }
            child.block_lb[bidx] = s;
            child.block_u[bidx].clear();
            child.block_v[bidx].clear();
            child.block_p[bidx].clear();
            continue;
        }

        let any_d1 = scratch.f1_block.iter().any(|&u| dirty1[u]);
        let stars2: Vec<SortedStar> = if any_d1 {
            scratch
                .f2_block
                .iter()
                .map(|&v| SortedStar::from_residual(g2, &child.decided2, -1, v))
                .collect()
        } else {
            Vec::new()
        };

        let blk_lbl = blocks.elems[bidx];
        let dim = m1.max(m2);
        scratch.ensure(dim);
        for i in 0..m1 {
            let u = scratch.f1_block[i];
            let d1_u = dirty1[u];
            let u1_cost = child.unmap1_bnd[u] + child.unmap1_star[u];
            let row_off = u * g2.n;
            let s1_opt = if d1_u {
                Some(SortedStar::from_residual(g1, &child.decided1, -2, u))
            } else {
                None
            };
            for j in 0..m2 {
                let v = scratch.f2_block[j];
                let idx = row_off + v;
                if d1_u {
                    let s1 = s1_opt.as_ref().unwrap().as_slice();
                    let s2 = stars2[j].as_slice();
                    child.star_pair[idx] = opt_star_merged_clean(sw, blk_lbl, s1, s2) as i32;
                }
                let u2_cost = child.unmap2_bnd[v] + child.unmap2_star[v];
                scratch.cost[i * dim + j] =
                    (child.bnd_pair[idx] as i64 + child.star_pair[idx] as i64).min(u1_cost + u2_cost);
            }
            for j in m2..dim {
                scratch.cost[i * dim + j] = u1_cost;
            }
        }
        for i in m1..dim {
            for j in 0..m2 {
                let v = scratch.f2_block[j];
                scratch.cost[i * dim + j] = child.unmap2_bnd[v] + child.unmap2_star[v];
            }
        }

        let m1_p = if bidx == star_bidx { m1 + 1 } else { m1 };
        let dim_p = m1_p.max(m2);
        let can_warm = dim > 4
            && parent.block_u[bidx].len() == dim_p
            && (bidx != star_bidx || rem_i != usize::MAX);

        let bmin = if can_warm {
            let pu = &parent.block_u[bidx];
            let pv = &parent.block_v[bidx];
            let pp = &parent.block_p[bidx];
            scratch.dirty_row[..dim].fill(false);
            scratch.dirty_col[..dim].fill(false);
            for i in 0..m1 {
                scratch.dirty_row[i] = dirty1[scratch.f1_block[i]];
            }
            if bidx != star_bidx {
                scratch.u[1..=dim].copy_from_slice(pu);
                scratch.v[1..=dim].copy_from_slice(pv);
                scratch.p[1..=dim].copy_from_slice(pp);
            } else if m1_p > m2 {
                // dim = dim_p - 1: row rem_i dropped, last dummy col (dim_p - 1) dropped!
                for i in 0..dim {
                    let old_i = if i < rem_i { i } else { i + 1 };
                    scratch.u[i + 1] = pu[old_i];
                }
                for j in 0..dim {
                    scratch.v[j + 1] = pv[j];
                    let old_i1 = pp[j];
                    if old_i1 > 0 {
                        let old_i = old_i1 - 1;
                        if old_i != rem_i {
                            let new_i = if old_i < rem_i { old_i } else { old_i - 1 };
                            scratch.p[j + 1] = new_i + 1;
                        } else {
                            scratch.p[j + 1] = 0;
                        }
                    } else {
                        scratch.p[j + 1] = 0;
                    }
                }
            } else {
                // m1_p <= m2 => dim == dim_p: real rows shift left, row m1 becomes new dummy row!
                for i in 0..m1 {
                    let old_i = if i < rem_i { i } else { i + 1 };
                    scratch.u[i + 1] = pu[old_i];
                }
                scratch.u[m1 + 1] = 0;
                scratch.dirty_row[m1] = true;
                for i in (m1 + 1)..dim {
                    scratch.u[i + 1] = pu[i];
                }
                for j in 0..dim {
                    scratch.v[j + 1] = pv[j];
                    let old_i1 = pp[j];
                    if old_i1 > 0 {
                        let old_i = old_i1 - 1;
                        if old_i == rem_i {
                            scratch.p[j + 1] = 0;
                        } else if old_i < rem_i {
                            scratch.p[j + 1] = old_i + 1;
                        } else if old_i < m1_p {
                            scratch.p[j + 1] = old_i; // shifted left by 1
                        } else {
                            // old dummy row stays at same index (m1 + 1..dim)
                            scratch.p[j + 1] = old_i + 1;
                        }
                    } else {
                        scratch.p[j + 1] = 0;
                    }
                }
            }
            scratch.solve_warm_dirty(dim)
        } else {
            scratch.solve_in_place(dim)
        };

        child.block_lb[bidx] = bmin;
        child.block_u[bidx].resize(dim, 0);
        child.block_u[bidx].copy_from_slice(&scratch.u[1..=dim]);
        child.block_v[bidx].resize(dim, 0);
        child.block_v[bidx].copy_from_slice(&scratch.v[1..=dim]);
        child.block_p[bidx].resize(dim, 0);
        child.block_p[bidx].copy_from_slice(&scratch.p[1..=dim]);

        extract_canonical_duals(
            &scratch.f1_block,
            &scratch.f2_block,
            &child.block_u[bidx],
            &child.block_v[bidx],
            &child.unmap1_bnd,
            &child.unmap1_star,
            &child.unmap2_bnd,
            &child.unmap2_star,
            &mut child.alpha_d,
            &mut child.beta_d,
        );
        for i in 0..m1 {
            let j = scratch.assign[i];
            if j < m2 {
                child.map1[scratch.f1_block[i]] = Some(scratch.f2_block[j]);
            }
        }
    }

    let mut total_scaled = child.int_cost_scaled;
    for &b in &child.block_lb {
        total_scaled += b;
    }
    debug_assert!(
        total_scaled >= parent.raw_lb_scaled,
        "Unlifted unmap commit violated monotonicity: {} < {}",
        total_scaled,
        parent.raw_lb_scaled
    );
    child.raw_lb_scaled = total_scaled;
    child.lb_scaled = total_scaled.max(parent.lb_scaled).max(rc_floor_scaled);
    child.lb_2 = scaled_to_lb2(child.lb_scaled, all_even);
    child
}

// ---------------------------------------------------------------------------
// Supercharged Sound Primal Heuristics (every candidate evaluated via `eval_partial_bij_2`)
// ---------------------------------------------------------------------------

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

fn wl_primal_seed(
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    guide_cost: &[i64],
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
                let mut score: i64 = guide_cost[u * g2.n + v];
                if wl1[2][u] == wl2[2][v] {
                    score -= 10_000;
                } else if wl1[1][u] == wl2[1][v] {
                    score -= 3_000;
                } else if wl1[0][u] == wl2[0][v] {
                    score -= 500;
                }
                scratch.cost[i * dim + j] = score;
            }
            for j in m2..dim {
                scratch.cost[i * dim + j] = 1_000;
            }
        }
        for i in m1..dim {
            for j in 0..dim {
                scratch.cost[i * dim + j] = 1_000;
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

/// Fast 1-opt (relocate to free `v2`) + 2-opt (swap two `u1`s in same element block) local search.
fn local_search_1_2_opt(
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    map1: &mut [Option<usize>],
    max_passes: usize,
) -> u32 {
    let mut used2 = vec![false; g2.n];
    for &opt in map1.iter() {
        if let Some(v) = opt {
            used2[v] = true;
        }
    }
    let mut cost = eval_partial_bij_2(g1, g2, map1);

    for _pass in 0..max_passes {
        let mut improved = false;
        // 1-opt relocate: move u to any free v of same element (or unmap if cur_ov == 0? keep mapped)
        for bidx in 0..blocks.elems.len() {
            let v1s = &blocks.v1_by_elem[bidx];
            let v2s = &blocks.v2_by_elem[bidx];
            if v1s.is_empty() || v2s.is_empty() {
                continue;
            }
            for &u in v1s {
                let cur_v = map1[u];
                let cur_ov = if let Some(v) = cur_v {
                    let mut s = 0i32;
                    for &(nb, w1) in &g1.adj[u] {
                        if let Some(vnb) = map1[nb] {
                            let w2 = g2.weight(v, vnb);
                            if w2 > 0 {
                                s += w1.min(w2) as i32;
                            }
                        }
                    }
                    s
                } else {
                    0
                };
                let mut best_v = cur_v;
                let mut best_ov = cur_ov;
                for &v in v2s {
                    if used2[v] {
                        continue;
                    }
                    let mut s = 0i32;
                    for &(nb, w1) in &g1.adj[u] {
                        if let Some(vnb) = map1[nb] {
                            let w2 = g2.weight(v, vnb);
                            if w2 > 0 {
                                s += w1.min(w2) as i32;
                            }
                        }
                    }
                    if s > best_ov {
                        best_ov = s;
                        best_v = Some(v);
                    }
                }
                if best_ov > cur_ov {
                    if let Some(old_v) = cur_v {
                        used2[old_v] = false;
                    }
                    if let Some(new_v) = best_v {
                        used2[new_v] = true;
                    }
                    map1[u] = best_v;
                    cost -= (2 * (best_ov - cur_ov)) as u32;
                    improved = true;
                }
            }

            // 2-opt swap within element block
            if v1s.len() < 2 {
                continue;
            }
            for a_idx in 0..v1s.len() {
                let u1 = v1s[a_idx];
                for b_idx in (a_idx + 1)..v1s.len() {
                    let u2 = v1s[b_idx];
                    let v1_opt = map1[u1];
                    let v2_opt = map1[u2];
                    if v1_opt == v2_opt {
                        continue;
                    }
                    let edge_ov = |u: usize, vo: Option<usize>, ou: usize, ovo: Option<usize>| -> i32 {
                        let mut ov = 0i32;
                        if let Some(v) = vo {
                            for &(nb, w1) in &g1.adj[u] {
                                let vnb_opt = if nb == ou { ovo } else { map1[nb] };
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
                        map1[u1] = v2_opt;
                        map1[u2] = v1_opt;
                        cost -= (2 * (after - before)) as u32;
                        improved = true;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
    cost
}

/// Damped boundary-guided LAP polish + 1-opt/2-opt local search.
fn primal_lap_polish(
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
    let mut prev_rewards = vec![0i64; g1.n * g2.n];

    for r in 0..rounds {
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
                    let idx = u * g2.n + v;
                    let blended = if r == 0 {
                        reward * 16
                    } else {
                        reward * 12 + prev_rewards[idx] * 4
                    };
                    prev_rewards[idx] = reward;
                    scratch.cost[i * dim + j] = -blended;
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

    best_cost = local_search_1_2_opt(g1, g2, blocks, &mut best_map, 6);
    (best_cost, best_map)
}

/// Connected BFS Region-Growing completion from ANY valid partial mapping `map1`.
/// Prioritizes ring-closing vertices (≥ 2 mapped neighbors) and newly-matched bond weight,
/// breaking ties by low lifted guide cost `guide_cost[u, v]`!
fn greedy_grow_from_partial(
    g1: &MolGraph,
    g2: &MolGraph,
    map1: &mut [Option<usize>],
    guide_cost: &[i64],
    prefer_exact_bond: bool,
) {
    let mut used2 = vec![false; g2.n];
    let mut in_frontier = vec![false; g1.n];
    let mut frontier = Vec::with_capacity(g1.n);

    for u in 0..g1.n {
        if let Some(v) = map1[u] {
            used2[v] = true;
        }
    }
    for u in 0..g1.n {
        if map1[u].is_some() {
            for &(nb, _) in &g1.adj[u] {
                if map1[nb].is_none() && !in_frontier[nb] {
                    in_frontier[nb] = true;
                    frontier.push(nb);
                }
            }
        }
    }

    loop {
        // Grow current connected frontier until exhausted
        while !frontier.is_empty() {
            let mut best_score = i64::MIN;
            let mut best_pair = None;
            for &u in &frontier {
                if map1[u].is_some() {
                    continue;
                }
                let lu = g1.labels[u];
                for &(nb, _) in &g1.adj[u] {
                    if let Some(vnb) = map1[nb] {
                        for &(v, _) in &g2.adj[vnb] {
                            if used2[v] || g2.labels[v] != lu {
                                continue;
                            }
                            let mut gain = 0i64;
                            let mut matched_edges = 0i64;
                            let mut exact_cnt = 0i64;
                            for &(nb2, w1) in &g1.adj[u] {
                                if let Some(vnb2) = map1[nb2] {
                                    let w2 = g2.weight(v, vnb2);
                                    if w2 > 0 {
                                        gain += w1.min(w2) as i64;
                                        matched_edges += 1;
                                        if w1 == w2 {
                                            exact_cnt += 1;
                                        }
                                    }
                                }
                            }
                            if gain > 0 {
                                // Ring-closing bonus (`matched_edges >= 2`) locks polycyclic rings cleanly!
                                let ring_bonus = if matched_edges >= 2 { 500_000 } else { 0 };
                                let exact_bonus = if prefer_exact_bond { exact_cnt * 20_000 } else { 0 };
                                let sc = gain * 1_000_000 + ring_bonus + exact_bonus - guide_cost[u * g2.n + v];
                                if sc > best_score {
                                    best_score = sc;
                                    best_pair = Some((u, v));
                                }
                            }
                        }
                    }
                }
            }
            let Some((u, v)) = best_pair else { break };
            map1[u] = Some(v);
            used2[v] = true;
            for &(nb, _) in &g1.adj[u] {
                if map1[nb].is_none() && !in_frontier[nb] {
                    in_frontier[nb] = true;
                    frontier.push(nb);
                }
            }
        }

        // Seed next disconnected component from best unmatched edge pair (u0-u1, v0-v1)
        let mut best_edge_seed = None;
        let mut best_sc = i64::MAX;
        for u in 0..g1.n {
            if map1[u].is_some() {
                continue;
            }
            let lu = g1.labels[u];
            if !g1.adj[u].iter().any(|&(nb, _)| map1[nb].is_none()) {
                continue;
            }
            for v in 0..g2.n {
                if used2[v] || g2.labels[v] != lu {
                    continue;
                }
                let c = guide_cost[u * g2.n + v];
                if c < best_sc {
                    best_sc = c;
                    best_edge_seed = Some((u, v));
                }
            }
        }
        let Some((su, sv)) = best_edge_seed else { break };
        map1[su] = Some(sv);
        used2[sv] = true;
        frontier.clear();
        in_frontier.fill(false);
        for &(nb, _) in &g1.adj[su] {
            if map1[nb].is_none() {
                in_frontier[nb] = true;
                frontier.push(nb);
            }
        }
    }
}

/// Ruin-and-Recreate: keep the largest connected component of matched edges in `best_map`,
/// clear the rest, re-grow connectedly, and polish with 1-opt/2-opt!
fn ruin_and_recreate(
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    best_map: &[Option<usize>],
    guide_cost: &[i64],
) -> (u32, Vec<Option<usize>>) {
    // Build matched-edge components
    let mut comp = vec![usize::MAX; g1.n];
    let mut best_comp_id = usize::MAX;
    let mut best_comp_weight = 0u32;
    let mut cur_id = 0usize;
    let mut stack = Vec::new();

    for start in 0..g1.n {
        if comp[start] != usize::MAX || best_map[start].is_none() {
            continue;
        }
        let mut cw = 0u32;
        comp[start] = cur_id;
        stack.push(start);
        while let Some(u) = stack.pop() {
            let vu = best_map[u].unwrap();
            for &(nb, w1) in &g1.adj[u] {
                if let Some(vnb) = best_map[nb] {
                    let w2 = g2.weight(vu, vnb);
                    if w2 > 0 {
                        cw += w1.min(w2) as u32;
                        if comp[nb] == usize::MAX {
                            comp[nb] = cur_id;
                            stack.push(nb);
                        }
                    }
                }
            }
        }
        if cw > best_comp_weight {
            best_comp_weight = cw;
            best_comp_id = cur_id;
        }
        cur_id += 1;
    }

    if best_comp_id == usize::MAX {
        return (eval_partial_bij_2(g1, g2, best_map), best_map.to_vec());
    }

    // Keep vertices in the largest matched component that have full or >= 2 matched edges
    let mut partial = vec![None; g1.n];
    let mut kept = 0usize;
    for u in 0..g1.n {
        if comp[u] == best_comp_id {
            if let Some(vu) = best_map[u] {
                let mut mdeg = 0usize;
                for &(nb, _) in &g1.adj[u] {
                    if let Some(vnb) = best_map[nb] {
                        if g2.weight(vu, vnb) > 0 {
                            mdeg += 1;
                        }
                    }
                }
                if mdeg >= 2 || mdeg == g1.adj[u].len() {
                    partial[u] = Some(vu);
                    kept += 1;
                }
            }
        }
    }
    if kept == 0 || kept == g1.n {
        return (eval_partial_bij_2(g1, g2, best_map), best_map.to_vec());
    }
    greedy_grow_from_partial(g1, g2, &mut partial, guide_cost, true);
    let c = local_search_1_2_opt(g1, g2, blocks, &mut partial, 6);
    (c, partial)
}

/// Comprehensive multi-seed root primal UB solver (lifted-LAP + clean-LAP + WL + oriented-edge
/// BFS grow + ruin-and-recreate + 1-opt/2-opt). Every candidate is verified via `eval_partial_bij_2`.
fn root_primal_ub(
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    clean_root: &LocalFrameNode,
    lift_probe: Option<&LiftScratch>,
    symm_star: &[i32],
    dead_2: u32,
    global_lb_2: u32,
    scratch: &mut LapScratch,
) -> (u32, Vec<Option<usize>>) {
    // Clean guide: unpolluted 1-hop symmetric star + mild reduced-cost preference (avoids λ-artifacts!)
    let mut guide = vec![0i64; g1.n * g2.n];
    for u in 0..g1.n {
        for v in 0..g2.n {
            let idx = u * g2.n + v;
            let rc = match lift_probe {
                Some(pr) => pr.rc_map(clean_root, g2.n, u, v),
                None => clean_root.rc_map(g2.n, u, v),
            };
            guide[idx] = symm_star[idx] as i64 + (rc >> 2);
        }
    }

    let lifted_map = match lift_probe {
        Some(pr) => pr.map1.as_slice(),
        None => clean_root.map1.as_slice(),
    };
    let clean_map = clean_root.map1.as_slice();

    // 1. Lifted-LAP seed + clean-LAP seed + damped LAP + 1-opt/2-opt polish
    let (mut best_ub, mut best_map) = primal_lap_polish(g1, g2, blocks, lifted_map, 4, scratch);
    if dead_2 + best_ub <= global_lb_2 {
        return (best_ub, best_map);
    }
    if clean_map != lifted_map {
        let (ub_c, map_c) = primal_lap_polish(g1, g2, blocks, clean_map, 4, scratch);
        if ub_c < best_ub {
            best_ub = ub_c;
            best_map = map_c;
            if dead_2 + best_ub <= global_lb_2 {
                return (best_ub, best_map);
            }
        }
    }

    // 2. 3-round 1-WL seed + polish
    let wl1 = wl_primal_seed(g1, g2, blocks, &guide, scratch);
    let (ub_wl, map_wl) = primal_lap_polish(g1, g2, blocks, &wl1, 4, scratch);
    if ub_wl < best_ub {
        best_ub = ub_wl;
        best_map = map_wl;
        if dead_2 + best_ub <= global_lb_2 {
            return (best_ub, best_map);
        }
    }

    // 3. Oriented-Edge BFS Region Grow (crushes polycyclic aromatics & large scaffolds!)
    let mut edge_seeds: Vec<(i64, usize, usize, usize, usize)> = Vec::new();
    for u0 in 0..g1.n {
        let lu0 = g1.labels[u0];
        let d_u0 = g1.adj[u0].len();
        if d_u0 == 0 {
            continue;
        }
        let mut cand_v0: Vec<usize> = Vec::with_capacity(4);
        if let Some(v) = lifted_map[u0] {
            cand_v0.push(v);
        }
        if let Some(v) = clean_map[u0] {
            if !cand_v0.contains(&v) {
                cand_v0.push(v);
            }
        }
        let mut best_v0 = None;
        let mut best_c0 = i64::MAX;
        for &v in &blocks.v2_by_elem[blocks.elem_of_v1[u0]] {
            if !cand_v0.contains(&v) {
                let c = guide[u0 * g2.n + v];
                if c < best_c0 {
                    best_c0 = c;
                    best_v0 = Some(v);
                }
            }
        }
        if let Some(v) = best_v0 {
            cand_v0.push(v);
        }
        if d_u0 >= 3 {
            for &v in &blocks.v2_by_elem[blocks.elem_of_v1[u0]] {
                if g2.adj[v].len() >= 3 && !cand_v0.contains(&v) {
                    cand_v0.push(v);
                    if cand_v0.len() >= 4 {
                        break;
                    }
                }
            }
        }

        for &v0 in &cand_v0 {
            let deg_bonus = (d_u0.min(g2.adj[v0].len()) as i64) * 120;
            let bridge_bonus = if d_u0 >= 3 && g2.adj[v0].len() >= 3 { 200 } else { 0 };
            let hetero_bonus = if lu0 != 6 { 100 } else { 0 };
            let &(u1, w1) = g1.adj[u0]
                .iter()
                .max_by_key(|&&(nb, w)| (g1.adj[nb].len() >= 3, w, g1.adj[nb].len()))
                .unwrap();
            let lu1 = g1.labels[u1];
            for &(v1, w2) in &g2.adj[v0] {
                if g2.labels[v1] != lu1 {
                    continue;
                }
                let exact_b = if w1 == w2 { 80 } else { 0 };
                let sc = guide[u0 * g2.n + v0] + guide[u1 * g2.n + v1]
                    - deg_bonus
                    - bridge_bonus
                    - hetero_bonus
                    - exact_b;
                edge_seeds.push((sc, u0, v0, u1, v1));
            }
        }
    }
    edge_seeds.sort_unstable_by_key(|x| x.0);

    let mut per_u0_cnt = vec![0u8; g1.n];
    let mut tried = 0usize;
    let max_seeds = if g1.n >= 24 { 20 } else { 14 };
    let mut work_map = vec![None; g1.n];

    for &(_, u0, v0, u1, v1) in &edge_seeds {
        if per_u0_cnt[u0] >= 3 {
            continue;
        }
        per_u0_cnt[u0] += 1;
        work_map.fill(None);
        work_map[u0] = Some(v0);
        work_map[u1] = Some(v1);
        greedy_grow_from_partial(g1, g2, &mut work_map, &guide, tried % 2 == 0);
        let raw_c = eval_partial_bij_2(g1, g2, &work_map);
        // Only run 1-opt/2-opt polish on promising grown seeds!
        let c = if raw_c <= best_ub + 8 {
            local_search_1_2_opt(g1, g2, blocks, &mut work_map, 3)
        } else {
            raw_c
        };
        if c < best_ub {
            best_ub = c;
            best_map = work_map.clone();
            if dead_2 + best_ub <= global_lb_2 {
                return (best_ub, best_map);
            }
        }
        tried += 1;
        if tried >= max_seeds {
            break;
        }
    }

    // Final full local-search + Ruin-and-Recreate polish on the best mapping found!
    let c_pol = local_search_1_2_opt(g1, g2, blocks, &mut best_map, 8);
    if c_pol < best_ub {
        best_ub = c_pol;
    }
    if dead_2 + best_ub > global_lb_2 {
        for _ in 0..2 {
            let (rc, rmap) = ruin_and_recreate(g1, g2, blocks, &best_map, &guide);
            if rc < best_ub {
                best_ub = rc;
                best_map = rmap;
                if dead_2 + best_ub <= global_lb_2 {
                    break;
                }
            } else {
                break;
            }
        }
    }

    (best_ub, best_map)
}

// ---------------------------------------------------------------------------
// Smart Exact Branching with Domain Wipeout & Forced-Fixing Detection
// ---------------------------------------------------------------------------

enum BranchChoice {
    Complete,
    PruneWipeout,
    Branch(usize),
}

/// Choose the next free vertex `u*` using canonical dual reduced costs:
/// - Immediately returns `PruneWipeout` if ANY free `u` has 0 surviving branches under `prune_ceil_2`!
/// - Prioritizes forced variables (`surviving == 1`, branching factor 1!), then smallest surviving
///   domain (MRV), then highest boundary degree, regret (2nd-smallest RC), and weighted degree.
fn pick_branch_vertex_smart(
    g1: &MolGraph,
    g2: &MolGraph,
    blocks: &ElementBlocks,
    node: &LocalFrameNode,
    probe: Option<&LiftScratch>,
    prune_ceil_2: u32,
    all_even: bool,
) -> BranchChoice {
    let mut best_u: Option<usize> = None;
    let mut best_key: (u8, u32, i32, i64, u32) = (0, 0, i32::MIN, i64::MIN, 0);
    let mut seen_sg: Vec<u32> = Vec::with_capacity(8);
    let mut any_free = false;

    for u in 0..g1.n {
        if node.decided1[u] != -2 {
            continue;
        }
        any_free = true;
        let bidx = blocks.elem_of_v1[u];
        let v2s = &blocks.v2_by_elem[bidx];

        let mut surviving = 0i32;
        let mut rc_min1 = i64::MAX;
        let mut rc_min2 = i64::MAX;
        seen_sg.clear();

        for &v in v2s {
            if node.decided2[v] != -1 {
                continue;
            }
            let sg = g2.sibling_group[v];
            if sg != u32::MAX {
                if seen_sg.contains(&sg) {
                    continue;
                }
                seen_sg.push(sg);
            }
            let mut floor_s = node.raw_lb_scaled + node.rc_map(g2.n, u, v);
            if let Some(pr) = probe {
                let pf = pr.raw_lb_scaled + pr.rc_map(node, g2.n, u, v);
                if pf > floor_s {
                    floor_s = pf;
                }
            }
            let lb_rc_2 = scaled_to_lb2(floor_s.max(node.lb_scaled), all_even);
            if lb_rc_2 < prune_ceil_2 {
                surviving += 1;
                if floor_s < rc_min1 {
                    rc_min2 = rc_min1;
                    rc_min1 = floor_s;
                } else if floor_s < rc_min2 {
                    rc_min2 = floor_s;
                }
            }
        }

        // Unmap branch `u ↦ ⊥`
        let mut floor_u = node.raw_lb_scaled + node.rc_unmap(u);
        if let Some(pr) = probe {
            let pf = pr.raw_lb_scaled + pr.rc_unmap(node, u);
            if pf > floor_u {
                floor_u = pf;
            }
        }
        let lb_rc_u_2 = scaled_to_lb2(floor_u.max(node.lb_scaled), all_even);
        if lb_rc_u_2 < prune_ceil_2 {
            surviving += 1;
            if floor_u < rc_min1 {
                rc_min2 = rc_min1;
                rc_min1 = floor_u;
            } else if floor_u < rc_min2 {
                rc_min2 = floor_u;
            }
        }

        // Domain wipeout: NO valid branch of `u` can beat `prune_ceil_2` -> prune whole node!
        if surviving == 0 {
            return BranchChoice::PruneWipeout;
        }

        let mut bnd_deg: u32 = 0;
        let mut wdeg: u32 = 0;
        for &(nb, wt) in &g1.adj[u] {
            wdeg += wt as u32;
            if node.decided1[nb] >= 0 {
                bnd_deg += wt as u32;
            }
        }

        let is_forced = if surviving == 1 { 1u8 } else { 0u8 };
        let regret = if rc_min2 == i64::MAX { i64::MAX / 2 } else { rc_min2 - rc_min1 };
        // Prioritize: forced fixing (branching factor 1!) > boundary attachment (cascades 2*|w1-w2|!)
        // > smallest surviving domain (MRV after RC pruning) > regret > weighted degree.
        let key = (is_forced, bnd_deg, -surviving, regret, wdeg);
        if best_u.is_none() || key > best_key {
            best_u = Some(u);
            best_key = key;
        }
    }

    if !any_free {
        BranchChoice::Complete
    } else {
        BranchChoice::Branch(best_u.unwrap())
    }
}

/// Configurable solver parameters (all sound for any non-negative values).
#[derive(Debug, Clone, Copy)]
pub struct SolveConfig {
    pub root_lift_rounds: u32,
    pub node_lift_rounds: u32,
}

impl Default for SolveConfig {
    fn default() -> Self {
        SolveConfig {
            root_lift_rounds: 6,
            node_lift_rounds: 2,
        }
    }
}

pub fn solve_approx_mces(
    orig_g1: &MolGraph,
    orig_g2: &MolGraph,
    threshold_2: u32,
    eps_2: u32,
    max_nodes: u32,
    time_limit_ms: u64,
) -> McesResult {
    solve_approx_mces_with_config(
        orig_g1,
        orig_g2,
        threshold_2,
        eps_2,
        max_nodes,
        time_limit_ms,
        SolveConfig::default(),
    )
}

pub fn solve_approx_mces_with_config(
    orig_g1: &MolGraph,
    orig_g2: &MolGraph,
    threshold_2: u32,
    eps_2: u32,
    max_nodes: u32,
    time_limit_ms: u64,
    cfg: SolveConfig,
) -> McesResult {
    let t0 = Instant::now();
    let use_thr = threshold_2 < u32::MAX;
    let all_even = orig_g1.all_even && orig_g2.all_even;
    let max_ub_2 = orig_g1.total_w + orig_g2.total_w;
    let mut lb_pre_2: u32 = 0;

    // Clamped `bound0` (`bound0_clamped_sound`: unconditionally <= d_2)
    let b0 = bound0_2(orig_g1, orig_g2);
    if b0 > lb_pre_2 {
        lb_pre_2 = b0;
    }
    if use_thr && lb_pre_2 > threshold_2 {
        return McesResult {
            lb_2: lb_pre_2,
            ub_2: max_ub_2,
            status: STATUS_BELOW,
            nodes_expanded: 0,
            root_lb_2: lb_pre_2,
            root_ub_2: max_ub_2,
            pruned_dead_2: 0,
        };
    }

    let mut b1 = bound1_2(orig_g1, orig_g2);
    if all_even && (b1 & 1) == 1 {
        b1 += 1;
    }
    b1 = b1.min(max_ub_2);
    if b1 > lb_pre_2 {
        lb_pre_2 = b1;
    }
    if use_thr && lb_pre_2 > threshold_2 {
        return McesResult {
            lb_2: lb_pre_2,
            ub_2: max_ub_2,
            status: STATUS_BELOW,
            nodes_expanded: 0,
            root_lb_2: lb_pre_2,
            root_ub_2: max_ub_2,
            pruned_dead_2: 0,
        };
    }

    // Pillar 1: Exact static unmatchable-edge pruning + isolated-vertex elimination
    let (p1, p2, dead_2) = exact_static_reduce(orig_g1, orig_g2);
    let (g1, g2) = if p1.n <= p2.n { (&p1, &p2) } else { (&p2, &p1) };

    if g1.n == 0 || g2.n == 0 {
        let exact_2 = dead_2 + g1.total_w + g2.total_w;
        let status = if use_thr && exact_2 > threshold_2 {
            STATUS_BELOW
        } else {
            STATUS_EXACT
        };
        return McesResult {
            lb_2: exact_2,
            ub_2: exact_2,
            status,
            nodes_expanded: 0,
            root_lb_2: exact_2,
            root_ub_2: exact_2,
            pruned_dead_2: dead_2,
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
    let mut mini = LapScratch::new(16);

    // Pillar 2: Root α-Split Local-Frame LAPs + Non-Polluting Monotone Dual-Slack Lifting (RLT-1)
    let clean_symm = build_root_node(SplitMode::Symmetric, g1, g2, &blocks, all_even, &mut scratch);
    let symm_star_copy = clean_symm.star_pair.clone();
    let clean_light = build_root_node(SplitMode::ByLightAtom, g1, g2, &blocks, all_even, &mut scratch);
    let clean_heavy = build_root_node(SplitMode::ByHeavyAtom, g1, g2, &blocks, all_even, &mut scratch);

    // Early threshold stop even BEFORE lifting if round-0 already exceeds threshold!
    let r0_max_2 = dead_2 + clean_symm.lb_2.max(clean_light.lb_2).max(clean_heavy.lb_2);
    if use_thr && r0_max_2 > threshold_2 {
        let lb_out = lb_pre_2.max(r0_max_2);
        return McesResult {
            lb_2: lb_out,
            ub_2: max_ub_2,
            status: STATUS_BELOW,
            nodes_expanded: 0,
            root_lb_2: lb_out,
            root_ub_2: max_ub_2,
            pruned_dead_2: dead_2,
        };
    }

    let thr_stop_reduced_2 = if use_thr {
        (threshold_2.saturating_sub(dead_2)).saturating_add(1)
    } else {
        u32::MAX
    };

    // Zero-allocation LiftScratch buffers reused across root & entire B&B search!
    let mut lift_a = if cfg.root_lift_rounds > 0 || cfg.node_lift_rounds > 0 {
        Some(LiftScratch::new(g1, g2, &blocks))
    } else {
        None
    };

    let (best_mode, mut clean_root, root_lift_probe) = if cfg.root_lift_rounds > 0 {
        let probe_rounds = cfg.root_lift_rounds.min(2);
        let mut lp_symm = lift_a.take().unwrap();
        let mut lp_light = LiftScratch::new(g1, g2, &blocks);
        lp_symm.run_from_node(
            &clean_symm,
            SplitMode::Symmetric,
            g1,
            g2,
            &blocks,
            all_even,
            probe_rounds,
            thr_stop_reduced_2,
            &mut scratch,
            &mut mini,
        );
        lp_light.run_from_node(
            &clean_light,
            SplitMode::ByLightAtom,
            g1,
            g2,
            &blocks,
            all_even,
            probe_rounds,
            thr_stop_reduced_2,
            &mut scratch,
            &mut mini,
        );
        let rem_rounds = cfg.root_lift_rounds.saturating_sub(probe_rounds);
        let (mode, lifted_winner, clean_winner, spare_lift) =
            if clean_heavy.lb_scaled > lp_symm.lb_scaled && clean_heavy.lb_scaled > lp_light.lb_scaled {
                lp_symm.run_from_node(
                    &clean_heavy,
                    SplitMode::ByHeavyAtom,
                    g1,
                    g2,
                    &blocks,
                    all_even,
                    rem_rounds,
                    thr_stop_reduced_2,
                    &mut scratch,
                    &mut mini,
                );
                (SplitMode::ByHeavyAtom, lp_symm, clean_heavy, lp_light)
            } else if lp_light.lb_scaled >= lp_symm.lb_scaled {
                if rem_rounds > 0 && lp_light.lb_2 < thr_stop_reduced_2 {
                    lp_light.continue_rounds(
                        &clean_light,
                        SplitMode::ByLightAtom,
                        g1,
                        g2,
                        &blocks,
                        all_even,
                        rem_rounds,
                        thr_stop_reduced_2,
                        &mut scratch,
                        &mut mini,
                    );
                }
                (SplitMode::ByLightAtom, lp_light, clean_light, lp_symm)
            } else {
                if rem_rounds > 0 && lp_symm.lb_2 < thr_stop_reduced_2 {
                    lp_symm.continue_rounds(
                        &clean_symm,
                        SplitMode::Symmetric,
                        g1,
                        g2,
                        &blocks,
                        all_even,
                        rem_rounds,
                        thr_stop_reduced_2,
                        &mut scratch,
                        &mut mini,
                    );
                }
                (SplitMode::Symmetric, lp_symm, clean_symm, lp_light)
            };
        lift_a = Some(spare_lift);
        (mode, clean_winner, Some(lifted_winner))
    } else if clean_heavy.lb_scaled >= clean_symm.lb_scaled && clean_heavy.lb_scaled >= clean_light.lb_scaled {
        (SplitMode::ByHeavyAtom, clean_heavy, None)
    } else if clean_light.lb_scaled >= clean_symm.lb_scaled {
        (SplitMode::ByLightAtom, clean_light, None)
    } else {
        (SplitMode::Symmetric, clean_symm, None)
    };

    if let Some(ref lp) = root_lift_probe {
        if lp.lb_scaled > clean_root.lb_scaled {
            clean_root.lb_scaled = lp.lb_scaled;
            clean_root.lb_2 = scaled_to_lb2(clean_root.lb_scaled, all_even);
        }
    }

    let root_lb_2 = lb_pre_2.max(dead_2 + clean_root.lb_2);
    let mut global_lb_2 = root_lb_2;

    if use_thr && global_lb_2 > threshold_2 {
        return McesResult {
            lb_2: global_lb_2,
            ub_2: max_ub_2,
            status: STATUS_BELOW,
            nodes_expanded: 0,
            root_lb_2,
            root_ub_2: max_ub_2,
            pruned_dead_2: dead_2,
        };
    }

    // Supercharged multi-seed root primal UB (seeded from BOTH lifted-LAP and clean-LAP)!
    let (mut best_ub_reduced_2, _) = root_primal_ub(
        g1,
        g2,
        &blocks,
        &clean_root,
        root_lift_probe.as_ref(),
        &symm_star_copy,
        dead_2,
        global_lb_2,
        &mut scratch,
    );
    let root_ub_2 = dead_2 + best_ub_reduced_2;

    if global_lb_2 >= dead_2 + best_ub_reduced_2 {
        return McesResult {
            lb_2: dead_2 + best_ub_reduced_2,
            ub_2: dead_2 + best_ub_reduced_2,
            status: STATUS_EXACT,
            nodes_expanded: 0,
            root_lb_2,
            root_ub_2,
            pruned_dead_2: dead_2,
        };
    }
    if max_nodes == 0 || (dead_2 + best_ub_reduced_2).saturating_sub(global_lb_2) <= eps_2 {
        return McesResult {
            lb_2: global_lb_2,
            ub_2: dead_2 + best_ub_reduced_2,
            status: STATUS_APPROX,
            nodes_expanded: 0,
            root_lb_2,
            root_ub_2,
            pruned_dead_2: dead_2,
        };
    }

    // Pillar 3: Anytime Best-First Certified Frontier with CLEAN (λ=0) Incremental Local Frames,
    // Zero-Alloc Non-Polluting Residual Dual-Slack Lift Probes, O(1) RC Fixing, and Orbit Pruning!
    let mut heap: BinaryHeap<LocalFrameNode> = BinaryHeap::new();
    heap.push(clean_root);
    let mut nodes_expanded: u32 = 0;
    let mut seen_sib_groups: Vec<u32> = Vec::with_capacity(8);

    while let Some(mut node) = heap.pop() {
        let cur_frontier_lb_2 = dead_2 + node.lb_2;
        if cur_frontier_lb_2 > global_lb_2 {
            global_lb_2 = cur_frontier_lb_2;
        }
        if global_lb_2 >= dead_2 + best_ub_reduced_2 {
            return McesResult {
                lb_2: dead_2 + best_ub_reduced_2,
                ub_2: dead_2 + best_ub_reduced_2,
                status: STATUS_EXACT,
                nodes_expanded,
                root_lb_2,
                root_ub_2,
                pruned_dead_2: dead_2,
            };
        }
        if use_thr && global_lb_2 > threshold_2 {
            return McesResult {
                lb_2: global_lb_2,
                ub_2: dead_2 + best_ub_reduced_2,
                status: STATUS_BELOW,
                nodes_expanded,
                root_lb_2,
                root_ub_2,
                pruned_dead_2: dead_2,
            };
        }
        if (dead_2 + best_ub_reduced_2).saturating_sub(global_lb_2) <= eps_2 {
            return McesResult {
                lb_2: global_lb_2,
                ub_2: dead_2 + best_ub_reduced_2,
                status: STATUS_APPROX,
                nodes_expanded,
                root_lb_2,
                root_ub_2,
                pruned_dead_2: dead_2,
            };
        }
        if nodes_expanded >= max_nodes
            || (time_limit_ms > 0 && t0.elapsed().as_millis() as u64 >= time_limit_ms)
        {
            return McesResult {
                lb_2: global_lb_2,
                ub_2: dead_2 + best_ub_reduced_2,
                status: STATUS_APPROX,
                nodes_expanded,
                root_lb_2,
                root_ub_2,
                pruned_dead_2: dead_2,
            };
        }

        let prune_ceil_2 = if use_thr {
            best_ub_reduced_2.min((threshold_2.saturating_sub(dead_2)).saturating_add(1))
        } else {
            best_ub_reduced_2
        };

        // Zero-alloc non-polluting residual Dual-Slack Lift probe on popped node!
        let mut used_node_probe = false;
        if node.depth > 0 && cfg.node_lift_rounds > 0 {
            if let Some(ref mut pr) = lift_a {
                pr.run_from_node(
                    &node,
                    best_mode,
                    g1,
                    g2,
                    &blocks,
                    all_even,
                    cfg.node_lift_rounds,
                    prune_ceil_2,
                    &mut scratch,
                    &mut mini,
                );
                if pr.lb_scaled > node.lb_scaled {
                    node.lb_scaled = pr.lb_scaled;
                    node.lb_2 = scaled_to_lb2(node.lb_scaled, all_even);
                }
                let lifted_ub = eval_partial_bij_2(g1, g2, &pr.map1);
                if lifted_ub < best_ub_reduced_2 {
                    let mut pm = pr.map1.clone();
                    best_ub_reduced_2 = local_search_1_2_opt(g1, g2, &blocks, &mut pm, 4).min(lifted_ub);
                }
                used_node_probe = true;
            }
        }

        let probe_ref: Option<&LiftScratch> = if node.depth == 0 {
            root_lift_probe.as_ref()
        } else if used_node_probe {
            lift_a.as_ref()
        } else {
            None
        };

        let prune_ceil_2 = if use_thr {
            best_ub_reduced_2.min((threshold_2.saturating_sub(dead_2)).saturating_add(1))
        } else {
            best_ub_reduced_2
        };
        if node.lb_2 >= prune_ceil_2 {
            continue;
        }

        // Smart branching vertex choice with instant domain-wipeout pruning (using max(clean, probe) RC!)
        let u_star = match pick_branch_vertex_smart(
            g1,
            g2,
            &blocks,
            &node,
            probe_ref,
            prune_ceil_2,
            all_even,
        ) {
            BranchChoice::Complete => {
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
            }
            BranchChoice::PruneWipeout => {
                continue;
            }
            BranchChoice::Branch(u) => u,
        };

        nodes_expanded += 1;

        // Periodic anchor-guided greedy primal completion during B&B (keeps UB improving on large graphs!)
        if nodes_expanded % 8 == 0 && node.depth >= 2 {
            let mut partial = vec![None; g1.n];
            for u in 0..g1.n {
                if node.decided1[u] >= 0 {
                    partial[u] = Some(node.decided1[u] as usize);
                }
            }
            let mut guide = vec![0i64; g1.n * g2.n];
            for u in 0..g1.n {
                for v in 0..g2.n {
                    guide[u * g2.n + v] = node.cell_eff(g2.n, u, v);
                }
            }
            greedy_grow_from_partial(g1, g2, &mut partial, &guide, true);
            let c = local_search_1_2_opt(g1, g2, &blocks, &mut partial, 4);
            if c < best_ub_reduced_2 {
                best_ub_reduced_2 = c;
            }
        }

        let bidx = blocks.elem_of_v1[u_star];
        seen_sib_groups.clear();

        // Collect surviving map candidates sorted by ascending RC floor (tightest first!)
        let mut map_cands: Vec<(i64, usize)> = Vec::new();
        for &v_star in &blocks.v2_by_elem[bidx] {
            if node.decided2[v_star] != -1 {
                continue;
            }
            let sg = g2.sibling_group[v_star];
            if sg != u32::MAX {
                if seen_sib_groups.contains(&sg) {
                    continue;
                }
                seen_sib_groups.push(sg);
            }
            let mut rc_floor = node.raw_lb_scaled + node.rc_map(g2.n, u_star, v_star);
            if let Some(pr) = probe_ref {
                let pf = pr.raw_lb_scaled + pr.rc_map(&node, g2.n, u_star, v_star);
                if pf > rc_floor {
                    rc_floor = pf;
                }
            }
            let lb_rc_2 = scaled_to_lb2(rc_floor.max(node.lb_scaled), all_even);
            if lb_rc_2 >= prune_ceil_2 {
                // O(1) Reduced-Cost Variable Fixing — pruned without cloning or solving child LAP!
                continue;
            }
            map_cands.push((rc_floor, v_star));
        }
        map_cands.sort_unstable_by_key(|x| x.0);

        for (rc_floor, v_star) in map_cands {
            let cur_ceil_2 = if use_thr {
                best_ub_reduced_2.min((threshold_2.saturating_sub(dead_2)).saturating_add(1))
            } else {
                best_ub_reduced_2
            };
            if scaled_to_lb2(rc_floor.max(node.lb_scaled), all_even) >= cur_ceil_2 {
                continue;
            }

            let child = refine_commit_map(
                &node,
                best_mode,
                g1,
                g2,
                &blocks,
                u_star,
                v_star,
                rc_floor,
                all_even,
                &mut scratch,
            );
            let child_ub = eval_partial_bij_2(g1, g2, &child.map1);
            if child_ub < best_ub_reduced_2 {
                let mut pm = child.map1.clone();
                best_ub_reduced_2 = local_search_1_2_opt(g1, g2, &blocks, &mut pm, 4).min(child_ub);
            }
            let post_ceil_2 = if use_thr {
                best_ub_reduced_2.min((threshold_2.saturating_sub(dead_2)).saturating_add(1))
            } else {
                best_ub_reduced_2
            };
            if child.lb_2 < post_ceil_2 {
                heap.push(child);
            }
        }

        // Unmap branch `u_star ↦ ⊥` with O(1) reduced-cost fixing!
        let cur_ceil_2 = if use_thr {
            best_ub_reduced_2.min((threshold_2.saturating_sub(dead_2)).saturating_add(1))
        } else {
            best_ub_reduced_2
        };
        let mut rc_u_floor = node.raw_lb_scaled + node.rc_unmap(u_star);
        if let Some(pr) = probe_ref {
            let pf = pr.raw_lb_scaled + pr.rc_unmap(&node, u_star);
            if pf > rc_u_floor {
                rc_u_floor = pf;
            }
        }
        if scaled_to_lb2(rc_u_floor.max(node.lb_scaled), all_even) < cur_ceil_2 {
            let child = refine_commit_unmap(
                &node,
                best_mode,
                g1,
                g2,
                &blocks,
                u_star,
                rc_u_floor,
                all_even,
                &mut scratch,
            );
            let child_ub = eval_partial_bij_2(g1, g2, &child.map1);
            if child_ub < best_ub_reduced_2 {
                let mut pm = child.map1.clone();
                best_ub_reduced_2 = local_search_1_2_opt(g1, g2, &blocks, &mut pm, 4).min(child_ub);
            }
            let post_ceil_2 = if use_thr {
                best_ub_reduced_2.min((threshold_2.saturating_sub(dead_2)).saturating_add(1))
            } else {
                best_ub_reduced_2
            };
            if child.lb_2 < post_ceil_2 {
                heap.push(child);
            }
        }
    }

    let final_ub_2 = dead_2 + best_ub_reduced_2;
    if use_thr && final_ub_2 > threshold_2 {
        let mut lb_out = global_lb_2.max(threshold_2 + 1);
        if all_even && (lb_out & 1) == 1 {
            lb_out += 1;
        }
        McesResult {
            lb_2: lb_out.min(final_ub_2),
            ub_2: final_ub_2,
            status: STATUS_BELOW,
            nodes_expanded,
            root_lb_2,
            root_ub_2,
            pruned_dead_2: dead_2,
        }
    } else {
        McesResult {
            lb_2: final_ub_2,
            ub_2: final_ub_2,
            status: STATUS_EXACT,
            nodes_expanded,
            root_lb_2,
            root_ub_2,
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
    approx_mces_ex_c(
        n1,
        labels1,
        m1,
        u1,
        v1,
        w1_2,
        n2,
        labels2,
        m2,
        u2,
        v2,
        w2_2,
        threshold_2,
        eps_2,
        max_nodes,
        time_limit_ms,
        SolveConfig::default().root_lift_rounds,
        SolveConfig::default().node_lift_rounds,
    )
}

#[no_mangle]
pub unsafe extern "C" fn approx_mces_ex_c(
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
    root_lift_rounds: u32,
    node_lift_rounds: u32,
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

    solve_approx_mces_with_config(
        &g1,
        &g2,
        threshold_2,
        eps_2,
        max_nodes,
        time_limit_ms,
        SolveConfig {
            root_lift_rounds,
            node_lift_rounds,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);
    impl TestRng {
        fn new(seed: u64) -> Self {
            TestRng(seed)
        }
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn usize(&mut self, bound: usize) -> usize {
            ((self.next() >> 16) as usize) % bound
        }
    }

    fn random_graph(rng: &mut TestRng, n: usize, allow_aromatic: bool, allow_disconnected: bool) -> MolGraph {
        let palette: [u16; 4] = [6, 6, 7, 8];
        let mut labels = Vec::with_capacity(n);
        for _ in 0..n {
            labels.push(palette[rng.usize(palette.len())]);
        }
        let weights: &[u8] = if allow_aromatic { &[2, 3, 4, 6] } else { &[2, 4, 6] };
        let mut eu = Vec::new();
        let mut ev = Vec::new();
        let mut ew = Vec::new();
        let p_edge = if allow_disconnected { 35 } else { 55 };
        for i in 0..n {
            for j in (i + 1)..n {
                if rng.usize(100) < p_edge {
                    eu.push(i as u32);
                    ev.push(j as u32);
                    ew.push(weights[rng.usize(weights.len())]);
                }
            }
        }
        MolGraph::from_edges(&labels, &eu, &ev, &ew)
    }

    /// Exact brute-force MCES oracle by exhaustive enumeration over all valid label-preserving PartialBijs.
    fn brute_force_mces_2(g1: &MolGraph, g2: &MolGraph) -> u32 {
        fn dfs(
            g1: &MolGraph,
            g2: &MolGraph,
            u: usize,
            map1: &mut [Option<usize>],
            used2: &mut [bool],
            best: &mut u32,
        ) {
            if u == g1.n {
                let c = eval_partial_bij_2(g1, g2, map1);
                if c < *best {
                    *best = c;
                }
                return;
            }
            // Branch: unmap u
            map1[u] = None;
            dfs(g1, g2, u + 1, map1, used2, best);
            // Branch: map u -> v
            let lu = g1.labels[u];
            for v in 0..g2.n {
                if !used2[v] && g2.labels[v] == lu {
                    used2[v] = true;
                    map1[u] = Some(v);
                    dfs(g1, g2, u + 1, map1, used2, best);
                    used2[v] = false;
                }
            }
            map1[u] = None;
        }
        let mut map1 = vec![None; g1.n];
        let mut used2 = vec![false; g2.n];
        let mut best = g1.total_w + g2.total_w;
        dfs(g1, g2, 0, &mut map1, &mut used2, &mut best);
        best
    }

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
        let exact = brute_force_mces_2(&g1, &g2);
        let r0 = solve_approx_mces(&g1, &g2, u32::MAX, 0, 0, 0);
        let r_ex = solve_approx_mces(&g1, &g2, u32::MAX, 0, 1000, 0);
        assert_eq!(r_ex.status, STATUS_EXACT);
        assert_eq!(r_ex.lb_2, exact);
        assert_eq!(r_ex.ub_2, exact);
        assert!(r0.lb_2 <= exact && exact <= r0.ub_2);
    }

    #[test]
    fn test_auditor_bound0_clamp_and_edge_cases() {
        // Auditor #8 item 1: CC vs OOO (W1+W2 = 6, raw bound0 = 10 > 6) with threshold=2.5 (thr_2=5)
        let cc = MolGraph::from_edges(&[6, 6], &[0], &[1], &[2]);
        let ooo = MolGraph::from_edges(&[8, 8, 8], &[0, 1], &[1, 2], &[2, 2]);
        let r1 = solve_approx_mces(&cc, &ooo, 5, 0, 128, 0);
        assert_eq!(r1.status, STATUS_BELOW);
        assert!(r1.lb_2 <= 6 && r1.ub_2 == 6 && r1.lb_2 <= r1.ub_2);

        // Auditor #8 item 1: B-N vs C-C (W1+W2 = 4, raw bound0 = 8 > 4) with threshold=1.5 (thr_2=3)
        let bn = MolGraph::from_edges(&[5, 7], &[0], &[1], &[2]);
        let r2 = solve_approx_mces(&bn, &cc, 3, 0, 128, 0);
        assert_eq!(r2.status, STATUS_BELOW);
        assert!(r2.lb_2 <= 4 && r2.ub_2 == 4 && r2.lb_2 <= r2.ub_2);

        // Empty and single-atom graphs
        let empty = MolGraph::from_edges(&[], &[], &[], &[]);
        let single = MolGraph::from_edges(&[6], &[], &[], &[]);
        let re = solve_approx_mces(&empty, &cc, u32::MAX, 0, 64, 0);
        assert_eq!(re.status, STATUS_EXACT);
        assert_eq!(re.lb_2, 2);
        assert_eq!(re.ub_2, 2);
        let rs = solve_approx_mces(&single, &single, u32::MAX, 0, 64, 0);
        assert_eq!(rs.status, STATUS_EXACT);
        assert_eq!(rs.lb_2, 0);
        assert_eq!(rs.ub_2, 0);

        // Disconnected multi-fragment salt vs single component
        let salt1 = MolGraph::from_edges(&[6, 6, 8, 8, 11], &[0, 2], &[1, 3], &[2, 4]);
        let salt2 = MolGraph::from_edges(&[6, 6, 8, 8, 17], &[0, 2], &[1, 3], &[2, 2]);
        let exact = brute_force_mces_2(&salt1, &salt2);
        let r_salt = solve_approx_mces(&salt1, &salt2, u32::MAX, 0, 256, 0);
        assert_eq!(r_salt.status, STATUS_EXACT);
        assert_eq!(r_salt.lb_2, exact);
        assert_eq!(r_salt.ub_2, exact);

        // Zero-weight, self-loop, and duplicate edges are safely ignored
        let noisy = MolGraph::from_edges(&[6, 6], &[0, 0, 0, 0], &[0, 1, 1, 1], &[2, 0, 2, 4]);
        assert_eq!(noisy.total_w, 2);
    }

    #[test]
    fn test_brute_force_oracle_randomized_stress() {
        let mut rng = TestRng::new(0xDEADBEEF_CAFEBABE);
        for case in 0..160 {
            let n1 = 2 + rng.usize(5); // 2..=6
            let n2 = 2 + rng.usize(5); // 2..=6
            let allow_arom = (case % 2) == 0;
            let allow_disc = (case % 3) == 0;
            let g1 = random_graph(&mut rng, n1, allow_arom, allow_disc);
            let g2 = random_graph(&mut rng, n2, allow_arom, allow_disc);
            let exact = brute_force_mces_2(&g1, &g2);

            // Check bound0_2 and bound1_2 unconditional soundness
            assert!(bound0_2(&g1, &g2) <= exact, "bound0 violated on case {}", case);
            assert!(bound1_2(&g1, &g2) <= exact, "bound1 violated on case {}", case);

            // Check budget monotonicity & soundness across B in {0, 2, 8, 2000}
            let mut prev_lb = 0u32;
            let mut prev_ub = u32::MAX;
            for &b in &[0u32, 2, 8, 2000] {
                let r = solve_approx_mces(&g1, &g2, u32::MAX, 0, b, 0);
                assert!(
                    r.lb_2 <= exact && exact <= r.ub_2,
                    "Soundness violation case={} B={}: lb={} exact={} ub={}",
                    case, b, r.lb_2, exact, r.ub_2
                );
                assert!(
                    r.lb_2 >= prev_lb && r.ub_2 <= prev_ub,
                    "Monotonicity violation case={} B={}: ({},{}) vs prev ({},{})",
                    case, b, r.lb_2, r.ub_2, prev_lb, prev_ub
                );
                prev_lb = r.lb_2;
                prev_ub = r.ub_2;
                if b == 2000 {
                    assert_eq!(r.status, STATUS_EXACT);
                    assert_eq!(r.lb_2, exact);
                    assert_eq!(r.ub_2, exact);
                }
            }

            // Reduced-cost + lifting equivalence: (rl=0, nl=0) matches (rl=6, nl=2)
            let r_nolift = solve_approx_mces_with_config(
                &g1,
                &g2,
                u32::MAX,
                0,
                2000,
                0,
                SolveConfig {
                    root_lift_rounds: 0,
                    node_lift_rounds: 0,
                },
            );
            assert_eq!(r_nolift.status, STATUS_EXACT);
            assert_eq!(r_nolift.lb_2, exact);
            assert_eq!(r_nolift.ub_2, exact);

            // Threshold censoring exactness around `exact`
            for delta in [-2i32, -1, 0, 1] {
                if (exact as i32) + delta < 0 {
                    continue;
                }
                let thr = ((exact as i32) + delta) as u32;
                let rt = solve_approx_mces(&g1, &g2, thr, 0, 2000, 0);
                assert!(
                    rt.lb_2 <= exact && exact <= rt.ub_2,
                    "Threshold soundness violation case={} thr={}: lb={} ex={} ub={}",
                    case, thr, rt.lb_2, exact, rt.ub_2
                );
                if exact > thr {
                    assert_eq!(rt.status, STATUS_BELOW, "case={} thr={} ex={}", case, thr, exact);
                    assert!(rt.lb_2 > thr);
                } else {
                    assert_eq!(rt.status, STATUS_EXACT, "case={} thr={} ex={}", case, thr, exact);
                    assert_eq!(rt.lb_2, exact);
                    assert_eq!(rt.ub_2, exact);
                }
            }
        }
    }

    #[test]
    fn test_unclamped_lb_monotonicity_duals_and_clean_star_equiv() {
        let mut rng = TestRng::new(0x1234_5678_9ABC_DEF0);
        for case in 0..80 {
            let n1 = 4 + rng.usize(5);
            let n2 = 4 + rng.usize(5);
            let g1 = random_graph(&mut rng, n1, case % 2 == 0, case % 4 == 0);
            let g2 = random_graph(&mut rng, n2, case % 2 == 0, case % 4 == 0);
            let blocks = ElementBlocks::build(&g1, &g2);
            let max_dim = blocks
                .v1_by_elem
                .iter()
                .zip(blocks.v2_by_elem.iter())
                .map(|(a, b)| a.len().max(b.len()))
                .max()
                .unwrap_or(0);
            let mut scratch = LapScratch::new(max_dim);
            let mut mini = LapScratch::new(16);
            let all_even = g1.all_even && g2.all_even;

            for sw in [SplitMode::Symmetric, SplitMode::ByHeavyAtom, SplitMode::ByLightAtom] {
                let root = build_root_node(sw, &g1, &g2, &blocks, all_even, &mut scratch);

                // 1. Verify opt_star_merged_clean == solve_mini_star_res(&[]) bit-for-bit!
                for bidx in 0..blocks.elems.len() {
                    for &u in &blocks.v1_by_elem[bidx] {
                        for &v in &blocks.v2_by_elem[bidx] {
                            let mini_val = solve_mini_star_res(
                                sw,
                                &g1,
                                &g2,
                                &root.decided1,
                                &root.decided2,
                                u,
                                v,
                                &[],
                                &mut mini,
                            );
                            assert_eq!(root.star_pair[u * g2.n + v] as i64, mini_val);
                        }
                    }
                }

                // 2. Verify canonical dual feasibility & zero duality gap on every block!
                for bidx in 0..blocks.elems.len() {
                    let mut sum_ab = 0i64;
                    for &u in &blocks.v1_by_elem[bidx] {
                        let u1 = root.unmap1_bnd[u] + root.unmap1_star[u];
                        assert!(root.alpha_d[u] <= u1);
                        sum_ab += root.alpha_d[u];
                    }
                    for &v in &blocks.v2_by_elem[bidx] {
                        let u2 = root.unmap2_bnd[v] + root.unmap2_star[v];
                        assert!(root.beta_d[v] <= u2);
                        sum_ab += root.beta_d[v];
                    }
                    for &u in &blocks.v1_by_elem[bidx] {
                        for &v in &blocks.v2_by_elem[bidx] {
                            assert!(root.alpha_d[u] + root.beta_d[v] <= root.cell_eff(g2.n, u, v));
                        }
                    }
                    assert_eq!(sum_ab, root.block_lb[bidx]);
                }

                // 3. Verify unclamped monotonicity AND RC lower-bound validity on all children of u=0!
                if g1.n > 0 {
                    let u_star = 0usize;
                    let bidx = blocks.elem_of_v1[u_star];
                    for &v_star in &blocks.v2_by_elem[bidx] {
                        let rc_floor = root.raw_lb_scaled + root.rc_map(g2.n, u_star, v_star);
                        let child = refine_commit_map(
                            &root, sw, &g1, &g2, &blocks, u_star, v_star, rc_floor, all_even, &mut scratch,
                        );
                        assert!(
                            child.raw_lb_scaled >= root.raw_lb_scaled,
                            "Unclamped map drop: {} < {}",
                            child.raw_lb_scaled,
                            root.raw_lb_scaled
                        );
                        assert!(
                            child.raw_lb_scaled >= rc_floor,
                            "Child raw LB {} < parent RC floor {}",
                            child.raw_lb_scaled,
                            rc_floor
                        );
                    }
                    let rc_u_floor = root.raw_lb_scaled + root.rc_unmap(u_star);
                    let child_u = refine_commit_unmap(
                        &root, sw, &g1, &g2, &blocks, u_star, rc_u_floor, all_even, &mut scratch,
                    );
                    assert!(
                        child_u.raw_lb_scaled >= root.raw_lb_scaled,
                        "Unclamped unmap drop: {} < {}",
                        child_u.raw_lb_scaled,
                        root.raw_lb_scaled
                    );
                    assert!(
                        child_u.raw_lb_scaled >= rc_u_floor,
                        "Unmap child raw LB {} < parent RC floor {}",
                        child_u.raw_lb_scaled,
                        rc_u_floor
                    );
                }

                // 4. Verify LiftScratch monotone lifting & soundness
                let mut lift = LiftScratch::new(&g1, &g2, &blocks);
                lift.run_from_node(&root, sw, &g1, &g2, &blocks, all_even, 4, u32::MAX, &mut scratch, &mut mini);
                assert!(lift.raw_lb_scaled >= root.raw_lb_scaled);
            }
        }
    }

    #[test]
    fn test_incremental_warm_dirty_lap_matches_fresh_lap() {
        let mut rng = TestRng::new(0xABCD_1234_5678_90EF);
        for _ in 0..300 {
            let dim = 2 + rng.usize(15);
            let mut s1 = LapScratch::new(dim);
            let mut s2 = LapScratch::new(dim);
            s1.ensure(dim);
            s2.ensure(dim);
            for i in 0..(dim * dim) {
                let c = (rng.usize(200) as i64) - 50; // include negative costs!
                s1.cost[i] = c;
            }
            let _ = s1.solve_in_place(dim);
            // Mutate k random rows and cols
            s1.dirty_row[..dim].fill(false);
            s1.dirty_col[..dim].fill(false);
            let k_r = 1 + rng.usize(3.min(dim));
            let k_c = rng.usize(3.min(dim));
            for _ in 0..k_r {
                let r = rng.usize(dim);
                s1.dirty_row[r] = true;
                for j in 0..dim {
                    s1.cost[r * dim + j] = (rng.usize(200) as i64) - 50;
                }
            }
            for _ in 0..k_c {
                let c = rng.usize(dim);
                s1.dirty_col[c] = true;
                for i in 0..dim {
                    s1.cost[i * dim + c] = (rng.usize(200) as i64) - 50;
                }
            }
            s2.cost[..dim * dim].copy_from_slice(&s1.cost[..dim * dim]);
            let warm_obj = s1.solve_warm_dirty(dim);
            let fresh_obj = s2.solve_in_place(dim);
            assert_eq!(warm_obj, fresh_obj, "Incremental warm-dirty LAP diverged from fresh LAP!");
        }
    }
}
