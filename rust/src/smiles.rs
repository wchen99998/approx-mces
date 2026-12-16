//! Blazing-fast, zero-heap-allocation, RDKit-exact native Rust SMILES parser,
//! explicit-H stripper, valence/implicit-H calculator, Kekulizer, and Daylight/RDKit
//! Hückel 4n+2 aromaticity perception engine for Morgan/ECFP fingerprint generation.
//!
//! # Correctness Contract
//! Every SMILES input returns one of three statuses:
//! - [`ParseStatus::Ok`]: atom properties (`atomic_num`, `total_degree`, `total_hs`,
//!   `formal_charge`, `delta_mass`, `is_aromatic`) and undirected typed bonds
//!   (`SINGLE=1, DOUBLE=2, TRIPLE=3, AROMATIC=12`) are 100% identical to RDKit's
//!   sanitized `Chem.MolFromSmiles`.
//! - [`ParseStatus::NeedsFallback`]: returned cleanly and fast for any exotic construct
//!   outside the verified fast-path subset (hypervalent `cleanUp` rewrites, bonded metals,
//!   ring radicals, unlisted isotopes, dummy `*`, `>MAX_FAST_ATOMS`, huge fused polycycles,
//!   ambiguous Kekulization, etc.) so Python transparently falls back to RDKit ONLY for
//!   that rare molecule.
//! - [`ParseStatus::Invalid`]: syntactically invalid SMILES guaranteed rejected by RDKit.

pub const BOND_SINGLE: u8 = 1;
pub const BOND_DOUBLE: u8 = 2;
pub const BOND_TRIPLE: u8 = 3;
pub const BOND_AROMATIC: u8 = 12;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseStatus {
    Ok = 0,
    NeedsFallback = 1,
    Invalid = 2,
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastParseStatus {
    Ok = 0,
    NeedsFallback = 1,
    Invalid = 2,
    /// Guaranteed RDKit-valid SMILES with sanitized atom count `< min_atoms`
    /// (`atomCount_upper_bound_prune_sound`). Never masks invalid SMILES (e.g.
    /// bad valence, un-Kekulizable `c1cccc1`, or non-ring aromatic `c1ccccc1-c`)
    /// as `PrunedAtomCount`.
    PrunedAtomCount = 3,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParsedAtom {
    pub atomic_num: u16,
    pub total_degree: u8,  // exact RDKit GetTotalDegree() = graph_degree + implicit_hs
    pub total_hs: u8,      // exact RDKit GetTotalNumHs(includeNeighbors=true)
    pub formal_charge: i8,
    pub delta_mass: i16,   // RDKit static_cast<int>(mass - atomicWeight), 0 if no isotope
    pub is_aromatic: bool, // RDKit sanitized aromaticity
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParsedBond {
    pub u: u16,
    pub v: u16,
    pub bond_type: u8,
}

#[derive(Debug, Clone, Default)]
pub struct ParsedMol {
    pub atoms: Vec<ParsedAtom>,
    pub bonds: Vec<ParsedBond>,
}

impl ParsedMol {
    pub fn new() -> Self {
        Self {
            atoms: Vec::with_capacity(128),
            bonds: Vec::with_capacity(144),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.atoms.clear();
        self.bonds.clear();
    }
}

// Fast-path capacity bounds (covers all drug-like molecules & macrocycles up to 256 atoms / 300 bonds).
const MAX_FAST_ATOMS: usize = 256;
const MAX_FAST_BONDS: usize = 300;
const MAX_DEG: usize = 6; // max valence of fast-path organic atoms is 6 (e.g. SF6)
const MAX_KEK_DEG: usize = 4;
const MAX_CAND_DEG: usize = 3; // every aromatic candidate atom has total_degree <= 3
const MAX_BRANCH_DEPTH: usize = 128;
const MAX_RING_CLOSURES: usize = 100;
const MAX_BLOCK_EDGES: usize = 64;
const MAX_BLOCK_VERTS: usize = 64;
const MAX_SSR_RINGS: usize = 16;
const MAX_FUSED_RING_SIZE: u32 = 24;
const MAX_FUSED_RING_COMBO: usize = 6;
const MAX_KEKULE_STEPS: u32 = 4096;
const NONE_U16: u16 = u16::MAX;

// RawAtom flags
const FLAG_NO_IMPLICIT: u8 = 1 << 0;
const FLAG_PARSED_AROM: u8 = 1 << 1;
const FLAG_HAS_ISOTOPE: u8 = 1 << 2;
const FLAG_IS_METAL: u8 = 1 << 3;

// RawBond flags
const BFLAG_PARSED_AROM: u8 = 1 << 0;
const BFLAG_DIRECTIONAL: u8 = 1 << 1;

#[inline(always)]
fn pack_adj(nbr: u16, bond: u16) -> u32 {
    (nbr as u32) | ((bond as u32) << 16)
}

#[inline(always)]
fn adj_nbr(packed: u32) -> u16 {
    packed as u16
}

#[inline(always)]
fn adj_bond(packed: u32) -> u16 {
    (packed >> 16) as u16
}

#[derive(Clone, Copy, Default)]
struct RawAtom {
    atomic_num: u16,
    delta_mass: i16,
    formal_charge: i8,
    explicit_hs: u8,
    implicit_hs: u8,
    flags: u8,
}

#[derive(Clone, Copy, Default)]
struct RawBond {
    u: u16,
    v: u16,
    bond_type: u8,
    flags: u8,
}

#[derive(Clone, Copy, Default)]
struct RingOpen {
    atom: u16,
    bond_type: u8,
    is_dir: u8,
}

#[derive(Clone, Copy, Default)]
struct DfsFrame {
    u: u16,
    parent_edge: u16,
    adj_idx: u8,
}

/// Compact L1d-resident (~18 KB), zero-heap-allocation scratch workspace for [`parse_smiles_into`].
pub struct SmilesScratch {
    raw_atoms: [RawAtom; MAX_FAST_ATOMS],
    raw_bonds: [RawBond; MAX_FAST_BONDS],
    /// Packed `(nbr: u16) | ((bond: u16) << 16)` adjacency list
    adj: [[u32; MAX_DEG]; MAX_FAST_ATOMS],
    adj_deg: [u8; MAX_FAST_ATOMS],
    bo_sum: [u8; MAX_FAST_ATOMS],

    // Parser scratch
    branch_stack: [u16; MAX_BRANCH_DEPTH],
    ring_open: [RingOpen; MAX_RING_CLOSURES],

    // RemoveHs remap scratch
    remove_flag: [bool; MAX_FAST_ATOMS],
    remap: [u16; MAX_FAST_ATOMS],

    // Kekulize scratch
    arom_deg: [u8; MAX_FAST_ATOMS],
    non_arom_bo: [u8; MAX_FAST_ATOMS],
    needs_double: [bool; MAX_FAST_ATOMS],
    kek_deg: [u8; MAX_FAST_ATOMS],
    kek_free_deg: [u8; MAX_FAST_ATOMS],
    kek_nbr: [[u16; MAX_KEK_DEG]; MAX_FAST_ATOMS],
    kek_match: [u16; MAX_FAST_ATOMS],
    kek_queue: [u16; MAX_FAST_ATOMS],
    kek_vis: [bool; MAX_FAST_ATOMS],
    kek_rem: [u16; MAX_FAST_ATOMS],
    kek_active: [u16; MAX_FAST_ATOMS],
    kek_trail: [(u16, u16); MAX_FAST_ATOMS],

    // Tarjan biconnected components scratch
    disc: [u16; MAX_FAST_ATOMS],
    low: [u16; MAX_FAST_ATOMS],
    dfs_stack: [DfsFrame; MAX_FAST_ATOMS],
    edge_stack: [u16; MAX_FAST_BONDS],
    bond_in_ring: [bool; MAX_FAST_BONDS],
    full_blk_edges: [u16; MAX_FAST_BONDS],
    full_blk_starts: [u16; MAX_FAST_BONDS],
    full_blk_lens: [u16; MAX_FAST_BONDS],

    // Aromaticity scratch
    pi_elecs: [i8; MAX_FAST_ATOMS],
    is_arom_atom: [bool; MAX_FAST_ATOMS],
    is_arom_bond: [bool; MAX_FAST_BONDS],
    // Filtered candidate graph (every vertex has total_deg <= 3 -> MAX_CAND_DEG = 3)
    cand_adj: [[u32; MAX_CAND_DEG]; MAX_FAST_ATOMS],
    cand_deg: [u8; MAX_FAST_ATOMS],
    cand_blk_edges: [u16; MAX_FAST_BONDS],
    cand_blk_starts: [u16; MAX_FAST_BONDS],
    cand_blk_lens: [u16; MAX_FAST_BONDS],
    // Local block scratch (0..v_c, 0..e_c)
    block_verts: [u16; MAX_FAST_ATOMS],
    vert_local: [u16; MAX_FAST_ATOMS],
    /// Packed `(lv: u8) | ((le: u8) << 8)`
    blk_adj: [[u16; MAX_CAND_DEG]; MAX_BLOCK_VERTS],
    blk_deg: [u8; MAX_BLOCK_VERTS],
    // BFS shortest-cycle scratch (only used for rank >= 3 fused aromatic blocks)
    bfs_dist: [i8; MAX_BLOCK_VERTS],
    bfs_q: [u8; MAX_BLOCK_VERTS],
    bfs_par_cnt: [u8; MAX_BLOCK_VERTS],
    bfs_par_ve: [[u16; 4]; MAX_BLOCK_VERTS],
    ssr_masks: [u64; MAX_SSR_RINGS],
}

impl Default for SmilesScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl SmilesScratch {
    pub fn new() -> Self {
        Self {
            raw_atoms: [RawAtom::default(); MAX_FAST_ATOMS],
            raw_bonds: [RawBond::default(); MAX_FAST_BONDS],
            adj: [[0; MAX_DEG]; MAX_FAST_ATOMS],
            adj_deg: [0; MAX_FAST_ATOMS],
            bo_sum: [0; MAX_FAST_ATOMS],

            branch_stack: [0; MAX_BRANCH_DEPTH],
            ring_open: [RingOpen::default(); MAX_RING_CLOSURES],

            remove_flag: [false; MAX_FAST_ATOMS],
            remap: [0; MAX_FAST_ATOMS],

            arom_deg: [0; MAX_FAST_ATOMS],
            non_arom_bo: [0; MAX_FAST_ATOMS],
            needs_double: [false; MAX_FAST_ATOMS],
            kek_deg: [0; MAX_FAST_ATOMS],
            kek_free_deg: [0; MAX_FAST_ATOMS],
            kek_nbr: [[0; MAX_KEK_DEG]; MAX_FAST_ATOMS],
            kek_match: [NONE_U16; MAX_FAST_ATOMS],
            kek_queue: [0; MAX_FAST_ATOMS],
            kek_vis: [false; MAX_FAST_ATOMS],
            kek_rem: [0; MAX_FAST_ATOMS],
            kek_active: [0; MAX_FAST_ATOMS],
            kek_trail: [(0, 0); MAX_FAST_ATOMS],

            disc: [0; MAX_FAST_ATOMS],
            low: [0; MAX_FAST_ATOMS],
            dfs_stack: [DfsFrame::default(); MAX_FAST_ATOMS],
            edge_stack: [0; MAX_FAST_BONDS],
            bond_in_ring: [false; MAX_FAST_BONDS],
            full_blk_edges: [0; MAX_FAST_BONDS],
            full_blk_starts: [0; MAX_FAST_BONDS],
            full_blk_lens: [0; MAX_FAST_BONDS],

            pi_elecs: [-1; MAX_FAST_ATOMS],
            is_arom_atom: [false; MAX_FAST_ATOMS],
            is_arom_bond: [false; MAX_FAST_BONDS],
            cand_adj: [[0; MAX_CAND_DEG]; MAX_FAST_ATOMS],
            cand_deg: [0; MAX_FAST_ATOMS],
            cand_blk_edges: [0; MAX_FAST_BONDS],
            cand_blk_starts: [0; MAX_FAST_BONDS],
            cand_blk_lens: [0; MAX_FAST_BONDS],
            block_verts: [0; MAX_FAST_ATOMS],
            vert_local: [NONE_U16; MAX_FAST_ATOMS],
            blk_adj: [[0; MAX_CAND_DEG]; MAX_BLOCK_VERTS],
            blk_deg: [0; MAX_BLOCK_VERTS],
            bfs_dist: [-1; MAX_BLOCK_VERTS],
            bfs_q: [0; MAX_BLOCK_VERTS],
            bfs_par_cnt: [0; MAX_BLOCK_VERTS],
            bfs_par_ve: [[0; 4]; MAX_BLOCK_VERTS],
            ssr_masks: [0; MAX_SSR_RINGS],
        }
    }
}

/// Zero-alloc SMILES column extraction from a line (strips trailing `\r`/`\n`).
/// - `delimiter == None`: split on ASCII space/tab (skip leading, collapse runs, standard `.smi`).
/// - `delimiter == Some(d)`: split on exact byte `d`, trim spaces/tabs & optional matching `"..."`.
/// Returns `&[]` if `smiles_col` is out of bounds or line is blank.
#[inline]
pub fn extract_smiles_from_line(
    line: &[u8],
    smiles_col: usize,
    delimiter: Option<u8>,
) -> &[u8] {
    let mut end = line.len();
    while end > 0 && (line[end - 1] == b'\n' || line[end - 1] == b'\r') {
        end -= 1;
    }
    let s = &line[..end];
    if s.is_empty() {
        return &[];
    }

    match delimiter {
        None => {
            let len = s.len();
            let mut i = 0usize;
            let mut col = 0usize;
            while i < len {
                while i < len && (s[i] == b' ' || s[i] == b'\t') {
                    i += 1;
                }
                if i >= len {
                    break;
                }
                let start = i;
                while i < len && s[i] != b' ' && s[i] != b'\t' {
                    i += 1;
                }
                if col == smiles_col {
                    return &s[start..i];
                }
                col += 1;
            }
            &[]
        }
        Some(delim) => {
            let mut col = 0usize;
            let mut start = 0usize;
            let len = s.len();
            let mut found: Option<&[u8]> = None;
            let mut i = 0usize;
            while i <= len {
                if i == len || s[i] == delim {
                    if col == smiles_col {
                        found = Some(&s[start..i]);
                        break;
                    }
                    col += 1;
                    start = i + 1;
                }
                i += 1;
            }
            let mut cell = match found {
                Some(c) => c,
                None => return &[],
            };
            while !cell.is_empty() && (cell[0] == b' ' || cell[0] == b'\t') {
                cell = &cell[1..];
            }
            while !cell.is_empty()
                && (cell[cell.len() - 1] == b' ' || cell[cell.len() - 1] == b'\t')
            {
                cell = &cell[..cell.len() - 1];
            }
            if cell.len() >= 2 && cell[0] == b'"' && cell[cell.len() - 1] == b'"' {
                cell = &cell[1..cell.len() - 1];
            }
            cell
        }
    }
}

/// Clears `out` and parses `smiles` (empty `b""` -> 0 atoms, `ParseStatus::Ok`).
#[inline]
pub fn parse_smiles_into(
    smiles: &[u8],
    out: &mut ParsedMol,
    scratch: &mut SmilesScratch,
) -> ParseStatus {
    match parse_smiles_core(smiles, 0, out, scratch) {
        FastParseStatus::Ok | FastParseStatus::PrunedAtomCount => ParseStatus::Ok,
        FastParseStatus::NeedsFallback => ParseStatus::NeedsFallback,
        FastParseStatus::Invalid => ParseStatus::Invalid,
    }
}

/// Clears `out` and parses `smiles`, skipping Stage 5 aromaticity perception and Stage 6
/// `ParsedMol` emission whenever the sanitized RDKit-valid molecule has `< min_atoms` atoms
/// (`atomCount_upper_bound_prune_sound`).
///
/// Always validates syntax, explicit-H stripping, Kekulization, RDKit valence bounds, and
/// ring-membership of lowercase aromatic atoms BEFORE returning `PrunedAtomCount`, so invalid
/// SMILES (e.g. `c1cccc1`, `C(C)(C)(C)(C)C`, `[CH5]`, `c1ccccc1-c`) are NEVER masked.
#[inline]
pub fn parse_smiles_into_with_min_atoms(
    smiles: &[u8],
    min_atoms: usize,
    out: &mut ParsedMol,
    scratch: &mut SmilesScratch,
) -> FastParseStatus {
    parse_smiles_core(smiles, min_atoms, out, scratch)
}

#[inline(always)]
fn parse_smiles_core(
    smiles: &[u8],
    min_atoms: usize,
    out: &mut ParsedMol,
    scratch: &mut SmilesScratch,
) -> FastParseStatus {
    out.clear();
    if smiles.is_empty() {
        return if min_atoms > 0 {
            FastParseStatus::PrunedAtomCount
        } else {
            FastParseStatus::Ok
        };
    }
    if smiles[0].is_ascii_whitespace() || smiles[smiles.len() - 1].is_ascii_whitespace() {
        return FastParseStatus::NeedsFallback;
    }

    // Helper closure mapping internal Stage 1-5 ParseStatus -> FastParseStatus
    #[inline(always)]
    fn map_st(st: ParseStatus) -> FastParseStatus {
        match st {
            ParseStatus::Ok => FastParseStatus::Ok,
            ParseStatus::NeedsFallback => FastParseStatus::NeedsFallback,
            ParseStatus::Invalid => FastParseStatus::Invalid,
        }
    }

    // -------------------------------------------------------------------------
    // Stage 1: Single-pass lexical & topological SMILES parse
    // -------------------------------------------------------------------------
    let mut n_atoms: usize = 0;
    let mut n_bonds: usize = 0;
    let mut prev_atom: u16 = NONE_U16;
    let mut pending_bond: u8 = 0;
    let mut pending_dir: u8 = 0;
    let mut has_explicit_pending: bool = false;
    let mut branch_sp: usize = 0;
    let mut open_ring_mask: u128 = 0;
    let mut just_opened_branch: bool = false;
    let mut just_saw_dot: bool = false;

    let mut has_explicit_h_atom = false;
    let mut has_parsed_arom = false;
    let mut has_metal = false;
    let mut n_ring_closures: u16 = 0;

    let len = smiles.len();
    let mut i: usize = 0;

    while i < len {
        let b = smiles[i];
        match b {
            b'C' | b'c' | b'N' | b'n' | b'O' | b'o' | b'S' | b's' | b'P' | b'p' | b'F' | b'I'
            | b'B' | b'b' => {
                let (z, is_arom, adv) = match b {
                    b'C' => {
                        if i + 1 < len && smiles[i + 1] == b'l' {
                            (17u16, false, 2usize)
                        } else {
                            (6, false, 1)
                        }
                    }
                    b'c' => (6, true, 1),
                    b'N' => (7, false, 1),
                    b'n' => (7, true, 1),
                    b'O' => (8, false, 1),
                    b'o' => (8, true, 1),
                    b'S' => (16, false, 1),
                    b's' => (16, true, 1),
                    b'P' => (15, false, 1),
                    b'p' => (15, true, 1),
                    b'F' => (9, false, 1),
                    b'I' => (53, false, 1),
                    b'B' => {
                        if i + 1 < len && smiles[i + 1] == b'r' {
                            (35, false, 2)
                        } else {
                            (5, false, 1)
                        }
                    }
                    b'b' => (5, true, 1),
                    _ => unreachable!(),
                };
                i += adv;
                if n_atoms >= MAX_FAST_ATOMS {
                    return FastParseStatus::NeedsFallback;
                }
                let idx = n_atoms;
                n_atoms += 1;
                let mut flags = 0u8;
                if is_arom {
                    flags |= FLAG_PARSED_AROM;
                    has_parsed_arom = true;
                }
                scratch.raw_atoms[idx] = RawAtom {
                    atomic_num: z,
                    delta_mass: 0,
                    formal_charge: 0,
                    explicit_hs: 0,
                    implicit_hs: 0,
                    flags,
                };
                scratch.adj_deg[idx] = 0;

                if prev_atom != NONE_U16 {
                    let st = add_raw_bond(
                        scratch,
                        &mut n_bonds,
                        prev_atom,
                        idx as u16,
                        pending_bond,
                        pending_dir,
                        &mut has_parsed_arom,
                    );
                    if st != ParseStatus::Ok {
                        return map_st(st);
                    }
                } else if has_explicit_pending {
                    return FastParseStatus::Invalid;
                }
                prev_atom = idx as u16;
                pending_bond = 0;
                pending_dir = 0;
                has_explicit_pending = false;
                just_opened_branch = false;
                just_saw_dot = false;
            }

            b'[' => {
                let (raw_atom, next_i, st) = parse_bracket_atom(smiles, i);
                if st != ParseStatus::Ok {
                    return map_st(st);
                }
                i = next_i;
                if n_atoms >= MAX_FAST_ATOMS {
                    return FastParseStatus::NeedsFallback;
                }
                let idx = n_atoms;
                n_atoms += 1;
                if raw_atom.atomic_num == 1 {
                    has_explicit_h_atom = true;
                }
                if (raw_atom.flags & FLAG_PARSED_AROM) != 0 {
                    has_parsed_arom = true;
                }
                if (raw_atom.flags & FLAG_IS_METAL) != 0 {
                    has_metal = true;
                }
                scratch.raw_atoms[idx] = raw_atom;
                scratch.adj_deg[idx] = 0;

                if prev_atom != NONE_U16 {
                    let bst = add_raw_bond(
                        scratch,
                        &mut n_bonds,
                        prev_atom,
                        idx as u16,
                        pending_bond,
                        pending_dir,
                        &mut has_parsed_arom,
                    );
                    if bst != ParseStatus::Ok {
                        return map_st(bst);
                    }
                } else if has_explicit_pending {
                    return FastParseStatus::Invalid;
                }
                prev_atom = idx as u16;
                pending_bond = 0;
                pending_dir = 0;
                has_explicit_pending = false;
                just_opened_branch = false;
                just_saw_dot = false;
            }

            b'-' | b'=' | b'#' | b':' | b'/' | b'\\' => {
                // Dative bond `->` -> delegate cleanly to RDKit
                if b == b'-' && i + 1 < len && smiles[i + 1] == b'>' {
                    return FastParseStatus::NeedsFallback;
                }
                if prev_atom == NONE_U16 || has_explicit_pending {
                    return FastParseStatus::Invalid;
                }
                let (bt, dir) = match b {
                    b'-' => (BOND_SINGLE, 0u8),
                    b'=' => (BOND_DOUBLE, 0u8),
                    b'#' => (BOND_TRIPLE, 0u8),
                    b':' => (BOND_AROMATIC, 0u8),
                    b'/' => (BOND_SINGLE, 1u8),
                    b'\\' => (BOND_SINGLE, 2u8),
                    _ => unreachable!(),
                };
                pending_bond = bt;
                pending_dir = dir;
                has_explicit_pending = true;
                i += 1;
            }

            // Dative bond `<-` -> delegate cleanly to RDKit
            b'<' if i + 1 < len && smiles[i + 1] == b'-' => {
                return FastParseStatus::NeedsFallback;
            }

            // Quadruple bond `$`, wildcard `*`, any-bond `~`, or space/tab CXSMILES/name suffix
            b'$' | b'*' | b'~' | b' ' | b'\t' => return FastParseStatus::NeedsFallback,

            b'(' => {
                if prev_atom == NONE_U16 || has_explicit_pending || just_opened_branch {
                    return FastParseStatus::Invalid;
                }
                if branch_sp >= MAX_BRANCH_DEPTH {
                    return FastParseStatus::NeedsFallback;
                }
                scratch.branch_stack[branch_sp] = prev_atom;
                branch_sp += 1;
                just_opened_branch = true;
                i += 1;
            }

            b')' => {
                if branch_sp == 0 || has_explicit_pending || just_opened_branch || just_saw_dot {
                    return FastParseStatus::Invalid;
                }
                branch_sp -= 1;
                prev_atom = scratch.branch_stack[branch_sp];
                i += 1;
            }

            b'.' => {
                if prev_atom == NONE_U16 || has_explicit_pending || just_opened_branch || just_saw_dot
                {
                    return FastParseStatus::Invalid;
                }
                prev_atom = NONE_U16;
                just_saw_dot = true;
                i += 1;
            }

            b'0'..=b'9' => {
                if prev_atom == NONE_U16 || just_opened_branch {
                    return FastParseStatus::Invalid;
                }
                let r = (b - b'0') as usize;
                i += 1;
                let st = handle_ring_closure(
                    scratch,
                    &mut n_bonds,
                    &mut open_ring_mask,
                    &mut n_ring_closures,
                    &mut has_parsed_arom,
                    prev_atom,
                    r,
                    pending_bond,
                    pending_dir,
                );
                if st != ParseStatus::Ok {
                    return map_st(st);
                }
                pending_bond = 0;
                pending_dir = 0;
                has_explicit_pending = false;
            }

            b'%' => {
                if prev_atom == NONE_U16 || just_opened_branch {
                    return FastParseStatus::Invalid;
                }
                if i + 1 < len && smiles[i + 1] == b'(' {
                    return FastParseStatus::NeedsFallback;
                }
                if i + 2 >= len {
                    return FastParseStatus::Invalid;
                }
                let d1 = smiles[i + 1];
                let d2 = smiles[i + 2];
                if !(b'1'..=b'9').contains(&d1) || !(b'0'..=b'9').contains(&d2) {
                    return FastParseStatus::Invalid;
                }
                let r = ((d1 - b'0') as usize) * 10 + ((d2 - b'0') as usize);
                i += 3;
                let st = handle_ring_closure(
                    scratch,
                    &mut n_bonds,
                    &mut open_ring_mask,
                    &mut n_ring_closures,
                    &mut has_parsed_arom,
                    prev_atom,
                    r,
                    pending_bond,
                    pending_dir,
                );
                if st != ParseStatus::Ok {
                    return map_st(st);
                }
                pending_bond = 0;
                pending_dir = 0;
                has_explicit_pending = false;
            }

            _ => return FastParseStatus::Invalid,
        }
    }

    if branch_sp != 0 || open_ring_mask != 0 || has_explicit_pending || just_saw_dot || n_atoms == 0
    {
        return FastParseStatus::Invalid;
    }

    // -------------------------------------------------------------------------
    // Stage 2: Exact RDKit RemoveHs (O(1) skip when no explicit [H] atoms)
    // -------------------------------------------------------------------------
    if has_explicit_h_atom {
        let mut any_removed = false;
        for v in 0..n_atoms {
            scratch.remove_flag[v] = false;
            let a = scratch.raw_atoms[v];
            if a.atomic_num == 1 {
                let keep = (a.flags & FLAG_HAS_ISOTOPE) != 0
                    || a.formal_charge != 0
                    || a.explicit_hs > 0
                    || scratch.adj_deg[v] != 1;
                if !keep {
                    let entry = scratch.adj[v][0];
                    let b_idx = adj_bond(entry) as usize;
                    let rb = scratch.raw_bonds[b_idx];
                    let nbr = adj_nbr(entry) as usize;
                    let keep_bond = if rb.bond_type != BOND_SINGLE
                        || scratch.raw_atoms[nbr].atomic_num == 1
                    {
                        true
                    } else if (rb.flags & BFLAG_DIRECTIONAL) != 0 {
                        // RDKit RemoveHs only retains a directional [H] (bond `/` or `\`)
                        // when neighbor `nbr` has degree 2 and its single other bond is
                        // `BOND_DOUBLE` (e.g. `[H]/C=C`, `[H]/N=C/C`, `[H]/N=N`, `[H]/C=C=C`).
                        // When `nbr` has no `BOND_DOUBLE` (`[H]/C`, `[H]/C#C`, `[H]/c1ccccc1`,
                        // `c1cc[n](/[H])c1`) or `nbr_deg >= 3` with a heavy single bond or
                        // multiple double bonds (`[H]/C(C)=C/C`, `[H]/S(=O)=O`), RDKit strips
                        // `[H]`. When `nbr` has `BOND_DOUBLE` plus another unlabelled `[H]`
                        // single bond (`[H]/C([H])=C/C`), delegate cleanly to RDKit.
                        let nbr_deg = scratch.adj_deg[nbr] as usize;
                        let mut has_double = false;
                        let mut has_other_heavy_single = false;
                        let mut has_other_h_single = false;
                        for k in 0..nbr_deg {
                            let ne = scratch.adj[nbr][k];
                            let nb_bond = adj_bond(ne) as usize;
                            if nb_bond == b_idx {
                                continue;
                            }
                            let nbt = scratch.raw_bonds[nb_bond].bond_type;
                            if nbt == BOND_DOUBLE {
                                has_double = true;
                            } else if nbt == BOND_SINGLE {
                                let other_u = adj_nbr(ne) as usize;
                                let other_a = scratch.raw_atoms[other_u];
                                if other_a.atomic_num == 1
                                    && (other_a.flags & FLAG_HAS_ISOTOPE) == 0
                                    && other_a.formal_charge == 0
                                {
                                    has_other_h_single = true;
                                } else {
                                    has_other_heavy_single = true;
                                }
                            }
                        }
                        if !has_double {
                            false
                        } else if nbr_deg == 2 {
                            true
                        } else if has_other_heavy_single {
                            false
                        } else if has_other_h_single {
                            // e.g. [H]/C([H])=C/C (redundant stereo on =CH2) -> delegate cleanly
                            return FastParseStatus::NeedsFallback;
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !keep_bond {
                        scratch.remove_flag[v] = true;
                        let new_eh = scratch.raw_atoms[nbr].explicit_hs.saturating_add(1);
                        if new_eh > 8 {
                            return FastParseStatus::NeedsFallback;
                        }
                        scratch.raw_atoms[nbr].explicit_hs = new_eh;
                        any_removed = true;
                    }
                }
            }
        }
        if any_removed {
            let mut new_n = 0usize;
            for v in 0..n_atoms {
                if !scratch.remove_flag[v] {
                    scratch.remap[v] = new_n as u16;
                    if new_n != v {
                        scratch.raw_atoms[new_n] = scratch.raw_atoms[v];
                    }
                    scratch.adj_deg[new_n] = 0;
                    new_n += 1;
                } else {
                    scratch.remap[v] = NONE_U16;
                }
            }
            let mut new_m = 0usize;
            for e in 0..n_bonds {
                let rb = scratch.raw_bonds[e];
                let ru = scratch.remap[rb.u as usize];
                let rv = scratch.remap[rb.v as usize];
                if ru != NONE_U16 && rv != NONE_U16 {
                    let bond_id = new_m as u16;
                    scratch.raw_bonds[new_m] = RawBond {
                        u: ru,
                        v: rv,
                        bond_type: rb.bond_type,
                        flags: rb.flags,
                    };
                    let du = scratch.adj_deg[ru as usize] as usize;
                    scratch.adj[ru as usize][du] = pack_adj(rv, bond_id);
                    scratch.adj_deg[ru as usize] = (du + 1) as u8;
                    let dv = scratch.adj_deg[rv as usize] as usize;
                    scratch.adj[rv as usize][dv] = pack_adj(ru, bond_id);
                    scratch.adj_deg[rv as usize] = (dv + 1) as u8;
                    new_m += 1;
                }
            }
            n_atoms = new_n;
            n_bonds = new_m;
        }
    }

    if has_metal {
        for v in 0..n_atoms {
            let a = scratch.raw_atoms[v];
            if (a.flags & FLAG_IS_METAL) != 0 {
                if scratch.adj_deg[v] != 0 || a.explicit_hs != 0 {
                    return FastParseStatus::NeedsFallback;
                }
                if !is_safe_isolated_metal_charge(a.atomic_num, a.formal_charge) {
                    return FastParseStatus::NeedsFallback;
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 3: Exact Kekulization (O(1) skip if no parsed aromatic atoms/bonds)
    // -------------------------------------------------------------------------
    if has_parsed_arom {
        let st = kekulize_parsed_aromatic(scratch, n_atoms, n_bonds);
        if st != ParseStatus::Ok {
            return map_st(st);
        }
    }

    // -------------------------------------------------------------------------
    // Stage 4: Exact Kekule Valence Validation & Implicit-H Calculation
    // -------------------------------------------------------------------------
    for v in 0..n_atoms {
        scratch.bo_sum[v] = 0;
    }
    for e in 0..n_bonds {
        let rb = scratch.raw_bonds[e];
        let bt = rb.bond_type;
        debug_assert!(bt == BOND_SINGLE || bt == BOND_DOUBLE || bt == BOND_TRIPLE);
        scratch.bo_sum[rb.u as usize] = scratch.bo_sum[rb.u as usize].saturating_add(bt);
        scratch.bo_sum[rb.v as usize] = scratch.bo_sum[rb.v as usize].saturating_add(bt);
    }
    for v in 0..n_atoms {
        let a = scratch.raw_atoms[v];
        if (a.flags & FLAG_IS_METAL) != 0 {
            scratch.raw_atoms[v].implicit_hs = 0;
            continue;
        }
        // Delegate RDKit `MolOps::cleanUp` hypervalent oxo rewrites:
        //  - I(=O)... (e.g. `I(=O)O -> [O-][I+]O`, `I(=O)(=O)[O-] -> [O-][I+2]([O-])[O-]`)
        //  - Unsaturated P(=O)(=X) (e.g. `O=P1=CC=CC=C1 -> [O-][p+]1ccccc1`, `O=P(C)=CC -> CC=[P+](C)[O-]`)
        // Normal phosphates/phosphonates/phosphine oxides (`O=P(X)(Y)Z`) have `bo_sum - adj_deg == 1`,
        // so they bypass the loop with zero hot-path overhead.
        if (a.atomic_num == 53 && scratch.bo_sum[v] > scratch.adj_deg[v])
            || (a.atomic_num == 15 && scratch.bo_sum[v] >= scratch.adj_deg[v].saturating_add(2))
        {
            let deg = scratch.adj_deg[v] as usize;
            for k in 0..deg {
                let packed = scratch.adj[v][k];
                let e = adj_bond(packed) as usize;
                if scratch.raw_bonds[e].bond_type == BOND_DOUBLE
                    && scratch.raw_atoms[adj_nbr(packed) as usize].atomic_num == 8
                {
                    return FastParseStatus::NeedsFallback;
                }
            }
        }
        let v_exp = scratch.bo_sum[v].saturating_add(a.explicit_hs);
        if (a.flags & FLAG_NO_IMPLICIT) == 0 {
            match organic_implicit_valence(a.atomic_num, v_exp) {
                Some(target_val) => {
                    scratch.raw_atoms[v].implicit_hs = target_val - v_exp;
                }
                None => return FastParseStatus::NeedsFallback,
            }
        } else {
            match bracket_max_explicit_valence(a.atomic_num, a.formal_charge) {
                Some(max_v) if v_exp <= max_v => {
                    scratch.raw_atoms[v].implicit_hs = 0;
                }
                _ => return FastParseStatus::NeedsFallback,
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 4.5: Exact Atom-Count Early Prune (`atomCount_upper_bound_prune_sound`)
    // Runs AFTER syntax, RemoveHs, Kekulization, and exact RDKit valence validation
    // so chemically invalid tiny SMILES (e.g. `c1cccc1`, `C(C)(C)(C)(C)C`, `[CH5]`,
    // `c1ccccc1-c`, `cc`) are NEVER masked as `PrunedAtomCount`, while skipping
    // Stage 5 Hückel/SSSR/fused aromaticity perception + Stage 6 ParsedMol emission!
    // -------------------------------------------------------------------------
    if min_atoms > 0 && n_atoms < min_atoms {
        if !has_parsed_arom {
            return FastParseStatus::PrunedAtomCount;
        }
        if n_ring_closures == 0 {
            return FastParseStatus::NeedsFallback;
        }
        let n_blks = find_ring_blocks_tarjan(scratch, n_atoms, n_bonds);
        if n_blks == 0 {
            return FastParseStatus::NeedsFallback;
        }
        for v in 0..n_atoms {
            if (scratch.raw_atoms[v].flags & FLAG_PARSED_AROM) != 0 {
                let deg = scratch.adj_deg[v] as usize;
                let mut in_ring = false;
                for k in 0..deg {
                    if scratch.bond_in_ring[adj_bond(scratch.adj[v][k]) as usize] {
                        in_ring = true;
                        break;
                    }
                }
                if !in_ring {
                    return FastParseStatus::NeedsFallback;
                }
            }
        }
        return FastParseStatus::PrunedAtomCount;
    }

    // -------------------------------------------------------------------------
    // Stage 5: Exact RDKit Aromaticity Perception (O(1) skip for acyclic mols)
    // -------------------------------------------------------------------------
    if n_ring_closures > 0 {
        for v in 0..n_atoms {
            scratch.is_arom_atom[v] = false;
        }
        for e in 0..n_bonds {
            scratch.is_arom_bond[e] = false;
        }
        let st = perceive_rdkit_aromaticity(scratch, n_atoms, n_bonds);
        if st != ParseStatus::Ok {
            return map_st(st);
        }

        if has_parsed_arom {
            for v in 0..n_atoms {
                if (scratch.raw_atoms[v].flags & FLAG_PARSED_AROM) != 0 && !scratch.is_arom_atom[v]
                {
                    return FastParseStatus::NeedsFallback;
                }
            }
            for e in 0..n_bonds {
                let rb = scratch.raw_bonds[e];
                if (rb.flags & BFLAG_PARSED_AROM) != 0
                    && !scratch.is_arom_bond[e]
                    && rb.bond_type == BOND_DOUBLE
                {
                    return FastParseStatus::NeedsFallback;
                }
            }
        }
    } else if has_parsed_arom {
        return FastParseStatus::NeedsFallback;
    }

    // -------------------------------------------------------------------------
    // Stage 6: Emit exact RDKit ParsedMol (atoms + bonds)
    // -------------------------------------------------------------------------
    out.atoms.reserve(n_atoms);
    out.bonds.reserve(n_bonds);

    let has_rings = n_ring_closures > 0;
    for v in 0..n_atoms {
        let a = scratch.raw_atoms[v];
        let deg = scratch.adj_deg[v] as usize;
        let mut exp_h_nbrs: u8 = 0;
        if has_explicit_h_atom {
            for k in 0..deg {
                let nb = adj_nbr(scratch.adj[v][k]) as usize;
                if scratch.raw_atoms[nb].atomic_num == 1 {
                    exp_h_nbrs += 1;
                }
            }
        }
        let non_graph_hs = a.explicit_hs + a.implicit_hs;
        let total_degree = (deg as u8) + non_graph_hs;
        let total_hs = non_graph_hs + exp_h_nbrs;
        out.atoms.push(ParsedAtom {
            atomic_num: a.atomic_num,
            total_degree,
            total_hs,
            formal_charge: a.formal_charge,
            delta_mass: a.delta_mass,
            is_aromatic: has_rings && scratch.is_arom_atom[v],
        });
    }

    for e in 0..n_bonds {
        let rb = scratch.raw_bonds[e];
        // RDKit sets isAromatic=true on ring triple bonds (e.g. benzyne C1#CC=CC=C1)
        // while keeping their BondType as TRIPLE (3), NOT AROMATIC (12)!
        let bt = if has_rings && scratch.is_arom_bond[e] && rb.bond_type != BOND_TRIPLE {
            BOND_AROMATIC
        } else {
            rb.bond_type
        };
        out.bonds.push(ParsedBond {
            u: rb.u,
            v: rb.v,
            bond_type: bt,
        });
    }

    FastParseStatus::Ok
}

// =============================================================================
// Stage 1 Helpers: Graph Construction & Bracket Atom Parsing
// =============================================================================

#[inline(always)]
fn add_raw_bond(
    scratch: &mut SmilesScratch,
    n_bonds: &mut usize,
    u: u16,
    v: u16,
    spec_bt: u8,
    dir: u8,
    has_parsed_arom: &mut bool,
) -> ParseStatus {
    if u == v {
        return ParseStatus::Invalid;
    }
    let du = scratch.adj_deg[u as usize] as usize;
    let dv = scratch.adj_deg[v as usize] as usize;
    for k in 0..du {
        if adj_nbr(scratch.adj[u as usize][k]) == v {
            return ParseStatus::Invalid;
        }
    }
    if du >= MAX_DEG || dv >= MAX_DEG || *n_bonds >= MAX_FAST_BONDS {
        return ParseStatus::NeedsFallback;
    }
    let (bt, bflags) = if spec_bt != 0 {
        let mut fl = if dir != 0 { BFLAG_DIRECTIONAL } else { 0 };
        if spec_bt == BOND_AROMATIC {
            fl |= BFLAG_PARSED_AROM;
            *has_parsed_arom = true;
        }
        (spec_bt, fl)
    } else {
        let both_arom = (scratch.raw_atoms[u as usize].flags & FLAG_PARSED_AROM) != 0
            && (scratch.raw_atoms[v as usize].flags & FLAG_PARSED_AROM) != 0;
        if both_arom {
            *has_parsed_arom = true;
            (BOND_AROMATIC, BFLAG_PARSED_AROM)
        } else {
            (BOND_SINGLE, 0)
        }
    };
    let bid = *n_bonds as u16;
    *n_bonds += 1;
    scratch.raw_bonds[bid as usize] = RawBond {
        u,
        v,
        bond_type: bt,
        flags: bflags,
    };
    scratch.adj[u as usize][du] = pack_adj(v, bid);
    scratch.adj_deg[u as usize] = (du + 1) as u8;
    scratch.adj[v as usize][dv] = pack_adj(u, bid);
    scratch.adj_deg[v as usize] = (dv + 1) as u8;
    ParseStatus::Ok
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn handle_ring_closure(
    scratch: &mut SmilesScratch,
    n_bonds: &mut usize,
    open_ring_mask: &mut u128,
    n_ring_closures: &mut u16,
    has_parsed_arom: &mut bool,
    cur_atom: u16,
    r: usize,
    pending_bond: u8,
    pending_dir: u8,
) -> ParseStatus {
    let bit = 1u128 << r;
    if (*open_ring_mask & bit) == 0 {
        *open_ring_mask |= bit;
        scratch.ring_open[r] = RingOpen {
            atom: cur_atom,
            bond_type: pending_bond,
            is_dir: pending_dir,
        };
        ParseStatus::Ok
    } else {
        *open_ring_mask &= !bit;
        let open = scratch.ring_open[r];
        let bt = if open.bond_type != 0 && pending_bond != 0 {
            if open.bond_type != pending_bond {
                return ParseStatus::NeedsFallback;
            }
            open.bond_type
        } else if open.bond_type != 0 {
            open.bond_type
        } else {
            pending_bond
        };
        let dir = open.is_dir | pending_dir;
        *n_ring_closures = n_ring_closures.saturating_add(1);
        add_raw_bond(
            scratch,
            n_bonds,
            open.atom,
            cur_atom,
            bt,
            dir,
            has_parsed_arom,
        )
    }
}

fn parse_bracket_atom(smiles: &[u8], start: usize) -> (RawAtom, usize, ParseStatus) {
    let len = smiles.len();
    let mut i = start + 1;
    let dummy = RawAtom::default();
    if i >= len {
        return (dummy, i, ParseStatus::Invalid);
    }

    let mut isotope: u16 = 0;
    let mut has_iso_digits = false;
    let iso_start = i;
    while i < len && smiles[i].is_ascii_digit() {
        has_iso_digits = true;
        isotope = isotope
            .saturating_mul(10)
            .saturating_add((smiles[i] - b'0') as u16);
        i += 1;
    }
    if i - iso_start >= 2 && smiles[iso_start] == b'0' {
        return (dummy, i, ParseStatus::Invalid);
    }
    if i >= len {
        return (dummy, i, ParseStatus::Invalid);
    }

    if smiles[i] == b'*' || smiles[i] == b'#' {
        return (dummy, i, ParseStatus::NeedsFallback);
    }
    let c0 = smiles[i];
    let (z, is_arom, is_metal, supported) = if c0.is_ascii_lowercase() {
        let c1 = if i + 1 < len { smiles[i + 1] } else { 0 };
        match (c0, c1) {
            (b's', b'e') => {
                i += 2;
                (34u16, true, false, true)
            }
            (b't', b'e') => {
                i += 2;
                (52, true, false, true)
            }
            (b's', b'i') => {
                i += 2;
                (14, true, false, true)
            }
            (b'a', b's') => {
                i += 2;
                (33, true, false, false)
            }
            (b'c', _) => {
                i += 1;
                (6, true, false, true)
            }
            (b'n', _) => {
                i += 1;
                (7, true, false, true)
            }
            (b'o', _) => {
                i += 1;
                (8, true, false, true)
            }
            (b'p', _) => {
                i += 1;
                (15, true, false, true)
            }
            (b's', _) => {
                i += 1;
                (16, true, false, true)
            }
            (b'b', _) => {
                i += 1;
                (5, true, false, true)
            }
            _ => return (dummy, i, ParseStatus::Invalid),
        }
    } else if c0.is_ascii_uppercase() {
        let c1 = if i + 1 < len && smiles[i + 1].is_ascii_lowercase() {
            smiles[i + 1]
        } else {
            0
        };
        if c1 != 0 {
            if let Some((z2, metal2, sup2)) = lookup_element_2(c0, c1) {
                i += 2;
                (z2, false, metal2, sup2)
            } else if let Some((z1, metal1, sup1)) = lookup_element_1(c0) {
                i += 1;
                (z1, false, metal1, sup1)
            } else {
                return (dummy, i, ParseStatus::Invalid);
            }
        } else if let Some((z1, metal1, sup1)) = lookup_element_1(c0) {
            i += 1;
            (z1, false, metal1, sup1)
        } else {
            return (dummy, i, ParseStatus::Invalid);
        }
    } else {
        return (dummy, i, ParseStatus::Invalid);
    };

    if !supported {
        return (dummy, i, ParseStatus::NeedsFallback);
    }

    if i < len && smiles[i] == b'@' {
        i += 1;
        if i < len && smiles[i] == b'@' {
            i += 1;
        } else if i < len && matches!(smiles[i], b'T' | b'A' | b'S' | b'O') {
            return (dummy, i, ParseStatus::NeedsFallback);
        }
    }

    let mut explicit_hs: u8 = 0;
    if i < len && smiles[i] == b'H' {
        i += 1;
        if i < len && smiles[i].is_ascii_digit() {
            let h_start = i;
            let mut h_val: u16 = 0;
            while i < len && smiles[i].is_ascii_digit() {
                h_val = h_val
                    .saturating_mul(10)
                    .saturating_add((smiles[i] - b'0') as u16);
                i += 1;
            }
            if i - h_start >= 2 && smiles[h_start] == b'0' {
                return (dummy, i, ParseStatus::Invalid);
            }
            if h_val > 9 {
                return (dummy, i, ParseStatus::NeedsFallback);
            }
            explicit_hs = h_val as u8;
        } else {
            explicit_hs = 1;
        }
    }

    let mut formal_charge: i8 = 0;
    if i < len && (smiles[i] == b'+' || smiles[i] == b'-') {
        let sign: i8 = if smiles[i] == b'+' { 1 } else { -1 };
        let ch = smiles[i];
        i += 1;
        if i < len && smiles[i].is_ascii_digit() {
            let c_start = i;
            let mut mag: i16 = 0;
            while i < len && smiles[i].is_ascii_digit() {
                mag = mag
                    .saturating_mul(10)
                    .saturating_add((smiles[i] - b'0') as i16);
                i += 1;
            }
            if i - c_start >= 2 && smiles[c_start] == b'0' {
                return (dummy, i, ParseStatus::Invalid);
            }
            if mag > 8 {
                return (dummy, i, ParseStatus::NeedsFallback);
            }
            formal_charge = (mag as i8) * sign;
        } else if i < len && smiles[i] == ch {
            // RDKit only accepts `+`, `++`, `-`, `--` (not `+++`/`---`); a 3rd sign
            // fails the closing `]` check below as `Invalid`.
            i += 1;
            formal_charge = 2 * sign;
        } else {
            formal_charge = sign;
        }
    }

    let mut map_overflow = false;
    if i < len && smiles[i] == b':' {
        i += 1;
        if i >= len || !smiles[i].is_ascii_digit() {
            return (dummy, i, ParseStatus::Invalid);
        }
        let m_start = i;
        let mut map_val: u64 = 0;
        while i < len && smiles[i].is_ascii_digit() {
            map_val = map_val
                .saturating_mul(10)
                .saturating_add((smiles[i] - b'0') as u64);
            i += 1;
        }
        if i - m_start >= 2 && smiles[m_start] == b'0' {
            return (dummy, i, ParseStatus::Invalid);
        }
        // RDKit's SMILES lexer checks `val >= INT_MAX / 10` (`214_748_364`) before
        // shifting the 10th digit, so `2_147_483_639` is the exact max accepted map.
        if map_val > 2_147_483_639 {
            map_overflow = true;
        }
    }

    if i >= len || smiles[i] != b']' {
        return (dummy, i, ParseStatus::Invalid);
    }
    i += 1;
    if map_overflow {
        return (dummy, i, ParseStatus::NeedsFallback);
    }

    let mut flags = FLAG_NO_IMPLICIT;
    if is_arom {
        flags |= FLAG_PARSED_AROM;
    }
    if is_metal {
        flags |= FLAG_IS_METAL;
    }
    let delta_mass = if has_iso_digits && isotope != 0 {
        flags |= FLAG_HAS_ISOTOPE;
        match lookup_isotope_delta_mass(z, isotope) {
            Some(dm) => dm,
            None => return (dummy, i, ParseStatus::NeedsFallback),
        }
    } else {
        0i16
    };

    (
        RawAtom {
            atomic_num: z,
            delta_mass,
            formal_charge,
            explicit_hs,
            implicit_hs: 0,
            flags,
        },
        i,
        ParseStatus::Ok,
    )
}

// =============================================================================
// Periodic Table, Exact RDKit Valences, and Exact RDKit Isotope delta_mass
// =============================================================================

#[inline]
fn lookup_element_1(c0: u8) -> Option<(u16, bool, bool)> {
    match c0 {
        b'H' => Some((1, false, true)),
        b'B' => Some((5, false, true)),
        b'C' => Some((6, false, true)),
        b'N' => Some((7, false, true)),
        b'O' => Some((8, false, true)),
        b'F' => Some((9, false, true)),
        b'P' => Some((15, false, true)),
        b'S' => Some((16, false, true)),
        b'K' => Some((19, true, true)),
        b'V' => Some((23, true, false)),
        b'Y' => Some((39, true, false)),
        b'I' => Some((53, false, true)),
        b'W' => Some((74, true, false)),
        b'U' => Some((92, true, false)),
        _ => None,
    }
}

#[inline]
fn lookup_element_2(c0: u8, c1: u8) -> Option<(u16, bool, bool)> {
    match (c0, c1) {
        (b'L', b'i') => Some((3, true, true)),
        (b'N', b'a') => Some((11, true, true)),
        (b'M', b'g') => Some((12, true, true)),
        (b'A', b'l') => Some((13, true, true)),
        (b'S', b'i') => Some((14, false, true)),
        (b'C', b'l') => Some((17, false, true)),
        (b'C', b'a') => Some((20, true, true)),
        (b'F', b'e') => Some((26, true, true)),
        (b'Z', b'n') => Some((30, true, true)),
        (b'S', b'e') => Some((34, false, true)),
        (b'B', b'r') => Some((35, false, true)),
        (b'T', b'e') => Some((52, false, true)),
        (b'H', b'e') => Some((2, false, false)),
        (b'B', b'e') => Some((4, true, false)),
        (b'N', b'e') => Some((10, false, false)),
        (b'A', b'r') => Some((18, false, false)),
        (b'S', b'c') => Some((21, true, false)),
        (b'T', b'i') => Some((22, true, false)),
        (b'C', b'r') => Some((24, true, false)),
        (b'M', b'n') => Some((25, true, false)),
        (b'C', b'o') => Some((27, true, false)),
        (b'N', b'i') => Some((28, true, false)),
        (b'C', b'u') => Some((29, true, false)),
        (b'G', b'a') => Some((31, true, false)),
        (b'G', b'e') => Some((32, false, false)),
        (b'A', b's') => Some((33, false, false)),
        (b'K', b'r') => Some((36, false, false)),
        (b'R', b'b') => Some((37, true, false)),
        (b'S', b'r') => Some((38, true, false)),
        (b'Z', b'r') => Some((40, true, false)),
        (b'N', b'b') => Some((41, true, false)),
        (b'M', b'o') => Some((42, true, false)),
        (b'T', b'c') => Some((43, true, false)),
        (b'R', b'u') => Some((44, true, false)),
        (b'R', b'h') => Some((45, true, false)),
        (b'P', b'd') => Some((46, true, false)),
        (b'A', b'g') => Some((47, true, false)),
        (b'C', b'd') => Some((48, true, false)),
        (b'I', b'n') => Some((49, true, false)),
        (b'S', b'n') => Some((50, true, false)),
        (b'S', b'b') => Some((51, false, false)),
        (b'X', b'e') => Some((54, false, false)),
        (b'C', b's') => Some((55, true, false)),
        (b'B', b'a') => Some((56, true, false)),
        (b'L', b'a') => Some((57, true, false)),
        (b'C', b'e') => Some((58, true, false)),
        (b'P', b'r') => Some((59, true, false)),
        (b'N', b'd') => Some((60, true, false)),
        (b'P', b'm') => Some((61, true, false)),
        (b'S', b'm') => Some((62, true, false)),
        (b'E', b'u') => Some((63, true, false)),
        (b'G', b'd') => Some((64, true, false)),
        (b'T', b'b') => Some((65, true, false)),
        (b'D', b'y') => Some((66, true, false)),
        (b'H', b'o') => Some((67, true, false)),
        (b'E', b'r') => Some((68, true, false)),
        (b'T', b'm') => Some((69, true, false)),
        (b'Y', b'b') => Some((70, true, false)),
        (b'L', b'u') => Some((71, true, false)),
        (b'H', b'f') => Some((72, true, false)),
        (b'T', b'a') => Some((73, true, false)),
        (b'R', b'e') => Some((75, true, false)),
        (b'O', b's') => Some((76, true, false)),
        (b'I', b'r') => Some((77, true, false)),
        (b'P', b't') => Some((78, true, false)),
        (b'A', b'u') => Some((79, true, false)),
        (b'H', b'g') => Some((80, true, false)),
        (b'T', b'l') => Some((81, true, false)),
        (b'P', b'b') => Some((82, true, false)),
        (b'B', b'i') => Some((83, true, false)),
        (b'P', b'o') => Some((84, true, false)),
        (b'A', b't') => Some((85, false, false)),
        (b'R', b'n') => Some((86, false, false)),
        (b'F', b'r') => Some((87, true, false)),
        (b'R', b'a') => Some((88, true, false)),
        (b'A', b'c') => Some((89, true, false)),
        (b'T', b'h') => Some((90, true, false)),
        (b'P', b'a') => Some((91, true, false)),
        (b'N', b'p') => Some((93, true, false)),
        (b'P', b'u') => Some((94, true, false)),
        (b'A', b'm') => Some((95, true, false)),
        (b'C', b'm') => Some((96, true, false)),
        (b'B', b'k') => Some((97, true, false)),
        (b'C', b'f') => Some((98, true, false)),
        (b'E', b's') => Some((99, true, false)),
        (b'F', b'm') => Some((100, true, false)),
        (b'M', b'd') => Some((101, true, false)),
        (b'N', b'o') => Some((102, true, false)),
        (b'L', b'r') => Some((103, true, false)),
        (b'R', b'f') => Some((104, true, false)),
        (b'D', b'b') => Some((105, true, false)),
        (b'S', b'g') => Some((106, true, false)),
        (b'B', b'h') => Some((107, true, false)),
        (b'H', b's') => Some((108, true, false)),
        (b'M', b't') => Some((109, true, false)),
        (b'D', b's') => Some((110, true, false)),
        (b'R', b'g') => Some((111, true, false)),
        (b'C', b'n') => Some((112, true, false)),
        (b'N', b'h') => Some((113, true, false)),
        (b'F', b'l') => Some((114, true, false)),
        (b'M', b'c') => Some((115, true, false)),
        (b'L', b'v') => Some((116, true, false)),
        (b'T', b's') => Some((117, false, false)),
        (b'O', b'g') => Some((118, false, false)),
        _ => None,
    }
}

#[inline]
fn lookup_isotope_delta_mass(z: u16, iso: u16) -> Option<i16> {
    match (z, iso) {
        (1, 1) => Some(0),
        (1, 2) => Some(1),
        (1, 3) => Some(2),
        (5, 10) => Some(0),
        (5, 11) => Some(0),
        (6, 11) => Some(0),
        (6, 12) => Some(0),
        (6, 13) => Some(0),
        (6, 14) => Some(1),
        (7, 13) => Some(-1),
        (7, 14) => Some(0),
        (7, 15) => Some(0),
        (8, 15) => Some(0),
        (8, 16) => Some(0),
        (8, 17) => Some(1),
        (8, 18) => Some(2),
        (9, 18) => Some(0),
        (9, 19) => Some(0),
        (15, 31) => Some(0),
        (15, 32) => Some(0),
        (15, 33) => Some(1),
        (16, 32) => Some(0),
        (16, 33) => Some(0),
        (16, 34) => Some(1),
        (16, 35) => Some(2),
        (16, 36) => Some(3),
        (17, 35) => Some(0),
        (17, 36) => Some(0),
        (17, 37) => Some(1),
        (35, 79) => Some(0),
        (35, 81) => Some(1),
        (53, 123) => Some(-3),
        (53, 124) => Some(-2),
        (53, 125) => Some(-1),
        (53, 127) => Some(0),
        (53, 131) => Some(4),
        _ => None,
    }
}

#[inline]
fn is_safe_isolated_metal_charge(z: u16, chg: i8) -> bool {
    matches!(
        (z, chg),
        (3, 0 | 1)
            | (11, 0 | 1)
            | (12, 0 | 2)
            | (13, 0 | 3)
            | (19, 0 | 1)
            | (20, 0 | 2)
            | (26, 0 | 2 | 3)
            | (30, 0 | 2)
    )
}

#[inline]
fn organic_implicit_valence(z: u16, v_exp: u8) -> Option<u8> {
    match z {
        5 => (v_exp <= 3).then_some(3),
        6 => (v_exp <= 4).then_some(4),
        7 => (v_exp <= 3).then_some(3),
        8 => (v_exp <= 2).then_some(2),
        9 | 17 | 35 => (v_exp <= 1).then_some(1),
        15 => {
            if v_exp <= 3 {
                Some(3)
            } else if v_exp <= 5 {
                Some(5)
            } else {
                None
            }
        }
        16 => {
            if v_exp <= 2 {
                Some(2)
            } else if v_exp <= 4 {
                Some(4)
            } else if v_exp <= 6 {
                Some(6)
            } else {
                None
            }
        }
        53 => {
            if v_exp <= 1 {
                Some(1)
            } else if v_exp <= 3 {
                Some(3)
            } else if v_exp <= 5 {
                Some(5)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[inline]
fn bracket_max_explicit_valence(z: u16, chg: i8) -> Option<u8> {
    match (z, chg) {
        (1, 0) => Some(1),
        (1, 1) | (1, -1) => Some(0),
        (5, 0) => Some(3),
        (5, -1) => Some(4),
        (5, 1) => Some(2),
        (6, 0) => Some(4),
        (6, 1) | (6, -1) => Some(3),
        (7, 0) => Some(3),
        (7, 1) => Some(4),
        (7, -1) => Some(2),
        (8, 0) => Some(2),
        (8, 1) => Some(3),
        (8, -1) => Some(1),
        (9 | 17 | 35, 0) => Some(1),
        (9 | 17 | 35, -1) => Some(0),
        (14, 0) => Some(4),
        (14, -1) => Some(5),
        (14, 1) => Some(3),
        (15, 0) => Some(5),
        (15, 1) => Some(4),
        (15, -1) => Some(6),
        (16 | 34 | 52, 0) => Some(6),
        (16 | 34 | 52, 1) | (16 | 34 | 52, -1) => Some(5),
        (53, 0) => Some(5),
        (53, -1) => Some(0),
        _ => None,
    }
}

#[inline]
fn outer_electrons(z: u16) -> u8 {
    match z {
        1 => 1,
        5 => 3,
        6 | 14 => 4,
        7 | 15 | 33 => 5,
        8 | 16 | 34 | 52 => 6,
        9 | 17 | 35 | 53 => 7,
        _ => 0,
    }
}

/// Exact RDKit `PeriodicTable::moreElectroNegative(nbr_z, atom_z)`:
/// returns `Some(true)` iff `nbr_z` has strictly more outer electrons than `atom_z`,
/// or the same outer electrons with a strictly smaller atomic number (higher period).
/// Returns `None` for elements outside the supported valence table.
#[inline]
fn more_electronegative(nbr_z: u16, atom_z: u16) -> Option<bool> {
    let nbr_outer = outer_electrons(nbr_z);
    let atom_outer = outer_electrons(atom_z);
    if nbr_outer == 0 || atom_outer == 0 {
        return None;
    }
    Some(nbr_outer > atom_outer || (nbr_outer == atom_outer && nbr_z < atom_z))
}

// =============================================================================
// Stage 3: Exact Kekulization of Parsed Aromatic Subgraph via Perfect Matching
// =============================================================================

fn kekulize_parsed_aromatic(
    scratch: &mut SmilesScratch,
    n_atoms: usize,
    n_bonds: usize,
) -> ParseStatus {
    // Linear bond scan for arom_deg and non_arom_bo (cache-friendly, no adj indirection!)
    for v in 0..n_atoms {
        scratch.arom_deg[v] = 0;
        scratch.non_arom_bo[v] = scratch.raw_atoms[v].explicit_hs;
        scratch.needs_double[v] = false;
        scratch.kek_deg[v] = 0;
        scratch.kek_match[v] = NONE_U16;
        scratch.kek_vis[v] = false;
    }
    for e in 0..n_bonds {
        let rb = scratch.raw_bonds[e];
        let u = rb.u as usize;
        let v = rb.v as usize;
        if rb.bond_type == BOND_AROMATIC {
            scratch.arom_deg[u] += 1;
            scratch.arom_deg[v] += 1;
        } else {
            let bt = rb.bond_type;
            scratch.non_arom_bo[u] = scratch.non_arom_bo[u].saturating_add(bt);
            scratch.non_arom_bo[v] = scratch.non_arom_bo[v].saturating_add(bt);
        }
    }

    let mut n_need: usize = 0;
    for v in 0..n_atoms {
        let arom_deg = scratch.arom_deg[v];
        let a = scratch.raw_atoms[v];
        if arom_deg == 0 {
            if (a.flags & FLAG_PARSED_AROM) != 0 {
                return ParseStatus::NeedsFallback;
            }
            continue;
        }
        if arom_deg > 3 || scratch.adj_deg[v].saturating_add(a.explicit_hs) > 3 {
            return ParseStatus::NeedsFallback;
        }
        let s = scratch.non_arom_bo[v].saturating_add(arom_deg);
        let no_imp = (a.flags & FLAG_NO_IMPLICIT) != 0;
        let need = match (a.atomic_num, a.formal_charge) {
            (6, 0) | (14, 0) => {
                if !no_imp {
                    if s == 2 || s == 3 {
                        true
                    } else if s == 4 {
                        false
                    } else {
                        return ParseStatus::NeedsFallback;
                    }
                } else if s == 3 {
                    true
                } else if s == 4 {
                    false
                } else {
                    return ParseStatus::NeedsFallback;
                }
            }
            (6, -1) | (6, 1) => {
                if s == 3 {
                    false
                } else {
                    return ParseStatus::NeedsFallback;
                }
            }
            (7, chg) | (15, chg) if (-1..=1).contains(&chg) => {
                let target = (3i8 + chg) as u8;
                if s + 1 == target {
                    true
                } else if s == target {
                    false
                } else {
                    return ParseStatus::NeedsFallback;
                }
            }
            (8, chg) | (16, chg) | (34, chg) | (52, chg) if (0..=1).contains(&chg) => {
                let target = (2i8 + chg) as u8;
                if s + 1 == target {
                    true
                } else if s == target {
                    false
                } else {
                    return ParseStatus::NeedsFallback;
                }
            }
            (5, chg) if (-1..=0).contains(&chg) => {
                let target = (3i8 - chg) as u8;
                if s + 1 == target {
                    true
                } else if s == target {
                    false
                } else {
                    return ParseStatus::NeedsFallback;
                }
            }
            _ => return ParseStatus::NeedsFallback,
        };
        if need {
            scratch.needs_double[v] = true;
            n_need += 1;
        }
    }

    if (n_need & 1) != 0 {
        return ParseStatus::NeedsFallback;
    }

    if n_need > 0 {
        for e in 0..n_bonds {
            let rb = scratch.raw_bonds[e];
            if rb.bond_type == BOND_AROMATIC
                && scratch.needs_double[rb.u as usize]
                && scratch.needs_double[rb.v as usize]
            {
                let u = rb.u as usize;
                let v = rb.v as usize;
                let du = scratch.kek_deg[u] as usize;
                let dv = scratch.kek_deg[v] as usize;
                scratch.kek_nbr[u][du] = rb.v;
                scratch.kek_deg[u] = (du + 1) as u8;
                scratch.kek_nbr[v][dv] = rb.u;
                scratch.kek_deg[v] = (dv + 1) as u8;
            }
        }

        let mut rem_len = 0usize;
        for start in 0..n_atoms {
            if !scratch.needs_double[start] || scratch.kek_vis[start] {
                continue;
            }
            let mut qh = 0usize;
            let mut qt = 0usize;
            scratch.kek_queue[qt] = start as u16;
            qt += 1;
            scratch.kek_vis[start] = true;
            let mut all_deg2 = true;
            while qh < qt {
                let u = scratch.kek_queue[qh] as usize;
                qh += 1;
                let d = scratch.kek_deg[u];
                if d == 0 {
                    return ParseStatus::NeedsFallback;
                }
                if d != 2 {
                    all_deg2 = false;
                }
                for k in 0..(d as usize) {
                    let nb = scratch.kek_nbr[u][k] as usize;
                    if !scratch.kek_vis[nb] {
                        scratch.kek_vis[nb] = true;
                        scratch.kek_queue[qt] = nb as u16;
                        qt += 1;
                    }
                }
            }
            if (qt & 1) != 0 {
                return ParseStatus::NeedsFallback;
            }
            if all_deg2 {
                let mut cur = start;
                let mut prev = NONE_U16 as usize;
                let mut pair = true;
                for _ in 0..qt {
                    let n0 = scratch.kek_nbr[cur][0] as usize;
                    let n1 = scratch.kek_nbr[cur][1] as usize;
                    let next = if n0 != prev { n0 } else { n1 };
                    if pair {
                        scratch.kek_match[cur] = next as u16;
                        scratch.kek_match[next] = cur as u16;
                    }
                    pair = !pair;
                    prev = cur;
                    cur = next;
                }
            } else {
                for qi in 0..qt {
                    scratch.kek_rem[rem_len] = scratch.kek_queue[qi];
                    rem_len += 1;
                }
            }
        }

        if rem_len > 0 && !kekule_peel_and_solve(scratch, rem_len) {
            return ParseStatus::NeedsFallback;
        }
    }

    for e in 0..n_bonds {
        if scratch.raw_bonds[e].bond_type == BOND_AROMATIC {
            let u = scratch.raw_bonds[e].u as usize;
            let v = scratch.raw_bonds[e].v;
            scratch.raw_bonds[e].bond_type = if scratch.kek_match[u] == v {
                BOND_DOUBLE
            } else {
                BOND_SINGLE
            };
        }
    }

    ParseStatus::Ok
}

fn kekule_peel_and_solve(scratch: &mut SmilesScratch, rem_len: usize) -> bool {
    let mut qh = 0usize;
    let mut qt = 0usize;
    for idx in 0..rem_len {
        let u = scratch.kek_rem[idx] as usize;
        let d = scratch.kek_deg[u];
        scratch.kek_free_deg[u] = d;
        if d == 1 {
            scratch.kek_queue[qt] = u as u16;
            qt += 1;
        }
    }

    while qh < qt {
        let u = scratch.kek_queue[qh] as usize;
        qh += 1;
        if scratch.kek_match[u] != NONE_U16 {
            continue;
        }
        let d = scratch.kek_deg[u] as usize;
        let mut only_nbr = NONE_U16;
        for k in 0..d {
            let nb = scratch.kek_nbr[u][k];
            if scratch.kek_match[nb as usize] == NONE_U16 {
                only_nbr = nb;
                break;
            }
        }
        if only_nbr == NONE_U16 {
            return false;
        }
        let v = only_nbr as usize;
        scratch.kek_match[u] = only_nbr;
        scratch.kek_match[v] = u as u16;
        let dv = scratch.kek_deg[v] as usize;
        for k in 0..dv {
            let w = scratch.kek_nbr[v][k] as usize;
            if scratch.kek_match[w] == NONE_U16 {
                let fd = scratch.kek_free_deg[w].saturating_sub(1);
                scratch.kek_free_deg[w] = fd;
                if fd == 0 {
                    return false;
                }
                if fd == 1 {
                    scratch.kek_queue[qt] = w as u16;
                    qt += 1;
                }
            }
        }
    }

    let mut active_len = 0usize;
    for idx in 0..rem_len {
        let u = scratch.kek_rem[idx] as usize;
        if scratch.kek_match[u] == NONE_U16 {
            scratch.kek_active[active_len] = u as u16;
            active_len += 1;
        }
    }
    if active_len == 0 {
        return true;
    }

    let mut steps = 0u32;
    kekule_backtrack(scratch, active_len, 0, &mut steps)
}

fn kekule_backtrack(
    scratch: &mut SmilesScratch,
    active_len: usize,
    trail_base: usize,
    steps: &mut u32,
) -> bool {
    *steps += 1;
    if *steps > MAX_KEKULE_STEPS {
        return false;
    }

    let mut trail_top = trail_base;
    let mut best_u: u16;
    let mut best_deg: u8;
    loop {
        let mut forced = false;
        best_u = NONE_U16;
        best_deg = u8::MAX;
        for idx in 0..active_len {
            let u = scratch.kek_active[idx] as usize;
            if scratch.kek_match[u] != NONE_U16 {
                continue;
            }
            let d = scratch.kek_deg[u] as usize;
            let mut free_cnt = 0u8;
            let mut only_nbr = NONE_U16;
            for k in 0..d {
                let nb = scratch.kek_nbr[u][k];
                if scratch.kek_match[nb as usize] == NONE_U16 {
                    free_cnt += 1;
                    only_nbr = nb;
                }
            }
            if free_cnt == 0 {
                while trail_top > trail_base {
                    trail_top -= 1;
                    let (a, b) = scratch.kek_trail[trail_top];
                    scratch.kek_match[a as usize] = NONE_U16;
                    scratch.kek_match[b as usize] = NONE_U16;
                }
                return false;
            }
            if free_cnt == 1 {
                scratch.kek_match[u] = only_nbr;
                scratch.kek_match[only_nbr as usize] = u as u16;
                scratch.kek_trail[trail_top] = (u as u16, only_nbr);
                trail_top += 1;
                forced = true;
            } else if free_cnt < best_deg {
                best_deg = free_cnt;
                best_u = u as u16;
            }
        }
        if !forced {
            break;
        }
    }

    if best_u == NONE_U16 {
        return true;
    }

    let u = best_u as usize;
    let d = scratch.kek_deg[u] as usize;
    let mut cands = [(0u8, 0u16); MAX_KEK_DEG];
    let mut n_cands = 0usize;
    for k in 0..d {
        let nb = scratch.kek_nbr[u][k];
        if scratch.kek_match[nb as usize] == NONE_U16 {
            cands[n_cands] = (scratch.kek_deg[nb as usize], nb);
            n_cands += 1;
        }
    }
    for a in 1..n_cands {
        let key = cands[a];
        let mut b = a;
        while b > 0 && cands[b - 1].0 > key.0 {
            cands[b] = cands[b - 1];
            b -= 1;
        }
        cands[b] = key;
    }

    for k in 0..n_cands {
        let nb = cands[k].1;
        scratch.kek_match[u] = nb;
        scratch.kek_match[nb as usize] = best_u;
        scratch.kek_trail[trail_top] = (best_u, nb);
        if kekule_backtrack(scratch, active_len, trail_top + 1, steps) {
            return true;
        }
        scratch.kek_match[u] = NONE_U16;
        scratch.kek_match[nb as usize] = NONE_U16;
    }

    while trail_top > trail_base {
        trail_top -= 1;
        let (a, b) = scratch.kek_trail[trail_top];
        scratch.kek_match[a as usize] = NONE_U16;
        scratch.kek_match[b as usize] = NONE_U16;
    }
    false
}

// =============================================================================
// Stage 5: Exact RDKit Aromaticity Perception (Single-Pass Tarjan + Theta Fast Path)
// =============================================================================

fn find_ring_blocks_tarjan(scratch: &mut SmilesScratch, n_atoms: usize, n_bonds: usize) -> usize {
    for v in 0..n_atoms {
        scratch.disc[v] = 0;
        scratch.low[v] = 0;
    }
    for e in 0..n_bonds {
        scratch.bond_in_ring[e] = false;
    }

    let mut timer: u16 = 0;
    let mut estop: usize = 0;
    let mut n_blks: usize = 0;
    let mut blk_cursor: usize = 0;

    for root in 0..n_atoms {
        if scratch.disc[root] != 0 || scratch.adj_deg[root] < 2 {
            continue;
        }
        timer += 1;
        scratch.disc[root] = timer;
        scratch.low[root] = timer;
        let mut sp: usize = 1;
        scratch.dfs_stack[0] = DfsFrame {
            u: root as u16,
            parent_edge: NONE_U16,
            adj_idx: 0,
        };

        while sp > 0 {
            let top = sp - 1;
            let u = scratch.dfs_stack[top].u as usize;
            let p_edge = scratch.dfs_stack[top].parent_edge;
            let k = scratch.dfs_stack[top].adj_idx as usize;

            if k < scratch.adj_deg[u] as usize {
                scratch.dfs_stack[top].adj_idx = (k + 1) as u8;
                let packed = scratch.adj[u][k];
                let e = adj_bond(packed);
                if e == p_edge {
                    continue;
                }
                let v = adj_nbr(packed) as usize;
                if scratch.adj_deg[v] < 2 {
                    continue;
                }
                if scratch.disc[v] == 0 {
                    scratch.edge_stack[estop] = e;
                    estop += 1;
                    timer += 1;
                    scratch.disc[v] = timer;
                    scratch.low[v] = timer;
                    scratch.dfs_stack[sp] = DfsFrame {
                        u: v as u16,
                        parent_edge: e,
                        adj_idx: 0,
                    };
                    sp += 1;
                } else if scratch.disc[v] < scratch.disc[u] {
                    scratch.edge_stack[estop] = e;
                    estop += 1;
                    if scratch.disc[v] < scratch.low[u] {
                        scratch.low[u] = scratch.disc[v];
                    }
                }
            } else {
                sp -= 1;
                if sp > 0 {
                    let parent = scratch.dfs_stack[sp - 1].u as usize;
                    if scratch.low[u] < scratch.low[parent] {
                        scratch.low[parent] = scratch.low[u];
                    }
                    if scratch.low[u] >= scratch.disc[parent] {
                        let old_estop = estop;
                        while estop > 0 {
                            estop -= 1;
                            if scratch.edge_stack[estop] == p_edge {
                                break;
                            }
                        }
                        let cnt = old_estop - estop;
                        if cnt >= 3 {
                            scratch.full_blk_starts[n_blks] = blk_cursor as u16;
                            scratch.full_blk_lens[n_blks] = cnt as u16;
                            n_blks += 1;
                            for idx in estop..old_estop {
                                let be = scratch.edge_stack[idx];
                                scratch.bond_in_ring[be as usize] = true;
                                scratch.full_blk_edges[blk_cursor] = be;
                                blk_cursor += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    n_blks
}

#[inline]
fn is_ring_radical(a: RawAtom, total_val: u8) -> bool {
    if (a.flags & FLAG_NO_IMPLICIT) == 0 {
        return false;
    }
    let chg = a.formal_charge;
    let def_val_adj: i8 = match a.atomic_num {
        5 => 3 - chg,
        6 | 14 => 4 - chg.abs(),
        7 | 15 => 3 + chg,
        8 | 16 | 34 | 52 => 2 + chg,
        _ => return false,
    };
    (total_val as i8) < def_val_adj
}

/// Cold-path exact check for mixed sp2+sp3 fused blocks (General Path D):
/// Determines whether a simple cycle of length `cyc_len` (given by global edge indices
/// `edges[0..cyc_len]`) is a genuine symmetrized-SSSR ring in the FULL molecular graph
/// (i.e., NOT a phantom cycle created by removing an sp3 bridge shortcut such as
/// 1,6-methano[10]annulene `C1=CC=C2C=CC=CC=C1C2` or 1,4-methanobenzene `C1=CC2=CC=C1C2`).
/// Returns `true` iff at least one edge `e = (u, v)` of the cycle has shortest-path
/// distance `>= cyc_len - 1` between `u` and `v` in `G \ {e}`.
#[cold]
fn is_simple_cycle_full_graph_ssr(
    scratch: &SmilesScratch,
    n_atoms: usize,
    edges: &[u16],
) -> bool {
    let cyc_len = edges.len();
    if cyc_len < 3 {
        return false;
    }
    let target = (cyc_len - 1) as i16;
    let mut dist = [-1i16; MAX_FAST_ATOMS];
    let mut q = [0u16; MAX_FAST_ATOMS];
    for &ge in edges {
        let rb = scratch.raw_bonds[ge as usize];
        let src = rb.u as usize;
        let dst = rb.v as usize;
        for d in dist.iter_mut().take(n_atoms) {
            *d = -1;
        }
        dist[src] = 0;
        let mut qh = 0usize;
        let mut qt = 1usize;
        q[0] = rb.u;
        let mut found_shorter = false;
        while qh < qt {
            let u = q[qh] as usize;
            qh += 1;
            let du = dist[u];
            if du + 1 >= target {
                break; // cannot beat `target` anymore
            }
            let nd = du + 1;
            let deg = scratch.adj_deg[u] as usize;
            for k in 0..deg {
                let packed = scratch.adj[u][k];
                let e = adj_bond(packed);
                if e == ge {
                    continue;
                }
                let nb = adj_nbr(packed) as usize;
                if nb == dst {
                    found_shorter = true;
                    break;
                }
                if dist[nb] == -1 {
                    dist[nb] = nd;
                    q[qt] = nb as u16;
                    qt += 1;
                }
            }
            if found_shorter {
                break;
            }
        }
        if !found_shorter {
            return true; // This edge has shortest cycle == cyc_len in the full graph!
        }
    }
    false
}

/// Fast O(V) filter: returns true only if the cycle contains >= 2 vertices with an incident
/// ring bond going OUTSIDE the cycle (i.e. `ring_deg(v) >= 3`, covering both direct sp3 bridges
/// like `-CH2-` and mixed bridges like `-O-CH2-` where `O` has `pi >= 0`!) that are NOT a
/// single adjacent edge pair in the cycle.
#[inline]
fn cycle_needs_sp3_ssr_check(scratch: &SmilesScratch, edges: &[u16]) -> bool {
    let mut attach_cnt = 0usize;
    let mut a0 = NONE_U16;
    let mut a1 = NONE_U16;
    for &ge in edges {
        let rb = scratch.raw_bonds[ge as usize];
        for v_u16 in [rb.u, rb.v] {
            if v_u16 == a0 || v_u16 == a1 {
                continue;
            }
            let v = v_u16 as usize;
            let deg = scratch.adj_deg[v] as usize;
            let mut ring_deg = 0u8;
            for k in 0..deg {
                let e = adj_bond(scratch.adj[v][k]) as usize;
                if scratch.bond_in_ring[e] {
                    ring_deg += 1;
                }
            }
            if ring_deg >= 3 {
                attach_cnt += 1;
                if attach_cnt == 1 {
                    a0 = v_u16;
                } else if attach_cnt == 2 {
                    a1 = v_u16;
                } else {
                    return true;
                }
            }
        }
    }
    if attach_cnt < 2 {
        return false;
    }
    for &ge in edges {
        let rb = scratch.raw_bonds[ge as usize];
        if (rb.u == a0 && rb.v == a1) || (rb.u == a1 && rb.v == a0) {
            return false;
        }
    }
    true
}

/// Checks whether a 2-coordinate ring atom `v` (`adj_deg[v] == 2`, e.g. neutral `-O-`/`-S-`)
/// lies in at least one ring of size `<= 8` in the full molecular graph (`dist(n0, n1) <= 6`
/// in `G \ {v}`). Marked `#[cold]` so it adds zero overhead on the hot path (`v_b <= 8` or
/// simple isolated rings).
#[cold]
fn deg2_atom_in_ring_le_8(scratch: &SmilesScratch, n_atoms: usize, v: usize) -> bool {
    if scratch.adj_deg[v] != 2 {
        return false;
    }
    let n0 = adj_nbr(scratch.adj[v][0]) as usize;
    let n1 = adj_nbr(scratch.adj[v][1]) as usize;
    let mut dist = [-1i8; MAX_FAST_ATOMS];
    let mut q = [0u16; MAX_FAST_ATOMS];
    debug_assert!(n_atoms <= MAX_FAST_ATOMS);
    dist[v] = 0; // block v
    dist[n0] = 0;
    let mut qh = 0usize;
    let mut qt = 1usize;
    q[0] = n0 as u16;

    while qh < qt {
        let u = q[qh] as usize;
        qh += 1;
        let du = dist[u];
        if du >= 6 {
            continue;
        }
        let nd = du + 1;
        let deg = scratch.adj_deg[u] as usize;
        for k in 0..deg {
            let nb = adj_nbr(scratch.adj[u][k]) as usize;
            if nb == n1 {
                return true; // cycle length = 2 + nd <= 8
            }
            if dist[nb] == -1 {
                dist[nb] = nd;
                q[qt] = nb as u16;
                qt += 1;
            }
        }
    }
    false
}

fn count_atom_elecs_rdkit(
    scratch: &SmilesScratch,
    n_atoms: usize,
    v: usize,
    blk_v_cnt: usize,
    blk_is_simple: bool,
) -> Result<i8, ()> {
    let a = scratch.raw_atoms[v];
    let z = a.atomic_num;
    if !matches!(z, 5 | 6 | 7 | 8 | 14 | 15 | 16 | 34 | 52) {
        return Ok(-1);
    }

    let deg = scratch.adj_deg[v] as usize;
    let total_deg = (deg as u8) + a.explicit_hs + a.implicit_hs;
    if total_deg > 3 {
        return Ok(-1);
    }

    let mut n_ring_double: u8 = 0;
    let mut n_ring_triple: u8 = 0;
    let mut n_exo_double: u8 = 0;
    let mut n_exo_triple: u8 = 0;
    let mut exo_double_nbr_z: u16 = 0;

    for k in 0..deg {
        let packed = scratch.adj[v][k];
        let e = adj_bond(packed) as usize;
        let bt = scratch.raw_bonds[e].bond_type;
        if bt == BOND_DOUBLE {
            if scratch.bond_in_ring[e] {
                n_ring_double += 1;
            } else {
                n_exo_double += 1;
                exo_double_nbr_z = scratch.raw_atoms[adj_nbr(packed) as usize].atomic_num;
            }
        } else if bt == BOND_TRIPLE {
            if scratch.bond_in_ring[e] {
                n_ring_triple += 1;
            } else {
                n_exo_triple += 1;
            }
        }
    }

    let total_val = scratch.bo_sum[v] + a.explicit_hs + a.implicit_hs;
    if is_ring_radical(a, total_val) {
        return Err(());
    }

    let chg = a.formal_charge;
    if n_exo_triple > 0 || n_ring_double > 1 || n_exo_double > 1 {
        return Ok(-1);
    }
    if (n_ring_double > 0 || n_ring_triple > 0) && n_exo_double > 0 {
        return Ok(-1);
    }

    if n_ring_double == 0 && n_ring_triple == 0 && n_exo_double == 0 {
        let pi = match (z, chg, total_val) {
            (5, 1, 2) => 0,
            (6 | 14, -1, 3) => 2,
            (6 | 14, 1, 3) => 0,
            (7 | 15, 0, 3) | (7 | 15, -1, 2) => 2,
            (8 | 16, 0, 2) => {
                // RDKit AROMATICITY_RDKIT: neutral 2-coord O/S only contribute 2 pi electrons
                // if their smallest ring in the full molecular graph has size <= 8.
                let ok_ring8 = if blk_v_cnt <= 8 {
                    true
                } else if blk_is_simple {
                    false
                } else {
                    deg2_atom_in_ring_le_8(scratch, n_atoms, v)
                };
                if ok_ring8 { 2 } else { -1 }
            }
            (8 | 16, 1, 3) => 2,
            (34 | 52, 0, 2) | (34 | 52, 1, 3) => 2,
            _ => -1,
        };
        return Ok(pi);
    }

    if (n_ring_double == 1 && n_ring_triple == 0) || (n_ring_triple == 1 && n_ring_double == 0) {
        let pi = match (z, chg, total_val) {
            (6 | 14, 0, 4) | (6 | 14, -1, 3) => 1,
            (6 | 14, 1, 3) => 2,
            (7 | 15, 0, 3) | (7 | 15, 1, 4) => 1,
            (8 | 16 | 34 | 52, 1, 3) => 1,
            (5, 0, 3) | (5, -1, 4) => 1,
            _ => -1,
        };
        return Ok(pi);
    }

    if n_exo_double == 1 && n_ring_double == 0 && n_ring_triple == 0 {
        match (z, chg, total_val) {
            (5, -1, 4) | (6 | 14, 0, 4) | (7 | 15, 1, 4) if total_deg == 3 => {
                match more_electronegative(exo_double_nbr_z, z) {
                    Some(true) => return Ok(0),
                    Some(false) => return Ok(1),
                    None => return Err(()),
                }
            }
            (15 | 16 | 34 | 52, 0, _) | (16, 1, _) => return Ok(-1),
            _ => return Err(()),
        }
    }

    Ok(-1)
}

fn perceive_rdkit_aromaticity(
    scratch: &mut SmilesScratch,
    n_atoms: usize,
    n_bonds: usize,
) -> ParseStatus {
    let n_full_blks = find_ring_blocks_tarjan(scratch, n_atoms, n_bonds);
    if n_full_blks == 0 {
        return ParseStatus::Ok;
    }

    for fb in 0..n_full_blks {
        let start = scratch.full_blk_starts[fb] as usize;
        let e_b = scratch.full_blk_lens[fb] as usize;

        let mut v_b = 0usize;
        for idx in 0..e_b {
            let e = scratch.full_blk_edges[start + idx] as usize;
            let rb = scratch.raw_bonds[e];
            let u = rb.u as usize;
            let v = rb.v as usize;
            if scratch.vert_local[u] == NONE_U16 {
                scratch.vert_local[u] = v_b as u16;
                scratch.block_verts[v_b] = rb.u;
                v_b += 1;
            }
            if scratch.vert_local[v] == NONE_U16 {
                scratch.vert_local[v] = v_b as u16;
                scratch.block_verts[v_b] = rb.v;
                v_b += 1;
            }
        }

        let blk_is_simple = e_b == v_b;
        let mut all_cand = true;
        let mut cand_v_cnt = 0usize;
        let mut pi_sum: i32 = 0;
        let mut fallback = false;
        for vi in 0..v_b {
            let gv = scratch.block_verts[vi] as usize;
            match count_atom_elecs_rdkit(scratch, n_atoms, gv, v_b, blk_is_simple) {
                Ok(pi) => {
                    scratch.pi_elecs[gv] = pi;
                    if pi >= 0 {
                        cand_v_cnt += 1;
                        pi_sum += pi as i32;
                    } else {
                        all_cand = false;
                    }
                }
                Err(()) => {
                    fallback = true;
                    break;
                }
            }
        }

        if fallback {
            for vi in 0..v_b {
                scratch.vert_local[scratch.block_verts[vi] as usize] = NONE_U16;
            }
            return ParseStatus::NeedsFallback;
        }

        // Fast path A: Simple isolated ring (e_b == v_b)
        if e_b == v_b {
            if all_cand && pi_sum >= 2 && (pi_sum - 2) % 4 == 0 {
                for vi in 0..v_b {
                    scratch.is_arom_atom[scratch.block_verts[vi] as usize] = true;
                }
                for idx in 0..e_b {
                    scratch.is_arom_bond[scratch.full_blk_edges[start + idx] as usize] = true;
                }
            }
            for vi in 0..v_b {
                scratch.vert_local[scratch.block_verts[vi] as usize] = NONE_U16;
            }
            continue;
        }

        // Fast path B: Aliphatic fused/bridged scaffold (< 3 candidate atoms)
        if cand_v_cnt < 3 {
            for vi in 0..v_b {
                scratch.vert_local[scratch.block_verts[vi] as usize] = NONE_U16;
            }
            continue;
        }

        // Fast path C: Pure all-candidate fused block (ZERO 2nd Tarjan pass!)
        if all_cand {
            for idx in 0..e_b {
                scratch.cand_blk_edges[idx] = scratch.full_blk_edges[start + idx];
            }
            let st = evaluate_fused_aromatic_block(scratch, n_atoms, 0, e_b, v_b, false);
            for vi in 0..v_b {
                scratch.vert_local[scratch.block_verts[vi] as usize] = NONE_U16;
            }
            if st != ParseStatus::Ok {
                return st;
            }
            continue;
        }

        // General path D: Mixed sp2+sp3 fused block (filter out sp3 atoms & split via Tarjan)
        for vi in 0..v_b {
            let gv = scratch.block_verts[vi] as usize;
            scratch.cand_deg[gv] = 0;
            scratch.disc[gv] = 0;
            scratch.low[gv] = 0;
            scratch.vert_local[gv] = NONE_U16;
        }
        let mut cand_edges_cnt = 0usize;
        for idx in 0..e_b {
            let ge = scratch.full_blk_edges[start + idx];
            let rb = scratch.raw_bonds[ge as usize];
            let u = rb.u as usize;
            let v = rb.v as usize;
            if scratch.pi_elecs[u] >= 0 && scratch.pi_elecs[v] >= 0 {
                let du = scratch.cand_deg[u] as usize;
                let dv = scratch.cand_deg[v] as usize;
                scratch.cand_adj[u][du] = pack_adj(rb.v, ge);
                scratch.cand_deg[u] = (du + 1) as u8;
                scratch.cand_adj[v][dv] = pack_adj(rb.u, ge);
                scratch.cand_deg[v] = (dv + 1) as u8;
                cand_edges_cnt += 1;
            }
        }
        if cand_edges_cnt < 3 {
            continue;
        }

        let mut timer: u16 = 0;
        let mut estop: usize = 0;
        let mut n_sub_blks: usize = 0;
        let mut sub_cursor: usize = 0;

        for vi in 0..v_b {
            let root = scratch.block_verts[vi] as usize;
            if scratch.disc[root] != 0 || scratch.cand_deg[root] < 2 {
                continue;
            }
            timer += 1;
            scratch.disc[root] = timer;
            scratch.low[root] = timer;
            let mut sp: usize = 1;
            scratch.dfs_stack[0] = DfsFrame {
                u: root as u16,
                parent_edge: NONE_U16,
                adj_idx: 0,
            };

            while sp > 0 {
                let top = sp - 1;
                let u = scratch.dfs_stack[top].u as usize;
                let p_edge = scratch.dfs_stack[top].parent_edge;
                let k = scratch.dfs_stack[top].adj_idx as usize;

                if k < scratch.cand_deg[u] as usize {
                    scratch.dfs_stack[top].adj_idx = (k + 1) as u8;
                    let packed = scratch.cand_adj[u][k];
                    let e = adj_bond(packed);
                    if e == p_edge {
                        continue;
                    }
                    let v = adj_nbr(packed) as usize;
                    if scratch.cand_deg[v] < 2 {
                        continue;
                    }
                    if scratch.disc[v] == 0 {
                        scratch.edge_stack[estop] = e;
                        estop += 1;
                        timer += 1;
                        scratch.disc[v] = timer;
                        scratch.low[v] = timer;
                        scratch.dfs_stack[sp] = DfsFrame {
                            u: v as u16,
                            parent_edge: e,
                            adj_idx: 0,
                        };
                        sp += 1;
                    } else if scratch.disc[v] < scratch.disc[u] {
                        scratch.edge_stack[estop] = e;
                        estop += 1;
                        if scratch.disc[v] < scratch.low[u] {
                            scratch.low[u] = scratch.disc[v];
                        }
                    }
                } else {
                    sp -= 1;
                    if sp > 0 {
                        let parent = scratch.dfs_stack[sp - 1].u as usize;
                        if scratch.low[u] < scratch.low[parent] {
                            scratch.low[parent] = scratch.low[u];
                        }
                        if scratch.low[u] >= scratch.disc[parent] {
                            let old_estop = estop;
                            while estop > 0 {
                                estop -= 1;
                                if scratch.edge_stack[estop] == p_edge {
                                    break;
                                }
                            }
                            let cnt = old_estop - estop;
                            if cnt >= 3 {
                                scratch.cand_blk_starts[n_sub_blks] = sub_cursor as u16;
                                scratch.cand_blk_lens[n_sub_blks] = cnt as u16;
                                n_sub_blks += 1;
                                for idx in estop..old_estop {
                                    scratch.cand_blk_edges[sub_cursor] = scratch.edge_stack[idx];
                                    sub_cursor += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        for sb in 0..n_sub_blks {
            let s_start = scratch.cand_blk_starts[sb] as usize;
            let e_c = scratch.cand_blk_lens[sb] as usize;
            let mut v_c = 0usize;
            for idx in 0..e_c {
                let ge = scratch.cand_blk_edges[s_start + idx] as usize;
                let rb = scratch.raw_bonds[ge];
                let u = rb.u as usize;
                let v = rb.v as usize;
                if scratch.vert_local[u] == NONE_U16 {
                    scratch.vert_local[u] = v_c as u16;
                    scratch.block_verts[v_c] = rb.u;
                    v_c += 1;
                }
                if scratch.vert_local[v] == NONE_U16 {
                    scratch.vert_local[v] = v_c as u16;
                    scratch.block_verts[v_c] = rb.v;
                    v_c += 1;
                }
            }
            let st = if e_c == v_c {
                let mut sp_sum: i32 = 0;
                for vi in 0..v_c {
                    sp_sum += scratch.pi_elecs[scratch.block_verts[vi] as usize] as i32;
                }
                if sp_sum >= 2 && (sp_sum - 2) % 4 == 0 {
                    // Guard against phantom cycles created by removing an sp3 bridge shortcut!
                    let cyc_edges = &scratch.cand_blk_edges[s_start..(s_start + e_c)];
                    let valid_ssr = !cycle_needs_sp3_ssr_check(scratch, cyc_edges)
                        || is_simple_cycle_full_graph_ssr(scratch, n_atoms, cyc_edges);
                    if valid_ssr {
                        for vi in 0..v_c {
                            scratch.is_arom_atom[scratch.block_verts[vi] as usize] = true;
                        }
                        for idx in 0..e_c {
                            scratch.is_arom_bond[scratch.cand_blk_edges[s_start + idx] as usize] =
                                true;
                        }
                    }
                }
                ParseStatus::Ok
            } else {
                evaluate_fused_aromatic_block(scratch, n_atoms, s_start, e_c, v_c, true)
            };
            for vi in 0..v_c {
                scratch.vert_local[scratch.block_verts[vi] as usize] = NONE_U16;
            }
            if st != ParseStatus::Ok {
                return st;
            }
        }
    }

    ParseStatus::Ok
}

fn evaluate_fused_aromatic_block(
    scratch: &mut SmilesScratch,
    n_atoms: usize,
    edge_start: usize,
    e_c: usize,
    v_c: usize,
    from_mixed_block: bool,
) -> ParseStatus {
    let rank = e_c + 1 - v_c;
    if e_c > MAX_BLOCK_EDGES || v_c > MAX_BLOCK_VERTS || rank > 8 {
        return ParseStatus::NeedsFallback;
    }

    for lv in 0..v_c {
        scratch.blk_deg[lv] = 0;
    }
    for le in 0..e_c {
        let ge = scratch.cand_blk_edges[edge_start + le] as usize;
        let rb = scratch.raw_bonds[ge];
        let lu = scratch.vert_local[rb.u as usize] as usize;
        let lv = scratch.vert_local[rb.v as usize] as usize;
        let du = scratch.blk_deg[lu] as usize;
        let dv = scratch.blk_deg[lv] as usize;
        scratch.blk_adj[lu][du] = (lv as u16) | ((le as u16) << 8);
        scratch.blk_deg[lu] = (du + 1) as u8;
        scratch.blk_adj[lv][dv] = (lu as u16) | ((le as u16) << 8);
        scratch.blk_deg[lv] = (dv + 1) as u8;
    }

    if rank == 2 {
        return evaluate_theta_aromatic_block(
            scratch,
            n_atoms,
            edge_start,
            e_c,
            v_c,
            from_mixed_block,
        );
    }

    let mut n_rings: usize = 0;
    for le in 0..e_c {
        let ge = scratch.cand_blk_edges[edge_start + le] as usize;
        let rb = scratch.raw_bonds[ge];
        let src = scratch.vert_local[rb.u as usize] as usize;
        let dst = scratch.vert_local[rb.v as usize] as usize;

        for lv in 0..v_c {
            scratch.bfs_dist[lv] = -1;
            scratch.bfs_par_cnt[lv] = 0;
        }
        scratch.bfs_dist[src] = 0;
        let mut qh = 0usize;
        let mut qt = 0usize;
        scratch.bfs_q[qt] = src as u8;
        qt += 1;

        while qh < qt {
            let u = scratch.bfs_q[qh] as usize;
            qh += 1;
            let du_dist = scratch.bfs_dist[u];
            if scratch.bfs_dist[dst] >= 0 && du_dist >= scratch.bfs_dist[dst] {
                break;
            }
            let nd = du_dist + 1;
            let deg = scratch.blk_deg[u] as usize;
            for k in 0..deg {
                let ve = scratch.blk_adj[u][k];
                let ee = (ve >> 8) as usize;
                if ee == le {
                    continue;
                }
                let nb = (ve & 0xFF) as usize;
                if scratch.bfs_dist[nb] == -1 {
                    scratch.bfs_dist[nb] = nd;
                    scratch.bfs_par_ve[nb][0] = (u as u16) | ((ee as u16) << 8);
                    scratch.bfs_par_cnt[nb] = 1;
                    scratch.bfs_q[qt] = nb as u8;
                    qt += 1;
                } else if scratch.bfs_dist[nb] == nd {
                    let pc = scratch.bfs_par_cnt[nb] as usize;
                    if pc < 4 {
                        scratch.bfs_par_ve[nb][pc] = (u as u16) | ((ee as u16) << 8);
                        scratch.bfs_par_cnt[nb] = (pc + 1) as u8;
                    }
                }
            }
        }

        if scratch.bfs_dist[dst] < 0 {
            continue;
        }

        let mut path_masks = [0u64; 8];
        let mut n_pm = 0usize;
        collect_shortest_paths(scratch, dst, src, 1u64 << le, &mut path_masks, &mut n_pm);

        for pm in &path_masks[..n_pm] {
            let mask = *pm;
            let mut dup = false;
            for r in 0..n_rings {
                if scratch.ssr_masks[r] == mask {
                    dup = true;
                    break;
                }
            }
            if !dup {
                if n_rings >= MAX_SSR_RINGS {
                    return ParseStatus::NeedsFallback;
                }
                scratch.ssr_masks[n_rings] = mask;
                n_rings += 1;
            }
        }
    }

    if n_rings < rank {
        return ParseStatus::NeedsFallback;
    }

    let mut arom_edge_mask: u64 = 0;
    let full_edge_mask: u64 = if e_c == 64 { u64::MAX } else { (1u64 << e_c) - 1 };

    for r in 0..n_rings {
        let mask = scratch.ssr_masks[r];
        if check_cycle_huckel(scratch, edge_start, mask)
            && (!from_mixed_block || is_mask_full_graph_ssr(scratch, n_atoms, edge_start, mask))
        {
            arom_edge_mask |= mask;
        }
    }

    if arom_edge_mask != full_edge_mask && n_rings >= 2 {
        // RDKit AROMATICITY_RDKIT only fuses rings that are ortho-fused (sharing exactly 1 bond),
        // NEVER bridging rings that share >= 2 bonds!
        let mut valid_ssr_bits: u16 = 0;
        for r in 0..n_rings {
            if !from_mixed_block
                || is_mask_full_graph_ssr(scratch, n_atoms, edge_start, scratch.ssr_masks[r])
            {
                valid_ssr_bits |= 1u16 << r;
            }
        }
        let mut ortho_adj = [0u16; MAX_SSR_RINGS];
        let mut bridge_adj = [0u16; MAX_SSR_RINGS];
        let mut any_ortho = false;
        let mut any_bridge = false;
        for i in 0..n_rings {
            if (valid_ssr_bits & (1u16 << i)) == 0 {
                continue;
            }
            let mi = scratch.ssr_masks[i];
            for j in (i + 1)..n_rings {
                if (valid_ssr_bits & (1u16 << j)) == 0 {
                    continue;
                }
                let ov = (mi & scratch.ssr_masks[j]).count_ones();
                if ov == 1 {
                    ortho_adj[i] |= 1u16 << j;
                    ortho_adj[j] |= 1u16 << i;
                    any_ortho = true;
                } else if ov >= 2 {
                    bridge_adj[i] |= 1u16 << j;
                    bridge_adj[j] |= 1u16 << i;
                    any_bridge = true;
                }
            }
        }
        // Conservative zero-false-Ok guard: exotic rank >= 3 polycycles that simultaneously mix
        // ortho-fused (ov == 1) and bridged (ov >= 2) rings with unsaturated edges (e.g.
        // 1,3-oxeteno-naphthalene C1=CC=C2C(=C1)C=C1C=C2O1) delegate cleanly to RDKit.
        if any_ortho && any_bridge {
            return ParseStatus::NeedsFallback;
        }
        if any_ortho {
            let max_k = n_rings.min(MAX_FUSED_RING_COMBO);
            for i in 0..n_rings {
                if ortho_adj[i] == 0 {
                    continue;
                }
                let m0 = scratch.ssr_masks[i];
                fuse_dfs(
                    scratch,
                    edge_start,
                    v_c,
                    n_rings,
                    max_k,
                    i + 1,
                    1,
                    1u16 << i,
                    m0,
                    &ortho_adj,
                    &bridge_adj,
                    &mut arom_edge_mask,
                    full_edge_mask,
                );
                if arom_edge_mask == full_edge_mask {
                    break;
                }
            }
        }
    }

    apply_arom_edge_mask(scratch, edge_start, arom_edge_mask);
    ParseStatus::Ok
}

#[inline]
fn is_mask_full_graph_ssr(
    scratch: &SmilesScratch,
    n_atoms: usize,
    edge_start: usize,
    mut mask: u64,
) -> bool {
    let mut edges = [0u16; MAX_BLOCK_EDGES];
    let mut cnt = 0usize;
    while mask != 0 {
        let le = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        edges[cnt] = scratch.cand_blk_edges[edge_start + le];
        cnt += 1;
    }
    !cycle_needs_sp3_ssr_check(scratch, &edges[..cnt])
        || is_simple_cycle_full_graph_ssr(scratch, n_atoms, &edges[..cnt])
}

fn evaluate_theta_aromatic_block(
    scratch: &mut SmilesScratch,
    n_atoms: usize,
    edge_start: usize,
    e_c: usize,
    v_c: usize,
    from_mixed_block: bool,
) -> ParseStatus {
    let mut j0 = usize::MAX;
    let mut j1 = usize::MAX;
    for lv in 0..v_c {
        if scratch.blk_deg[lv] == 3 {
            if j0 == usize::MAX {
                j0 = lv;
            } else {
                j1 = lv;
                break;
            }
        }
    }
    if j0 == usize::MAX || j1 == usize::MAX {
        return ParseStatus::NeedsFallback;
    }

    let mut path_mask = [0u64; 3];
    let mut path_len = [0u32; 3];
    let mut path_inner_pi = [0i32; 3];

    for p in 0..3 {
        let ve0 = scratch.blk_adj[j0][p];
        let first_e = (ve0 >> 8) as usize;
        let mut cur = (ve0 & 0xFF) as usize;
        let mut prev = j0;
        let mut mask = 1u64 << first_e;
        let mut len = 1u32;
        let mut inner_pi = 0i32;
        while cur != j1 {
            inner_pi += scratch.pi_elecs[scratch.block_verts[cur] as usize] as i32;
            let ve_a = scratch.blk_adj[cur][0];
            let ve_next = if (ve_a & 0xFF) as usize != prev {
                ve_a
            } else {
                scratch.blk_adj[cur][1]
            };
            let next_e = (ve_next >> 8) as usize;
            let next_v = (ve_next & 0xFF) as usize;
            mask |= 1u64 << next_e;
            len += 1;
            prev = cur;
            cur = next_v;
        }
        path_mask[p] = mask;
        path_len[p] = len;
        path_inner_pi[p] = inner_pi;
    }

    let mut ord = [0usize, 1, 2];
    if path_len[ord[0]] > path_len[ord[1]] {
        ord.swap(0, 1);
    }
    if path_len[ord[1]] > path_len[ord[2]] {
        ord.swap(1, 2);
    }
    if path_len[ord[0]] > path_len[ord[1]] {
        ord.swap(0, 1);
    }
    let (p0, p1, p2) = (ord[0], ord[1], ord[2]);

    let junc_pi = (scratch.pi_elecs[scratch.block_verts[j0] as usize] as i32)
        + (scratch.pi_elecs[scratch.block_verts[j1] as usize] as i32);

    let full_edge_mask: u64 = if e_c == 64 { u64::MAX } else { (1u64 << e_c) - 1 };
    let mut arom_edge_mask: u64 = 0;

    let m01 = path_mask[p0] | path_mask[p1];
    let ssr01 = !from_mixed_block || is_mask_full_graph_ssr(scratch, n_atoms, edge_start, m01);
    let pi_01 = junc_pi + path_inner_pi[p0] + path_inner_pi[p1];
    if ssr01 && pi_01 >= 2 && (pi_01 - 2) % 4 == 0 {
        arom_edge_mask |= m01;
    }

    let m02 = path_mask[p0] | path_mask[p2];
    let ssr02 = !from_mixed_block || is_mask_full_graph_ssr(scratch, n_atoms, edge_start, m02);
    let pi_02 = junc_pi + path_inner_pi[p0] + path_inner_pi[p2];
    if ssr02 && pi_02 >= 2 && (pi_02 - 2) % 4 == 0 {
        arom_edge_mask |= m02;
    }

    if arom_edge_mask != full_edge_mask {
        let m12 = path_mask[p1] | path_mask[p2];
        if path_len[p0] == path_len[p1] {
            // Symmetric tie: p1 | p2 has the exact same length as p0 | p2, so it IS an individual
            // symmetrized SSR ring (not a fused ring) — test without size or bridge restriction!
            let ssr12 =
                !from_mixed_block || is_mask_full_graph_ssr(scratch, n_atoms, edge_start, m12);
            let pi_12 = junc_pi + path_inner_pi[p1] + path_inner_pi[p2];
            if ssr12 && pi_12 >= 2 && (pi_12 - 2) % 4 == 0 {
                arom_edge_mask |= m12;
            }
        } else if path_len[p0] == 1 && ssr01 && ssr02 {
            // Ortho-fused bicyclic (two SSR rings sharing exactly 1 bond): test fused perimeter <= 24.
            // Bridged bicyclics (path_len[p0] >= 2 with p0 < p1) are NEVER fused by RDKit!
            let perim_len = path_len[p1] + path_len[p2];
            if perim_len <= MAX_FUSED_RING_SIZE {
                let pi_12 = junc_pi + path_inner_pi[p1] + path_inner_pi[p2];
                if pi_12 >= 2 && (pi_12 - 2) % 4 == 0 {
                    arom_edge_mask |= m12;
                }
            }
        }
    }

    apply_arom_edge_mask(scratch, edge_start, arom_edge_mask);
    ParseStatus::Ok
}

#[inline]
fn apply_arom_edge_mask(scratch: &mut SmilesScratch, edge_start: usize, mut m: u64) {
    while m != 0 {
        let le = m.trailing_zeros() as usize;
        m &= m - 1;
        let ge = scratch.cand_blk_edges[edge_start + le] as usize;
        scratch.is_arom_bond[ge] = true;
        let rb = scratch.raw_bonds[ge];
        scratch.is_arom_atom[rb.u as usize] = true;
        scratch.is_arom_atom[rb.v as usize] = true;
    }
}

fn collect_shortest_paths(
    scratch: &SmilesScratch,
    cur: usize,
    src: usize,
    cur_mask: u64,
    out: &mut [u64; 8],
    n_out: &mut usize,
) {
    if *n_out >= 8 {
        return;
    }
    if cur == src {
        out[*n_out] = cur_mask;
        *n_out += 1;
        return;
    }
    let pc = scratch.bfs_par_cnt[cur] as usize;
    for k in 0..pc {
        let ve = scratch.bfs_par_ve[cur][k];
        let pv = (ve & 0xFF) as usize;
        let pe = (ve >> 8) as usize;
        collect_shortest_paths(scratch, pv, src, cur_mask | (1u64 << pe), out, n_out);
    }
}

#[inline]
fn is_ortho_connected(chosen: u16, ortho_adj: &[u16; MAX_SSR_RINGS]) -> bool {
    let mut vis = 1u16 << chosen.trailing_zeros();
    let mut frontier = vis;
    while frontier != 0 {
        let mut next = 0u16;
        let mut f = frontier;
        while f != 0 {
            let idx = f.trailing_zeros() as usize;
            f &= f - 1;
            next |= ortho_adj[idx] & chosen & !vis;
        }
        vis |= next;
        frontier = next;
    }
    vis == chosen
}

#[allow(clippy::too_many_arguments)]
fn fuse_dfs(
    scratch: &SmilesScratch,
    edge_start: usize,
    v_c: usize,
    n_rings: usize,
    max_k: usize,
    next_idx: usize,
    depth: usize,
    chosen_bits: u16,
    cur_mask: u64,
    ortho_adj: &[u16; MAX_SSR_RINGS],
    bridge_adj: &[u16; MAX_SSR_RINGS],
    arom_edge_mask: &mut u64,
    full_edge_mask: u64,
) {
    if depth >= 2 {
        let cnt = cur_mask.count_ones();
        if cnt >= 3
            && cnt <= MAX_FUSED_RING_SIZE
            && (cur_mask & !*arom_edge_mask) != 0
            && is_ortho_connected(chosen_bits, ortho_adj)
            && is_single_simple_cycle_and_huckel(scratch, edge_start, v_c, cur_mask)
        {
            *arom_edge_mask |= cur_mask;
            if *arom_edge_mask == full_edge_mask {
                return;
            }
        }
    }
    if depth >= max_k {
        return;
    }
    for j in next_idx..n_rings {
        if ortho_adj[j] == 0 || (bridge_adj[j] & chosen_bits) != 0 {
            continue;
        }
        let rj = scratch.ssr_masks[j];
        let next_mask = cur_mask ^ rj;
        if next_mask == 0 {
            continue;
        }
        fuse_dfs(
            scratch,
            edge_start,
            v_c,
            n_rings,
            max_k,
            j + 1,
            depth + 1,
            chosen_bits | (1u16 << j),
            next_mask,
            ortho_adj,
            bridge_adj,
            arom_edge_mask,
            full_edge_mask,
        );
        if *arom_edge_mask == full_edge_mask {
            return;
        }
    }
}

#[inline]
fn check_cycle_huckel(scratch: &SmilesScratch, edge_start: usize, mask: u64) -> bool {
    let mut v_bits: u64 = 0;
    let mut m = mask;
    while m != 0 {
        let le = m.trailing_zeros() as usize;
        m &= m - 1;
        let ge = scratch.cand_blk_edges[edge_start + le] as usize;
        let rb = scratch.raw_bonds[ge];
        let lu = scratch.vert_local[rb.u as usize] as usize;
        let lv = scratch.vert_local[rb.v as usize] as usize;
        v_bits |= (1u64 << lu) | (1u64 << lv);
    }
    let mut pi_sum: i32 = 0;
    let mut vb = v_bits;
    while vb != 0 {
        let lv = vb.trailing_zeros() as usize;
        vb &= vb - 1;
        let gv = scratch.block_verts[lv] as usize;
        pi_sum += scratch.pi_elecs[gv] as i32;
    }
    pi_sum >= 2 && (pi_sum - 2) % 4 == 0
}

fn is_single_simple_cycle_and_huckel(
    scratch: &SmilesScratch,
    edge_start: usize,
    v_c: usize,
    mask: u64,
) -> bool {
    let n_edges = mask.count_ones() as usize;
    let mut deg = [0u8; MAX_BLOCK_VERTS];
    let mut nb0 = [0u8; MAX_BLOCK_VERTS];
    let mut nb1 = [0u8; MAX_BLOCK_VERTS];
    let mut v_bits: u64 = 0;

    let mut m = mask;
    while m != 0 {
        let le = m.trailing_zeros() as usize;
        m &= m - 1;
        let ge = scratch.cand_blk_edges[edge_start + le] as usize;
        let rb = scratch.raw_bonds[ge];
        let lu = scratch.vert_local[rb.u as usize] as usize;
        let lv = scratch.vert_local[rb.v as usize] as usize;
        v_bits |= (1u64 << lu) | (1u64 << lv);
        let du = deg[lu];
        if du == 0 {
            nb0[lu] = lv as u8;
        } else if du == 1 {
            nb1[lu] = lv as u8;
        } else {
            return false;
        }
        deg[lu] = du + 1;

        let dv = deg[lv];
        if dv == 0 {
            nb0[lv] = lu as u8;
        } else if dv == 1 {
            nb1[lv] = lu as u8;
        } else {
            return false;
        }
        deg[lv] = dv + 1;
    }

    if v_bits.count_ones() as usize != n_edges {
        return false;
    }
    let start = v_bits.trailing_zeros() as usize;
    if start >= v_c {
        return false;
    }
    let mut pi_sum: i32 = 0;
    let mut vb = v_bits;
    while vb != 0 {
        let lv = vb.trailing_zeros() as usize;
        vb &= vb - 1;
        if deg[lv] != 2 {
            return false;
        }
        pi_sum += scratch.pi_elecs[scratch.block_verts[lv] as usize] as i32;
    }

    if pi_sum < 2 || (pi_sum - 2) % 4 != 0 {
        return false;
    }

    let mut cur = start;
    let mut prev = usize::MAX;
    let mut visited = 0usize;
    loop {
        visited += 1;
        let a = nb0[cur] as usize;
        let b = nb1[cur] as usize;
        let next = if a != prev { a } else { b };
        prev = cur;
        cur = next;
        if cur == start {
            break;
        }
        if visited > n_edges {
            return false;
        }
    }
    visited == n_edges
}

// =============================================================================
// Comprehensive Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> (ParseStatus, ParsedMol) {
        let mut mol = ParsedMol::new();
        let mut scratch = SmilesScratch::new();
        let st = parse_smiles_into(s.as_bytes(), &mut mol, &mut scratch);
        (st, mol)
    }

    #[test]
    fn test_empty_and_simple_alkanes() {
        let (st, m) = parse("");
        assert_eq!(st, ParseStatus::Ok);
        assert!(m.atoms.is_empty() && m.bonds.is_empty());

        let (st, m) = parse("C");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms.len(), 1);
        assert_eq!(m.atoms[0].atomic_num, 6);
        assert_eq!(m.atoms[0].total_degree, 4);
        assert_eq!(m.atoms[0].total_hs, 4);
        assert!(!m.atoms[0].is_aromatic);

        let (st, m) = parse("CCO");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms.len(), 3);
        assert_eq!(m.bonds.len(), 2);
        assert_eq!(m.atoms[0].total_hs, 3);
        assert_eq!(m.atoms[1].total_hs, 2);
        assert_eq!(m.atoms[2].total_hs, 1);
        assert_eq!(m.atoms[2].total_degree, 2);
    }

    #[test]
    fn test_kekule_and_aromatic_parity() {
        let pairs = [
            ("C1=CC=CC=C1", "c1ccccc1", 6, 6),
            ("C1=CC=NC=C1", "c1ccncc1", 6, 6),
            ("O1C=CC=C1", "c1ccoc1", 5, 5),
            ("N1C=CC=C1", "c1cc[nH]c1", 5, 5),
            ("S1C=CC=C1", "c1ccsc1", 5, 5),
            ("C1=CC=C2C=CC=CC2=C1", "c1ccc2ccccc2c1", 10, 11),
            ("C1=CC=C2NC=CC2=C1", "c1ccc2[nH]ccc2c1", 9, 10),
            ("C1=NC2=C(N1)C=NC=N2", "c1ncc2[nH]cnc2n1", 9, 10),
            ("O=C1C=CC=CN1", "O=c1cccc[nH]1", 6, 6),
            ("O=C1OC2=CC=CC=C2C=C1", "O=c1ccc2ccccc2o1", 10, 11),
            ("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "Cn1c(=O)c2c(ncn2C)n(C)c1=O", 9, 10),
            ("C1=CC2=CC=CN2C=C1", "c1ccn2cccc2c1", 9, 10),
            ("C1=CC=C2C=CC=C2C=C1", "c1ccc2cccc-2cc1", 10, 10),
            ("C1=CC=C2C(=C1)CC3=CC=CC=C32", "c1ccc2c(c1)Cc1ccccc1-2", 12, 12),
            ("C1=CC2=C(C=C1)C1=CC=CC=C12", "c1ccc2c(c1)-c1ccccc1-2", 12, 12),
            ("C1=CC2=CC=C3C=CC=C4C=CC(=C1)C2=C34", "c1cc2ccc3cccc4ccc(c1)c2c34", 16, 19),
        ];
        for (kek, aro, exp_na, exp_nb) in pairs {
            let (st1, m1) = parse(kek);
            let (st2, m2) = parse(aro);
            assert_eq!(st1, ParseStatus::Ok, "kekule failed: {kek}");
            assert_eq!(st2, ParseStatus::Ok, "aromatic failed: {aro}");
            let na1 = m1.atoms.iter().filter(|a| a.is_aromatic).count();
            let nb1 = m1.bonds.iter().filter(|b| b.bond_type == BOND_AROMATIC).count();
            let na2 = m2.atoms.iter().filter(|a| a.is_aromatic).count();
            let nb2 = m2.bonds.iter().filter(|b| b.bond_type == BOND_AROMATIC).count();
            assert_eq!((na1, nb1), (exp_na, exp_nb), "kekule mismatch: {kek}");
            assert_eq!((na2, nb2), (exp_na, exp_nb), "aromatic mismatch: {aro}");
        }
    }

    #[test]
    fn test_non_aromatic_rings_stay_non_aromatic() {
        for s in [
            "O=C1C=CC(=O)C=C1",
            "O=C1C=CC(=O)O1",
            "O=C1NC(=O)NC(=O)C1",
            "C1=CC=CC=CC=C1",
            "C1=CC=C1",
            "O=S1C=CC=C1",
            "O=S1(=O)C=CC=C1",
            "C1=CC=C2C(=C1)OC1=CC=CC=C1O2",
        ] {
            let (st, m) = parse(s);
            assert_eq!(st, ParseStatus::Ok, "failed: {s}");
            let na = m.atoms.iter().filter(|a| a.is_aromatic).count();
            if s.contains("OC1") {
                assert_eq!(na, 12, "dibenzodioxin outer benzenes: {s}");
            } else {
                assert_eq!(na, 0, "should not be aromatic: {s}");
            }
        }
    }

    #[test]
    fn test_explicit_h_and_isotopes_and_salts() {
        let (st, m) = parse("[H]C");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms.len(), 1);
        assert_eq!(m.atoms[0].total_hs, 4);
        assert_eq!(m.atoms[0].total_degree, 4);

        // Retained directional [H] when neighbor has no other single bond
        let (st, m) = parse("[H]/N=C/C");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms.len(), 4);
        assert_eq!(m.atoms[0].atomic_num, 1);
        assert_eq!(m.atoms[0].total_degree, 1);
        assert_eq!(m.atoms[0].total_hs, 0);
        assert_eq!(m.atoms[1].atomic_num, 7);
        assert_eq!(m.atoms[1].total_degree, 2);
        assert_eq!(m.atoms[1].total_hs, 1);

        // Stripped directional [H] when neighbor HAS another heavy single bond
        let (st, m) = parse("[H]/C(C)=C/C");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms.len(), 4);
        assert!(m.atoms.iter().all(|a| a.atomic_num == 6));
        assert_eq!(m.atoms[0].total_hs, 1);
        assert_eq!(m.atoms[0].total_degree, 3);

        // Ambiguous redundant directional [H] on =CH2 -> NeedsFallback
        let (st, _) = parse("[H]/C([H])=C/C");
        assert_eq!(st, ParseStatus::NeedsFallback);

        let (st, m) = parse("[2H]C");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms.len(), 2);
        assert_eq!(m.atoms[0].delta_mass, 1);
        assert_eq!(m.atoms[1].total_degree, 4);
        assert_eq!(m.atoms[1].total_hs, 4);

        let (st, m) = parse("[13CH4]");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms[0].delta_mass, 0);
        let (st, m) = parse("[14CH4]");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms[0].delta_mass, 1);
        let (st, m) = parse("[37Cl]C");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms[0].delta_mass, 1);
        let (st, m) = parse("[79Br]C");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms[0].delta_mass, 0);
        let (st, m) = parse("[81Br]C");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms[0].delta_mass, 1);

        let (st, m) = parse("CC(=O)[O-].[Na+]");
        assert_eq!(st, ParseStatus::Ok);
        assert_eq!(m.atoms.len(), 5);
        assert_eq!(m.atoms[4].atomic_num, 11);
        assert_eq!(m.atoms[4].formal_charge, 1);
        assert_eq!(m.atoms[4].total_degree, 0);
        assert_eq!(m.atoms[4].total_hs, 0);
    }

    #[test]
    fn test_invalid_and_fallback_statuses() {
        for bad in [
            "C1CC", "C((C))", "C()C", "(C)C", ".C", "C.", "C..C", "C11", "C12CC12",
            "C%01CC%01", "[H2]", "C==C", "CC=", "=CC", "[Xx]", "C(C", "C)C",
        ] {
            let (st, _) = parse(bad);
            assert_eq!(st, ParseStatus::Invalid, "expected Invalid for {bad}");
        }
        for fb in [
            "CN(=O)=O",
            "CN=N#N",
            "*C",
            "c1ccc1",
            "[c]1ccccc1",
            "[235U]",
            "C[Fe](C)C",
            // RDKit SMILES extensions (must return NeedsFallback, NEVER Invalid!)
            "[NH3]->[Pt](Cl)(Cl)<-[NH3]",
            "C->[Fe]",
            "[Fe]<-N",
            "C~C",
            "[#6]",
            "[#6H3]",
            "CCO |r|",
            "CCO |&1:0|",
            "CCO foo",
            "C%(100)CCC%(100)",
        ] {
            let (st, _) = parse(fb);
            assert_eq!(st, ParseStatus::NeedsFallback, "expected NeedsFallback for {fb}");
        }
    }

    #[test]
    fn test_scratch_reuse_and_polycyclic_ring_digits() {
        let mut mol = ParsedMol::new();
        let mut scratch = SmilesScratch::new();
        assert_eq!(
            parse_smiles_into(b"C12C3C4C1C1C2C3C41", &mut mol, &mut scratch),
            ParseStatus::Ok
        );
        assert_eq!(mol.atoms.len(), 8);
        assert_eq!(mol.bonds.len(), 12);

        assert_eq!(
            parse_smiles_into(b"C%10CCCCC%10", &mut mol, &mut scratch),
            ParseStatus::Ok
        );
        assert_eq!(mol.atoms.len(), 6);
        assert_eq!(mol.bonds.len(), 6);

        assert_eq!(
            parse_smiles_into(b"c1ccccc1", &mut mol, &mut scratch),
            ParseStatus::Ok
        );
        assert_eq!(mol.atoms.len(), 6);
        assert!(mol.atoms.iter().all(|a| a.is_aromatic && a.total_hs == 1));
    }

    #[test]
    fn test_bridgehead_n_and_exocyclic_carbonyl_aromatics() {
        for s in [
            "CC(C)n1nc2c(S(=O)(=O)N3CCCCC3)cccn2c1=O",
            "CCc1nc2sc(C(C)C)nn2c1S(=O)(=O)NCc1cccs1",
            "Cc1nc(N2CCOCC2)ccc1Nc1cc(-c2ccccc2)nc2ncnn12",
            "COCCn1/c(=N\\C(=O)C23CC4CC(CC(C4)C2)C3)sc2cc(S(C)(=O)=O)ccc21",
            "CSCC[C@H](NC(=O)Cc1c(C)c2cc3c(-c4ccc(F)cc4)coc3cc2oc1=O)C(=O)O",
            "[H]/N=C1\\c2c(F)cccc2NC(=O)C1c1nc2ccc(N3CCN(C)CC3)cc2[nH]1",
        ] {
            let (st, m) = parse(s);
            assert_eq!(st, ParseStatus::Ok, "failed on {s}");
            assert!(!m.atoms.is_empty());
        }
        // Benzyne & aromatic ring triple bond stay BOND_TRIPLE (3) in RDKit!
        for s in ["C1#CC=CC=C1", "c1cnc#cn1"] {
            let (st, m) = parse(s);
            assert_eq!(st, ParseStatus::Ok, "failed on {s}");
            assert!(m.atoms.iter().all(|a| a.is_aromatic));
            assert_eq!(m.bonds.iter().filter(|b| b.bond_type == BOND_TRIPLE).count(), 1);
            assert_eq!(m.bonds.iter().filter(|b| b.bond_type == BOND_AROMATIC).count(), 5);
        }
    }

    #[test]
    fn test_bridged_ring_fusion_and_os_ring_size_limit() {
        // Bug 1 reproducers: bridged rings sharing >= 2 bonds must NOT fuse perimeters in RDKit
        let bridged_expected = [
            ("C=C1N2C=CC=CN1C=C2", 0usize),
            ("O=c1n2ccn1C=CC=C2", 5),
            ("C=c1[nH]c2cc1=CC=CN2", 5),
            ("C1=CC=C2C=CC=CC(=C1)C=C2", 0),
            ("Oc1ccc2[nH]c3cc(c1[nH]3)C=CNC=C2", 10),
            ("Oc1ccc2oc3cc(c1[nH]3)C=CSC=C2", 10),
            ("O=C1C2=CC=C1C=C2", 0),
            ("C1=CC=C2C=CC=CC=C1O2", 0),
            ("C1=CC=C2C=CC=CC=C1C2", 0),         // sp3 CH2-bridged [10]annulene (phantom 10-ring!)
            ("C1=CC=C2C=CC=CC=C1CC2", 0),        // sp3 CH2-CH2-bridged [10]annulene
            ("C1=CC=C2C=CC=CC=C1CCC2", 10),      // sp3 C3-bridged [10]annulene (no shortcut -> arom!)
            ("C1=CC2=CC=C1C2", 0),               // 1,4-methanobenzene (CH2 shortcut len 2 < 3)
            ("C1=CC2=CC=C1CC2", 6),              // 1,4-ethanobenzene (len 3 == 3 -> arom!)
            ("C1=CC2=CC(=C1)C2", 6),             // 1,3-methanobenzene (len 2 == 2 -> arom!)
            ("C1=CC=C2C=CC=CC=C1OC2", 0),        // mixed -O-CH2- bridged [10]annulene
            ("O=C1N2C=CN1C2=S", 6),              // symmetric (2,2,3) SSR tie
            ("O=C1C(=O)N2C(=O)C(=O)N1C=C2", 8), // symmetric (3,3,3) SSR tie
            ("C1=CC2=CC=C3C=CC=C1N23", 11),     // peri-fused ortho 5+5+6
            ("C1=CC2=CC3=CC=C(N3)C=C3C=CC(=N3)C=C3C=CC(=N3)C=C1N2", 20), // porphyrin
        ];
        for (smi, exp_na) in bridged_expected {
            let (st, m) = parse(smi);
            assert_eq!(st, ParseStatus::Ok, "bridged failed: {smi}");
            let na = m.atoms.iter().filter(|a| a.is_aromatic).count();
            assert_eq!(na, exp_na, "bridged arom atom count mismatch: {smi}");
        }
        // Exotic rank >= 3 mixed ortho+bridged polycycles delegate cleanly to RDKit
        for fb_smi in [
            "c1cc2ccc3ccn(c12)c3",
            "c1cc2n3ccc(ccc1=2)c3",
            "C1=CC=C2C(=C1)C=C1C=C2O1",
        ] {
            assert_eq!(parse(fb_smi).0, ParseStatus::NeedsFallback, "expected fb: {fb_smi}");
        }

        // Bug 2 reproducers: neutral 2-coord O/S require minRingSize <= 8
        let os_expected = [
            ("C1=CC=COC=CC=C1", 0usize),             // 9-ring O -> not aromatic
            ("C1=CC=CSC=CC=C1", 0),                  // 9-ring S -> not aromatic
            ("C1=COC=COC=C1", 8),                    // 8-ring O -> aromatic
            ("C1=CSC=CSC=C1", 8),                    // 8-ring S -> aromatic
            ("O=C1C=CC=CC=CC=CO1", 0),               // 10-ring O -> not aromatic
            ("O=C1C=CC=CC=CC=CS1", 0),               // 10-ring S -> not aromatic
            ("O=C1C=CC=CC=CC=CN1", 10),              // 10-ring N -> aromatic
            ("C1=CC=COC=CC=COC=C1", 0),              // 12-ring O -> not aromatic
            ("C1=CSC=CC=c2[nH]ccc2=C1", 5),          // S only in 9-ring -> only 5-ring arom
            ("C1=COC=CC=c2[nH]ccc2=C1", 5),          // O only in 9-ring -> only 5-ring arom
            ("O=C1OC2=CC=CC=CC=CC=CC2=C1", 14),      // O in 5-ring fused to 11-ring -> arom!
            ("O1C2=CC=CC=CC=C1CC2", 9),              // O in aliphatic 5-ring + sp2 9-ring -> arom!
            ("S1C2=CC=CC=CC=C1CC2", 9),              // S in aliphatic 5-ring + sp2 9-ring -> arom!
        ];
        for (smi, exp_na) in os_expected {
            let (st, m) = parse(smi);
            assert_eq!(st, ParseStatus::Ok, "O/S ring-size failed: {smi}");
            let na = m.atoms.iter().filter(|a| a.is_aromatic).count();
            assert_eq!(na, exp_na, "O/S ring-size arom atom count mismatch: {smi}");
        }
    }

    #[test]
    fn test_parse_with_min_atoms_soundness() {
        let mut mol = ParsedMol::new();
        let mut scratch = SmilesScratch::new();

        // Empty SMILES: Ok when min_atoms == 0, PrunedAtomCount when min_atoms > 0
        assert_eq!(
            parse_smiles_into_with_min_atoms(b"", 0, &mut mol, &mut scratch),
            FastParseStatus::Ok
        );
        assert_eq!(
            parse_smiles_into_with_min_atoms(b"", 1, &mut mol, &mut scratch),
            FastParseStatus::PrunedAtomCount
        );

        // Valid tiny molecules below min_atoms -> PrunedAtomCount (exact post-RemoveHs atom count!)
        for smi in [
            "C",
            "CCO",
            "[H]C([H])([H])[H]", // 5 lexical atoms -> 1 sanitized atom < 4!
            "c1ccccc1",          // 6 atoms < 8
            "c1ccc1",            // valid cyclobutadiene, 4 atoms < 8
            "c1cc[nH]c1",        // 5 atoms < 8
            "C1=CC=CC=C1",       // 6 atoms < 8
            "[Na+].[Cl-]",       // 2 atoms < 8
            "CC(=O)[O-].[Na+]",  // 5 atoms < 8
        ] {
            let st = parse_smiles_into_with_min_atoms(smi.as_bytes(), 8, &mut mol, &mut scratch);
            assert_eq!(st, FastParseStatus::PrunedAtomCount, "expected prune for {smi}");
            assert!(mol.atoms.is_empty());
        }

        // Exact boundary n_atoms == min_atoms -> Ok (NOT pruned!)
        let st = parse_smiles_into_with_min_atoms(b"c1ccccc1", 6, &mut mol, &mut scratch);
        assert_eq!(st, FastParseStatus::Ok);
        assert_eq!(mol.atoms.len(), 6);
        assert!(mol.atoms.iter().all(|a| a.is_aromatic));

        // Retained directional [H] counts as a real sanitized atom: [H]/N=C/C has 4 atoms!
        assert_eq!(
            parse_smiles_into_with_min_atoms(b"[H]/N=C/C", 4, &mut mol, &mut scratch),
            FastParseStatus::Ok
        );
        assert_eq!(mol.atoms.len(), 4);
        assert_eq!(
            parse_smiles_into_with_min_atoms(b"[H]/N=C/C", 5, &mut mol, &mut scratch),
            FastParseStatus::PrunedAtomCount
        );

        // Chemically INVALID tiny SMILES MUST NEVER return PrunedAtomCount (must be NeedsFallback or Invalid)!
        for bad_chem in [
            "c1cccc1",          // un-Kekulizable 5-ring
            "c1nncn1",          // un-Kekulizable triazole
            "C(C)(C)(C)(C)C",   // pentavalent C
            "CN(C)(C)(C)C",     // pentavalent neutral N
            "[CH5]",            // overvalent bracket C
            "C#C=C",            // pentavalent C
            "cc",               // non-ring aromatic atoms
            "c",                // lone lowercase c
            "c1ccccc1-c",       // non-ring aromatic atom 6
            "c1ccccc1-cc",      // non-ring aromatic chain
            "c1c[cH2]c[cH2]c1", // un-Kekulizable
            "c1cc(C)(C)c(C)(C)c1", // sp3 lowercase c (total_deg 4)
            "c1ccc2c(c1)(C)cccc2", // bridgehead lowercase c with extra methyl (total_deg 4)
            "CN(Cc1cccc(C#N)c1)c1nc2(cnn2-c2ccccc2)c(=O)[nH]1", // spiro lowercase c (arom_deg 4)
        ] {
            let st = parse_smiles_into_with_min_atoms(bad_chem.as_bytes(), 20, &mut mol, &mut scratch);
            assert_eq!(
                st,
                FastParseStatus::NeedsFallback,
                "chemically invalid SMILES must not be pruned: {bad_chem}"
            );
        }

        // Syntactically INVALID tiny SMILES -> Invalid (never PrunedAtomCount)
        for bad_syn in ["C1CC", "C((C))", "[H2]", "C11", ".C", "C."] {
            let st = parse_smiles_into_with_min_atoms(bad_syn.as_bytes(), 20, &mut mol, &mut scratch);
            assert_eq!(st, FastParseStatus::Invalid, "expected Invalid for {bad_syn}");
        }
    }

    #[test]
    fn test_extract_smiles_from_line() {
        // Standard whitespace-delimited .smi (delimiter == None)
        assert_eq!(extract_smiles_from_line(b"CCO ethanol\n", 0, None), b"CCO");
        assert_eq!(extract_smiles_from_line(b"CCO\tethanol\r\n", 0, None), b"CCO");
        assert_eq!(extract_smiles_from_line(b"  \t CCO   ethanol  \r\n", 0, None), b"CCO");
        assert_eq!(extract_smiles_from_line(b"MOL1   c1ccccc1   benzene\n", 1, None), b"c1ccccc1");
        assert_eq!(extract_smiles_from_line(b"MOL1\tc1ccccc1\tbenzene", 2, None), b"benzene");
        assert_eq!(extract_smiles_from_line(b"ONLY_ONE", 1, None), b"");
        assert_eq!(extract_smiles_from_line(b"   \t  \r\n", 0, None), b"");
        assert_eq!(extract_smiles_from_line(b"", 0, None), b"");

        // Explicit TSV delimiter (Some(b'\t'))
        assert_eq!(extract_smiles_from_line(b"id1\tCCO\tname\r\n", 1, Some(b'\t')), b"CCO");
        assert_eq!(extract_smiles_from_line(b"\tCCO\t", 0, Some(b'\t')), b"");
        assert_eq!(extract_smiles_from_line(b"\tCCO\t", 1, Some(b'\t')), b"CCO");
        assert_eq!(extract_smiles_from_line(b"a\tb", 2, Some(b'\t')), b"");

        // Explicit CSV delimiter (Some(b',')) with trimming and optional matching quotes
        assert_eq!(extract_smiles_from_line(b"id1, CCO , 1.5\r\n", 1, Some(b',')), b"CCO");
        assert_eq!(extract_smiles_from_line(b"id1, \"c1ccccc1\" , 1.5\n", 1, Some(b',')), b"c1ccccc1");
        assert_eq!(extract_smiles_from_line(b"\"CCO\",mol1", 0, Some(b',')), b"CCO");
        assert_eq!(extract_smiles_from_line(b"\"\",mol1", 0, Some(b',')), b"");
        assert_eq!(extract_smiles_from_line(b"\"CCO,mol1", 0, Some(b',')), b"\"CCO");
        assert_eq!(extract_smiles_from_line(b"", 0, Some(b',')), b"");
    }

    #[test]
    fn test_redteam_adversarial_regressions() {
        // Bug 1: Leading-zero multi-digit integers and >2 repeated charge signs in brackets -> Invalid
        for bad in [
            "[CH01]",
            "[CH02]",
            "[CH00]",
            "[BH02-]",
            "B1[BH02-]-[C+]=[O+]1",
            "[FeH01]",
            "[Fe+02]",
            "[O-01]",
            "[C+00]",
            "[C-00]",
            "[C:01]",
            "[C:00]",
            "[C:010]",
            "[013C]",
            "[00C]",
            "[01C]",
            "[Fe+++]",
            "[Al+++]",
            "[C+++]",
            "[O---]",
        ] {
            assert_eq!(parse(bad).0, ParseStatus::Invalid, "expected Invalid for {bad}");
        }
        // Single-digit 0s and valid ++ remain Ok; >9 H / >8 charge / -2 non-metal / >2_147_483_639 atom-map -> NeedsFallback
        for ok in [
            "[CH0]",
            "[C+0]",
            "[C-0]",
            "[C:0]",
            "[0C]",
            "[Fe++]",
            "[Mg++]",
            "[C:1000000000]",
            "[C:2147483639]",
        ] {
            assert_eq!(parse(ok).0, ParseStatus::Ok, "expected Ok for {ok}");
        }
        for fb in [
            "[O--]",
            "[FeH10]",
            "[CH10]",
            "[C+10]",
            "[C:2147483640]",
            "[C:2147483647]",
            "[cH:2147483640]1ccccc1",
            "[C:10000000000]",
        ] {
            assert_eq!(parse(fb).0, ParseStatus::NeedsFallback, "expected NeedsFallback for {fb}");
        }

        // Bug 2: RDKit cleanUp hypervalent I(=O) and unsaturated P(=O) -> NeedsFallback
        for fb in [
            "I(=O)O",
            "I(=O)(=O)O",
            "I(=O)[O-]",
            "I(=O)(=O)[O-]",
            "OI(=O)(=O)=O",
            "[I](=O)O",
            "O=P1=CC=CC=C1",
            "O=P(C)=CC",
            "O=P(C)=NC",
            "O=P1=NC=CC=C1",
            "O=P1=CCC1",
        ] {
            assert_eq!(parse(fb).0, ParseStatus::NeedsFallback, "expected cleanUp fb for {fb}");
        }
        // Normal phosphates / phosphine oxides stay native Ok!
        for ok in ["O=P(O)(O)O", "O=P(C)(C)C", "O=P(O)(O)[O-]", "O=P(O)O"] {
            assert_eq!(parse(ok).0, ParseStatus::Ok, "expected normal P Ok for {ok}");
        }

        // Bug 3: Charged C/Si/B aromaticity pi-electron counts in count_atom_elecs_rdkit
        let arom_cases = [
            ("[SiH-]1C=CC=C1", 5usize),
            ("[SiH+]1C=CC=CC=C1", 7),
            ("[C-]1=CC=CC=C1", 6),
            ("[Si-]1=CC=CC=C1", 6),
            ("[C+]1=C[C+]=C1", 4),
            ("[Si+]1=C[Si+]=C1", 4),
            ("O=C1[C+]=C[C+]=C1", 5),
            ("C=[N+]1C=C[C+]=C1", 5),
            ("C=[N+]1C=C[Si+]=C1", 5),
            ("[B+]1C=C1", 3),
            ("[B+]1C=CC=CC=C1", 7),
        ];
        for (smi, exp_na) in arom_cases {
            let (st, m) = parse(smi);
            assert_eq!(st, ParseStatus::Ok, "expected Ok for {smi}");
            let na = m.atoms.iter().filter(|a| a.is_aromatic).count();
            assert_eq!(na, exp_na, "arom atom count mismatch for {smi}");
        }

        // Bug 4: Exocyclic double-bond moreElectroNegative rule for [N+]=X, [P+]=X, [Si]=X, [B-]=X, C=X
        let exo_cases = [
            ("C=[N+]1C=C[N+](=C)C=C1", 6usize),
            ("C=[N+]1[C+]=C[O+]=P1", 5),
            ("C=[P+]1C=C[P+](=C)C=C1", 6),
            ("N=[P+]1C=C1", 3),
            ("C=[Si]1C=C1", 3),
            ("C=[B-]1C=C1", 3),
            ("[SiH2]=C1C(=C)C(=O)1", 3),
            ("[SiH2]=C1C=C1", 0),
        ];
        for (smi, exp_na) in exo_cases {
            let (st, m) = parse(smi);
            assert_eq!(st, ParseStatus::Ok, "expected Ok for exo case {smi}");
            let na = m.atoms.iter().filter(|a| a.is_aromatic).count();
            assert_eq!(na, exp_na, "exo arom atom count mismatch for {smi}");
        }

        // Bug 5: Stage 2 RemoveHs directional [H] only kept when nbr_deg == 2 && other bond is DOUBLE
        for (smi, exp_atoms) in [
            ("[H]/C", 1usize),
            ("[H]\\C", 1),
            ("[H]/C#C", 2),
            ("[H]/C#CC", 3),
            ("c1cc[n](/[H])c1", 5),
            ("c1ccc(/[H])cc1", 6),
            ("[H]/c1ccccc1", 6),
            ("[H]/S(=O)=O", 3),
            ("[H]/S(=O)=C", 3),
            ("[H]/C(C)=C/C", 4),
            ("[H]/C([2H])=C/C", 4), // [H] stripped, [2H] kept
            ("[H]/C=C", 3),         // kept!
            ("[H]/C=C/C", 4),       // kept!
            ("[H]/N=C", 3),         // kept!
            ("[H]/N=C/C", 4),       // kept!
            ("[H]/N=N", 3),         // kept!
            ("[H]/N=N/[H]", 4),     // both kept!
            ("[H]/C=C=C", 4),       // kept!
            ("[H]/[CH]=C/C", 4),    // kept!
        ] {
            let (st, m) = parse(smi);
            assert_eq!(st, ParseStatus::Ok, "expected Ok for directional H {smi}");
            assert_eq!(m.atoms.len(), exp_atoms, "atom count mismatch for {smi}");
        }
    }
}
