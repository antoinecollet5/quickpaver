//! Recursive clipping of one large polygon against many convex windows.
//!
//! Clipping a ring of `n` vertices against each of `m` cells separately costs
//! `O(n m)`. Here the ring is first clipped to the bounding rectangle of a
//! block of cells, then the block is halved and each half receives only its
//! part of the ring, so the cost is about `O((n + m) log m)`. The area stays
//! exact: clipping a concave ring against a rectangle can only create
//! zero-width bridges (see [`crate::clip`]). Blocks entirely inside the polygon
//! are recognised and need no clipping.

use crate::clip::{area, clip_convex, clip_rect, Buf, VecPoly};
use crate::geom::Polys;
use crate::transfer::{mask_ok, Grid};

/// Exterior ring first, then the holes.
type Rings = Vec<VecPoly>;

/// What a clipped cell looks like.
pub enum Hit {
    /// Entirely covered.
    Full,
    /// Area only (non-convex polygon).
    Area(f64),
    /// Area and clipped ring (convex polygon, geometry requested).
    Ring(f64, VecPoly),
}

/// Relative area defect below which a window counts as fully covered.
const FULL_TOL: f64 = 1e-15;
/// Largest block accepted as fully covered at once: bounds the share of the
/// (rounding-level) defect that a single cell can receive.
const FULL_MAX: usize = 4096;
/// Blocks larger than this are split across threads.
const PAR_MIN: usize = 4096;

pub fn load(p: &Polys, i: usize) -> Rings {
    let (x, y) = p.exterior(i);
    let mut v = vec![VecPoly {
        x: x.to_vec(),
        y: y.to_vec(),
    }];
    for h in p.holes(i) {
        let (x, y) = p.ring(h);
        v.push(VecPoly {
            x: x.to_vec(),
            y: y.to_vec(),
        });
    }
    v
}

fn n_verts(r: &Rings) -> usize {
    r.iter().map(|p| p.len()).sum()
}

/// Part of `r` inside a rectangle, `None` when nothing is left.
fn clip_to(r: &Rings, b: [f64; 4]) -> Option<Rings> {
    let mut out = Vec::with_capacity(r.len());
    let mut q = VecPoly::default();
    for (k, ring) in r.iter().enumerate() {
        let mut p = ring.clone();
        clip_rect(&mut p, &mut q, b[0], b[1], b[2], b[3]);
        if p.len() >= 3 {
            out.push(p);
        } else if k == 0 {
            return None;
        }
    }
    Some(out)
}

enum Cover {
    Full,
    Nothing,
    Partial,
}

/// Coverage of a rectangle of area `block` by rings already clipped to it.
fn coverage(r: &Rings, block: f64) -> Cover {
    let whole = |p: &VecPoly| p.len() <= 8 && block - area(p) <= FULL_TOL * block;
    if r[1..].iter().any(whole) {
        Cover::Nothing
    } else if r.len() == 1 && whole(&r[0]) {
        Cover::Full
    } else {
        Cover::Partial
    }
}

pub struct CellClip<'a> {
    pub g: &'a Grid<'a>,
    pub mask: Option<&'a [bool]>,
    pub eps_area: f64,
    /// Return the clipped rings (only valid for a convex polygon).
    pub want_ring: bool,
}

impl CellClip<'_> {
    /// Clip `rings` against cells `i0..=i1 x j0..=j1`; hits sorted by cell.
    pub fn run(&self, rings: &Rings, c: (usize, usize, usize, usize)) -> Vec<(usize, Hit)> {
        let mut v = self.block(rings, c);
        v.sort_unstable_by_key(|h| h.0);
        v
    }

    fn block(
        &self,
        rings: &Rings,
        (i0, i1, j0, j1): (usize, usize, usize, usize),
    ) -> Vec<(usize, Hit)> {
        let nx = self.g.xe.len() - 1;
        let b = [
            self.g.xe[i0],
            self.g.ye[j0],
            self.g.xe[i1 + 1],
            self.g.ye[j1 + 1],
        ];
        let Some(part) = clip_to(rings, b) else {
            return vec![];
        };
        let (ni, nj) = (i1 - i0 + 1, j1 - j0 + 1);
        let n = ni * nj;
        if n <= FULL_MAX {
            match coverage(&part, (b[2] - b[0]) * (b[3] - b[1])) {
                Cover::Nothing => return vec![],
                Cover::Full => {
                    return (j0..=j1)
                        .flat_map(|j| (i0..=i1).map(move |i| j * nx + i))
                        .filter(|&r| mask_ok(self.mask, r))
                        .map(|r| (r, Hit::Full))
                        .collect()
                }
                Cover::Partial => {}
            }
        }
        if n == 1 {
            let r = j0 * nx + i0;
            if !mask_ok(self.mask, r) {
                return vec![];
            }
            let ar = area(&part[0]) - part[1..].iter().map(area).sum::<f64>();
            if ar <= self.eps_area {
                return vec![];
            }
            let hit = if self.want_ring {
                Hit::Ring(ar, part.into_iter().next().unwrap())
            } else {
                Hit::Area(ar)
            };
            return vec![(r, hit)];
        }
        let (lo, hi) = if ni >= nj {
            let m = i0 + ni / 2;
            ((i0, m - 1, j0, j1), (m, i1, j0, j1))
        } else {
            let m = j0 + nj / 2;
            ((i0, i1, j0, m - 1), (i0, i1, m, j1))
        };
        let (mut a, b) = if n > PAR_MIN {
            rayon::join(|| self.block(&part, lo), || self.block(&part, hi))
        } else {
            (self.block(&part, lo), self.block(&part, hi))
        };
        a.extend(b);
        a
    }
}

/// Convex CCW windows in ragged form, with their bounding boxes.
pub struct Windows<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub off: &'a [usize],
    pub bounds: &'a [[f64; 4]],
}

/// Area of `rings` (exterior minus holes) inside each window `ids`, as
/// `(window, area)` in no particular order.
pub fn window_areas(rings: &Rings, w: &Windows, mut ids: Vec<u32>) -> Vec<(u32, f64)> {
    // stop splitting when the rings are small or the windows are few
    if ids.len() <= 4 || n_verts(rings) <= 16 {
        let (mut p, mut q) = (VecPoly::default(), VecPoly::default());
        return ids
            .into_iter()
            .map(|id| {
                let r = w.off[id as usize]..w.off[id as usize + 1];
                let mut ar = 0.0;
                for (k, ring) in rings.iter().enumerate() {
                    p.copy_from(ring);
                    clip_convex(&mut p, &mut q, &w.x[r.clone()], &w.y[r.clone()]);
                    let a = if p.len() < 3 { 0.0 } else { area(&p) };
                    if k == 0 {
                        ar = a;
                        if a <= 0.0 {
                            break;
                        }
                    } else {
                        ar -= a;
                    }
                }
                (id, ar)
            })
            .collect();
    }
    let mid = |id: u32, ax: usize| {
        let b = &w.bounds[id as usize];
        b[ax] + b[ax + 2]
    };
    let spread = |ax: usize| {
        let (lo, hi) = ids
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &i| {
                (l.min(mid(i, ax)), h.max(mid(i, ax)))
            });
        hi - lo
    };
    let ax = usize::from(spread(1) > spread(0));
    let m = ids.len() / 2;
    ids.select_nth_unstable_by(m, |&a, &b| {
        mid(a, ax).total_cmp(&mid(b, ax)).then(a.cmp(&b))
    });
    let upper = ids.split_off(m);
    let side = |ids: Vec<u32>| -> Vec<(u32, f64)> {
        let b = ids.iter().fold(
            [
                f64::INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NEG_INFINITY,
            ],
            |b, &i| {
                let r = &w.bounds[i as usize];
                [
                    b[0].min(r[0]),
                    b[1].min(r[1]),
                    b[2].max(r[2]),
                    b[3].max(r[3]),
                ]
            },
        );
        let zero = |ids: Vec<u32>| ids.into_iter().map(|i| (i, 0.0)).collect();
        match clip_to(rings, b) {
            None => zero(ids),
            Some(p) => match coverage(&p, (b[2] - b[0]) * (b[3] - b[1])) {
                Cover::Nothing => zero(ids),
                _ => window_areas(&p, w, ids),
            },
        }
    };
    let (mut a, b) = if ids.len() > PAR_MIN / 4 {
        rayon::join(|| side(ids), || side(upper))
    } else {
        (side(ids), side(upper))
    };
    a.extend(b);
    a
}
