//! Geometry for the polygon map: the view transform, hit testing and the
//! edits the map makes. No GPUI here, so all of it is unit tested.
//!
//! Two spaces meet here:
//! - **world**: metres from the centre of the world, x east, y north
//!   (how the Polygons node stores its corners);
//! - **screen**: pixels from the canvas's top-left corner, y down.

use std::collections::BTreeSet;

use terrain_core::Polygon;

pub type Pt = [f64; 2];

/// A corner is picked within this many pixels.
pub const VERTEX_PX: f64 = 7.0;
/// An edge is picked within this many pixels.
pub const EDGE_PX: f64 = 5.0;

/// Where the map looks: the world point at the canvas centre and the zoom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub centre: Pt,
    /// Pixels per metre.
    pub scale: f64,
}

impl View {
    /// The whole world in a canvas of `canvas` pixels, with a margin.
    pub fn fit(world: [f64; 2], canvas: [f64; 2]) -> Self {
        const MARGIN: f64 = 40.0;
        let sx = (canvas[0] - 2.0 * MARGIN).max(40.0) / world[0].max(1.0);
        let sy = (canvas[1] - 2.0 * MARGIN).max(40.0) / world[1].max(1.0);
        Self { centre: [0.0, 0.0], scale: sx.min(sy) }
    }

    pub fn to_screen(self, p: Pt, canvas: [f64; 2]) -> Pt {
        [
            canvas[0] / 2.0 + (p[0] - self.centre[0]) * self.scale,
            canvas[1] / 2.0 - (p[1] - self.centre[1]) * self.scale,
        ]
    }

    pub fn to_world(self, q: Pt, canvas: [f64; 2]) -> Pt {
        [
            self.centre[0] + (q[0] - canvas[0] / 2.0) / self.scale,
            self.centre[1] - (q[1] - canvas[1] / 2.0) / self.scale,
        ]
    }

    /// Move the content by `d` pixels (it follows the fingers).
    pub fn pan(&mut self, d: Pt) {
        self.centre[0] -= d[0] / self.scale;
        self.centre[1] += d[1] / self.scale;
    }

    /// Zoom by `factor`, keeping the world point under `q` where it is.
    /// `limits` are the smallest and largest pixels-per-metre.
    pub fn zoom_around(&mut self, q: Pt, canvas: [f64; 2], factor: f64, limits: [f64; 2]) {
        let fixed = self.to_world(q, canvas);
        self.scale = (self.scale * factor).clamp(limits[0], limits[1]);
        self.centre = [
            fixed[0] - (q[0] - canvas[0] / 2.0) / self.scale,
            fixed[1] + (q[1] - canvas[1] / 2.0) / self.scale,
        ];
    }
}

/// What is under the pointer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    None,
    /// A corner of the active polygon.
    Vertex { poly: usize, index: usize },
    /// The edge of the active polygon from corner `index` to the next,
    /// at world point `at`.
    Edge { poly: usize, index: usize, at: Pt },
    /// Inside a polygon (or on its outline).
    Body(usize),
}

fn dist2(a: Pt, b: Pt) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

/// The point on segment `a`–`b` nearest `p`, and how far along (0..1).
pub fn project(p: Pt, a: Pt, b: Pt) -> (Pt, f64) {
    let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
    let len2 = ex * ex + ey * ey;
    let t = if len2 > 0.0 { (((p[0] - a[0]) * ex + (p[1] - a[1]) * ey) / len2).clamp(0.0, 1.0) } else { 0.0 };
    ([a[0] + t * ex, a[1] + t * ey], t)
}

/// Even-odd point in polygon, as the Polygons node fills them.
pub fn inside(points: &[Pt], p: Pt) -> bool {
    let mut inside = false;
    for i in 0..points.len() {
        let (a, b) = (points[i], points[(i + 1) % points.len()]);
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
            inside = !inside;
        }
    }
    inside
}

/// Nearest edge of `points` to screen point `q`: (edge index, world point
/// on it, distance in pixels).
fn nearest_edge(points: &[Pt], view: &View, canvas: [f64; 2], q: Pt) -> Option<(usize, Pt, f64)> {
    (0..points.len())
        .map(|i| {
            let a = view.to_screen(points[i], canvas);
            let b = view.to_screen(points[(i + 1) % points.len()], canvas);
            let (on, t) = project(q, a, b);
            let (wa, wb) = (points[i], points[(i + 1) % points.len()]);
            let at = [wa[0] + t * (wb[0] - wa[0]), wa[1] + t * (wb[1] - wa[1])];
            (i, at, dist2(on, q).sqrt())
        })
        .min_by(|x, y| x.2.total_cmp(&y.2))
}

/// What a click at screen point `q` lands on. Corners and edges count only
/// for the active polygon (the one being edited); later polygons are on top.
pub fn hit(polys: &[Polygon], active: Option<usize>, view: &View, canvas: [f64; 2], q: Pt) -> Hit {
    if let Some(a) = active.filter(|&a| a < polys.len()) {
        let pts = &polys[a].points;
        let corner = pts
            .iter()
            .enumerate()
            .map(|(i, p)| (i, dist2(view.to_screen(*p, canvas), q)))
            .filter(|(_, d)| *d <= VERTEX_PX * VERTEX_PX)
            .min_by(|x, y| x.1.total_cmp(&y.1));
        if let Some((index, _)) = corner {
            return Hit::Vertex { poly: a, index };
        }
        if let Some((index, at, d)) = nearest_edge(pts, view, canvas, q)
            && d <= EDGE_PX
        {
            return Hit::Edge { poly: a, index, at };
        }
    }
    let w = view.to_world(q, canvas);
    for (i, p) in polys.iter().enumerate().rev() {
        if inside(&p.points, w) || nearest_edge(&p.points, view, canvas, q).is_some_and(|(_, _, d)| d <= EDGE_PX) {
            return Hit::Body(i);
        }
    }
    Hit::None
}

/// `to`, turned about `from` to the nearest 45° (Shift while drawing).
pub fn snap45(from: Pt, to: Pt) -> Pt {
    let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
    let len = (dx * dx + dy * dy).sqrt();
    let step = std::f64::consts::FRAC_PI_4;
    let angle = (dy.atan2(dx) / step).round() * step;
    [from[0] + len * angle.cos(), from[1] + len * angle.sin()]
}

/// `d` along its main axis only (Shift while dragging).
pub fn axis_lock(d: Pt) -> Pt {
    if d[0].abs() >= d[1].abs() { [d[0], 0.0] } else { [0.0, d[1]] }
}

/// Corners of `points` inside the screen rectangle spanned by `a` and `b`.
pub fn in_rect(points: &[Pt], view: &View, canvas: [f64; 2], a: Pt, b: Pt) -> BTreeSet<usize> {
    let (x0, x1) = (a[0].min(b[0]), a[0].max(b[0]));
    let (y0, y1) = (a[1].min(b[1]), a[1].max(b[1]));
    points
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            let s = view.to_screen(**p, canvas);
            (x0..=x1).contains(&s[0]) && (y0..=y1).contains(&s[1])
        })
        .map(|(i, _)| i)
        .collect()
}

/// `polys[poly]` without the corners in `remove`; the whole polygon goes
/// when fewer than three would be left. Returns whether it was removed.
pub fn remove_vertices(polys: &mut Vec<Polygon>, poly: usize, remove: &BTreeSet<usize>) -> bool {
    let keep: Vec<Pt> =
        polys[poly].points.iter().enumerate().filter(|(i, _)| !remove.contains(i)).map(|(_, p)| *p).collect();
    if keep.len() < 3 {
        polys.remove(poly);
        true
    } else {
        polys[poly].points = keep;
        false
    }
}

/// Area centroid, for the label (the mean of the corners when degenerate).
pub fn centroid(points: &[Pt]) -> Pt {
    let mut a = 0.0;
    let (mut cx, mut cy) = (0.0, 0.0);
    for i in 0..points.len() {
        let (p, q) = (points[i], points[(i + 1) % points.len()]);
        let cross = p[0] * q[1] - q[0] * p[1];
        a += cross;
        cx += (p[0] + q[0]) * cross;
        cy += (p[1] + q[1]) * cross;
    }
    if a.abs() < 1e-9 {
        let n = points.len().max(1) as f64;
        return [points.iter().map(|p| p[0]).sum::<f64>() / n, points.iter().map(|p| p[1]).sum::<f64>() / n];
    }
    [cx / (3.0 * a), cy / (3.0 * a)]
}

/// "Polygon N" with the first N not taken.
pub fn next_name(polys: &[Polygon]) -> String {
    (1..).map(|n| format!("Polygon {n}")).find(|name| polys.iter().all(|p| &p.name != name)).unwrap()
}

/// A height for display: "500 m", "1.25 km".
pub fn format_height(m: f64) -> String {
    if m.abs() >= 10_000.0 {
        format!("{:.1} km", m / 1000.0)
    } else {
        format!("{} m", (m.round() as i64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(name: &str, c: Pt, r: f64) -> Polygon {
        Polygon {
            name: name.into(),
            height_m: 100.0,
            points: vec![[c[0] - r, c[1] - r], [c[0] + r, c[1] - r], [c[0] + r, c[1] + r], [c[0] - r, c[1] + r]],
        }
    }

    const CANVAS: [f64; 2] = [800.0, 600.0];

    #[test]
    fn screen_and_world_round_trip_with_north_up() {
        let view = View { centre: [100.0, -50.0], scale: 0.1 };
        let p = [1234.0, 567.0];
        let back = view.to_world(view.to_screen(p, CANVAS), CANVAS);
        assert!(dist2(p, back) < 1e-9);
        // North is up: a larger y is higher on screen.
        assert!(view.to_screen([0.0, 1000.0], CANVAS)[1] < view.to_screen([0.0, 0.0], CANVAS)[1]);
    }

    #[test]
    fn fit_shows_the_whole_world() {
        let view = View::fit([8192.0, 8192.0], CANVAS);
        for corner in [[-4096.0, -4096.0], [4096.0, 4096.0]] {
            let s = view.to_screen(corner, CANVAS);
            assert!((0.0..=CANVAS[0]).contains(&s[0]) && (0.0..=CANVAS[1]).contains(&s[1]), "{s:?}");
        }
    }

    #[test]
    fn zoom_keeps_the_point_under_the_cursor() {
        let mut view = View::fit([8192.0, 8192.0], CANVAS);
        let q = [600.0, 150.0];
        let before = view.to_world(q, CANVAS);
        view.zoom_around(q, CANVAS, 3.0, [1e-4, 100.0]);
        assert!(dist2(before, view.to_world(q, CANVAS)) < 1e-6);
        view.pan([10.0, -20.0]);
        let moved = view.to_screen(before, CANVAS);
        assert!(dist2(moved, [q[0] + 10.0, q[1] - 20.0]) < 1e-6);
    }

    #[test]
    fn hits_corners_and_edges_of_the_active_polygon_only() {
        let view = View { centre: [0.0, 0.0], scale: 0.1 };
        let polys = vec![square("a", [0.0, 0.0], 1000.0), square("b", [3000.0, 0.0], 500.0)];
        let corner = view.to_screen([1000.0, 1000.0], CANVAS);
        assert_eq!(hit(&polys, Some(0), &view, CANVAS, corner), Hit::Vertex { poly: 0, index: 2 });
        // Not editing it: the corner is just part of the shape.
        assert_eq!(hit(&polys, None, &view, CANVAS, corner), Hit::Body(0));
        let mid_edge = view.to_screen([0.0, -1000.0], CANVAS);
        match hit(&polys, Some(0), &view, CANVAS, [mid_edge[0], mid_edge[1] + 3.0]) {
            Hit::Edge { poly: 0, index: 0, at } => assert!(dist2(at, [0.0, -1000.0]) < 40.0 * 40.0, "{at:?}"),
            other => panic!("{other:?}"),
        }
        assert_eq!(hit(&polys, Some(0), &view, CANVAS, view.to_screen([3000.0, 0.0], CANVAS)), Hit::Body(1));
        assert_eq!(hit(&polys, Some(0), &view, CANVAS, view.to_screen([2000.0, 2000.0], CANVAS)), Hit::None);
    }

    #[test]
    fn later_polygons_are_on_top() {
        let view = View { centre: [0.0, 0.0], scale: 0.1 };
        let polys = vec![square("big", [0.0, 0.0], 2000.0), square("small", [0.0, 0.0], 500.0)];
        assert_eq!(hit(&polys, None, &view, CANVAS, view.to_screen([0.0, 0.0], CANVAS)), Hit::Body(1));
        assert_eq!(hit(&polys, None, &view, CANVAS, view.to_screen([1500.0, 0.0], CANVAS)), Hit::Body(0));
    }

    #[test]
    fn snapping_and_axis_lock() {
        let s = snap45([0.0, 0.0], [10.0, 9.0]);
        assert!((s[0] - s[1]).abs() < 1e-9, "{s:?}");
        let s = snap45([0.0, 0.0], [10.0, 1.0]);
        assert!(s[1].abs() < 1e-9 && s[0] > 10.0, "{s:?}");
        assert_eq!(axis_lock([5.0, -2.0]), [5.0, 0.0]);
        assert_eq!(axis_lock([1.0, -2.0]), [0.0, -2.0]);
    }

    #[test]
    fn marquee_selects_corners_inside() {
        let view = View { centre: [0.0, 0.0], scale: 0.1 };
        let pts = square("a", [0.0, 0.0], 1000.0).points;
        let a = view.to_screen([-1500.0, 1500.0], CANVAS);
        let b = view.to_screen([0.0, 0.0], CANVAS);
        assert_eq!(in_rect(&pts, &view, CANVAS, a, b), BTreeSet::from([3]));
    }

    #[test]
    fn removing_corners_keeps_at_least_a_triangle() {
        let mut polys = vec![square("a", [0.0, 0.0], 1000.0)];
        assert!(!remove_vertices(&mut polys, 0, &BTreeSet::from([1])));
        assert_eq!(polys[0].points.len(), 3);
        assert!(remove_vertices(&mut polys, 0, &BTreeSet::from([0])));
        assert!(polys.is_empty());
    }

    #[test]
    fn centroid_names_and_heights() {
        let c = centroid(&square("a", [300.0, -200.0], 50.0).points);
        assert!(dist2(c, [300.0, -200.0]) < 1e-9);
        let polys = vec![square("Polygon 1", [0.0, 0.0], 1.0), square("Polygon 3", [0.0, 0.0], 1.0)];
        assert_eq!(next_name(&polys), "Polygon 2");
        assert_eq!(format_height(500.4), "500 m");
        assert_eq!(format_height(12_345.0), "12.3 km");
    }
}
