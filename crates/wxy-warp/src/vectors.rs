//! Vector components across a warp (design doc 02 DM5; design m39).
//!
//! A vector field, such as ocean currents or wind, is stored as two scalar
//! arrays `(u, v)` whose meaning depends on a frame:
//!
//! - [`VectorFrame::EastNorth`]: `u` eastward, `v` northward (CF
//!   `eastward_sea_water_velocity`, `northward_wind`). Usual on lon/lat grids.
//! - [`VectorFrame::Grid`]: `u` along the source grid's +x axis, `v` along
//!   its +y axis (CF `sea_water_x_velocity`), on a conformal projected grid
//!   such as a polar stereographic model grid.
//!
//! Warping `u` and `v` as two scalars moves each arrow to the right place but
//! leaves it pointing along the source's axes. [`Rotation`] fixes that after
//! the warp: at each target cell centre it turns the source-frame components
//! into components along the target grid's axes (east/north for a lon/lat
//! target), as the direction of the vector's image on the target map, with
//! the vector's length kept. For conformal source and target that is a pure
//! rotation by the local angle between the two frames.
//!
//! The angles come from finite differences of the same CRS transform pair
//! the warp uses, so nothing here depends on which projection engine is
//! built in, and the rotation is computed once per target grid and reused
//! for every slice (time, depth) of a warp.

use crate::{crs, Error, GridSpec, Result};
use rwarp::CrsTransform;
use wxy_source::Values;

/// What a pair of component arrays means. See the module docs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorFrame {
    /// `u` eastward, `v` northward.
    EastNorth,
    /// `u` along the grid's +x axis, `v` along +y.
    Grid,
}

impl VectorFrame {
    pub const fn name(self) -> &'static str {
        match self {
            VectorFrame::EastNorth => "east-north",
            VectorFrame::Grid => "grid",
        }
    }
}

/// WGS84, for the metres per degree of a lon/lat CRS. A lon/lat CRS on
/// another ellipsoid changes the ratio of the two by less than 1e-3, which
/// moves an arrow on a non-conformal map by less than 0.03 degrees; conformal
/// maps do not use the ratio.
const A: f64 = 6_378_137.0;
const E2: f64 = 6.694_379_990_141_316e-3;

/// Metres per radian east (N cos lat) and north (M) at `lat` degrees.
fn metres_per_radian(lat: f64) -> (f64, f64) {
    let (s, c) = lat.to_radians().sin_cos();
    let w = 1.0 - E2 * s * s;
    (A / w.sqrt() * c, A * (1.0 - E2) / (w * w.sqrt()))
}

/// Per target cell, the map from source-frame components to the target
/// frame, applied as `|(u, v)| * M(u, v) / |M(u, v)|`.
#[derive(Debug, Clone)]
pub struct Rotation {
    /// Row-major 2x2 matrices, one per target cell, row by row from the
    /// top; NaN where the cell centre has no source position.
    m: Vec<[f64; 4]>,
    size: [usize; 2],
}

impl Rotation {
    /// The rotation from `frame` components of a source in `src_crs` to the
    /// axes of `dst`, at each of `dst`'s cell centres.
    ///
    /// `step` is the finite difference in source units: about a thousandth
    /// of a source cell is right; `None` takes 1e-5 degrees for a lon/lat
    /// source and 1 unit (a metre) for a projected one.
    pub fn new(
        src_crs: &str,
        frame: VectorFrame,
        dst: &GridSpec,
        step: Option<f64>,
    ) -> Result<Self> {
        let src_geo = crs::is_geographic_degrees(src_crs)?;
        let dst_geo = crs::is_geographic_degrees(&dst.crs)?;
        let [ncol, nrow] = dst.size;
        if crate::same_crs(src_crs, &dst.crs) && (frame == VectorFrame::Grid || src_geo) {
            return Ok(Self {
                m: vec![[1.0, 0.0, 0.0, 1.0]; ncol * nrow],
                size: dst.size,
            });
        }
        if frame == VectorFrame::EastNorth && !src_geo {
            return Err(Error::Unsupported(format!(
                "east/north components on a projected source ({src_crs}) need the source's \
                 lon/lat, which this build does not ask for yet: warp them from a lon/lat \
                 source, or give grid-relative components"
            )));
        }
        let (to_src, to_dst) = crs::crs_pair(src_crs, &dst.crs)?;
        let h = step.unwrap_or(if src_geo { 1e-5 } else { 1.0 });
        let g = dst.geotransform;
        let mut m = Vec::with_capacity(ncol * nrow);
        for row in 0..nrow {
            for col in 0..ncol {
                let (c, r) = (col as f64 + 0.5, row as f64 + 0.5);
                let xt = g[0] + c * g[1] + r * g[2];
                let yt = g[3] + c * g[4] + r * g[5];
                m.push(cell(&*to_src, &*to_dst, xt, yt, h, src_geo, dst_geo));
            }
        }
        Ok(Self { m, size: dst.size })
    }

    /// Target size, `[ncol, nrow]`.
    pub fn size(&self) -> [usize; 2] {
        self.size
    }

    /// The anticlockwise angle in degrees by which a unit `+u` source
    /// vector turns on the target grid at cell `(col, row)`: what a plain
    /// warp gets wrong there. NaN outside the source.
    pub fn angle(&self, col: usize, row: usize) -> f64 {
        let m = self.m[row * self.size[0] + col];
        m[2].atan2(m[0]).to_degrees()
    }

    /// Rotate one target slice of components in place: `u` and `v` are
    /// row-major over the target grid. A cell where either is `nodata` (or
    /// NaN) is missing in both afterwards, since half a vector cannot be
    /// turned: the other component becomes `nodata`, or NaN without one.
    /// Cells that have no source position are left alone.
    pub fn apply_f64(&self, u: &mut [f64], v: &mut [f64], nodata: Option<f64>) {
        let missing = |x: f64| x.is_nan() || nodata.is_some_and(|n| x == n);
        let fill = nodata.unwrap_or(f64::NAN);
        for ((a, b), m) in u.iter_mut().zip(v.iter_mut()).zip(&self.m) {
            if missing(*a) || missing(*b) {
                (*a, *b) = (fill, fill);
                continue;
            }
            if let Some((x, y)) = turn(m, *a, *b) {
                (*a, *b) = (x, y);
            }
        }
    }

    /// Rotate warped slices in place: `u` and `v` hold whole target slices
    /// one after another, of the same type. Integer values are rounded and
    /// clamped to the type, which is right for packed data whose two
    /// components share a scale factor and have no offset. As in
    /// [`Self::apply_f64`], a cell missing either component is missing in
    /// both afterwards.
    pub fn apply(&self, u: &mut Values, v: &mut Values, nodata: Option<f64>) -> Result<()> {
        let n = self.m.len();
        macro_rules! run {
            ($a:expr, $b:expr, $t:ty, $round:expr) => {{
                if $a.len() != $b.len() || $a.len() % n != 0 {
                    return Err(Error::Unsupported(format!(
                        "components of {} and {} values on a grid of {n} cells",
                        $a.len(),
                        $b.len()
                    )));
                }
                for (sa, sb) in $a.chunks_mut(n).zip($b.chunks_mut(n)) {
                    for ((a, b), m) in sa.iter_mut().zip(sb.iter_mut()).zip(&self.m) {
                        let f: fn(f64) -> $t = $round;
                        let (x, y) = (*a as f64, *b as f64);
                        let missing = |z: f64| z.is_nan() || nodata.is_some_and(|d| z == d);
                        if missing(x) || missing(y) {
                            // an integer type is only half missing when it has nodata
                            let fill = f(nodata.unwrap_or(f64::NAN));
                            (*a, *b) = (fill, fill);
                            continue;
                        }
                        if let Some((p, q)) = turn(m, x, y) {
                            (*a, *b) = (f(p), f(q));
                        }
                    }
                }
            }};
        }
        match (u, v) {
            (Values::F64(a), Values::F64(b)) => run!(a, b, f64, |x| x),
            (Values::F32(a), Values::F32(b)) => run!(a, b, f32, |x| x as f32),
            (Values::I16(a), Values::I16(b)) => run!(a, b, i16, |x| x.round() as i16),
            (Values::I32(a), Values::I32(b)) => run!(a, b, i32, |x| x.round() as i32),
            (Values::I8(a), Values::I8(b)) => run!(a, b, i8, |x| x.round() as i8),
            _ => {
                return Err(Error::Unsupported(
                    "vector components must share a signed or floating-point type".into(),
                ))
            }
        }
        Ok(())
    }
}

/// `|(a, b)| * M(a, b) / |M(a, b)|`, or `None` where `M` is unknown.
fn turn(m: &[f64; 4], a: f64, b: f64) -> Option<(f64, f64)> {
    let (x, y) = (m[0] * a + m[1] * b, m[2] * a + m[3] * b);
    let w = x.hypot(y);
    if !w.is_finite() {
        return None;
    }
    if w == 0.0 {
        return Some((0.0, 0.0));
    }
    let k = a.hypot(b) / w;
    Some((x * k, y * k))
}

/// The matrix at one target point `(xt, yt)`.
///
/// Its columns are the images on the target map of the source frame's two
/// unit vectors, written in the target's axes (for a lon/lat target, in
/// metres east and north).
fn cell(
    to_src: &dyn CrsTransform,
    to_dst: &dyn CrsTransform,
    xt: f64,
    yt: f64,
    h: f64,
    src_geo: bool,
    dst_geo: bool,
) -> [f64; 4] {
    const NAN: [f64; 4] = [f64::NAN; 4];
    let Some((xs, ys)) = to_src.convert(xt, yt) else {
        return NAN;
    };
    // keep the source step off a pole
    let ys = if src_geo {
        ys.clamp(-90.0 + 2.0 * h, 90.0 - 2.0 * h)
    } else {
        ys
    };
    let diff = |dx: f64, dy: f64| -> Option<(f64, f64)> {
        let (x0, y0) = to_dst.convert(xs - dx, ys - dy)?;
        let (x1, y1) = to_dst.convert(xs + dx, ys + dy)?;
        let mut d = (x1 - x0, y1 - y0);
        if dst_geo {
            // longitudes the short way round, then degrees to metres
            d.0 = (d.0 + 540.0).rem_euclid(360.0) - 180.0;
            let (ke, kn) = metres_per_radian(yt);
            d = (d.0.to_radians() * ke, d.1.to_radians() * kn);
        }
        Some(d)
    };
    let (Some(ex), Some(ny)) = (diff(h, 0.0), diff(0.0, h)) else {
        return NAN;
    };
    // per unit of physical length along each source frame axis
    let (kx, ky) = if src_geo {
        let (ke, kn) = metres_per_radian(ys);
        (
            1.0 / (2.0 * h.to_radians() * ke),
            1.0 / (2.0 * h.to_radians() * kn),
        )
    } else {
        // a conformal source: both axes have the same scale, which the
        // normalisation in `turn` removes
        (1.0, 1.0)
    };
    [ex.0 * kx, ny.0 * ky, ex.1 * kx, ny.1 * ky]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn polar() -> GridSpec {
        GridSpec::from_extent("EPSG:3031", [-5e6, 5e6, -5e6, 5e6], [100, 100])
    }

    /// Eastward flow at longitude L points at map angle -L in EPSG:3031
    /// (x = r sin L, y = r cos L there).
    #[test]
    fn east_in_south_polar_stereographic() {
        let dst = polar();
        let r = Rotation::new("EPSG:4326", VectorFrame::EastNorth, &dst, None).unwrap();
        let g = dst.geotransform;
        let mut worst: f64 = 0.0;
        for row in 0..100 {
            for col in 0..100 {
                let x = g[0] + (col as f64 + 0.5) * g[1];
                let y = g[3] + (row as f64 + 0.5) * g[5];
                if x.hypot(y) < 2e5 {
                    continue;
                }
                let want = -x.atan2(y).to_degrees();
                let d = (r.angle(col, row) - want + 540.0).rem_euclid(360.0) - 180.0;
                worst = worst.max(d.abs());
            }
        }
        assert!(worst < 1e-5, "worst angle error {worst} degrees");
    }

    #[test]
    fn rotation_keeps_speed_and_turns_north() {
        let dst = polar();
        let r = Rotation::new("EPSG:4326", VectorFrame::EastNorth, &dst, None).unwrap();
        let n = 100 * 100;
        let mut u = vec![0.3; n];
        let mut v = vec![0.4; n];
        r.apply_f64(&mut u, &mut v, None);
        for (a, b) in u.iter().zip(&v) {
            assert!((a.hypot(*b) - 0.5).abs() < 1e-12);
        }
        // northward flow on the 90E meridian (x > 0, y = 0) points away
        // from the south pole, which is +x on this map
        let (col, row) = (75, 50);
        let mut u = vec![0.0; n];
        let mut v = vec![1.0; n];
        r.apply_f64(&mut u, &mut v, None);
        let i = row * 100 + col;
        assert!(
            (u[i] - 1.0).abs() < 1e-3 && v[i].abs() < 2e-2,
            "{} {}",
            u[i],
            v[i]
        );
    }

    /// Grid-relative components of EPSG:3413 (north polar stereographic,
    /// lon_0 45W) on a lon/lat target: the grid's +y axis has bearing
    /// L + 45 degrees at longitude L (northward at 45W, east at 45E).
    #[test]
    fn north_polar_grid_to_lonlat() {
        let ll = GridSpec::from_extent("EPSG:4326", [-182.5, 177.5, 50.0, 85.0], [72, 7]);
        let r = Rotation::new("EPSG:3413", VectorFrame::Grid, &ll, None).unwrap();
        let n = 72 * 7;
        let mut u = vec![0.0; n];
        let mut v = vec![1.0; n];
        r.apply_f64(&mut u, &mut v, None);
        let mut worst: f64 = 0.0;
        for row in 0..7 {
            for col in 0..72 {
                let lon = -180.0 + 5.0 * col as f64;
                let i = row * 72 + col;
                let bearing = u[i].atan2(v[i]).to_degrees();
                let d = (bearing - (lon + 45.0) + 540.0).rem_euclid(360.0) - 180.0;
                worst = worst.max(d.abs());
            }
        }
        assert!(worst < 1e-4, "worst bearing error {worst} degrees");
    }

    #[test]
    fn packed_integers_round() {
        let dst = GridSpec::from_extent("EPSG:3031", [-1e6, 1e6, -1e6, 1e6], [2, 2]);
        let r = Rotation::new("EPSG:4326", VectorFrame::EastNorth, &dst, None).unwrap();
        let mut u = Values::I16(vec![1000, 1000, -32768, 1000]);
        let mut v = Values::I16(vec![0, 0, 0, 0]);
        r.apply(&mut u, &mut v, Some(-32768.0)).unwrap();
        let (Values::I16(u), Values::I16(v)) = (u, v) else {
            unreachable!()
        };
        assert_eq!(u[2], -32768);
        for i in [0, 1, 3] {
            let s = (u[i] as f64).hypot(v[i] as f64);
            assert!((s - 1000.0).abs() <= 1.0, "{s}");
        }
    }

    /// A cell with one component missing must not keep the other one
    /// unturned: both become missing.
    #[test]
    fn half_missing_cells_become_missing() {
        let dst = GridSpec::from_extent("EPSG:3031", [-1e6, 1e6, -1e6, 1e6], [2, 2]);
        let r = Rotation::new("EPSG:4326", VectorFrame::EastNorth, &dst, None).unwrap();

        let mut u = vec![1.0, f64::NAN, 1.0, 1.0];
        let mut v = vec![0.0, 0.0, f64::NAN, 0.0];
        r.apply_f64(&mut u, &mut v, None);
        for i in [1, 2] {
            assert!(
                u[i].is_nan() && v[i].is_nan(),
                "cell {i}: {} {}",
                u[i],
                v[i]
            );
        }
        assert!((u[3].hypot(v[3]) - 1.0).abs() < 1e-12 && v[3].abs() > 0.1);

        let mut u = vec![1.0, -9999.0, 1.0, 1.0];
        let mut v = vec![0.0, 0.0, -9999.0, 0.0];
        r.apply_f64(&mut u, &mut v, Some(-9999.0));
        for i in [1, 2] {
            assert_eq!((u[i], v[i]), (-9999.0, -9999.0), "cell {i}");
        }

        let mut u = Values::I16(vec![1000, -32768, 1000, 1000]);
        let mut v = Values::I16(vec![0, 0, -32768, 0]);
        r.apply(&mut u, &mut v, Some(-32768.0)).unwrap();
        let (Values::I16(u), Values::I16(v)) = (u, v) else {
            unreachable!()
        };
        for i in [1, 2] {
            assert_eq!((u[i], v[i]), (-32768, -32768), "cell {i}");
        }

        let mut u = Values::F32(vec![1.0, f32::NAN, 1.0, 1.0]);
        let mut v = Values::F32(vec![0.0, 0.0, f32::NAN, 0.0]);
        r.apply(&mut u, &mut v, None).unwrap();
        let (Values::F32(u), Values::F32(v)) = (u, v) else {
            unreachable!()
        };
        for i in [1, 2] {
            assert!(u[i].is_nan() && v[i].is_nan(), "cell {i}");
        }
    }

    #[test]
    fn east_north_on_projected_source_is_refused() {
        let ll = GridSpec::from_extent("EPSG:4326", [-180.0, 180.0, 50.0, 85.0], [4, 4]);
        assert!(Rotation::new("EPSG:3413", VectorFrame::EastNorth, &ll, None).is_err());
    }
}
