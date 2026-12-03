//! Sanya-Danzhou-Wenchang tri-static geometry on a spherical Earth.
//!
//! Sites use the published coordinates (0.1 deg for the receive-only sites).
//! Beam directions are azimuth clockwise from north and elevation above the
//! local horizon. `steer` scales the in-plane direction cosine of a horizontal
//! phased array: a phase table computed at f_table but used at f_radio steers
//! the beam to sin(zenith) * f_table / f_radio (1 when the table is correct).
//! The Bragg vector of a transmitter-receiver pair is k = k_s - k_i, with k_i
//! from the transmitter to the scattering point and k_s from the point to the
//! receiver; |k| = 2 k0 cos(gamma/2), gamma the angle at the point between the
//! directions to the two stations, and k points along their bisector (toward
//! the stations). A velocity component along k-hat is positive toward the
//! stations, matching the monostatic "toward the radar" convention.
use anyhow::{ensure, Result};
use nalgebra::Vector3 as V;

pub const EARTH_RADIUS_KM: f64 = 6371.05;

#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub name: &'static str,
    pub lat_deg: f64,
    pub lon_deg: f64,
}
pub const SANYA: Site = Site { name: "Sanya", lat_deg: 18.3492, lon_deg: 109.6222 };
pub const DANZHOU: Site = Site { name: "Danzhou", lat_deg: 19.5, lon_deg: 109.1 };
pub const WENCHANG: Site = Site { name: "Wenchang", lat_deg: 19.6, lon_deg: 110.8 };

/// East, north, up unit vectors (ECEF) at a geocentric latitude/longitude.
pub fn enu(lat_deg: f64, lon_deg: f64) -> [V<f64>; 3] {
    let (la, lo) = (lat_deg.to_radians(), lon_deg.to_radians());
    [
        V::new(-lo.sin(), lo.cos(), 0.),
        V::new(-la.sin() * lo.cos(), -la.sin() * lo.sin(), la.cos()),
        V::new(la.cos() * lo.cos(), la.cos() * lo.sin(), la.sin()),
    ]
}
pub fn position(site: &Site) -> V<f64> {
    enu(site.lat_deg, site.lon_deg)[2] * EARTH_RADIUS_KM
}
/// Unit beam direction (ECEF) with the phase-table steering scale.
pub fn ray(site: &Site, az_deg: f64, el_deg: f64, steer: f64) -> V<f64> {
    let [e, n, u] = enu(site.lat_deg, site.lon_deg);
    let a = az_deg.to_radians();
    let s = ((90. - el_deg).to_radians().sin() * steer).min(1.);
    u * (1. - s * s).sqrt() + (n * a.cos() + e * a.sin()) * s
}
pub fn altitude_km(p: &V<f64>) -> f64 {
    p.norm() - EARTH_RADIUS_KM
}
pub fn lat_lon_deg(p: &V<f64>) -> (f64, f64) {
    ((p.z / p.norm()).asin().to_degrees(), p.y.atan2(p.x).to_degrees())
}

/// Closest approach of the transmit and receive beam axes: (transmit range,
/// receive range, miss distance) in km.
pub fn crossing(tx: (&Site, f64, f64), rx: (&Site, f64, f64), steer: f64) -> Result<(f64, f64, f64)> {
    let (p1, d1) = (position(tx.0), ray(tx.0, tx.1, tx.2, steer));
    let (p2, d2) = (position(rx.0), ray(rx.0, rx.1, rx.2, steer));
    let w = p1 - p2;
    let (a, b, c, d, e) = (d1.dot(&d1), d1.dot(&d2), d2.dot(&d2), d1.dot(&w), d2.dot(&w));
    let den = a * c - b * b;
    ensure!(den.abs() > 1e-12, "parallel beams");
    let t = (b * e - c * d) / den;
    let s = (a * e - b * d) / den;
    ensure!(t > 0. && s > 0., "beams cross behind a site");
    Ok((t, s, ((p1 + d1 * t) - (p2 + d2 * s)).norm()))
}

/// Scattering point on the transmit beam at transmit range `r_km`.
pub fn point(tx: &Site, az: f64, el: f64, steer: f64, r_km: f64) -> V<f64> {
    position(tx) + ray(tx, az, el, steer) * r_km
}
/// Bistatic path (transmitter -> point -> receiver) in km.
pub fn path_km(tx: &Site, az: f64, el: f64, steer: f64, r_km: f64, rx: &Site) -> f64 {
    r_km + (point(tx, az, el, steer, r_km) - position(rx)).norm()
}
/// Transmit range whose bistatic path to `rx` equals `path` (bisection).
pub fn range_for_path(tx: &Site, az: f64, el: f64, steer: f64, path: f64, rx: &Site) -> Result<f64> {
    let (mut lo, mut hi) = (0., 3000.);
    ensure!(path_km(tx, az, el, steer, hi, rx) > path, "path beyond search range");
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if path_km(tx, az, el, steer, mid, rx) < path { lo = mid } else { hi = mid }
    }
    Ok(0.5 * (lo + hi))
}

/// Scattering geometry of one transmitter-receiver pair at a point.
#[derive(Clone, Debug)]
pub struct Scatter {
    /// Bragg wavenumber magnitude [rad/m].
    pub k: f64,
    /// Bragg unit vector in local geographic east, north, up at the point.
    pub k_enu: [f64; 3],
    /// Angle between k and the plane perpendicular to B [deg].
    pub aspect_deg: f64,
    /// Field magnitude [nT] and unit B in local east, north, up.
    pub b_nt: f64,
    pub b_enu: [f64; 3],
    pub altitude_km: f64,
    pub lat_deg: f64,
    pub lon_deg: f64,
    /// Bistatic angle gamma at the point between the directions to the
    /// transmitter and the receiver [deg]; 0 for monostatic backscatter.
    pub bistatic_angle_deg: f64,
}
pub fn scatter(p: &V<f64>, tx: &Site, rx: &Site, frequency_hz: f64, year: f64) -> Result<Scatter> {
    let k0 = std::f64::consts::TAU * frequency_hz / 299792458.;
    let to_tx = (position(tx) - p).normalize();
    let to_rx = (position(rx) - p).normalize();
    let bis = to_tx + to_rx;
    ensure!(bis.norm() > 1e-6, "forward scatter geometry");
    let khat = bis.normalize();
    let k = k0 * bis.norm(); // = 2 k0 cos(gamma/2)
    let (lat, lon) = lat_lon_deg(p);
    let z = altitude_km(p);
    let [e, n, u] = enu(lat, lon);
    let bned = crate::geomagnetic::igrf14(year, lat, lon, z)?;
    let b_nt = bned.iter().map(|x| x * x).sum::<f64>().sqrt();
    let b_enu = [bned[1] / b_nt, bned[0] / b_nt, -bned[2] / b_nt];
    let k_enu = [khat.dot(&e), khat.dot(&n), khat.dot(&u)];
    let along = (k_enu[0] * b_enu[0] + k_enu[1] * b_enu[1] + k_enu[2] * b_enu[2]).abs();
    Ok(Scatter {
        k,
        k_enu,
        aspect_deg: along.clamp(0., 1.).asin().to_degrees(),
        b_nt,
        b_enu,
        altitude_km: z,
        lat_deg: lat,
        lon_deg: lon,
        bistatic_angle_deg: to_tx.dot(&to_rx).clamp(-1., 1.).acos().to_degrees(),
    })
}
/// Rows mapping a local ENU velocity to (perpendicular east, perpendicular
/// north, parallel to B): perpendicular east is horizontal and normal to B,
/// perpendicular north is perpendicular-east x B-hat, which points upward and
/// northward (meridional, normal to B) in the northern hemisphere.
pub fn magnetic_axes(b_enu: [f64; 3]) -> [[f64; 3]; 3] {
    let b = V::new(b_enu[0], b_enu[1], b_enu[2]);
    let pe = V::new(b.y, -b.x, 0.).normalize();
    let pn = pe.cross(&b).normalize();
    [[pe.x, pe.y, pe.z], [pn.x, pn.y, pn.z], [b.x, b.y, b.z]]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn monostatic_limit_gives_twice_k0_toward_radar() {
        let p = point(&SANYA, 0., 90., 1., 300.);
        let s = scatter(&p, &SANYA, &SANYA, 430.2e6, 2025.4).unwrap();
        let k0 = std::f64::consts::TAU * 430.2e6 / 299792458.;
        assert!((s.k - 2. * k0).abs() < 1e-9);
        assert!((s.k_enu[2] + 1.).abs() < 1e-9); // toward the radar: down
        assert!(s.bistatic_angle_deg.abs() < 1e-3);
    }
    #[test]
    fn crossing_and_path_are_consistent() {
        // Receive beam aimed exactly at a point on the zenith beam.
        let p = point(&SANYA, 0., 90., 1., 350.);
        let d = p - position(&DANZHOU);
        let [e, n, u] = enu(DANZHOU.lat_deg, DANZHOU.lon_deg);
        let az = d.dot(&e).atan2(d.dot(&n)).to_degrees();
        let el = (d.dot(&u) / d.norm()).asin().to_degrees();
        let (t, s, miss) = crossing((&SANYA, 0., 90.), (&DANZHOU, az, el), 1.).unwrap();
        assert!((t - 350.).abs() < 1e-6 && miss < 1e-6 && (s - d.norm()).abs() < 1e-6);
        let path = path_km(&SANYA, 0., 90., 1., 350., &DANZHOU);
        let r = range_for_path(&SANYA, 0., 90., 1., path, &DANZHOU).unwrap();
        assert!((r - 350.).abs() < 1e-6);
    }
    #[test]
    fn perpendicular_north_points_up_and_north() {
        // Sanya-like field: northward and downward, dip about 15 deg.
        let (c, s) = (15f64.to_radians().cos(), 15f64.to_radians().sin());
        let ax = magnetic_axes([0., c, -s]);
        assert!(ax[0][0] > 0.99 && ax[1][1] > 0. && ax[1][2] > 0.9);
    }
    #[test]
    fn steering_scale_moves_beam_off_broadside() {
        let a = ray(&SANYA, 0., 75., 1.);
        let b = ray(&SANYA, 0., 75., 440. / 430.2);
        let up = enu(SANYA.lat_deg, SANYA.lon_deg)[2];
        assert!(b.dot(&up) < a.dot(&up));
    }
}
