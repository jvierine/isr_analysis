//! Zenith-ray receive gains for a fixed 300 km analog pointing.
use anyhow::Result;
use nalgebra::Vector3 as V;
use rustplotlib::*;
fn up(lat: f64, lon: f64) -> V<f64> {
    let (lat, lon) = (lat.to_radians(), lon.to_radians());
    V::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin())
}
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-10 { 1. } else { x.sin() / x }
}
fn main() -> Result<()> {
    let path = std::env::args_os().nth(1).expect("output figure path");
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.width_mm = 178.;
    f.height_mm = 104.;
    f.font_pt = 9.;
    let tx = up(18.3492, 109.6222);
    let lambda = 299792458. / 430.2e6;
    for (i, (lat, lon, az, name)) in [
        (19.5281, 109.1322_f64, 158.3_f64, "Danzhou"),
        (19.5982, 110.7908_f64, 221.9_f64, "Wenchang"),
    ]
    .into_iter()
    .enumerate()
    {
        let z = up(lat, lon);
        let lon = lon.to_radians();
        let e = V::new(-lon.sin(), lon.cos(), 0.);
        let n = z.cross(&e);
        let tilt = 20_f64.to_radians();
        let a = az.to_radians();
        let normal = z * tilt.cos() + (e * a.sin() + n * a.cos()) * tilt.sin();
        let x = (z - normal * z.dot(&normal)).normalize();
        let y = normal.cross(&x);
        let ray = |h: f64| (tx * (6371. + h) - z * 6371.).normalize();
        let gain = |h| {
            let p = ray(h);
            let q = p - ray(300.);
            let analog = sinc(std::f64::consts::PI * 3.04 * q.dot(&x) / lambda)
                * sinc(std::f64::consts::PI * 2. * q.dot(&y) / lambda);
            43. + 20. * (analog.abs() * p.dot(&normal)).max(1e-12).log10()
        };
        let mut axis = Axes::new(
            [200., 500.],
            [0., 45.],
            if i == 1 { "Altitude (km)" } else { "" },
            "Receive gain (dBi)",
        );
        axis.xticks = vec![200., 250., 300., 350., 400., 450., 500.];
        axis.yticks = vec![0., 10., 20., 30., 40.];
        axis.show_x_axis = i == 1;
        let top = 13. + i as f64 * 43.;
        let mut p = Panel::new(Rect::new(23., top, 146., 33.), axis);
        let points = (200..=500).map(|h| [h as f64, gain(h as f64)]).collect();
        p.push(Layer::Line(Line::new(points, "#24577e")));
        f.labels.push(Label::new(name, 96., top - 3.));
        f.panels.push(p);
    }
    f.save(path)?;
    Ok(())
}
