//! Measured counterpart of HPLA Memo 73 Figure 3: one panel per fixed beam,
//! 150-350 km altitude, +-40 kHz, the same article layout as the prediction.
//! Input: beam-<target>km.h5 products of prepare_beam_movies.py (one window).
//! Non-positive signed estimates are shown at the colour floor; the stored
//! values are not modified.
use anyhow::{ensure, Result};
use rustplotlib::*;
use std::{env, path::Path};

fn edges(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    (0..=n)
        .map(|i| {
            if i == 0 {
                x[0] - (x[1] - x[0]) / 2.
            } else if i == n {
                x[n - 1] + (x[n - 1] - x[n - 2]) / 2.
            } else {
                (x[i - 1] + x[i]) / 2.
            }
        })
        .collect()
}

fn main() -> Result<()> {
    let a: Vec<_> = env::args().collect();
    ensure!(a.len() == 3 || a.len() == 4, "memo073_measured BEAM_DIR OUTPUT_PREFIX [WINDOW]");
    let dir = Path::new(&a[1]);
    let window: usize = a.get(3).map(|v| v.parse()).transpose()?.unwrap_or(0);
    let layout = ArticleLayout::new(179.324, 11.)?;
    let mut fig = layout.figure(1., 75.)?;
    let floor = 1e-4;
    let sc = fig.scale(Scale::new([floor, 1e-1], Normalization::Log, ColorMap::inferno())?);
    for j in 0..5 {
        let target = 150 + 50 * j;
        let h = hdf5::File::open(dir.join(format!("beam-{target}km.h5")))?;
        let z = h.dataset("altitude_km")?.read_raw::<f64>()?;
        let freq = h.dataset("frequency_hz")?.read_raw::<f64>()?;
        let v = h.dataset("normalized_psd_1e4_per_hz")?.read_raw::<f64>()?;
        let (nz, nf) = (z.len(), freq.len());
        ensure!(v.len() % (nz * nf) == 0 && window < v.len() / (nz * nf), "window out of range");
        let rows: Vec<_> = (0..nz).filter(|&k| z[k] >= 146. && z[k] <= 354.).collect();
        let cols: Vec<_> = (0..nf).filter(|&i| freq[i].abs() <= 40000.).collect();
        let zz: Vec<_> = rows.iter().map(|&k| z[k]).collect();
        let x: Vec<_> = cols.iter().map(|&i| freq[i] / 1000.).collect();
        let mut data = Vec::with_capacity(rows.len() * cols.len());
        for &k in &rows {
            for &i in &cols {
                let s = v[(window * nz + k) * nf + i];
                data.push(if s.is_finite() && s > floor { s } else { floor });
            }
        }
        let left = 17. + j as f64 * 33.;
        let mut ax = Axes::new([-40., 40.], [150., 350.], "", if j == 0 { "Altitude (km)" } else { "" });
        ax.xticks = vec![-20., 0., 20.];
        ax.yticks = if j == 0 { vec![150., 250., 350.] } else { vec![] };
        let mut p = Panel::new(Rect::new(left, 8., 27., 32.), ax);
        p.push(Layer::Pcolormesh(Field::new(edges(&x), edges(&zz), data, sc)?));
        fig.panels.push(p);
        fig.labels.push(Label::new(format!("{target} km"), left + 13.5, 3.));
    }
    fig.labels.push(Label::new("Doppler frequency (kHz)", 96., 52.));
    let mut cb = Colorbar::new(
        Rect::new(30., 59., 135., 2.),
        sc,
        r"Normalized PSD ($10^{-4}$ Hz$^{-1}$)",
        vec![1e-4, 1e-3, 1e-2, 1e-1],
    );
    cb.horizontal = true;
    fig.colorbars.push(cb);
    fig.save(&format!("{}.pdf", a[2]))?;
    fig.save(&format!("{}.png", a[2]))?;
    Ok(())
}
