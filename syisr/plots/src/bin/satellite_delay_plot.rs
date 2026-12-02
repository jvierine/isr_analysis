//! satellite_delay_plot UNCORRECTED.h5 CORRECTED.h5 OUT_PREFIX
//!
//! Measured minus SGP4-predicted slant range of catalogued satellites from
//! `ac_satellite_range`, without (a) and with (b) the receiver delay
//! correction. Filled markers: accepted crossings; open: rejected (weak or at
//! the window edge). Horizontal line: median of accepted crossings.
use anyhow::Result;
use rustplotlib::*;

fn read(f: &hdf5::File, n: &str) -> Result<Vec<f64>> {
    Ok(f.dataset(n)?.read_raw::<f64>()?)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() == 4, "satellite_delay_plot UNCORRECTED.h5 CORRECTED.h5 OUT_PREFIX");
    let mut fig = Figure::new(IntendedUse::ArticleWide);
    fig.height_mm = 72.;
    for (k, path) in [&a[1], &a[2]].into_iter().enumerate() {
        let f = hdf5::File::open(path)?;
        let r = read(&f, "predicted_range_km")?;
        let o = read(&f, "offset_km")?;
        let acc = read(&f, "accepted")?;
        let med: f64 = f.attr("median_offset_km")?.read_scalar()?;
        let good: Vec<[f64; 2]> = (0..r.len()).filter(|&i| acc[i] > 0.).map(|i| [r[i], o[i]]).collect();
        let bad: Vec<[f64; 2]> = (0..r.len()).filter(|&i| acc[i] == 0. && o[i].abs() < 40.).map(|i| [r[i], o[i]]).collect();
        let ylim = if k == 0 { [10., 40.] } else { [-15., 15.] };
        let x0 = 22. + k as f64 * 82.;
        let mut ax = Axes::new(
            [350., 1700.],
            ylim,
            r"$\text{predicted slant range}\;[\mathrm{km}]$",
            if k == 0 { r"$\text{measured} - \text{predicted range}\;[\mathrm{km}]$" } else { "" },
        );
        ax.xticks = vec![500., 1000., 1500.];
        let mut p = Panel::new(Rect::new(x0, 8., 66., 46.), ax);
        p.push(Layer::Line(Line::series(vec![[350., med], [1700., med]], 2)));
        let groups = [
            MarkerGroup {
                label: "accepted",
                points: &good,
                style: MarkerStyle { shape: MarkerShape::Circle, size_pt: 3.5, color: [0.0, 0.447, 0.698] },
            },
            MarkerGroup {
                label: "rejected",
                points: &bad,
                style: MarkerStyle { shape: MarkerShape::Triangle, size_pt: 3.0, color: [0.835, 0.369, 0.0] },
            },
        ];
        let legend = p.marker_groups(&groups)?;
        if k == 0 {
            p.legend = Some(legend);
        }
        fig.panels.push(p);
        fig.labels.push(Label::new(format!(r"${})$", ["a", "b"][k]), x0 + 1., 3.));
    }
    for ext in ["png", "pdf", "svg"] {
        fig.save(format!("{}.{ext}", a[3]))?;
    }
    Ok(())
}
