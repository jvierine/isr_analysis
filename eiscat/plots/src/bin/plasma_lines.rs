use anyhow::{ensure, Result};
use rustplotlib::*;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.len() == 2, "Usage: plasma_lines INPUT_HDF5 OUTPUT_PNG");
    let file = hdf5::File::open(&args[0])?;
    let times = file.dataset("utc_seconds_of_day")?.read_raw::<f64>()?;
    let date = file.dataset("utc_ymd")?.read_raw::<f64>()?;
    let band = file.group("band_0")?;
    let freq = band
        .dataset("nominal_signed_frequency_hz")?
        .read_raw::<f64>()?;
    let ranges = band.dataset("slant_range_km")?.read_raw::<f64>()?;
    let power = band.dataset("power_native")?;
    let shape = power.shape();
    ensure!(
        shape.len() == 3 && shape[0] == times.len() && shape[2] == freq.len(),
        "Invalid power dimensions"
    );
    let gates = shape[1];
    ensure!(
        ranges.len() == gates,
        "Range coordinate does not match the spectra"
    );
    let bins = shape[2];
    ensure!(
        gates > 0 && bins > 1 && freq.windows(2).all(|w| w[0] < w[1]),
        "Expected ascending BEATA frequency axis"
    );
    let power = power.read_raw::<f64>()?;
    let minute_edges: Vec<_> = (0..=1440).map(|m| m as f64 / 60.).collect();
    let df = freq[1] - freq[0];
    let frequency_edges: Vec<_> = (0..=bins)
        .map(|i| (freq[0] + (i as f64 - 0.5) * df) * 1e-6)
        .collect();
    let mut figure = Figure::new(IntendedUse::Custom {
        width_mm: 255.,
        font_pt: 10.,
    });
    figure.height_mm = 21. + gates.div_ceil(2) as f64 * 39.;
    figure.labels.push(Label::new(
        format!("{:04}-{:02}-{:02} UTC", date[0], date[1], date[2]),
        127.5,
        4.,
    ));
    let scale = figure.scale(Scale::new(
        [-6., 12.],
        Normalization::Linear,
        ColorMap::storm(),
    )?);
    for (gate, range) in ranges.into_iter().enumerate() {
        let mut values = vec![0.; bins * 1440];
        let mut count = vec![0_u32; values.len()];
        for (&time, record) in times.iter().zip(power.chunks_exact(gates * bins)) {
            let minute = (time / 60.) as usize;
            if minute >= 1440 {
                continue;
            }
            for (bin, &sample) in record[gate * bins..(gate + 1) * bins].iter().enumerate() {
                if sample.is_finite() {
                    let i = bin * 1440 + minute;
                    values[i] += sample;
                    count[i] += 1;
                }
            }
        }
        let mut reference = Vec::new();
        for (v, n) in values.iter_mut().zip(count) {
            *v = if n > 0 { *v / f64::from(n) } else { f64::NAN };
            if v.is_finite() && *v > 0. {
                reference.push(*v);
            }
        }
        reference.sort_unstable_by(f64::total_cmp);
        let median = reference
            .get(reference.len() / 2)
            .copied()
            .unwrap_or(f64::NAN);
        values
            .iter_mut()
            .for_each(|v| *v = 10. * (*v / median).log10());
        let row = gate / 2;
        let x = 22. + (gate % 2) as f64 * 109.;
        let y = 13. + row as f64 * 39.;
        let bottom = row + 1 == gates.div_ceil(2);
        let mut axes = Axes::new(
            [0., 24.],
            [frequency_edges[0], frequency_edges[bins]],
            if bottom { "UTC hour" } else { "" },
            if gate % 2 == 0 { "Offset (MHz)" } else { "" },
        );
        axes.xticks = if bottom {
            vec![0., 6., 12., 18., 24.]
        } else {
            vec![]
        };
        axes.yticks = vec![-5., -4., -3.];
        let mut panel = Panel::new(Rect::new(x, y, 96., 31.), axes);
        panel.pcolormesh(minute_edges.clone(), frequency_edges.clone(), values, scale)?;
        figure.panels.push(panel);
        figure.labels.push(Label::new(
            format!("{range:.0} km slant range"),
            x + 48.,
            y - 3.,
        ));
    }
    figure.colorbars.push(Colorbar::new(
        Rect::new(235., 13., 3., 54.),
        scale,
        "Power relative to gate median (dB)",
        vec![-6., 0., 6., 12.],
    ));
    figure.save(&args[1])
}
