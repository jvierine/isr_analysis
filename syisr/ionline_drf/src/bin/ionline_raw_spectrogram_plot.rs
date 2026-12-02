//! ionline_raw_spectrogram_plot NOISE_RAW.h5 RECEIVER_FIR.h5 FIR_INTERVAL_S OUT_PREFIX
//!
//! End-of-IPP spectrum of a narrowband raw recording, in the layout of
//! `ionline_tail_spectrogram`: a) spectrum per time bin, dB relative to one
//! reference for the whole period (median inner-60% band PSD over all bins); b) the average with
//! the white-noise shape predicted from the supplied receiver voltage FIR
//! (taps on FIR_INTERVAL_S, aliased at the recording sample rate). Input is an
//! `ionline_noise raw` product: `tail_spectrum_adu2` is the per-bin median over
//! pulses / ln 2 of DC-removed tail periodograms. The DC bin is excluded from
//! the averages; in the image it is drawn as the mean of its neighbours.
//! Columns are the product's time bins (minutes or beam dwells); each cell
//! extends to the next bin, so recording gaps are bridged by the previous bin.
//! Frequency is baseband (receiver centred on the transmitter frequency).
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use rustplotlib::*;

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(
        a.len() == 5 || a.len() == 6,
        "NOISE_RAW.h5 RECEIVER_FIR.h5 FIR_INTERVAL_S OUT_PREFIX [NOISE_TEMPERATURE.h5]"
    );
    let h = hdf5::File::open(&a[1])?;
    let times: Vec<f64> = h.dataset("utc_unix_s")?.read_raw()?;
    let freq0: Vec<f64> = h.dataset("tail_spectrum_frequency_hz")?.read_raw()?;
    let flat: Vec<f64> = h.dataset("tail_spectrum_adu2")?.read_raw()?;
    let rate: f64 = h.attr("sample_rate_hz")?.read_scalar()?;
    let nf = freq0.len();
    let nt = times.len();
    ensure!(flat.len() == nt * nf, "spectrum shape");
    // Reorder bins to ascending frequency.
    let mut order: Vec<usize> = (0..nf).collect();
    order.sort_by(|&i, &j| freq0[i].total_cmp(&freq0[j]));
    let freq: Vec<f64> = order.iter().map(|&i| freq0[i]).collect();
    let rows: Vec<Vec<f64>> = (0..nt)
        .map(|t| order.iter().map(|&i| flat[t * nf + i]).collect())
        .collect();
    let dc: Vec<bool> = freq
        .iter()
        .map(|f| f.abs() < 0.5 * rate / nf as f64)
        .collect();
    let band: Vec<usize> = (0..nf)
        .filter(|&i| freq[i].abs() <= 0.3 * rate && !dc[i])
        .collect();
    let median = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    // Receiver FIR (voltage taps on a fine grid), aliased power response.
    let fir = hdf5::File::open(&a[2])?;
    let taps: Vec<f64> = fir.dataset("voltage_impulse_response")?.read_raw()?;
    let dt: f64 = a[3].parse()?;
    let dcg: f64 = taps.iter().sum();
    let resp2 = |f: f64| -> f64 {
        let (mut re, mut im) = (0., 0.);
        for (k, t) in taps.iter().enumerate() {
            let ph = 2. * std::f64::consts::PI * f * k as f64 * dt;
            re += t * ph.cos();
            im -= t * ph.sin();
        }
        (re * re + im * im) / (dcg * dcg)
    };
    let shape: Vec<f64> = freq
        .iter()
        .map(|&f| {
            // Aliases only within the FIR grid's own Nyquist band.
            (-40..=40)
                .map(|m| f + m as f64 * rate)
                .filter(|g| g.abs() < 0.5 / dt)
                .map(resp2)
                .sum()
        })
        .collect();
    let mean: Vec<f64> = (0..nf)
        .map(|j| rows.iter().map(|r| r[j]).sum::<f64>() / nt as f64)
        .collect();
    let level = median(&mut band.iter().map(|&i| mean[i] / shape[i]).collect());
    // One reference for the whole period (median over all time bins of the
    // inner-band PSD), so broadband power changes with time remain visible.
    let reference = median(
        &mut rows
            .iter()
            .flat_map(|r| band.iter().map(move |&i| r[i]))
            .collect(),
    );
    let rel: Vec<Vec<f64>> = rows
        .iter()
        .map(|r| r.iter().map(|v| 10. * (v / reference).log10()).collect())
        .collect();

    // Figure, same layout as the Digital RF end-of-IPP spectrogram.
    let half = rate / 2e3;
    let tday = (times[0] / 86400.).floor() * 86400.;
    let hours: Vec<f64> = times.iter().map(|t| (t - tday) / 3600.).collect();
    let step = if nt > 1 {
        (hours[nt - 1] - hours[0]) / (nt - 1) as f64
    } else {
        1. / 60.
    };
    let mut xe: Vec<f64> = hours.iter().map(|h| h - 0.5 * step).collect();
    xe.push(hours[nt - 1] + 0.5 * step);
    let df = rate / nf as f64 / 1e3;
    let fe: Vec<f64> = (0..=nf)
        .map(|i| freq[0] / 1e3 + (i as f64 - 0.5) * df)
        .collect();
    let mut cells = vec![f64::NAN; nf * nt];
    // The DC bin (receiver offset removed per pulse) is drawn as the mean of its
    // two neighbours so the image has no blank row; it stays excluded from the
    // averages and the reported feature.
    for (c, r) in rel.iter().enumerate() {
        for j in 0..nf {
            let v = if dc[j] && j > 0 && j + 1 < nf {
                0.5 * (r[j - 1] + r[j + 1])
            } else {
                r[j]
            };
            cells[j * nt + c] = v.clamp(-2., 8.);
        }
    }
    let mut f = Figure::new(IntendedUse::ArticleWide);
    f.height_mm = if a.len() == 6 { 176. } else { 128. };
    let scale = f.scale(Scale::new(
        [-2., 8.],
        Normalization::Linear,
        ColorMap::storm(),
    )?);
    // Hour ticks (3 or 6 h) up to three days; beyond, day ticks (1, 5 or 7 days).
    let span = xe[nt] - xe[0];
    let every = if span <= 36. {
        3
    } else if span <= 72. {
        6
    } else if span <= 24. * 10. {
        24
    } else if span <= 24. * 40. {
        24 * 5
    } else {
        24 * 7
    };
    let first = (xe[0] / every as f64).ceil() as i64 * every;
    let ticks: Vec<f64> = (0..)
        .map(|i| (first + every * i) as f64)
        .take_while(|h| *h <= xe[nt])
        .collect();
    let labels: Vec<String> = ticks
        .iter()
        .map(|h| {
            let t = chrono::DateTime::from_timestamp((tday + h * 3600.) as i64, 0).unwrap();
            if t.format("%H").to_string() == "00" {
                format!(r"$\text{{{}}}$", t.format("%d %b"))
            } else {
                format!(r"$\text{{{}}}$", t.format("%H:%M"))
            }
        })
        .collect();
    let flabel = r"$f-f_\mathrm{tx}\;[\mathrm{kHz}]$";
    let mut ax = Axes::new([xe[0], xe[nt]], [-half, half], r"$\text{UTC}$", flabel);
    ax.xticks = ticks.clone();
    ax.xminor_ticks = vec![];
    ax.xticklabels = Some(labels.clone());
    let mut pa = Panel::new(Rect::new(20., 8., 130., 50.), ax);
    pa.push(Layer::Pcolormesh(Field::new(
        xe.clone(),
        fe.clone(),
        cells,
        scale,
    )?));
    f.panels.push(pa);
    let mut bar = Colorbar::new(
        Rect::new(154., 8., 2.5, 50.),
        scale,
        r"$\text{PSD relative to period median}\;[\mathrm{dB}]$",
        vec![-2., 0., 2., 4., 6., 8.],
    );
    bar.horizontal = false;
    f.colorbars.push(bar);
    let db = |v: &[f64]| -> Vec<[f64; 2]> {
        freq.iter()
            .zip(v)
            .zip(&dc)
            .filter(|(_, d)| !**d)
            .map(|((x, y), _)| [x / 1e3, 10. * (y / level).log10()])
            .collect()
    };
    let mut pb = Panel::new(
        Rect::new(20., 74., 130., 36.),
        Axes::new(
            [-half, half],
            [-4., 14.],
            flabel,
            r"$\mathrm{relative\ PSD}\;[\mathrm{dB}]$",
        ),
    );
    pb.plot(db(&mean), "measured, robust average");
    let pred: Vec<f64> = shape.iter().map(|v| v * level).collect();
    pb.plot(db(&pred), "predicted receiver FIR noise shape");
    f.panels.push(pb);
    f.labels.push(Label::new(r"$a)$", 6., 4.));
    f.labels.push(Label::new(r"$b)$", 6., 70.));
    // Optional c): system temperature P/g and the night fit T_rx + T_sky
    // (GSM2016) from `ionline_noise fit`, on the time axis of panel a.
    if let Some(path) = a.get(5) {
        let nt5 = hdf5::File::open(path)?;
        let tt: Vec<f64> = nt5.dataset("utc_unix_s")?.read_raw()?;
        let tsys: Vec<f64> = nt5.dataset("system_temperature_k")?.read_raw()?;
        let tsky: Vec<f64> = nt5.dataset("sky_temperature_k")?.read_raw()?;
        let trx: f64 = nt5.group("night")?.attr("receiver_temperature_k")?.read_scalar()?;
        let hx: Vec<f64> = tt.iter().map(|t| (t - tday) / 3600.).collect();
        let segs = |y: &dyn Fn(usize) -> f64| -> Vec<Vec<[f64; 2]>> {
            let mut out: Vec<Vec<[f64; 2]>> = vec![vec![]];
            for i in 0..tt.len() {
                if i > 0 && tt[i] - tt[i - 1] > 1800. {
                    out.push(vec![]);
                }
                out.last_mut().unwrap().push([hx[i], y(i)]);
            }
            out
        };
        // Capped so short solar-noon spikes do not compress the fit (they run off the top).
        let ymax = tsys.iter().cloned().fold(0., f64::max).min(1000.) * 1.15;
        let mut ax = Axes::new([xe[0], xe[nt]], [0., ymax.max(400.)], r"$\text{UTC}$", r"$T\;[\mathrm{K}]$");
        ax.xticks = ticks.clone();
        ax.xminor_ticks = vec![];
        ax.xticklabels = Some(labels.clone());
        let mut pc = Panel::new(Rect::new(20., 126., 130., 36.), ax);
        let curves: [(Box<dyn Fn(usize) -> f64>, String); 3] = [
            (Box::new(|i| tsys[i]), r"$T_\mathrm{sys}=P/g$".to_string()),
            (Box::new(|i| trx + tsky[i]), format!(r"$T_\mathrm{{rx}}+T_\mathrm{{sky}}$, $T_\mathrm{{rx}}={trx:.0}$\,K")),
            (Box::new(|i| tsky[i]), r"$T_\mathrm{sky}$ (GSM2016)".to_string()),
        ];
        for (k, (y, label)) in curves.iter().enumerate() {
            for (j, seg) in segs(y.as_ref()).into_iter().enumerate() {
                if seg.is_empty() {
                    continue;
                }
                let line = Line::series(seg, k);
                if j == 0 {
                    let key = line.legend(label.as_str());
                    match &mut pc.legend {
                        Some(l) => l.entries.push(key),
                        None => pc.legend = Some(Legend::new(vec![key])),
                    }
                }
                pc.push(Layer::Line(line));
            }
        }
        f.panels.push(pc);
        f.labels.push(Label::new(r"$c)$", 6., 122.));
    }
    for ext in ["png", "svg"] {
        f.save(format!("{}.{ext}", a[4]))?;
    }
    let out = hdf5::File::create(format!("{}.h5", a[4]))?;
    out.new_dataset_builder()
        .with_data(&freq)
        .create("frequency_hz")?;
    out.new_dataset_builder()
        .with_data(&mean)
        .create("mean_psd_adu2")?;
    out.new_dataset_builder()
        .with_data(&pred)
        .create("predicted_white_noise_psd_adu2")?;
    out.new_attr::<hdf5::types::VarLenUnicode>().shape(()).create("description")?.write_scalar(
        &"Average of per-minute end-of-IPP robust spectra (per-bin median over pulses / ln 2, DC removed per pulse) and the receiver-FIR white-noise shape aliased at the sample rate, scaled to the measured level within the inner 60% of the band."
            .parse::<hdf5::types::VarLenUnicode>()?,
    )?;
    let pk = (0..nf)
        .filter(|&i| !dc[i])
        .max_by(|&i, &j| (mean[i] / shape[i]).total_cmp(&(mean[j] / shape[j])))
        .unwrap();
    println!(
        "{nt} minutes; strongest feature {:.3} kHz at {:.1} dB",
        freq[pk] / 1e3,
        10. * (mean[pk] / shape[pk] / level).log10()
    );
    Ok(())
}
