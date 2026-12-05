//! One-year summary of SYISR LP480 zenith full-profile fits.
//!
//! Usage: lp480_year_summary PROFILES.h5 BEAMS.h5 MSIS.h5 OUTPUT_DIR
//! PROFILES.h5 is written by syisr/operations/lp480_year_zenith.py: 30-minute
//! zenith profiles on a 5 km altitude grid with per-field support flags.
//! Each panel maps one profile-derived quantity against day of year and solar
//! local time (UTC + longitude/15 h). Every map pixel samples the 30-minute
//! window that contains its UTC instant; no temporal interpolation is applied.
//! Values without support are drawn at half opacity and stay in the HDF5 output.
//!
//! Derived quantities per window:
//!   NmF2, hmF2: maximum of Ne within 150-600 km, rejected at the search edge.
//!     Supported when Ne at the peak has short-lag detection >= 5 sigma.
//!   Ti, Te: altitude means over 250-350 km; supported when >= 80% of gates
//!     carry stored temperature data support.
//!   H20: lowest altitude above the 500 km composition cutoff where the H+
//!     fraction reaches 0.2; supported when both bracketing gates are detected.
//!
//! BEAMS.h5 (syisr/operations/lp480_year_beams.py) holds every fitted beam's
//! LOS velocity (positive toward the radar) on a 10 km grid. At each altitude
//! 250-400 km the robust regional inversion of syisr_ac::drift solves for the
//! magnetic perpendicular-east, perpendicular-meridional (upward) and along-B
//! ion velocity, with IGRF14 at the observation epoch and each beam's own
//! scattering position. Usable samples: accepted window, residual RMS <= 3
//! sigma, Ne > 1e10 m^-3, short-lag detection >= 5 sigma, |v| < 1900 m/s;
//! at least five beams. The window value is the median over altitudes whose
//! inversion passes the drift consistency test; four such altitudes are
//! required for full opacity.
//!   E x B east: magnetic perpendicular-east component.
//!   E x B up: perpendicular-meridional component, positive upward.
//!   Meridional wind (Zhang et al. 2024, doi:10.1029/2024JA032514, Eq. 10):
//!     U = (v_par - w_D)/cos(I), positive magnetic northward, with v_par the
//!     along-B ion velocity (b points north and down here) and w_D the
//!     ambipolar diffusion velocity along b,
//!       w_D = D_a sin(I) [dlnNe/dh + dln(Ti+Te)/dh + m_i g/(k(Ti+Te))],
//!       D_a = k(Ti+Te)/(m_i nu_in),
//!     from the zenith Ne, Ti, Te profiles (+-10 km differences), O+ ions
//!     (m_i = 16 u; H+ is prescribed zero below 500 km) and nu_in for O+ with
//!     O (resonant), N2 and O2 (Schunk and Nagy 2009, Table 4.5) using
//!     NRLMSISE-00 neutrals (MSIS.h5, operations/lp480_year_msis.py). Vertical
//!     neutral wind is neglected and the profiles are assumed horizontally
//!     uniform over the scattering volume.
use anyhow::{Result, ensure};
use chrono::{DateTime, Datelike, Utc};
use rustplotlib::*;
use std::path::Path;

// SYISR (Sanya) geographic longitude, degrees east.
const LONGITUDE_DEG: f64 = 109.6;
const WINDOW_S: i64 = 1800;

struct Field {
    values: Vec<f64>,
    supported: Vec<bool>,
}

fn read_field(f: &hdf5::File, name: &str, nt: usize, nz: usize) -> Result<Field> {
    let values: Vec<f32> = f.dataset(name)?.read_raw()?;
    let supported: Vec<u8> = f.dataset(&format!("{name}_supported"))?.read_raw()?;
    ensure!(values.len() == nt * nz && supported.len() == nt * nz, "{name} shape");
    Ok(Field {
        values: values.into_iter().map(f64::from).collect(),
        supported: supported.into_iter().map(|s| s != 0).collect(),
    })
}

fn layer_mean(field: &Field, z: &[f64], t: usize, nz: usize, lo: f64, hi: f64) -> (f64, bool) {
    let (mut sum, mut n, mut good) = (0., 0usize, 0usize);
    for (k, &h) in z.iter().enumerate() {
        if h < lo || h > hi {
            continue;
        }
        let v = field.values[t * nz + k];
        if !v.is_finite() {
            return (f64::NAN, false);
        }
        sum += v;
        n += 1;
        good += field.supported[t * nz + k] as usize;
    }
    if n == 0 {
        return (f64::NAN, false);
    }
    (sum / n as f64, good as f64 >= 0.8 * n as f64)
}

/// Day-of-year x solar-local-time raster, sampled from the per-window series.
fn local_time_image(
    series: &[f64],
    supported: &[bool],
    days: usize,
    scale: &Scale,
) -> image::RgbaImage {
    let (px_per_day, rows) = (4u32, 288u32);
    let width = days as u32 * px_per_day;
    let shift_s = LONGITUDE_DEG / 15. * 3600.;
    let mut im = image::RgbaImage::new(width, rows);
    for y in 0..rows {
        let slt_h = 24. * (1. - (y as f64 + 0.5) / rows as f64);
        for x in 0..width {
            let day = (x as f64 + 0.5) / px_per_day as f64;
            let utc = day.floor() * 86400. + slt_h * 3600. - shift_s;
            let i = (utc / WINDOW_S as f64).floor();
            if i < 0. || i as usize >= series.len() {
                continue;
            }
            let i = i as usize;
            if let Some(mut rgba) = scale.map(series[i]) {
                if !supported[i] {
                    rgba[3] = 128;
                }
                im.put_pixel(x, y, image::Rgba(rgba));
            }
        }
    }
    im
}

/// Regional magnetic ion-velocity inversion per window; see the module notes.
struct Profiles<'a> {
    z: &'a [f64],
    ne: &'a Field,
    ti: &'a Field,
    te: &'a Field,
}

struct Drifts {
    east: Vec<f64>,
    up: Vec<f64>,
    wind: Vec<f64>,
    ok: Vec<bool>,
    diffusion: Vec<f64>,
}

const KB: f64 = 1.380649e-23;
const AMU: f64 = 1.66053907e-27;

/// O+ ion-neutral momentum-transfer collision frequency (s^-1); densities in m^-3.
fn nu_oplus(n_o: f64, n_n2: f64, n_o2: f64, ti: f64, tn: f64) -> f64 {
    let tr = 0.5 * (ti + tn);
    let resonant = 3.67e-11 * n_o * 1e-6 * tr.sqrt() * (1. - 0.064 * tr.log10()).powi(2);
    resonant + 6.82e-10 * n_n2 * 1e-6 + 6.64e-10 * n_o2 * 1e-6
}

/// Along-b ambipolar diffusion velocity (m/s, b north and down) of O+ at altitude index k.
fn diffusion_velocity(p: &Profiles, t: usize, k: usize, nu: f64, sin_i: f64) -> f64 {
    let nz = p.z.len();
    let (lo, hi) = (k.saturating_sub(2), (k + 2).min(nz - 1));
    let at = |f: &Field, i: usize| f.values[t * nz + i];
    let dh = (p.z[hi] - p.z[lo]) * 1e3;
    let tp = at(p.ti, k) + at(p.te, k);
    let (ne0, ne1) = (at(p.ne, lo), at(p.ne, hi));
    let (tp0, tp1) = (at(p.ti, lo) + at(p.te, lo), at(p.ti, hi) + at(p.te, hi));
    if !(ne0 > 0. && ne1 > 0. && tp0 > 0. && tp1 > 0. && tp > 0. && nu > 0. && dh > 0.) {
        return f64::NAN;
    }
    let mi = 16. * AMU;
    let g = 9.80665 * (6371.0 / (6371.0 + p.z[k])).powi(2);
    let da = KB * tp / (mi * nu);
    da * sin_i * ((ne1 / ne0).ln() / dh + (tp1 / tp0).ln() / dh + mi * g / (KB * tp))
}

fn vector_drifts(path: &Path, msis: &Path, start: &[i64], year: i32, prof: &Profiles) -> Result<Drifts> {
    let f = hdf5::File::open(path)?;
    let bstart: Vec<i64> = f.dataset("window_start_utc_s")?.read_raw()?;
    ensure!(bstart == start, "beam and profile window grids differ");
    let z: Vec<f64> = f.dataset("altitude_km")?.read_raw()?;
    let az: Vec<f64> = f.dataset("beam_azimuth_deg")?.read_raw()?;
    let el: Vec<f64> = f.dataset("beam_elevation_deg")?.read_raw()?;
    let rd = |n: &str| -> Result<Vec<f64>> { Ok(f.dataset(n)?.read_raw::<f32>()?.into_iter().map(f64::from).collect()) };
    let (v, ne, det) = (rd("los_velocity_m_s")?, rd("ne_m3")?, rd("short_lag_detection_sigma")?);
    let rms: Vec<f64> = f.dataset("residual_rms_sigma")?.read_raw::<f32>()?.into_iter().map(f64::from).collect();
    let status: Vec<u8> = f.dataset("status_code")?.read_raw()?;
    let (nt, nb, nz) = (start.len(), az.len(), z.len());
    ensure!(v.len() == nt * nb * nz && status.len() == nt * nb, "beam array shape");
    let epoch = year as f64 + 0.5;
    let levels: Vec<usize> = (0..nz).filter(|&k| (250. ..=400.).contains(&z[k])).collect();
    // Geometry per beam and level: magnetic projection row and cos(dip).
    let mut geom = vec![([0.; 3], 0.); nb * nz];
    for b in 0..nb {
        for &k in &levels {
            let g = syisr_ac::drift::geometry_at_epoch(epoch, z[k], az[b], el[b])?;
            let [n, e, d] = g.field_ned_nt;
            geom[b * nz + k] = (g.magnetic_row, (n * n + e * e).sqrt() / (n * n + e * e + d * d).sqrt());
        }
    }
    let m = hdf5::File::open(msis)?;
    let mstart: Vec<i64> = m.dataset("window_start_utc_s")?.read_raw()?;
    let mz: Vec<f64> = m.dataset("altitude_km")?.read_raw()?;
    ensure!(mstart == start, "MSIS and profile window grids differ");
    let mread = |n: &str| -> Result<Vec<f64>> { Ok(m.dataset(n)?.read_raw()?) };
    let (n_o, n_n2, n_o2, tn) = (mread("n_o_m3")?, mread("n_n2_m3")?, mread("n_o2_m3")?, mread("t_neutral_k")?);
    let nmz = mz.len();
    // Index maps: beam level -> MSIS level, zenith-profile level; dip at the zenith point.
    let mut map = vec![(0usize, 0usize, 0.); nz];
    for &k in &levels {
        let mi = mz.iter().position(|h| (h - z[k]).abs() < 1e-6).ok_or_else(|| anyhow::anyhow!("MSIS lacks {} km", z[k]))?;
        let pi = prof.z.iter().position(|h| (h - z[k]).abs() < 1e-6).ok_or_else(|| anyhow::anyhow!("profiles lack {} km", z[k]))?;
        let [n, e, d] = syisr_ac::drift::geometry_at_epoch(epoch, z[k], 0., 90.)?.field_ned_nt;
        map[k] = (mi, pi, d / (n * n + e * e + d * d).sqrt());
    }
    let (mut east, mut exb, mut wind, mut diffusion) = (vec![f64::NAN; nt], vec![f64::NAN; nt], vec![f64::NAN; nt], vec![f64::NAN; nt]);
    let mut ok = vec![false; nt];
    let median = |mut x: Vec<f64>| {
        x.sort_by(f64::total_cmp);
        let n = x.len();
        if n % 2 == 1 { x[n / 2] } else { 0.5 * (x[n / 2 - 1] + x[n / 2]) }
    };
    for t in 0..nt {
        let (mut ea, mut up, mut par, mut dif, mut good) = (vec![], vec![], vec![], vec![], 0usize);
        for &k in &levels {
            let (mut rows, mut y, mut cosdip) = (vec![], vec![], vec![]);
            for b in 0..nb {
                let i = (t * nb + b) * nz + k;
                let usable = matches!(status[t * nb + b], 1 | 2)
                    && rms[t * nb + b] <= 3.
                    && v[i].is_finite()
                    && v[i].abs() < 1900.
                    && ne[i] > 1e10
                    && det[i] >= 5.;
                if usable {
                    rows.push(geom[b * nz + k].0);
                    y.push(v[i]);
                    cosdip.push(geom[b * nz + k].1);
                }
            }
            if y.len() < 5 {
                continue;
            }
            let Ok(fit) = syisr_ac::drift::invert(&rows, &y) else { continue };
            if !fit.consistency_ok {
                continue;
            }
            good += 1;
            ea.push(fit.velocity_m_s[0]);
            up.push(fit.velocity_m_s[1]);
            // Along-B is positive along b (north and down here); a northward
            // horizontal wind U drives U cos(I) along b, plus diffusion w_D.
            let (mi, pi, sin_i) = map[k];
            let j = t * nmz + mi;
            let nu = nu_oplus(n_o[j], n_n2[j], n_o2[j], prof.ti.values[t * prof.z.len() + pi], tn[j]);
            let w = diffusion_velocity(prof, t, pi, nu, sin_i);
            if w.is_finite() {
                par.push((fit.velocity_m_s[2] - w) / median(cosdip));
                dif.push(w);
            }
        }
        if good > 0 {
            east[t] = median(ea);
            exb[t] = median(up);
            ok[t] = good >= 4;
        }
        if !par.is_empty() {
            wind[t] = median(par);
            diffusion[t] = median(dif);
        }
    }
    Ok(Drifts { east, up: exb, wind, ok, diffusion })
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    ensure!(a.len() == 5, "PROFILES.h5 BEAMS.h5 MSIS.h5 OUTPUT_DIR");
    let out = Path::new(&a[4]);
    std::fs::create_dir_all(out)?;
    let f = hdf5::File::open(&a[1])?;
    let start: Vec<i64> = f.dataset("window_start_utc_s")?.read_raw()?;
    let z: Vec<f64> = f.dataset("altitude_km")?.read_raw()?;
    let status: Vec<u8> = f.dataset("status_code")?.read_raw()?;
    let (nt, nz) = (start.len(), z.len());
    let t0 = start[0];
    ensure!(t0 % 86400 == 0 && start.windows(2).all(|w| w[1] - w[0] == WINDOW_S), "window grid");
    let year = DateTime::<Utc>::from_timestamp(t0, 0).unwrap().year();
    let days = nt / 48;
    let ne = read_field(&f, "ne_m3", nt, nz)?;
    let ti = read_field(&f, "ti_k", nt, nz)?;
    let te = read_field(&f, "te_k", nt, nz)?;
    let hf = read_field(&f, "h_fraction", nt, nz)?;

    let nan = || vec![f64::NAN; nt];
    let no = || vec![false; nt];
    let (mut nmf2, mut hmf2, mut peak_ok) = (nan(), nan(), no());
    let (mut ti_m, mut ti_ok, mut te_m, mut te_ok) = (nan(), no(), nan(), no());
    let (mut h20, mut h20_ok) = (nan(), no());
    for t in 0..nt {
        if status[t] == 0 {
            continue;
        }
        // F2 peak in 150-600 km; a maximum on the search edge is not a peak.
        let range: Vec<usize> = (0..nz).filter(|&k| (150. ..=600.).contains(&z[k])).collect();
        let best = range
            .iter()
            .copied()
            .filter(|&k| ne.values[t * nz + k].is_finite())
            .max_by(|&p, &q| ne.values[t * nz + p].total_cmp(&ne.values[t * nz + q]));
        if let Some(k) = best {
            if k != range[0] && k != *range.last().unwrap() {
                nmf2[t] = ne.values[t * nz + k];
                hmf2[t] = z[k];
                peak_ok[t] = ne.supported[t * nz + k];
            }
        }
        (ti_m[t], ti_ok[t]) = layer_mean(&ti, &z, t, nz, 250., 350.);
        (te_m[t], te_ok[t]) = layer_mean(&te, &z, t, nz, 250., 350.);
        for k in 1..nz {
            let (f0, f1) = (hf.values[t * nz + k - 1], hf.values[t * nz + k]);
            if z[k - 1] >= 500. && f0.is_finite() && f1.is_finite() && f0 < 0.2 && f1 >= 0.2 {
                h20[t] = z[k - 1] + (0.2 - f0) / (f1 - f0) * (z[k] - z[k - 1]);
                h20_ok[t] = hf.supported[t * nz + k - 1] && hf.supported[t * nz + k];
                break;
            }
        }
    }

    let prof = Profiles { z: &z, ne: &ne, ti: &ti, te: &te };
    let d = vector_drifts(Path::new(&a[2]), Path::new(&a[3]), &start, year, &prof)?;
    let (east, up, wind, drift_ok) = (d.east, d.up, d.wind, d.ok);

    let mut fig = Figure::new(IntendedUse::ArticleWide);
    fig.width_mm = 190.;
    fig.height_mm = 312.;
    fig.raster_dpi = 220.;
    fig.latex.cache = out.join("latex-cache");
    fig.labels.push(Label::new(
        format!("SYISR 480 $\\mu$s long pulse, zenith full-profile fits, {year}"),
        95.,
        5.,
    ));

    let xlim = [0., days as f64];
    let month_start: Vec<f64> = (1..=12)
        .map(|m| {
            let d = chrono::NaiveDate::from_ymd_opt(year, m, 1).unwrap();
            (d.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp() - t0) as f64 / 86400.
        })
        .collect();
    let month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    // Month labels at mid-month; month boundaries as minor ticks.
    let mid: Vec<f64> = month_start
        .iter()
        .zip(month_start.iter().skip(1).chain(std::iter::once(&(days as f64))))
        .map(|(a, b)| 0.5 * (a + b))
        .collect();

    type Panel_ = (&'static str, Vec<f64>, Vec<bool>, Scale, &'static str, Vec<f64>);
    let panels: Vec<Panel_> = vec![
        ("(a)", nmf2.iter().map(|v| v.log10()).collect(), peak_ok.clone(), Scale::new([11., 12.8], Normalization::Linear, ColorMap::storm())?,
         r"$\log_{10} N_mF_2$ (m$^{-3}$)", vec![11., 11.5, 12., 12.5]),
        ("(b)", hmf2, peak_ok, Scale::new([200., 500.], Normalization::Linear, ColorMap::storm())?,
         r"$h_mF_2$ (km)", vec![200., 300., 400., 500.]),
        ("(c)", ti_m, ti_ok, Scale::new([600., 1600.], Normalization::Linear, ColorMap::storm())?,
         r"$T_i$, 250--350 km (K)", vec![600., 1000., 1400.]),
        ("(d)", te_m, te_ok, Scale::new([600., 3600.], Normalization::Linear, ColorMap::storm())?,
         r"$T_e$, 250--350 km (K)", vec![1000., 2000., 3000.]),
        ("(e)", h20, h20_ok, Scale::new([500., 1600.], Normalization::Linear, ColorMap::storm())?,
         r"H$^+$ 20\% height (km)", vec![600., 1000., 1400.]),
        ("(f)", east, drift_ok.clone(), Scale::new([-150., 150.], Normalization::Linear, ColorMap::diverging())?,
         r"$\mathbf{E}\times\mathbf{B}$ east (m/s)", vec![-150., 0., 150.]),
        ("(g)", up, drift_ok.clone(), Scale::new([-50., 50.], Normalization::Linear, ColorMap::diverging())?,
         r"$\mathbf{E}\times\mathbf{B}$ up (m/s)", vec![-50., 0., 50.]),
        ("(h)", wind, drift_ok, Scale::new([-150., 150.], Normalization::Linear, ColorMap::diverging())?,
         r"Wind north (m/s)", vec![-150., 0., 150.]),
    ];
    let (left, width, top, height, gap) = (18., 148., 13., 28., 5.);
    let n = panels.len();
    for (i, (tag, series, ok, scale, label, ticks)) in panels.iter().enumerate() {
        let last = i + 1 == n;
        let s = fig.scale(scale.clone());
        let mut ax = Axes::new(xlim, [0., 24.], if last { "Local solar date, 2024" } else { "" }, "Local time (h)");
        ax.xticks = mid.clone();
        ax.xticklabels = Some(month_names.iter().map(|m| m.to_string()).collect());
        ax.xminor_ticks = month_start.clone();
        ax.yticks = vec![0., 6., 12., 18., 24.];
        ax.show_x_axis = last;
        let y = top + i as f64 * (height + gap);
        let mut p = Panel::new(Rect::new(left, y, width, height), ax);
        p.push(Layer::Image(local_time_image(series, ok, days, &fig.scales[s])));
        fig.panels.push(p);
        fig.colorbars.push(Colorbar::new(Rect::new(left + width + 4., y, 3., height), s, *label, ticks.clone()));
        fig.labels.push(Label::new(*tag, left - 13., y - 1.5));
    }
    let windows = status.iter().filter(|s| **s != 0).count();
    let converged = status.iter().filter(|s| **s == 1).count();
    fig.labels.push(Label::new(
        format!(
            "{windows} zenith windows, {converged} converged; blank: no observation; half opacity: weak preliminary support, not error bars. (f--h): nine-beam vector inversion, 250--400 km median; (h) magnetic-meridional neutral wind $(v_\\parallel - w_D)/\\cos I$ with ambipolar diffusion from the fitted profiles and NRLMSISE-00"
        ),
        95.,
        top + n as f64 * (height + gap) + 18.,
    ));

    let name = format!("lp480-{year}-zenith-summary");
    fig.save(out.join(format!("{name}.png")))?;
    fig.save(out.join(format!("{name}.pdf")))?;

    let h = hdf5::File::create(out.join(format!("{name}.h5")))?;
    h.new_attr::<hdf5::types::VarLenUnicode>()
        .create("generator")?
        .write_scalar(&"syisr plots/src/bin/lp480_year_summary.rs".parse::<hdf5::types::VarLenUnicode>().unwrap())?;
    h.new_attr::<f64>().create("solar_local_time_longitude_deg")?.write_scalar(&LONGITUDE_DEG)?;
    h.new_dataset_builder().with_data(&start).create("window_start_utc_s")?;
    h.new_dataset_builder().with_data(&d.diffusion).create("diffusion_along_b_m_s")?;
    for (key, (series, ok)) in [
        ("log10_nmf2_m3", (&panels[0].1, &panels[0].2)),
        ("hmf2_km", (&panels[1].1, &panels[1].2)),
        ("ti_250_350_k", (&panels[2].1, &panels[2].2)),
        ("te_250_350_k", (&panels[3].1, &panels[3].2)),
        ("h20_altitude_km", (&panels[4].1, &panels[4].2)),
        ("exb_east_m_s", (&panels[5].1, &panels[5].2)),
        ("exb_up_m_s", (&panels[6].1, &panels[6].2)),
        ("meridional_wind_north_m_s", (&panels[7].1, &panels[7].2)),
    ] {
        h.new_dataset_builder().with_data(series.as_slice()).create(key)?;
        h.new_dataset_builder()
            .with_data(&ok.iter().map(|b| *b as u8).collect::<Vec<_>>())
            .create(format!("{key}_supported").as_str())?;
    }
    Ok(())
}
