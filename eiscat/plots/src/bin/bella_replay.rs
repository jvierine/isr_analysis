use anyhow::{ensure, Context, Result};
use rustplotlib::*;
use std::{fs, path::Path, time::UNIX_EPOCH};

const LABELS: [&str; 4] = [
    r"$\log_{10} N_e$ (m$^{-3}$)",
    r"$T_e$ (K)",
    r"$T_i$ (K)",
    r"$v_i$ (m s$^{-1}$)",
];
const LIMITS: [[f64; 2]; 4] = [[9., 12.], [0., 5000.], [0., 3500.], [-1000., 1000.]];
const CADENCES: [usize; 3] = [1800, 540, 60];
const HEIGHTS: [f64; 29] = [
    80., 90., 112.5, 137.5, 162.5, 187.5, 212.5, 237.5, 262.5, 287.5, 312.5, 337.5, 362.5, 387.5,
    412.5, 437.5, 462.5, 487.5, 512.5, 537.5, 562.5, 587.5, 612.5, 637.5, 662.5, 687.5, 712.5,
    737.5, 763.5,
];

struct ResultWindow {
    finished: f64,
    minute: usize,
    width: usize,
    values: Vec<[f64; 4]>,
    system_temperature: f64,
    transmit_power_kw: f64,
}

fn windows(root: &Path, cadence: usize, heights: &[f64]) -> Result<Vec<ResultWindow>> {
    let mut windows = Vec::new();
    for entry in fs::read_dir(root.join(cadence.to_string()))? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("h5") {
            continue;
        }
        let h = hdf5::File::open(&path)?;
        let read = |key| h.dataset(key)?.read_raw::<f64>();
        let tag: usize = path
            .file_stem()
            .context("Missing UTC tag")?
            .to_string_lossy()
            .parse()?;
        let minute = tag / 10000 * 60 + tag / 100 % 100;
        let altitude = read("altitude_km")?;
        let mut values = vec![[f64::NAN; 4]; heights.len() - 1];
        for (&height, estimate) in altitude.iter().zip(eiscat_plots::screened_values(&h)?) {
            if let Some(row) = heights
                .windows(2)
                .position(|p| (p[0]..p[1]).contains(&height))
            {
                values[row] = estimate;
            }
        }
        let transmit_power_kw = if h
            .attr_names()?
            .iter()
            .any(|name| name == "median_transmit_power_w")
        {
            h.attr("median_transmit_power_w")?.read_scalar::<f64>()? / 1000.
        } else {
            f64::NAN
        };
        windows.push(ResultWindow {
            transmit_power_kw,
            finished: entry
                .metadata()?
                .modified()?
                .duration_since(UNIX_EPOCH)?
                .as_secs_f64(),
            minute,
            width: cadence / 60,
            values,
            system_temperature: if h
                .attr_names()?
                .iter()
                .any(|name| name == "system_temperature_k")
            {
                h.attr("system_temperature_k")?.read_scalar()?
            } else {
                f64::NAN
            },
        });
    }
    windows.sort_by(|a, b| a.finished.total_cmp(&b.finished));
    Ok(windows)
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 2,
        "Usage: bella_replay RUN_DIRECTORY FRAME_DIRECTORY"
    );
    let root = Path::new(&args[0]);
    let output = Path::new(&args[1]);
    fs::create_dir_all(output)?;
    let render_setting = |key, default| -> Result<usize> {
        Ok(match std::env::var(key) {
            Ok(value) => value.parse()?,
            Err(_) => default,
        })
    };
    let workers = render_setting("BELLA_REPLAY_SHARDS", 1)?;
    let worker = render_setting("BELLA_REPLAY_SHARD", 0)?;
    let demo = std::env::var("BELLA_REPLAY_DEMO").as_deref() == Ok("1");
    let terminal = std::env::var("BELLA_REPLAY_TERMINAL").as_deref() == Ok("1");
    let header_x = render_setting("BELLA_REPLAY_HEADER_X_MM", 160)? as f64;
    ensure!(
        worker < workers,
        "Replay shard must be less than shard count"
    );
    let dpi = match render_setting("BELLA_REPLAY_HEIGHT", 1080)? {
        1080 => 152.4,
        2160 => 304.8,
        _ => anyhow::bail!("Replay height must be 1080 or 2160"),
    };
    let epoch = |name| -> Result<f64> { Ok(fs::read_to_string(root.join(name))?.trim().parse()?) };
    let start = epoch("start_epoch")?;
    let finish = epoch("finish_epoch")?;
    let mut core_load = Vec::new();
    let core_log = root.join("core-load.log");
    if demo && std::env::var("BELLA_REPLAY_CORE_GRID").as_deref() != Ok("0") && core_log.is_file() {
        for line in fs::read_to_string(core_log)?.lines() {
            let values = line
                .split_whitespace()
                .map(str::parse::<f64>)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            ensure!(
                values.len() == 129,
                "Expected a timestamp and 128 CPU readings"
            );
            core_load.push((values[0], values[1..].to_vec()));
        }
        ensure!(
            core_load.windows(2).all(|w| w[0].0 <= w[1].0),
            "CPU samples must be in time order"
        );
    }
    let stage_times = [
        epoch("start_1800")?,
        epoch("start_540")?,
        epoch("start_60")?,
    ];
    let experiment = std::env::var("EISCAT_REPLAY_EXPERIMENT").unwrap_or_else(|_| "BELLA".into());
    let date = std::env::var("EISCAT_REPLAY_DATE").unwrap_or_else(|_| "2026-12-04".into());
    let beata = experiment == "BEATA";
    let low_altitudes = if beata {
        fs::read_dir(root.join("60"))?
            .filter_map(|entry| entry.ok())
            .find(|entry| entry.path().extension() == Some("h5".as_ref()))
            .map(|entry| -> Result<Vec<f64>> {
                Ok(hdf5::File::open(entry.path())?
                    .dataset("altitude_km")?
                    .read_raw()?)
            })
            .transpose()?
            .filter(|altitudes| altitudes.first().is_some_and(|height| *height < 80.))
    } else {
        None
    };
    let low_beata = low_altitudes.is_some();
    let heights: Vec<_> = if let Some(altitudes) = low_altitudes {
        eiscat_plots::beata_altitude_edges(&altitudes)
    } else if beata {
        (0..=19).map(|i| 137.5 + 25. * i as f64).collect()
    } else {
        HEIGHTS.to_vec()
    };
    let height_ticks = if low_beata {
        vec![50., 150., 250., 400., 600.]
    } else if beata {
        vec![150., 250., 400., 600.]
    } else {
        vec![80., 250., 500., 750.]
    };
    let altitude_limits = [heights[0], *heights.last().unwrap()];
    let stages = CADENCES
        .map(|c| windows(root, c, &heights))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let last_minute = stages
        .iter()
        .flatten()
        .map(|w| w.minute + w.width)
        .max()
        .context("No fitted windows")?;
    let (minutes, tick_step) = if last_minute <= 6 * 60 {
        (last_minute.div_ceil(60) * 60, 1.)
    } else {
        (1440, 3.)
    };
    let xmax = minutes as f64 / 60.;
    let ticks = (0..=(xmax / tick_step) as usize)
        .map(|i| i as f64 * tick_step)
        .collect::<Vec<_>>();
    let steps_per_s = render_setting("BELLA_REPLAY_FPS", 2)? as f64;
    ensure!(steps_per_s > 0., "Replay frame rate must be positive");
    let nframes = ((finish - start) * steps_per_s).ceil() as usize + 1;
    let time: Vec<_> = (0..=minutes).map(|m| m as f64 / 60.).collect();
    let mut grid = vec![[f64::NAN; 4]; minutes * (heights.len() - 1)];
    let mut tsys = vec![f64::NAN; minutes];
    let mut tx = vec![f64::NAN; minutes];
    let peak_tx = stages
        .iter()
        .flatten()
        .map(|w| w.transmit_power_kw)
        .fold(0_f64, f64::max);
    let max_tx = (peak_tx / 100.).ceil() * 100.;
    let mut resolution = vec![0; minutes];
    let mut cursor = [0; 3];
    for frame in 0..nframes {
        let now = (start + frame as f64 / steps_per_s).min(finish);
        for (stage, windows) in stages.iter().enumerate() {
            while let Some(window) = windows.get(cursor[stage]).filter(|w| w.finished <= now) {
                for min in window.minute..(window.minute + window.width).min(minutes) {
                    if resolution[min] > stage + 1 {
                        continue;
                    }
                    tsys[min] = window.system_temperature;
                    tx[min] = window.transmit_power_kw;
                    resolution[min] = stage + 1;
                    for (row, value) in window.values.iter().enumerate() {
                        grid[row * minutes + min] = *value;
                    }
                }
                cursor[stage] += 1;
            }
        }
        if frame % workers != worker {
            continue;
        }
        if frame + 1 == nframes {
            for (min, _) in resolution.iter().enumerate().filter(|(_, &s)| s != 3) {
                tsys[min] = f64::NAN;
                tx[min] = f64::NAN;
                for row in grid.chunks_exact_mut(minutes) {
                    row[min] = [f64::NAN; 4];
                }
            }
        }
        let active = stage_times.iter().rposition(|&t| t <= now).unwrap_or(0);
        let mut fig = Figure::new(IntendedUse::Custom {
            width_mm: 320.,
            font_pt: 12.,
        });
        fig.height_mm = 180.;
        fig.raster_dpi = dpi;
        let title = Label::new(
            if demo {
                "128-core parallelized ISR plasma-parameter fit".to_owned()
            } else {
                format!("{experiment} · {date} · Avaruus")
            },
            header_x,
            7.,
        );
        fig.labels.push(title);
        if demo {
            fig.labels.push(Label::new(
                format!("{experiment} 1 min · {date}"),
                header_x,
                14.,
            ));
        }
        fig.labels.push(Label::new(
            format!(
                "{:.1} s  ·  {} min fit  ·  {}/{} windows",
                now - start,
                CADENCES[active] / 60,
                cursor[active],
                stages[active].len()
            ),
            header_x,
            if demo { 21. } else { 14. },
        ));
        if terminal {
            fig.labels.push(Label::new(
                format!(r"\texttt{{j@avaruus | {experiment} fit}}"),
                243.,
                4.,
            ));
            for (stage, cadence) in CADENCES.iter().enumerate() {
                let total = stages[stage].len();
                let completed = cursor[stage];
                let filled = 16 * completed / total.max(1);
                let progress = format!("{}{}", "=".repeat(filled), "-".repeat(16 - filled));
                fig.labels.push(Label::new(
                    format!(
                        r"\texttt{{{:>2}m [{}] {:>4}/{:<4}}}",
                        cadence / 60,
                        progress,
                        completed,
                        total
                    ),
                    243.,
                    9. + 5. * stage as f64,
                ));
            }
        }
        let sample = core_load.partition_point(|(epoch, _)| *epoch <= now);
        if let Some((_, load)) = sample.checked_sub(1).and_then(|i| core_load.get(i)) {
            let busy = load.iter().filter(|&&v| v >= 0.5).count();
            fig.labels
                .push(Label::new(format!("{busy}/128 cores busy"), 277., 6.));
            let mut axes = Axes::new([0., 32.], [0., 16.], "", "");
            axes.show_x_axis = false;
            axes.show_y_axis = false;
            let mut panel = Panel::new(Rect::new(253., 10., 48., 13.), axes);
            let scale = fig.scale(Scale::new(
                [0., 1.],
                Normalization::Linear,
                ColorMap::new(vec![[0.75, 0.18, 0.22], [0.03, 0.52, 0.32]])?,
            )?);
            let mut tiles = vec![f64::NAN; 32 * 16];
            for (i, &reading) in load.iter().enumerate() {
                tiles[(14 - 2 * (i / 16)) * 32 + 2 * (i % 16)] =
                    if reading >= 0.5 { 1. } else { 0. };
            }
            let tile_edges = |size| {
                (0..=size)
                    .map(|i| {
                        if i % 2 == 0 {
                            i as f64
                        } else {
                            i as f64 + 0.65
                        }
                    })
                    .collect()
            };
            panel.pcolormesh(tile_edges(32), tile_edges(16), tiles, scale)?;
            fig.panels.push(panel);
        }
        let fields: &[usize] = if demo { &[0, 3] } else { &[0, 1, 2, 3] };
        for &field in fields {
            let (x, y, width, height) = if demo {
                (20., if field == 0 { 28. } else { 88. }, 270., 55.)
            } else {
                (
                    if field % 2 == 0 { 20. } else { 170. },
                    if field < 2 { 20. } else { 82. },
                    120.,
                    56.,
                )
            };
            let mut axes = Axes::new(
                [0., xmax],
                altitude_limits,
                "",
                if demo || field % 2 == 0 {
                    "Altitude (km)"
                } else {
                    ""
                },
            );
            axes.xticks = if demo || field < 2 {
                vec![]
            } else {
                ticks.clone()
            };
            axes.yticks = if demo || field % 2 == 0 {
                height_ticks.clone()
            } else {
                vec![]
            };
            let mut panel = Panel::new(Rect::new(x, y, width, height), axes);
            let mut limits = LIMITS[field];
            if low_beata && field == 0 {
                limits[0] = 8.;
            }
            let scale = fig.scale(Scale::new(
                limits,
                Normalization::Linear,
                if field == 3 {
                    ColorMap::diverging()
                } else {
                    ColorMap::storm()
                },
            )?);
            panel.pcolormesh(
                time.clone(),
                heights.clone(),
                grid.iter().map(|v| v[field]).collect(),
                scale,
            )?;
            fig.panels.push(panel);
            fig.colorbars.push(Colorbar::new(
                Rect::new(x + width + 4., y, 2.8, height),
                scale,
                LABELS[field],
                if field == 0 {
                    (limits[0] as i32..=12).map(f64::from).collect()
                } else {
                    vec![limits[0], 0.5 * (limits[0] + limits[1]), limits[1]]
                },
            ));
        }
        let diagnostics = [
            (&tsys, 1000., r"$T_{\mathrm{sys}}$ (K)", "#087a83"),
            (&tx, max_tx, "TX (kW)", "#a54d24"),
        ];
        for (i, (values, ymax, label, color)) in diagnostics.into_iter().enumerate() {
            if ymax <= 0. {
                continue;
            }
            let mut axes = Axes::new([0., xmax], [0., ymax], "UTC hour", label);
            axes.xticks = ticks.clone();
            axes.yticks = vec![0., ymax];
            let (x, width) = if max_tx > 0. {
                (20. + 146. * i as f64, 124.)
            } else {
                (20., 270.)
            };
            let mut panel = Panel::new(Rect::new(x, 153., width, 14.), axes);
            let mut points = Vec::new();
            for (m, &value) in values.iter().chain(std::iter::once(&f64::NAN)).enumerate() {
                if value.is_finite() {
                    points.extend([[time[m], value], [time[m + 1], value]]);
                } else if !points.is_empty() {
                    panel.push(Layer::Line(Line::new(std::mem::take(&mut points), color)));
                }
            }
            fig.panels.push(panel);
        }
        fig.save(output.join(format!("{frame:06}.png")))?;
    }
    Ok(())
}
