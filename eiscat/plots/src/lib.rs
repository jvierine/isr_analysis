use anyhow::Result;
use hdf5::File;

/// One-sigma limits for the quicklook. The stored fits and their errors are retained.
pub fn screened_values(file: &File) -> Result<Vec<[f64; 4]>> {
    let read = |name: &str| file.dataset(name)?.read_raw::<f64>();
    let altitude = read("altitude_km")?;
    let chi_square = read("reduced_chi_square")?;
    let fields = [
        "electron_density_m3",
        "ion_temperature_k",
        "electron_temperature_k",
        "spectral_velocity_m_s",
    ];
    let measurements: Vec<_> = fields
        .iter()
        .map(|name| {
            if file.link_exists(name) {
                read(name).map(Some)
            } else {
                Ok(None)
            }
        })
        .collect::<std::result::Result<_, _>>()?;
    let mut values = vec![[f64::NAN; 4]; altitude.len()];
    let beata = file
        .attr_names()?
        .iter()
        .any(|name| name == "beata_density_only_below_80_km");
    for (i, height) in altitude.iter().enumerate() {
        let gate = file.group(&format!("gates/{height}"))?;
        let show_bottom = beata && *height < 150.;
        if !show_bottom
            && (gate.dataset("status_utf8")?.read_raw::<u8>()? != b"converged"
                || !(0. ..=4.).contains(&chi_square[i])
                || (gate
                    .attr_names()?
                    .iter()
                    .any(|name| name == "adaptive_gate_accepted")
                    && gate.attr("adaptive_gate_accepted")?.read_scalar::<u8>()? == 0))
        {
            continue;
        }
        let conditional = gate
            .dataset("conditional_standard_error_scaled_power_ti_te_v_h_he")?
            .read_raw::<f64>()?;
        let record = gate
            .dataset("record_hac_standard_error_power_or_ne_ti_te_v")?
            .read_raw::<f64>()?;
        for (field, data) in measurements.iter().enumerate() {
            let Some(data) = data else { continue };
            let value = data[i];
            let scale = if field == 0 { 1e11 } else { 1. };
            let error = (conditional[field] * scale).max(record[field]);
            let limit = if field == 3 { 60. } else { 0.5 * value };
            if value.is_finite()
                && (show_bottom
                    || (conditional[field].is_finite() && error.is_finite() && error <= limit))
            {
                values[i][field] = if field == 0 { value.log10() } else { value };
            }
        }
    }
    Ok(values)
}

/// Display sampled gates at their actual lower and upper boundaries.
pub fn beata_altitude_edges(altitudes: &[f64]) -> Vec<f64> {
    if altitudes.contains(&50.75) || altitudes.contains(&52.25) {
        return (0..=67)
            .map(|i| 50. + 1.5 * f64::from(i))
            .chain((1..=19).map(|i| 137.5 + 25. * f64::from(i)))
            .collect();
    }
    let mut edges = vec![50., 60., 70., 80.];
    if altitudes.contains(&156.5) {
        edges.extend((1..=47).map(|i| 80. + 1.5 * f64::from(i)));
    } else if altitudes.contains(&80.75) {
        edges.extend((1..38).map(|i| 80. + 1.5 * f64::from(i)));
        edges.push(137.5);
    } else if altitudes.contains(&82.) {
        edges.extend((0..19).map(|i| 83.5 + 3. * f64::from(i)));
    } else {
        edges.extend([90., 100., 110., 120., 130., 137.5]);
    }
    edges.extend((1..=19).map(|i| 137.5 + 25. * f64::from(i)));
    edges
}
