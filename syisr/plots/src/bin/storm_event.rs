//! storm_event OUT.h5 "SPAN LABEL" TRI_CYCLE.h5 TRI_30MIN.h5 SANYA_L2.h5 SANYA_30MIN.h5
//!
//! Assemble one event parameter file from finished products, without
//! reprocessing: groups and their attributes are copied verbatim (H5Ocopy).
//!
//! - sanya_fullprofile_l2     <- export_joint_beams, per-visit (L2) fits
//! - sanya_fullprofile_30min  <- export_joint_beams, 30 min shared fits
//! - tristatic                <- tristatic_series at beam-cycle resolution
//!   (dwells, calibration, binned_<cycle>s) plus binned_<30 min>s from the
//!   second tristatic_series file.
//!
//! The tri-static H+ fraction is a fixed model input (zero at and below
//! 500 km; the common volume is near 350 km), so its sigma is written as zero.
//! Finally every value dataset (ne_m3, te_k, ti_k, velocity_m_s, h_fraction)
//! is checked for a matching one-sigma dataset; the program fails if one is
//! missing.
use anyhow::{bail, ensure, Context, Result};
use hdf5::types::VarLenUnicode;
use std::ffi::CString;

fn copy_object(src: &hdf5::Group, name: &str, dst: &hdf5::Group, new_name: &str) -> Result<()> {
    let a = CString::new(name)?;
    let b = CString::new(new_name)?;
    // SAFETY: valid open HDF5 location ids and NUL-terminated names; default
    // property lists copy the whole object tree including attributes.
    let status = unsafe {
        hdf5_sys::h5o::H5Ocopy(src.id(), a.as_ptr(), dst.id(), b.as_ptr(), hdf5_sys::h5p::H5P_DEFAULT, hdf5_sys::h5p::H5P_DEFAULT)
    };
    ensure!(status >= 0, "H5Ocopy {name} failed");
    Ok(())
}

fn put_str(loc: &hdf5::Location, k: &str, v: &str) -> Result<()> {
    let v: VarLenUnicode = v.parse().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    loc.new_attr::<VarLenUnicode>().create(k)?.write_scalar(&v)?;
    Ok(())
}

/// Root attributes of the products are f64 scalars or strings.
fn copy_attrs(src: &hdf5::Location, dst: &hdf5::Location) -> Result<()> {
    for k in src.attr_names()? {
        let a = src.attr(&k)?;
        if let Ok(v) = a.read_scalar::<f64>() {
            dst.new_attr::<f64>().create(k.as_str())?.write_scalar(&v)?;
        } else if let Ok(v) = a.read_scalar::<VarLenUnicode>() {
            put_str(dst, &k, v.as_str())?;
        } else if let Ok(v) = a.read_scalar::<hdf5::types::VarLenAscii>() {
            put_str(dst, &k, v.as_str())?;
        } else {
            bail!("attribute {k}: unsupported type");
        }
    }
    Ok(())
}

fn copy_file_into(src: &str, dst: &hdf5::Group, keep: impl Fn(&str) -> bool, attrs: bool) -> Result<()> {
    let s = hdf5::File::open(src).with_context(|| src.to_string())?;
    if attrs {
        copy_attrs(&s, dst)?;
    }
    for k in s.member_names()? {
        if keep(&k) {
            copy_object(&s, &k, dst, &k)?;
        }
    }
    Ok(())
}

fn missing_sigmas(g: &hdf5::Group, path: &str, out: &mut Vec<String>) -> Result<()> {
    const PAIRS: [(&str, &str); 5] = [
        ("ne_m3", "ne_sigma_m3"),
        ("te_k", "te_sigma_k"),
        ("ti_k", "ti_sigma_k"),
        ("velocity_m_s", "velocity_sigma_m_s"),
        ("h_fraction", "h_fraction_sigma"),
    ];
    let names = g.member_names()?;
    for (v, s) in PAIRS {
        if names.iter().any(|n| n == v) && g.dataset(v).is_ok() && !names.iter().any(|n| n == s) {
            out.push(format!("{path}/{v}"));
        }
    }
    for n in &names {
        if let Ok(c) = g.group(n) {
            missing_sigmas(&c, &format!("{path}/{n}"), out)?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() == 7, "storm_event OUT.h5 \"SPAN LABEL\" TRI_CYCLE.h5 TRI_30MIN.h5 SANYA_L2.h5 SANYA_30MIN.h5");
    let (out, span, tri_cycle, tri_30, l2, m30) = (&a[1], &a[2], &a[3], &a[4], &a[5], &a[6]);
    let f = hdf5::File::create(out)?;
    put_str(&f, "title", &format!("SYISR ionospheric parameters with one-sigma uncertainties, {span}"))?;
    put_str(
        &f,
        "description",
        "Groups: sanya_fullprofile_l2 - Sanya alternating-code full-profile fits per beam visit (L2 time resolution), \
         Ne, Te, Ti, line-of-sight ion velocity (toward the radar positive) and H+ fraction on each beam's gates, \
         each with a one-sigma error (_sigma_). sanya_fullprofile_30min - the same per beam at 30 min resolution from \
         the all-beam shared-composition fits, errors marginal over the shared H+ height and width. tristatic - \
         Sanya-Danzhou-Wenchang joint fits in the common volume: per-dwell (L2) estimates of Ti, Te and the \
         3-D ion velocity with errors, beam-cycle and 30 min combinations, Sanya-only multi-beam vector \
         velocities, bistatic densities calibrated against Sanya, and the calibration constants. Every estimate has a \
         one-sigma uncertainty; where no signal is detectable nothing is reported (NaN). See each group's attributes.",
    )?;
    put_str(&f, "time_convention", "UTC (s since 1970-01-01); China local time is UTC+8")?;
    f.new_attr::<f64>().create("radar_frequency_hz")?.write_scalar(&430.2e6)?;
    for (name, src) in [("sanya_fullprofile_l2", l2), ("sanya_fullprofile_30min", m30)] {
        let g = f.create_group(name)?;
        copy_file_into(src, &g, |_| true, true)?;
    }
    let t = f.create_group("tristatic")?;
    copy_file_into(tri_cycle, &t, |_| true, true)?;
    copy_file_into(tri_30, &t, |k| k.starts_with("binned_"), false)?;
    let d = t.group("dwells")?;
    let h: Vec<f64> = d.dataset("h_fraction")?.read_raw()?;
    let hs = d.new_dataset_builder().with_data(&vec![0.0f64; h.len()]).create("h_fraction_sigma")?;
    put_str(&hs, "units", "1")?;
    put_str(
        &hs,
        "description",
        "Zero: H+ fraction is a fixed model input of the tri-static fit (zero at and below 500 km by construction), not a fitted parameter.",
    )?;
    let mut missing = vec![];
    missing_sigmas(&f, "", &mut missing)?;
    ensure!(missing.is_empty(), "values without one-sigma uncertainty: {missing:?}");
    println!("{out}: every parameter has a one-sigma uncertainty");
    Ok(())
}
