//! Optional IRI molecular-ion composition for the alternating-code fits.
//!
//! When a campaign root holds `references/{t}.h5` (30 min IRI tables written by
//! `operations/lp480_references.py`, t = UTC seconds on the 1800 s grid), the
//! gated and joint fits use IRI's NO+ and O2+ fractions below 500 km instead of
//! pure O+. IRI's small N+ fraction is merged into O+ (mass 14 versus 16). At
//! and above 500 km the heavy ions are pure O+, where the fitted H fraction
//! takes over. Without a references directory the fits are unchanged.
use crate::lp480_fit::{interpolate, Reference};
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// Altitude below which IRI molecular ions are used.
pub const TOP_KM: f64 = 500.;

static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Reference>>>> = OnceLock::new();

fn reference(path: &Path) -> Result<Arc<Reference>> {
    let cache = CACHE.get_or_init(Default::default);
    if let Some(r) = cache.lock().unwrap().get(path) {
        return Ok(r.clone());
    }
    let r: Arc<Reference> = Arc::new(
        crate::campaign::load(path).with_context(|| format!("IRI reference {}", path.display()))?,
    );
    cache.lock().unwrap().insert(path.to_path_buf(), r.clone());
    Ok(r)
}

/// Heavy-ion fractions [O+, NO+, O2+, N+] for UTC time `t` and altitude `z_km`,
/// or None when `root` has no IRI references.
pub fn heavy_fractions(root: &Path, t: f64, z_km: f64) -> Result<Option<[f64; 4]>> {
    let dir = root.join("references");
    if !dir.is_dir() {
        return Ok(None);
    }
    if z_km >= TOP_KM {
        return Ok(Some([1., 0., 0., 0.]));
    }
    let slot = (t as i64).div_euclid(1800) * 1800;
    let r = reference(&dir.join(format!("{slot}.h5")))?;
    let at = |c: usize| {
        let v: Vec<f64> = r.heavy_fractions.iter().map(|f| f[c]).collect();
        interpolate(&r.altitude_km, &v, z_km.max(r.altitude_km[0])).max(0.)
    };
    let (o, no, o2, n) = (at(0), at(1), at(2), at(3));
    let total = o + no + o2 + n;
    if total <= 0. {
        return Ok(Some([1., 0., 0., 0.]));
    }
    Ok(Some([(o + n) / total, no / total, o2 / total, 0.]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_references_means_unchanged() {
        let d = std::env::temp_dir().join("syisr-iri-none");
        assert!(heavy_fractions(&d, 0., 200.).unwrap().is_none());
    }
}
