//! Per-beam constant density gain (SYISR_GAIN_TABLE). HDF5 file with 1-D
//! datasets azimuth_deg, elevation_deg, gain and fractional_error, one entry
//! per beam, written by `beam_gain_table` from the L2-matched gated fits.
use anyhow::{Context, Result};
use std::path::Path;

pub struct GainTable {
    pub az: Vec<f64>,
    pub el: Vec<f64>,
    pub gain: Vec<f64>,
    pub fractional_error: Vec<f64>,
}

impl GainTable {
    pub fn load(path: &Path) -> Result<Self> {
        let f = hdf5::File::open(path).with_context(|| path.display().to_string())?;
        Ok(Self {
            az: f.dataset("azimuth_deg")?.read_raw()?,
            el: f.dataset("elevation_deg")?.read_raw()?,
            gain: f.dataset("gain")?.read_raw()?,
            fractional_error: f.dataset("fractional_error")?.read_raw()?,
        })
    }
    /// Table from SYISR_GAIN_TABLE, if set.
    pub fn from_env() -> Result<Option<Self>> {
        std::env::var_os("SYISR_GAIN_TABLE").map(|p| Self::load(Path::new(&p))).transpose()
    }
    /// (gain, fractional error) of the beam at (az, el), within 0.01 deg.
    pub fn lookup(&self, az: f64, el: f64) -> Option<(f64, f64)> {
        (0..self.gain.len())
            .find(|&i| (self.az[i] - az).abs() < 0.01 && (self.el[i] - el).abs() < 0.01)
            .map(|i| (self.gain[i], self.fractional_error[i]))
    }
}
