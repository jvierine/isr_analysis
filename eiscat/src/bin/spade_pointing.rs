//! Read SPADE pointing and calibration metadata without decompressing the voltage.
#[path = "../mat4.rs"]
mod mat4;
use anyhow::{ensure, Context, Result};
use bzip2::read::BzDecoder;
use hdf5::File;
use rayon::prelude::*;
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

fn records(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(path)? {
        let p = entry?.path();
        if p.is_dir() {
            records(&p, out)?;
        } else if p.extension().is_some_and(|x| x == "bz2") {
            out.push(p);
        }
    }
    Ok(())
}

fn metadata(path: &Path) -> Result<[f64; 4]> {
    let mut decoder = BzDecoder::new(fs::File::open(path)?);
    let mut bytes = [0; 20 + 8 + 67 * 8];
    decoder.read_exact(&mut bytes)?;
    let data = mat4::parse(&bytes)?;
    let p = &data
        .get("d_parbl")
        .context("Expected parameter block first")?
        .real;
    ensure!(p.len() == 67 && p[40] == 4. && p[56] == 2.1);
    Ok([p[10], p[9].rem_euclid(360.), p[8], p[20]])
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(args.len() == 2, "spade_pointing RAW OUTPUT.h5");
    let mut paths = vec![];
    records(Path::new(&args[0]), &mut paths)?;
    ensure!(!paths.is_empty());
    let mut rows: Vec<_> = paths
        .par_iter()
        .map(|path| metadata(path).with_context(|| path.display().to_string()))
        .collect::<Result<_>>()?;
    rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
    let out = File::create_excl(&args[1])?;
    let group = out.create_group("batch_0000")?;
    for (index, key) in [
        "end_unix_s",
        "azimuth_deg",
        "elevation_deg",
        "noise_injection_k",
    ]
    .into_iter()
    .enumerate()
    {
        let values: Vec<_> = rows.iter().map(|r| r[index]).collect();
        group.new_dataset_builder().with_data(&values).create(key)?;
    }
    eprintln!("{} parameter blocks", rows.len());
    Ok(())
}
