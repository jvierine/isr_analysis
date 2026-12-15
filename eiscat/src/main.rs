//! Inspect native EISCAT dumps before selecting an experiment response.
mod gated;
mod leo_voltage;
mod mat4;
mod plasma_lines;

use anyhow::{bail, Context, Result};
use bzip2::read::BzDecoder;
use std::{env, fs::File, io::Read};

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    if env::args().nth(1).as_deref() == Some("plasma-lines") {
        return plasma_lines::run(&args.skip(1).collect::<Vec<_>>());
    }
    if env::args().nth(1).as_deref() == Some("filter-leo-voltage") {
        return leo_voltage::run(&args.skip(1).collect::<Vec<_>>());
    }
    if env::args().nth(1).as_deref() == Some("fit-gates") {
        return gated::run(&args.skip(1).collect::<Vec<_>>());
    }
    if args.next().as_deref() != Some("inspect") {
        bail!("usage: eiscat-analysis inspect FILE.mat.bz2 ...");
    }
    let paths: Vec<_> = args.collect();
    if paths.is_empty() {
        bail!("provide at least one recording");
    }
    for path in paths {
        let mut bytes = Vec::new();
        BzDecoder::new(File::open(&path)?).read_to_end(&mut bytes)?;
        let dump = mat4::parse(&bytes).with_context(|| path.clone())?;
        let experiment = dump
            .get("d_ExpInfo")
            .context("missing experiment identity")?;
        let block = dump.get("d_parbl").context("missing parameter block")?;
        println!("{path}: {}", experiment.text());
        println!("  UTC and integration: {:?}", block.real.get(..7));
        for (name, array) in dump {
            println!(
                "  {name}: {} × {}, complex={}",
                array.rows,
                array.cols,
                !array.imag.is_empty()
            );
        }
    }
    Ok(())
}
