//! Validate or run a versioned Sanya experiment recipe.
use anyhow::{ensure, Context, Result};
use syisr_ac::sanya::config::Analysis;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(
        (args.len() == 2 && (args[0] == "check" || args[0] == "run"))
            || (args.len() == 4 && args[0] == "uncertainty-normal"),
        "usage: sanya check|run CONFIG.json or sanya uncertainty-normal LP480_PROFILE.json FIT.h5 OUT.h5"
    );
    let file = std::fs::canonicalize(&args[1]).context("configuration file")?;
    let cfg: Analysis = serde_json::from_slice(&std::fs::read(&file)?)?;
    let mut cmd = cfg.command()?;
    let base = file.parent().unwrap();
    if args[0] == "uncertainty-normal" {
        let syisr_ac::sanya::config::Operation::Lp480Profile { input, .. } = &cfg.operation else {
            anyhow::bail!("uncertainty replay requires the nominal LP480 profile recipe")
        };
        let mut replay = std::process::Command::new(cmd.get_program());
        for (k, v) in cmd.get_envs() {
            if let Some(v) = v {
                replay.env(k, v);
            } else {
                replay.env_remove(k);
            }
        }
        let fit_path = base.join(&args[2]);
        let output = base.join(&args[3]);
        ensure!(
            fit_path != output && !output.exists(),
            "use a fresh uncertainty output"
        );
        replay
            .current_dir(base)
            .arg("uncertainty-normal")
            .arg(input)
            .arg(fit_path)
            .arg(output);
        ensure!(replay.status()?.success(), "normal-matrix replay failed");
        return Ok(());
    }
    cmd.current_dir(base);
    println!("{cmd:?}");
    if args[0] == "run" {
        cfg.bind_output(file.parent().unwrap())?;
        ensure!(
            cmd.status()
                .context("start sibling Sanya executable")?
                .success(),
            "analysis failed"
        );
    }
    Ok(())
}
