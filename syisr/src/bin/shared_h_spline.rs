//! shared_h_spline OUT.h5 SHARED_ROOT...
//!
//! Collects the all-beam shared H+ transition coordinates of every 30 min
//! window (`shared-windows/{start}.h5` from `syisr_shared`) into one time
//! spline file for `SYISR_H_SPLINE`. Nodes sit at window centres (start +
//! 900 s); windows without a fitted transition (unsupported or failed) are
//! skipped and listed.
include!("../glibc217.rs");
use anyhow::{ensure, Result};
use std::path::Path;
use syisr_ac::{campaign, h_time_spline::HTimeSpline};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().collect();
    ensure!(a.len() >= 3, "shared_h_spline OUT.h5 SHARED_ROOT...");
    let mut nodes: Vec<(f64, f64, f64)> = vec![];
    let mut skipped = vec![];
    for root in &a[2..] {
        let dir = Path::new(root).join("shared-windows");
        for e in std::fs::read_dir(&dir)? {
            let p = e?.path();
            if p.extension().is_none_or(|x| x != "h5") {
                continue;
            }
            let v: serde_json::Value = campaign::load(&p)?;
            let start = v["start"].as_f64().unwrap_or(f64::NAN);
            match v["h_transition"]["normalized_parameters"].as_array() {
                Some(q) if q.len() >= 2 && v["model_inferred_only"].as_bool() != Some(true) => {
                    nodes.push((start + 900., q[0].as_f64().unwrap(), q[1].as_f64().unwrap()))
                }
                _ => skipped.push(p.display().to_string()),
            }
        }
    }
    ensure!(!nodes.is_empty(), "no shared windows");
    nodes.sort_by(|x, y| x.0.total_cmp(&y.0));
    nodes.dedup_by(|x, y| (x.0 - y.0).abs() < 1.);
    let s = HTimeSpline {
        utc_s: nodes.iter().map(|n| n.0).collect(),
        q0: nodes.iter().map(|n| n.1).collect(),
        q1: nodes.iter().map(|n| n.2).collect(),
        source: format!(
            "Shared all-beam H+ transition per 30 min window (syisr_shared), nodes at window centres; natural cubic spline in time. Skipped windows: {}",
            skipped.len()
        ),
    };
    s.validate()?;
    campaign::save(Path::new(&a[1]), &s)?;
    println!("{} nodes, {} skipped windows", s.utc_s.len(), skipped.len());
    Ok(())
}
