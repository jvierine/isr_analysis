//! Shared H/O composition, beam-specific spline profiles and robust adjacent-time priors.
use crate::{
    campaign,
    coupled::{self, Cell, CoordinatePrior, Node, Problem, Product, Term},
    h_transition::Shape,
    lp480::{self, Decoded, Manifest, C_KM, DT, NL},
    sharedcomposition::{self, Temporal, TimeNeighbor},
    spline::{self, Spline},
    theory::Theory,
};
use anyhow::{ensure, Result};
use num_complex::Complex64 as C;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path, sync::Arc};

#[derive(Debug)]
pub struct NoSupportedBeamFits(pub i64, pub Vec<serde_json::Value>);

impl std::fmt::Display for NoSupportedBeamFits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no supported beam fits at {}: {:?}", self.0, self.1)
    }
}

impl std::error::Error for NoSupportedBeamFits {}
#[derive(Clone, Serialize, Deserialize)]
pub struct Reference {
    pub altitude_km: Vec<f64>,
    pub ne_m3: Vec<f64>,
    pub ti_k: Vec<f64>,
    pub te_k: Vec<f64>,
    pub heavy_fractions: Vec<[f64; 4]>,
    pub shape: Shape,
    pub provenance: serde_json::Value,
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Background {
    pub acf: Vec<[f64; 2]>,
    pub sigma: Vec<[f64; 2]>,
    pub blocks: usize,
    pub method: String,
    #[serde(default)]
    pub pulse_covariance: bool,
    #[serde(default)]
    pub variable_response: Vec<[f64;2]>,
    #[serde(default)]
    pub variable_response_sigma: Vec<[f64;2]>,
}
// Legacy products remain readable for audits and initialization, but must not
// silently enter a new production plasma fit after the receiver correction.
fn validate_fit_receiver(schema: &str, b: &Background) -> Result<()> {
    ensure!(schema.contains("v4-pulse-covariance"),
        "Unsafe legacy LP480 receiver subtraction: rebuild raw data as v4 pulse covariance before fitting");
    ensure!(b.pulse_covariance, "pulse covariance requires a covariance background reference");
    ensure!(b.variable_response.len()==NL+1 && b.variable_response_sigma.len()==NL+1,
        "LP480 production fitting requires independently calibrated affine receiver response");
    ensure!(b.variable_response.iter().chain(b.variable_response_sigma.iter()).flatten().all(|x| x.is_finite()),
        "nonfinite receiver response calibration");
    Ok(())
}
fn noise_response_slope(rows: &[(i64, usize, Vec<[f64;2]>)], within_dwell: bool) -> Vec<[f64;2]> {
    if rows.is_empty(){return vec![];}
    let mut groups=vec![vec![&rows[0]]];
    for r in &rows[1..]{if within_dwell && r.0-groups.last().unwrap().last().unwrap().0>15{groups.push(vec![]);}groups.last_mut().unwrap().push(r);}
    let means=groups.iter().map(|g|{
        let weight=g.iter().map(|r|r.1 as f64).sum::<f64>();
        (0..rows[0].2.len()).map(|l|[0,1].map(|c|g.iter().map(|r|r.1 as f64*r.2[l][c]).sum::<f64>()/weight)).collect::<Vec<_>>()
    }).collect::<Vec<_>>();
    let variance=groups.iter().zip(&means).map(|(g,m)|g.iter().map(|r|r.1 as f64*(r.2[0][0]-m[0][0]).powi(2)).sum::<f64>()).sum::<f64>();
    if variance<=0. {return vec![];}
    (0..rows[0].2.len()).map(|lag|[0,1].map(|part|{
        groups.iter().zip(&means).map(|(g,m)|g.iter().map(|r|r.1 as f64*(r.2[0][0]-m[0][0])*(r.2[lag][part]-m[lag][part])).sum::<f64>()).sum::<f64>()/variance
    })).collect()
}
/// Inspect ten-second far-range noise without changing any input or fit.
pub fn noise_audit(root: &Path, output: &Path, times: &[i64]) -> Result<()> {
    let manifest:Manifest=campaign::load(&root.join("index.h5"))?;
    let bg:Background=campaign::load(&root.join("background.h5"))?;
    let mut rows=Vec::new();let mut windows=Vec::new();
    for j in manifest.jobs.iter().filter(|j|j.el>89. && times.contains(&j.start)) {
        let d:Decoded=campaign::load(&root.join("products").join(format!("{}.h5",j.id)))?;
        ensure!(!d.blocks.is_empty(),"noise audit requires original10sblocks");
        let (median_scale,_)=noise_scale(&d,&bg);
        let mut zero=0.;let mut pairs=0usize;
        for b in &d.blocks {
            if b.kept<10||b.noise_pairs.iter().any(|n|*n==0){continue;}
            let acf=b.noise.iter().zip(&b.noise_pairs).map(|(v,n)|[v[0]/ *n as f64,v[1]/ *n as f64]).collect::<Vec<_>>();
            zero+=b.noise[0][0];pairs+=b.noise_pairs[0];
            rows.push((b.start,b.noise_pairs[0],acf));
        }
        let mean_scale=zero/pairs.max(1) as f64/bg.acf[0][0];
        windows.push(serde_json::json!({"time":j.start,"median_scale":median_scale,"pair_weighted_mean_scale":mean_scale,"mean_over_median":mean_scale/median_scale,"blocks":d.blocks.len()}));
    }
    ensure!(rows.len()>5,"insufficient noise blocks");rows.sort_by_key(|r|r.0);
    let slope=noise_response_slope(&rows,false);
    let dwell_slope=noise_response_slope(&rows,true);
    let mut day_rows=BTreeMap::new();
    for r in &rows{day_rows.entry(r.0.div_euclid(86400)).or_insert_with(Vec::new).push(r.clone());}
    let day_slopes=day_rows.iter().map(|(day,rr)|(day.to_string(),noise_response_slope(rr,true))).collect::<BTreeMap<_,_>>();
    let quiet=bg.acf.iter().map(|v|[v[0]/bg.acf[0][0],v[1]/bg.acf[0][0]]).collect::<Vec<_>>();
    campaign::save(output,&serde_json::json!({"rows":rows,"windows":windows,"lag_us":(0..=NL).map(|l|l*10).collect::<Vec<_>>(),"quiet_zero_lag_adu2":bg.acf[0][0],"quiet_normalized_acf":quiet,"variable_noise_regression_slope":slope,"within_dwell_noise_regression_slope":dwell_slope,"per_day_within_dwell_slopes":day_slopes,"dwell_split_gap_s":15,"note":"Ten-second far-range complex ACF. Global regression fits one intercept; within-dwell regression fits a separate intercept to each contiguous beam dwell, permitting plasma changes between dwells. Solar continuum whiteness, within-dwell plasma changes and receiver stationarity remain to be checked; this is not an adopted signal FIR or calibrated response."}))?;
    for w in windows{println!("NOISE_WINDOW {w}");}
    println!("NOISE_SLOPE_FIRST6 {}",serde_json::to_string(&slope[..6.min(slope.len())])?);
    Ok(())
}
pub(crate) fn detrended_noise_response(rows:&[(i64,usize,Vec<[f64;2]>)],reference:f64)->(Vec<[f64;2]>,Vec<[f64;2]>,usize){
    let n=rows.len();let nl=rows[0].2.len();
    let x=rows.iter().map(|r|r.2[0][0]/reference).collect::<Vec<_>>();
    let weights=rows.iter().zip(&x).map(|(r,x)|r.1 as f64/x.powi(2)).collect::<Vec<_>>();
    let mut xr=x.clone();let mut yr=rows.iter().map(|r|r.2.iter().map(|a|[a[0]/reference,a[1]/reference]).collect::<Vec<_>>()).collect::<Vec<_>>();
    let mut windows=BTreeMap::<i64,Vec<usize>>::new();for(i,r)in rows.iter().enumerate(){windows.entry(r.0.div_euclid(1800)).or_default().push(i);}
    for indices in windows.values(){let w=indices.iter().map(|i|weights[*i]).sum::<f64>();
        let mt=indices.iter().map(|i|weights[*i]*(rows[*i].0-rows[indices[0]].0)as f64/1800.).sum::<f64>()/w;
        let dt=|i:usize|(rows[i].0-rows[indices[0]].0)as f64/1800.-mt;
        let vt=indices.iter().map(|i|weights[*i]*dt(*i).powi(2)).sum::<f64>();
        let mx=indices.iter().map(|i|weights[*i]*x[*i]).sum::<f64>()/w;
        let sx=if vt>0.{indices.iter().map(|i|weights[*i]*dt(*i)*(x[*i]-mx)).sum::<f64>()/vt}else{0.};
        for i in indices{xr[*i]=x[*i]-mx-sx*dt(*i);}
        for l in 0..nl{for c in 0..2{let my=indices.iter().map(|i|weights[*i]*rows[*i].2[l][c]/reference).sum::<f64>()/w;
            let sy=if vt>0.{indices.iter().map(|i|weights[*i]*dt(*i)*(rows[*i].2[l][c]/reference-my)).sum::<f64>()/vt}else{0.};
            for i in indices{yr[*i][l][c]=rows[*i].2[l][c]/reference-my-sy*dt(*i);}}}
    }
    let denominator=weights.iter().zip(&xr).map(|(w,x)|w*x*x).sum::<f64>();
    let slope=(0..nl).map(|l|[0,1].map(|c|(0..n).map(|i|weights[i]*xr[i]*yr[i][l][c]).sum::<f64>()/denominator)).collect::<Vec<_>>();
    let mut groups=vec![vec![0usize]];for i in 1..n{if rows[i].0-rows[i-1].0>15{groups.push(vec![]);}groups.last_mut().unwrap().push(i);}
    let g=groups.len();let factor=g as f64/(g-1).max(1)as f64*(n-1)as f64/n.saturating_sub(2*windows.len()+1).max(1)as f64;
    let se=(0..nl).map(|l|[0,1].map(|c|{
        let variance=groups.iter().map(|group|group.iter().map(|i|weights[*i]*xr[*i]*(yr[*i][l][c]-xr[*i]*slope[l][c])).sum::<f64>().powi(2)).sum::<f64>();
        (factor*variance).sqrt()/denominator
    })).collect::<Vec<_>>();(slope,se,g)
}
pub fn noise_refine(input:&Path,output:&Path)->Result<()>{
    let mut data:serde_json::Value=campaign::load(input)?;
    let rows:Vec<(i64,usize,Vec<[f64;2]>)>=serde_json::from_value(data["rows"].clone())?;
    ensure!(rows.len()>10,"insufficient noise rows");let reference=data["quiet_zero_lag_adu2"].as_f64().unwrap();
    let(slope,se,groups)=detrended_noise_response(&rows,reference);
    let mut days=BTreeMap::new();for r in &rows{days.entry(r.0.div_euclid(86400)).or_insert_with(Vec::new).push(r.clone());}
    let per_day=days.iter().map(|(day,r)|{let(s,e,g)=detrended_noise_response(r,reference);(day.to_string(),serde_json::json!({"slope":s,"cluster_se":e,"dwell_clusters":g}))}).collect::<BTreeMap<_,_>>();
    data["window_detrended_noise_response"]=serde_json::json!({"slope":slope,"cluster_se":se,"dwell_clusters":groups,"per_day":per_day,"method":"Inverse-noise-variance weighted regression with separate intercept and linear time drift in each30minwindow; standard errors clustered by contiguous beam dwell. Conditional regression errors, not plasma parameter errors or validated receiver-calibration coverage."});
    campaign::save(output,&data)?;Ok(())
}
/// Read-only propagation of two candidate noise subtractions into actual lag products.
/// The quiet-anchored response is a sensitivity case, not an adopted calibration.
pub fn noise_sensitivity(root:&Path,response:&Path,output:&Path,times:&[i64])->Result<()> {
    let manifest:Manifest=campaign::load(&root.join("index.h5"))?;
    let bg:Background=campaign::load(&root.join("background.h5"))?;
    let audit:serde_json::Value=campaign::load(response)?;
    let slope:Vec<[f64;2]>=serde_json::from_value(audit["window_detrended_noise_response"]["slope"].clone())?;
    ensure!(slope.len()==bg.acf.len(),"response lag dimensions");
    let mut beams=Vec::new();
    for j in manifest.jobs.iter().filter(|j|times.contains(&j.start)) {
        let d:Decoded=campaign::load(&root.join("products").join(format!("{}.h5",j.id)))?;
        ensure!(d.averaged.is_none()&&!d.blocks.is_empty(),"original blocks required");
        let (products,gates,lags)=observations(&d,&bg);
        let (scale,_)=noise_scale(&d,&bg);
        let mut rows=Vec::new();
        for ((p,g),l) in products.iter().zip(&gates).zip(&lags) {
            let index=g*NL+l-1;
            let blocks=d.blocks.iter().filter(|b|b.counts[index]>0).collect::<Vec<_>>();
            ensure!(blocks.iter().all(|b|b.noise_pairs[0]>0),"missing simultaneous noise");
            let count=blocks.iter().map(|b|b.counts[index]).sum::<usize>()as f64;
            let n0=blocks.iter().map(|b|b.counts[index]as f64*b.noise[0][0]/b.noise_pairs[0]as f64).sum::<f64>()/count;
            let old=[0,1].map(|c|scale*bg.acf[*l][c]);
            let mean=[0,1].map(|c|n0/bg.acf[0][0]*bg.acf[*l][c]);
            let anchored=[0,1].map(|c|bg.acf[*l][c]+(n0-bg.acf[0][0])*slope[*l][c]);
            rows.push(serde_json::json!({"altitude_km":lp480::altitude(d.gates[*g].range_km,j.el),"lag_us":l*10,"assigned_sigma":p.sigma,"pair_weighted_noise_scale":n0/bg.acf[0][0],"mean_scaling_minus_current_sigma":[(old[0]-mean[0])/p.sigma[0],(old[1]-mean[1])/p.sigma[1]],"quiet_anchored_slope_minus_current_sigma":[(old[0]-anchored[0])/p.sigma[0],(old[1]-anchored[1])/p.sigma[1]]}));
        }
        beams.push(serde_json::json!({"time":j.start,"azimuth_deg":j.az,"elevation_deg":j.el,"current_median_noise_scale":scale,"rows":rows}));
    }
    campaign::save(output,&serde_json::json!({"beams":beams,"method":"Difference in signed noise-subtracted products using identical lag-dependent pulse-pair weights. Candidate1 rescales quiet shape with pair-weighted meanN0. Candidate2 anchors quiet ACF at quietN0 and scales only the solar-correlated response. Stored shifts are divided by existing diagonal assignedsigma, not independent z scores or parameter confidence. No production data or fits changed."}))?;
    Ok(())
}
/// Make isolated compact inputs for a controlled subtraction sensitivity refit.
pub fn noise_covariance_inputs(decoded:&Path,input:&Path,diagnostic:&Path,out:&Path)->Result<()> {
    use rayon::prelude::*;
    let audit:serde_json::Value=campaign::load(diagnostic)?;
    let rows=audit["beams"].as_array().unwrap();
    let mut manifest:Manifest=campaign::load(&decoded.join("index.h5"))?;
    manifest.jobs.retain(|j|rows.iter().any(|r|r["time"]==j.start&&r["azimuth_deg"]==j.az&&r["elevation_deg"]==j.el));
    ensure!(manifest.jobs.len()==rows.len(),"covariance diagnostic/manifest mismatch");
    ensure!(!out.exists(),"covariance pilot input already exists");
    std::fs::create_dir_all(out.join("products"))?;
    campaign::save(&out.join("index.h5"),&manifest)?;
    std::fs::copy(input.join("calibration.h5"),out.join("calibration.h5"))?;
    if input.join("calibration_metadata.h5").exists(){std::fs::copy(input.join("calibration_metadata.h5"),out.join("calibration_metadata.h5"))?;}
    std::os::unix::fs::symlink(std::fs::canonicalize(input.join("references"))?,out.join("references"))?;
    std::env::set_var("SYISR_LP480_PULSE_COVARIANCE","1");
    manifest.jobs.par_iter().map(|j|lp480::decode(j,&out.join("products").join(format!("{}.h5",j.id)))).collect::<Result<Vec<_>>>()?;
    background(out,&out.join("background.h5"))?;
    campaign::save(&out.join("sensitivity.h5"),&serde_json::json!({"mode":"pulse-covariance-pilot","note":"Original raw I/Q; unchanged satellite rejection and lag/pulse gating. Across-pulse coherent mean removed with finite-sample covariance correction in10sblocks, assuming independent incoherent fields between16mspulses. Empirical gain and references retained; quiet background recomputed from the lowest20percent of available pilot zenith blocks. The restricted reference and new working weights are pilot limitations; no production campaign replaced."}))?;
    Ok(())
}
pub fn noise_pilot_inputs(input:&Path,diagnostic:&Path,out:&Path,mode:&str)->Result<()> {
    ensure!(matches!(mode,"mean"|"anchored"),"unknown noise sensitivity mode");
    let key=if mode=="mean"{"mean_scaling_minus_current_sigma"}else{"quiet_anchored_slope_minus_current_sigma"};
    let audit:serde_json::Value=campaign::load(diagnostic)?;
    let rows=audit["beams"].as_array().unwrap();
    let mut manifest:Manifest=campaign::load(&input.join("index.h5"))?;
    manifest.jobs.retain(|j|rows.iter().any(|r|r["time"]==j.start&&r["azimuth_deg"]==j.az&&r["elevation_deg"]==j.el));
    ensure!(manifest.jobs.len()==rows.len(),"diagnostic/manifest mismatch");
    ensure!(!out.exists(),"sensitivity input already exists");
    std::fs::create_dir_all(out.join("products"))?;
    campaign::save(&out.join("index.h5"),&manifest)?;
    std::fs::copy(input.join("background.h5"),out.join("background.h5"))?;
    std::fs::copy(input.join("calibration.h5"),out.join("calibration.h5"))?;
    if input.join("calibration_metadata.h5").exists(){std::fs::copy(input.join("calibration_metadata.h5"),out.join("calibration_metadata.h5"))?;}
    std::os::unix::fs::symlink(std::fs::canonicalize(input.join("references"))?,out.join("references"))?;
    for job in &manifest.jobs {
        let row=rows.iter().find(|r|r["time"]==job.start&&r["azimuth_deg"]==job.az&&r["elevation_deg"]==job.el).unwrap();
        let values=row["rows"].as_array().unwrap();
        let mut d:Decoded=campaign::load(&input.join("products").join(format!("{}.h5",job.id)))?;
        let a=d.averaged.as_mut().ok_or_else(||anyhow::anyhow!("compact baseline required"))?;
        ensure!(a.products.len()==values.len(),"sensitivity product count mismatch");
        for (i,(p,v)) in a.products.iter_mut().zip(values).enumerate(){
            ensure!(v["lag_us"].as_u64()==Some((a.lags[i]*10)as u64),"sensitivity lag mismatch");
            ensure!((v["altitude_km"].as_f64().unwrap()-lp480::altitude(d.gates[a.gates[i]].range_km,job.el)).abs()<1e-8,"sensitivity gate mismatch");
            for c in 0..2 {
                let old_sigma=v["assigned_sigma"][c].as_f64().unwrap();
                ensure!((old_sigma-p.sigma[c]).abs()<=1e-10*old_sigma.abs().max(1.),"sensitivity weights mismatch");
                p.value[c]+=v[key][c].as_f64().unwrap()*old_sigma;
            }
        }
        campaign::save(&out.join("products").join(format!("{}.h5",job.id)),&d)?;
    }
    campaign::save(&out.join("sensitivity.h5"),&serde_json::json!({"mode":mode,"note":"Controlled receiver-subtraction sensitivity. Same empirical gain, geometry, gating, weights and reference. Only signed observed lag values differ. No production inputs changed; this is not an adopted receiver calibration."}))?;
    Ok(())
}
/// Cross-products of disjoint pulse means estimate a coherent field without the
/// positive variance bias of squared noisy means. Nothing is subtracted here.
fn coherent_far_acf(frames:&[Vec<num_complex::Complex32>],keep:&[bool])->(Vec<[f64;2]>,Vec<[f64;2]>,[usize;2]) {
    let ns=lp480::NS;let first=ns-160;let last=ns-NL;
    let mut means=[vec![C::default();160],vec![C::default();160]];let mut count=[0usize;2];
    let mut total=vec![C::default();NL+1];let mut used=0usize;
    for(x,ok)in frames.iter().zip(keep){if !ok{continue;}let half=used%2;used+=1;count[half]+=1;
        for k in first..ns{means[half][k-first]+=C::new(x[k].re as f64,x[k].im as f64);}
        for l in 0..=NL{for k in first..last{total[l]+=C::new(x[k].re as f64,x[k].im as f64)*C::new(x[k+l].re as f64,x[k+l].im as f64).conj();}}
    }
    for half in 0..2{for value in &mut means[half]{*value/=count[half].max(1)as f64;}}
    let coherent=(0..=NL).map(|l|{
        let v=(first..last).map(|k|{
            (means[0][k-first]*means[1][k+l-first].conj()+means[1][k-first]*means[0][k+l-first].conj())/2.
        }).sum::<C>()/(last-first)as f64;[v.re,v.im]
    }).collect();
    let total=total.into_iter().map(|v|{let v=v/(used.max(1)*(last-first))as f64;[v.re,v.im]}).collect();
    (total,coherent,count)
}
pub fn noise_coherence(root:&Path,output:&Path,times:&[i64])->Result<()> {
    use std::io::{BufReader,Seek,SeekFrom};
    let manifest:Manifest=campaign::load(&root.join("index.h5"))?;
    let bg:Background=campaign::load(&root.join("background.h5"))?;
    let mut rows=Vec::new();let mut excluded=Vec::new();
    for job in manifest.jobs.iter().filter(|j|j.el>89.&&times.contains(&j.start)) {
        let mut groups=BTreeMap::new();for p in &job.parts{groups.entry(p.block).or_insert_with(Vec::new).push(p);}
        let mut frames=Vec::new();let mut spans=Vec::new();
        for(start,parts)in groups{let begin=frames.len();
            for part in parts{let mut f=BufReader::new(std::fs::File::open(&part.file)?);f.seek(SeekFrom::Start(part.offset))?;
                for _ in 0..part.pulses{let frame=crate::reader::read_frame(&mut f)?.ok_or_else(||anyhow::anyhow!("unexpected EOF in indexed pulse"))?;
                    ensure!(frame.iq.len()==lp480::NS&&frame.header.pulse_width_us==480,"unsupported raw noise layout");frames.push(frame.iq);}}
            spans.push((start,begin,frames.len()));
        }
        let screen=crate::lp480_screen::screen(&frames,lp480::NS);
        for(start,begin,end)in spans{if end-begin<64{continue;}
            let(total,coherent,counts)=coherent_far_acf(&frames[begin..end],&screen.keep[begin..end]);
            if counts.iter().any(|n|*n<=10){
                excluded.push(serde_json::json!({"start":start,"window":job.start,"kept_split":counts,"reason":"Insufficient samples after unchanged satellite rejection"}));
                continue;
            }
            rows.push(serde_json::json!({"start":start,"window":job.start,"kept_split":counts,"total_far_acf":total,"cross_pulse_mean_acf":coherent}));
        }
    }
    ensure!(!rows.is_empty(),"no selected raw zenith observations");
    campaign::save(output,&serde_json::json!({"rows":rows,"excluded_blocks":excluded,"quiet_acf":bg.acf,"lag_us":(0..=NL).map(|l|l*10).collect::<Vec<_>>(),"method":"Original indexed raw I/Q with identical full-window satellite screen. Alternating retained pulses form disjoint mean voltage profiles within each10sblock. Symmetrized cross-mean ACF avoids the positive variance bias of squared sample means if pulse-to-pulse incoherent fields are independent. A nonzero contribution can be coherent interference or instrument offset; not proof of its physical origin. No mean removal, filtering or production modification."}))?;
    Ok(())
}
#[derive(Serialize, Deserialize)]
pub struct BeamFit {
    pub id: String,
    pub azimuth_deg: f64,
    pub elevation_deg: f64,
    pub exposure_s: f64,
    pub input_pulses: usize,
    pub kept_pulses: usize,
    pub spline: Spline,
    pub controls: Vec<Node>,
    pub altitude_km: Vec<f64>,
    pub ne_m3: Vec<f64>,
    pub ti_k: Vec<f64>,
    pub te_k: Vec<f64>,
    pub velocity_m_s: Vec<f64>,
    pub h_fraction: Vec<f64>,
    #[serde(default)]
    pub short_lag_detection_sigma: Vec<f64>,
    #[serde(default)]
    pub temperature_data_supported: Vec<bool>,
    pub raw_reduced_chi_square: f64,
    pub residual_rms_sigma: f64,
    pub measurement_gate: Vec<usize>,
    pub measurement_lag: Vec<usize>,
    pub residual: Vec<[f64; 2]>,
    pub observed: Vec<[f64; 2]>,
    pub predicted: Vec<[f64; 2]>,
    pub assigned_sigma: Vec<[f64; 2]>,
}
#[derive(Serialize, Deserialize)]
pub struct WindowFit {
    pub start_utc_s: i64,
    pub end_utc_s: i64,
    pub shape: Shape,
    pub shared_parameters: [f64; 5],
    pub status: String,
    pub iterations: usize,
    pub normalized_gradient: f64,
    pub objective_history: Vec<f64>,
    pub minimized_objective: f64,
    pub h_temporal_objective: f64,
    pub beams: Vec<BeamFit>,
    pub metadata: serde_json::Value,
}
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
pub fn interpolate(z: &[f64], v: &[f64], x: f64) -> f64 {
    let k = z
        .partition_point(|a| *a <= x)
        .saturating_sub(1)
        .min(z.len() - 2);
    let u = ((x - z[k]) / (z[k + 1] - z[k])).clamp(0., 1.);
    v[k] * (1. - u) + v[k + 1] * u
}
pub fn background(root: &Path, out: &Path) -> Result<Background> {
    let m: Manifest = campaign::load(&root.join("index.h5"))?;
    let mut blocks = vec![];
    let mut covariance_kind=None;
    for j in &m.jobs {
        if j.el < 89. {
            continue;
        }
        let d: Decoded = campaign::load(&root.join("products").join(format!("{}.h5", j.id)))?;
        let kind=d.schema.contains("pulse-covariance");
        ensure!(covariance_kind.is_none_or(|old|old==kind),"mixed coherent/raw and pulse-covariance references");
        covariance_kind=Some(kind);
        for b in d.blocks {
            if b.kept >= 100 && b.noise_pairs[0] > 0 {
                blocks.push((b.noise[0][0] / b.noise_pairs[0] as f64, b));
            }
        }
    }
    ensure!(blocks.len() > 20, "insufficient zenith background blocks");
    blocks.sort_by(|a, b| a.0.total_cmp(&b.0));
    let take = (blocks.len() / 5).max(20);
    let mut acf = vec![[0.; 2]; NL + 1];
    let mut sigma = acf.clone();
    for l in 0..=NL {
        let vals: Vec<_> = blocks[..take]
            .iter()
            .filter(|(_, b)| b.noise_pairs[l] > 0)
            .map(|(_, b)| {
                [
                    b.noise[l][0] / b.noise_pairs[l] as f64,
                    b.noise[l][1] / b.noise_pairs[l] as f64,
                ]
            })
            .collect();
        for c in 0..2 {
            let mean = vals.iter().map(|x| x[c]).sum::<f64>() / vals.len() as f64;
            acf[l][c] = mean;
            sigma[l][c] = (vals.iter().map(|x| (x[c] - mean).powi(2)).sum::<f64>()
                / (vals.len() * (vals.len() - 1)) as f64)
                .sqrt();
        }
    }
    let b=Background{acf,sigma,blocks:take,pulse_covariance:covariance_kind.unwrap_or(false),variable_response:vec![],variable_response_sigma:vec![],method:"Lower 20% power of screened zenith far-range 10 s blocks across campaign; common complex quiet-background reference, subtracted before finite-pulse response. Possible residual plasma in reference is not ruled out; it is not interpreted as a signal receiver FIR.".into()};
    campaign::save(out, &b)?;
    Ok(b)
}
fn one() -> f64 {
    1.
}
#[derive(Serialize, Deserialize)]
pub struct Averaged {
    #[serde(default = "one")]
    pub background_scale: f64,
    #[serde(default)]
    pub background_scale_sem: f64,
    pub products: Vec<Product>,
    pub gates: Vec<usize>,
    pub lags: Vec<usize>,
    pub input_pulses: usize,
    pub kept_pulses: usize,
    pub range_doppler_raw: Vec<f64>,
    pub range_doppler_pulses: usize,
    pub background_acf: Vec<[f64; 2]>,
}
pub fn pulse_counts(d: &Decoded) -> (usize, usize) {
    if let Some(a) = &d.averaged {
        (a.input_pulses, a.kept_pulses)
    } else {
        (
            d.blocks.iter().map(|b| b.pulses).sum(),
            d.blocks.iter().map(|b| b.kept).sum(),
        )
    }
}
pub fn compact(root: &Path, out: &Path) -> Result<()> {
    std::fs::create_dir_all(out.join("products"))?;
    let m: Manifest = campaign::load(&root.join("index.h5"))?;
    let b: Background = campaign::load(&root.join("background.h5"))?;
    campaign::save(&out.join("index.h5"), &m)?;
    campaign::save(&out.join("background.h5"), &b)?;
    for j in &m.jobs {
        let mut d: Decoded = campaign::load(&root.join("products").join(format!("{}.h5", j.id)))?;
        validate_fit_receiver(&d.schema, &b)?;
        let (p, g, l) = observations(&d, &b);
        let (input, kept) = pulse_counts(&d);
        let len = d.blocks.first().map_or(0, |a| a.range_doppler_raw.len());
        let mut rd = vec![0.; len];
        let mut n = 0;
        for block in &d.blocks {
            ensure!(block.range_doppler_raw.len() == len, "RD dimensions");
            let count = block.range_doppler_pulses;
            n += count;
            for (i, v) in rd.iter_mut().enumerate() {
                *v += block.range_doppler_raw[i] * count as f64;
            }
        }
        if n > 0 {
            rd.iter_mut().for_each(|v| *v /= n as f64);
        }
        let (background_scale, background_scale_sem) = noise_scale(&d, &b);
        d.averaged = Some(Averaged {
            background_scale,
            background_scale_sem,
            products: p,
            gates: g,
            lags: l,
            input_pulses: input,
            kept_pulses: kept,
            range_doppler_raw: rd,
            range_doppler_pulses: n,
            background_acf: b.acf.clone(),
        });
        d.blocks.clear();
        campaign::save(&out.join("products").join(format!("{}.h5", j.id)), &d)?;
    }
    Ok(())
}
pub struct Prepared {
    pub decoded: Decoded,
    pub spline: Spline,
    pub initial: Vec<Node>,
    pub problem: Problem,
    pub gate: Vec<usize>,
    pub lag: Vec<usize>,
}
pub fn noise_scale(d: &Decoded, b: &Background) -> (f64, f64) {
    if let Some(a) = &d.averaged {
        return (a.background_scale, a.background_scale_sem);
    }
    let mut values = d
        .blocks
        .iter()
        .filter(|x| x.noise_pairs[0] > 0)
        .map(|x| x.noise[0][0] / x.noise_pairs[0] as f64)
        .filter(|x| x.is_finite() && *x > 0.)
        .collect::<Vec<_>>();
    if values.is_empty() {
        return (1., 0.);
    }
    let center = median(&mut values);
    let mut deviations = values
        .iter()
        .map(|v| (v - center).abs())
        .collect::<Vec<_>>();
    (
        center / b.acf[0][0],
        1.2533 * 1.4826 * median(&mut deviations) / (values.len() as f64).sqrt() / b.acf[0][0],
    )
}
pub(crate) fn observations(d: &Decoded, b: &Background) -> (Vec<Product>, Vec<usize>, Vec<usize>) {
    if let Some(a) = &d.averaged {
        return (a.products.clone(), a.gates.clone(), a.lags.clone());
    }
    let (scale, scale_sem) = noise_scale(d, b);
    let covariance = d.schema.contains("v4-pulse-covariance");
    assert!(!covariance||b.pulse_covariance,"pulse covariance requires a covariance background reference");
    let affine=!b.variable_response.is_empty();
    assert!(!affine||(b.variable_response.len()==NL+1&&b.variable_response_sigma.len()==NL+1),"incomplete variable-noise calibration");
    let mut p = vec![];
    let mut gs = vec![];
    let mut ls = vec![];
    for (g, gate) in d.gates.iter().enumerate() {
        for l in 1..=NL {
            if gate.index < l {
                continue;
            }
            let j = g * NL + l - 1;
            let bs: Vec<_> = d.blocks.iter().filter(|a| a.counts[j] > 0 && (!covariance || a.noise_pairs[0]>0)).collect();
            if bs.len() < 3 {
                continue;
            }
            let n = bs.iter().map(|a| a.counts[j]).sum::<usize>() as f64;
            let mut mean = [0.; 2];
            let mut sigma = [0.; 2];
            for c in 0..2 {
                if covariance {
                    // Track continuum changes with the very same retained
                    // blocks/pulse weights as this gate/lag. The pulse-coherent
                    // mean has already been removed from signal AND reference.
                    let values=bs.iter().map(|a|{
                        let k=a.counts[j] as f64;
                        let local=a.noise[0][0]/a.noise_pairs[0] as f64/b.acf[0][0];
                        let background=if affine {b.acf[l][c]+(local-1.)*b.acf[0][0]*b.variable_response[l][c]}else{local*b.acf[l][c]};
                        (k,a.sums[j][c]/k-background,local)
                    }).collect::<Vec<_>>();
                    mean[c]=values.iter().map(|(k,v,_)|k*v).sum::<f64>()/n;
                    let reference_scale=values.iter().map(|(k,_,s)|k*s).sum::<f64>()/n;
                    let variance=values.iter().map(|(k,v,_)|k*(v-mean[c]).powi(2)).sum::<f64>()/((bs.len()-1)as f64*n);
                    let reference_variance=if affine {
                        // Conservative bound for unknown reference-lag versus
                        // reference-zero-lag error correlation; response errors
                        // are shared calibration errors, not independent pixels.
                        (b.sigma[l][c]+b.variable_response[l][c].abs()*b.sigma[0][0]).powi(2)
                            +((reference_scale-1.)*b.acf[0][0]*b.variable_response_sigma[l][c]).powi(2)
                    }else{(reference_scale*b.sigma[l][c]).powi(2)};
                    sigma[c]=(variance+reference_variance).sqrt().max(b.acf[0][0].abs()*1e-5);
                    continue;
                }
                mean[c] = bs.iter().map(|a| a.sums[j][c]).sum::<f64>() / n;
                let var = bs
                    .iter()
                    .map(|a| {
                        let k = a.counts[j] as f64;
                        k * (a.sums[j][c] / k - mean[c]).powi(2)
                    })
                    .sum::<f64>()
                    / ((bs.len() - 1) as f64 * n);
                sigma[c] =
                    (var + (scale * b.sigma[l][c]).powi(2) + (scale_sem * b.acf[l][c]).powi(2))
                        .sqrt()
                        .max(b.acf[0][0].abs() * 1e-5);
                mean[c] -= scale * b.acf[l][c];
            }
            p.push(Product { value: mean, sigma });
            gs.push(g);
            ls.push(l);
        }
    }
    (p, gs, ls)
}
/// Curvature of the evaluated profiles, integrated on a physical altitude grid.
/// This avoids treating cubic-spline coefficients as altitude samples, and keeps
/// regularization independent of the number of fine native source cells.
fn profile_curvature_priors(s: &Spline, elevation_deg: f64) -> Vec<CoordinatePrior> {
    let top = *s.knots.last().unwrap();
    let mut priors = Vec::new();
    let h = 2.5;
    let dz = 5.;
    let mut z = 100. + h;
    while z <= top - h {
        let length = (72. * elevation_deg.to_radians().sin())
            .max(45.) + 0.06 * (z - 400f64).max(0.);
        let mut curvature = BTreeMap::<usize, f64>::new();
        for (at, factor) in [(z - h, 1.), (z, -2.), (z + h, 1.)] {
            for (k, weight) in s.weights(at) {
                *curvature.entry(k).or_default() += factor * weight / (h * h);
            }
        }
        let scale = length * length * (dz / length).sqrt();
        // SYISR_LP480_NO_VELOCITY_CURVATURE=1 leaves the velocity profile
        // unregularized in altitude (waveform comparison against the AC fits).
        let fields = if std::env::var_os("SYISR_LP480_NO_VELOCITY_CURVATURE").is_some() { 3 } else { 4 };
        for (field, sigma) in [0.35, 0.15, 0.20, 0.025].into_iter().enumerate().take(fields) {
            priors.push(CoordinatePrior {
                coefficients: curvature.iter().filter(|(_, w)| w.abs() > 1e-14)
                    .map(|(k, w)| (6 * k + field, w * scale)).collect(),
                mean: 0., sigma, delta: 30.,
            });
        }
        z += dz;
    }
    priors
}

/// Soft log(Te/Ti) prior on evaluated spline profiles in the dark topside.
fn night_temperature_priors(
    spline: &Spline,
    elevation_deg: f64,
    solar_elevation_deg: f64,
) -> Vec<CoordinatePrior> {
    const EARTH_RADIUS_KM: f64 = 6371.;
    const GROUND_SITE_ALTITUDE_KM: f64 = 0.;
    const STEP_KM: usize = 25;
    const ALTITUDE_RAMP_KM: f64 = 250.;
    const TWILIGHT_RAMP_DEG: f64 = 4.;
    const LOG_RATIO_SIGMA: f64 = 0.20;
    let top = *spline.knots.last().unwrap();
    (575..top.floor() as usize)
        .step_by(STEP_KM)
        .filter_map(|height| {
            let z = height as f64;
            let altitude_weight = ((z - 550.) / ALTITUDE_RAMP_KM).clamp(0., 1.);
            // First-order spherical Earth shadow at the scatter altitude.
            // The per-beam horizontal displacement expands the terminator taper.
            let dip = (EARTH_RADIUS_KM / (EARTH_RADIUS_KM + z)).acos().to_degrees();
            let horizontal_offset = (z - GROUND_SITE_ALTITUDE_KM)
                / elevation_deg.to_radians().tan().abs();
            let uncertainty_deg = (horizontal_offset / EARTH_RADIUS_KM).to_degrees();
            let darkness = ((-solar_elevation_deg - dip - uncertainty_deg)
                / TWILIGHT_RAMP_DEG).clamp(0., 1.);
            let weight = altitude_weight * darkness * STEP_KM as f64 / 100.;
            (weight > 0.).then(|| CoordinatePrior {
                coefficients: spline.weights(z).iter().flat_map(|&(k, w)| {
                    [(6 * k + 1, -w), (6 * k + 2, w)]
                }).collect(),
                mean: 0.,
                sigma: LOG_RATIO_SIGMA / weight.sqrt(),
                delta: 3.,
            })
        })
        .collect()
}

pub fn prepare(
    d: Decoded,
    r: &Reference,
    b: &Background,
    gain: f64,
    prior: &[BeamFit],
) -> Result<Prepared> {
    validate_fit_receiver(&d.schema, &b)?;
    let top = lp480::beam_top_km(&d.job);
    let s = Spline::model_to(top as f64);
    let zc = s.controls();
    let products = observations(&d, b);
    ensure!(products.0.len() > 100, "insufficient products");
    let mut initial = zc
        .iter()
        .map(|z| Node {
            power_adu2: interpolate(&r.altitude_km, &r.ne_m3, *z).max(1e8) / 1e11,
            ti_k: interpolate(&r.altitude_km, &r.ti_k, *z).clamp(150., 6000.),
            te_k: interpolate(&r.altitude_km, &r.te_k, *z).clamp(150., 12000.),
            velocity_m_s: 0.,
            h_fraction: 0.,
            he_fraction: 0.,
            o_fraction: 1.,
        })
        .collect::<Vec<_>>();
    let q = Shape::encode(1000., 100.);
    initial[0].h_fraction = q[0];
    initial[1].h_fraction = q[1];
    initial[2].he_fraction = 0.;
    initial[3].he_fraction = 0.3;
    initial[4].he_fraction = 0.4;
    if let Some(previous) = prior.first() {
        ensure!(
            previous.spline.knots.len() == s.knots.len()
                && previous
                    .spline
                    .knots
                    .iter()
                    .zip(&s.knots)
                    .all(|(a, b)| (a - b).abs() < 1e-9)
                && previous.controls.len() == s.count(),
            "temporal grid changed"
        );
        initial = previous.controls.clone();
    }
    let mut priors = vec![];
    for previous in prior {
        let x = coupled::encode(&previous.controls);
        for k in 0..zc.len() {
            for c in 0..4 {
                priors.push(CoordinatePrior {
                    coefficients: vec![(6 * k + c, 1.)],
                    mean: x[6 * k + c],
                    sigma: 2. * [0.7, 0.4, 0.5, 0.2][c],
                    delta: 1.5,
                });
            }
        }
    }
    // Smooth in altitude at a scale comparable with pulse resolution, increasing aloft.
    if std::env::var_os("SYISR_LP480_PROFILE_CURVATURE").is_some() {
        priors.extend(profile_curvature_priors(&s, d.job.el));
    } else {
    for k in 1..zc.len() - 1 {
        let a = zc[k] - zc[k - 1];
        let c = zc[k + 1] - zc[k];
        let length = 30. + 0.05 * (zc[k] - 400.).max(0.);
        let w = [2. / (a * (a + c)), -2. / (a * c), 2. / (c * (a + c))];
        for f in 0..4 {
            priors.push(CoordinatePrior {
                coefficients: (0..3)
                    .map(|i| (6 * (k + i - 1) + f, w[i] * length * length))
                    .collect(),
                mean: 0.,
                sigma: [1., 0.5, 0.5, 0.25][f],
                delta: 3.,
            });
        }
    }
    }
    if std::env::var_os("SYISR_TOPSIDE_TEMPERATURE_SLOPE").is_some() {
        // A soft gradient anchors weak topside temperatures to the measured
        // lower-F profile, without imposing IRI temperatures or hard clipping.
        for k in 0..zc.len() - 1 {
            if zc[k + 1] <= 400. {
                continue;
            }
            let dz = (zc[k + 1] - zc[k]) / 100.;
            for (field, sigma) in [(1, 0.20), (2, 0.30)] {
                priors.push(CoordinatePrior {
                    coefficients: vec![(6 * k + field, -1.), (6 * (k + 1) + field, 1.)],
                    mean: 0.,
                    sigma: sigma * dz,
                    delta: 3.,
                });
            }
        }
    }
    if let Ok(solar_elevation) = std::env::var("SYISR_LP480_NIGHT_TE_TI_SUN_ELEVATION_DEG") {
        let solar_elevation: f64 = solar_elevation.parse()?;
        ensure!((-90. ..=90.).contains(&solar_elevation), "invalid pilot solar elevation");
        priors.extend(night_temperature_priors(&s, d.job.el, solar_elevation));
    }
    let shape = Arc::new(r.shape.clone());
    let mut cells = vec![];
    let mut cache = BTreeMap::<i64, Arc<Theory>>::new();
    let nf = 201;
    let frequency: Vec<_> = (0..nf).map(|i| -50000. + i as f64 * 500.).collect();
    let year = lp480::decimal_year(d.job.start)?;
    let finite_beam = crate::sanya::config::configured_model()?.is_some();
    for zz in (50..top + 100).step_by(5) {
        let z = zz as f64 + 2.5;
        let edge = [
            2. * lp480::range(zz as f64, d.job.el) / C_KM,
            2. * lp480::range(zz as f64 + 5., d.job.el) / C_KM,
        ];
        let rr = lp480::range(z, d.job.el);
        let legacy_bucket = if z < 300. {
            (z / 15.).round() as i64 * 15
        } else {
            (z / 50.).round() as i64 * 50
        };
        let near = finite_beam && Theory::beam_field_at_year(rr, d.job.az, d.job.el, year)?.1 < 4.5;
        let evaluation_height = if near { z } else { legacy_bucket as f64 };
        let bucket = evaluation_height.to_bits() as i64;
        let theory = if let Some(t) = cache.get(&bucket) {
            t.clone()
        } else {
            let mut t = Theory::from_beam_at_year(
                lp480::range(evaluation_height, d.job.el),
                d.job.az,
                d.job.el,
                500.,
                lp480::decimal_year(d.job.start)?,
            )?;
            let heavy: Vec<_> = (0..4)
                .map(|c| {
                    interpolate(
                        &r.altitude_km,
                        &r.heavy_fractions.iter().map(|v| v[c]).collect::<Vec<_>>(),
                        evaluation_height,
                    )
                })
                .collect();
            t.heavy_ion_fractions = heavy.try_into().unwrap();
            let t = Arc::new(t);
            cache.insert(bucket, t.clone());
            t
        };
        let mut terms = vec![];
        for (m, (&g, &l)) in products.1.iter().zip(&products.2).enumerate() {
            let w = lp480::weight(&d.gates[g], l, d.job.front_us, edge);
            if w <= 0. {
                continue;
            }
            let kernel = frequency
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    C::from_polar(
                        w * 500. * if i == 0 || i + 1 == nf { 0.5 } else { 1. },
                        -std::f64::consts::TAU * f * l as f64 * DT,
                    )
                })
                .collect();
            terms.push(Term {
                reuse: Some((l, w)),
                measurement: m,
                kernel,
            });
        }
        if !terms.is_empty() {
            cells.push(Cell {
                theory,
                shape_density_m3: None,
                density_calibration: Some((gain, rr, spline::h_weight(z))),
                knot_weights: s.weights(z),
                h_knot_weights: None,
                composition: Some((shape.clone(), z)),
                terms,
            });
        }
    }
    let (noise_gain, _) = noise_scale(&d, b);
    let covariance = d.schema.contains("v4-pulse-covariance");
    let bg = products
        .2
        .iter()
        .map(|l| if covariance {C::default()} else {C::new(noise_gain * b.acf[*l][0], noise_gain * b.acf[*l][1])})
        .collect();
    let problem = Problem {
        coordinate_priors: priors,
        frequency_hz: frequency,
        radar_frequency_hz: crate::theory::radar_frequency_hz(),
        shape_density_m3: 5e11,
        cells,
        products: products.0,
        knot_count: s.count(),
        background_basis: bg,
        background_sigma: 0.01,
    };
    Ok(Prepared {
        decoded: d,
        spline: s,
        initial,
        problem,
        gate: products.1,
        lag: products.2,
    })
}
pub fn sample(s: &Spline, n: &[Node], shape: &Shape, q: [f64; 5], z: f64) -> [f64; 5] {
    let x = coupled::encode(n);
    let mut a = [0.; 4];
    for (k, w) in s.weights(z) {
        for f in 0..4 {
            a[f] += x[6 * k + f] * w;
        }
    }
    [
        a[0].exp() * 1e11,
        a[1].exp() * 1000.,
        a[2].exp() * 1000.,
        a[3] * 1000.,
        shape.evaluate(z, [q[0], q[1]]).0 * spline::h_weight(z),
    ]
}
/// Reproject an earlier profile as an initialization, never as new measurements.
pub fn project_initial(old: &BeamFit, s: &Spline) -> Result<Vec<Node>> {
    project_controls(&old.spline, &old.controls, s)
}
fn project_controls(old_s: &Spline, old_nodes: &[Node], s: &Spline) -> Result<Vec<Node>> {
    let z = s.controls();
    let n = z.len();
    let x = coupled::encode(old_nodes);
    let mut a = nalgebra::DMatrix::<f64>::zeros(n, n);
    let mut y = nalgebra::DMatrix::<f64>::zeros(n, 4);
    for (i, z) in z.iter().enumerate() {
        for (k, w) in s.weights(*z) {
            a[(i, k)] = w;
        }
        for (k, w) in old_s.weights(*z) {
            for f in 0..4 {
                y[(i, f)] += w * x[6 * k + f];
            }
        }
    }
    let c = a
        .lu()
        .solve(&y)
        .ok_or_else(|| anyhow::anyhow!("singular warm-start projection"))?;
    let mut nodes = (0..n)
        .map(|i| Node {
            power_adu2: c[(i, 0)].exp(),
            ti_k: (1000. * c[(i, 1)].exp()).clamp(150., 6000.),
            te_k: (1000. * c[(i, 2)].exp()).clamp(150., 12000.),
            velocity_m_s: (1000. * c[(i, 3)]).clamp(-2000., 2000.),
            h_fraction: 0.,
            he_fraction: 0.,
            o_fraction: 1.,
        })
        .collect::<Vec<_>>();
    nodes[0].h_fraction = old_nodes[0].h_fraction;
    nodes[1].h_fraction = old_nodes[1].h_fraction;
    for k in 2..5 {
        nodes[k].he_fraction = old_nodes[k].he_fraction;
    }
    Ok(nodes)
}
/// Preserve the validated collisionless-electron aspect guard over the full pulse support.
pub fn minimum_aspect(j: &lp480::Job) -> Result<f64> {
    let mut minimum = 90f64;
    for zz in (50..lp480::beam_top_km(j) + 100).step_by(5) {
        let z = zz as f64 + 2.5;
        let bucket = if z < 300. {
            (z / 15.).round() * 15.
        } else {
            (z / 50.).round() * 50.
        };
        let (_, angle) = Theory::beam_field_at_year(
            lp480::range(bucket, j.el),
            j.az,
            j.el,
            lp480::decimal_year(j.start)?,
        )?;
        minimum = minimum.min(angle);
    }
    Ok(minimum)
}
fn nearest_initial(dir:&Path,time:i64)->Result<Option<std::path::PathBuf>> {
    let mut choices=Vec::new();
    for p in std::fs::read_dir(dir)?{let p=p?.path();if p.extension().is_some_and(|x|x=="h5"){if let Some(t)=p.file_stem().and_then(|s|s.to_str()).and_then(|s|s.parse::<i64>().ok()){choices.push(((t-time).unsigned_abs(),t>time,p));}}}
    choices.sort_by(|a,b|(a.0,a.1).cmp(&(b.0,b.1)));Ok(choices.into_iter().next().map(|x|x.2))
}
fn time_neighbor_paths(previous:Option<&Path>,context:Option<&Path>,time:i64)->Vec<std::path::PathBuf>{
    [time-1800,time+1800].into_iter().filter_map(|t|{
        let primary=previous.map(|p|p.join(format!("{t}.h5"))).filter(|p|p.exists());
        let external=if t<time {context.and_then(|p|[1800,3600].into_iter().filter_map(|gap|{
            let candidate=time-gap;
            (candidate.div_euclid(86400)<time.div_euclid(86400)).then(||p.join(format!("{candidate}.h5"))).filter(|p|p.exists())
        }).next())}else{None};
        primary.or(external)
    }).collect()
}
pub fn fit(
    root: &Path,
    time: i64,
    out: &Path,
    previous: Option<&Path>,
    iterations: usize,
) -> Result<()> {
    let manifest: Manifest = campaign::load(&root.join("index.h5"))?;
    let reference: Reference = campaign::load(&root.join("references").join(format!("{time}.h5")))?;
    let bg: Background = campaign::load(&root.join("background.h5"))?;
    let gains: BTreeMap<String, f64> = campaign::load(&root.join("calibration.h5"))?;
    let model = crate::sanya::config::configured_model()?;
    let calibration_meta = root.join("calibration_metadata.h5");
    if model.is_some() || calibration_meta.exists() {
        let meta: serde_json::Value = campaign::load(&calibration_meta)?;
        ensure!(meta["brownian"] == serde_json::to_value(&model)?
            && meta["raw_delay_us"].as_f64().unwrap_or(0.) == manifest.raw_delay_us
            && meta["radar_hz"].as_f64().map_or(model.is_none(), |hz| hz == crate::theory::radar_frequency_hz()),
            "recompute LP480 gain with the selected scattering model and carrier");
    }
    let jobs: Vec<_> = manifest.jobs.iter().filter(|j| j.start == time).collect();
    let mut neighbors = vec![];
    let fixed_context=std::env::var("SYISR_FIXED_TIME_CONTEXT").ok();
    let first_measured=manifest.jobs.iter().map(|j|j.start).min();
    let boundary_context=fixed_context.as_deref().filter(|_|first_measured==Some(time));
    for p in time_neighbor_paths(previous,boundary_context.map(Path::new),time){neighbors.push(campaign::load::<WindowFit>(&p)?);}
    let mut own_previous = None;
    if let Some(dir) = previous {
        let p = dir.join(format!("{time}.h5"));
        if p.exists() {
            own_previous = Some(campaign::load::<WindowFit>(&p)?);
        }
    }
    if own_previous.is_none() {
        if let Ok(dir) = std::env::var("SYISR_INITIAL_PROFILE_DIR") {
            let exact=Path::new(&dir).join(format!("{time}.h5"));
            let p=if exact.exists(){Some(exact)}else if std::env::var_os("SYISR_NEAREST_INITIAL_PROFILE").is_some(){nearest_initial(Path::new(&dir),time)?}else{None};
            if let Some(p)=p {
                own_previous = Some(campaign::load::<WindowFit>(&p)?);
            }
        }
    }
    let stabilized_previous = own_previous.as_ref().is_some_and(|w| {
        w.metadata["topside_temperature_gradient_prior"]
            .as_str()
            .is_some_and(|s| s != "off")
            && w.metadata["fit_top_altitude_km"].as_u64().unwrap_or(1400)
                == lp480::configured_top_km() as u64
    });
    let mut prep = vec![];
    let mut unsupported_beams = vec![];
    for j in jobs {
        if !gains.contains_key(&format!("{:.2}-{:.2}", j.az, j.el)) {
            let aspect = minimum_aspect(j)?;
            unsupported_beams.push(serde_json::json!({"azimuth_deg":j.az,"elevation_deg":j.el,"minimum_aspect_deg":aspect,"reason":if aspect<=3. && crate::sanya::config::configured_model()?.is_none(){"Finite-pulse support approaches within3degrees of perpendicular B; collisionless model not validated"}else{"No supported empirical density calibration"}}));
            continue;
        }
        let d: Decoded = campaign::load(&root.join("products").join(format!("{}.h5", j.id)))?;
        if let Some(a) = &d.averaged {
            ensure!(
                a.background_acf == bg.acf,
                "compact likelihood background mismatch"
            );
        }
        if d.averaged
            .as_ref()
            .map_or(d.blocks.len() < 3, |a| a.products.len() < 100)
        {
            unsupported_beams.push(serde_json::json!({
                "azimuth_deg": j.az, "elevation_deg": j.el,
                "blocks": d.blocks.len(),
                "products": d.averaged.as_ref().map(|a| a.products.len()),
                "reason": "Insufficient observations after screening"
            }));
            continue;
        }
        let key = format!("{:.2}-{:.2}", j.az, j.el);
        let prior = neighbors
            .iter()
            .filter_map(|n| {
                n.beams
                    .iter()
                    .find(|b| format!("{:.2}-{:.2}", b.azimuth_deg, b.elevation_deg) == key)
            })
            .map(|x| clone_beam(x))
            .collect::<Vec<_>>();
        let mut prepared = prepare(d, &reference, &bg, gains[&key], &prior)?;
        if let Some(w) = &own_previous {
            if let Some(b) = w
                .beams
                .iter()
                .find(|b| format!("{:.2}-{:.2}", b.azimuth_deg, b.elevation_deg) == key)
            {
                prepared.initial = if b.spline.knots == prepared.spline.knots {
                    b.controls.clone()
                } else {
                    project_initial(b, &prepared.spline)?
                };
            }
        }
        if let Some(dir) = std::env::var("SYISR_WARMSTART_DIR").ok().filter(|_| own_previous.is_none()) {
            let cp = Path::new(&dir).join(format!("{time}.checkpoint.h5"));
            if cp.exists() {
                let v: serde_json::Value = campaign::load(&cp)?;
                let nodes: Vec<Vec<Node>> = serde_json::from_value(v["nodes"].clone())?;
                let position = prep.len();
                ensure!(
                    position < nodes.len() && nodes[position].len() == prepared.initial.len(),
                    "warm-start dimensions"
                );
                prepared.initial = nodes[position].clone();
            }
        }
        if std::env::var_os("SYISR_LP480_FIT_HELIUM").is_some()
            && prepared.initial[2].he_fraction <= 1e-8
        {
            let seed = crate::h_transition::helium_encode(0.08, 800., 140.);
            for (node, q) in prepared.initial[2..5].iter_mut().zip(seed) {
                node.he_fraction = q;
                node.o_fraction = 1. - node.h_fraction - q;
            }
        }
        prep.push(prepared);
    }
    if prep.is_empty() {
        return Err(NoSupportedBeamFits(time, unsupported_beams).into());
    }
    let z: Vec<_> = (550..=lp480::configured_top_km())
        .step_by(100)
        .map(|x| x as f64)
        .collect();
    let temporal = Temporal {
        altitude_km: z.clone(),
        sigma_per_30min: {
            let sigma: f64 = std::env::var("SYISR_LP480_H_TIME_SIGMA")
                .unwrap_or_else(|_| "0.15".into()).parse()?;
            ensure!(sigma.is_finite() && (0.025..=0.5).contains(&sigma), "invalid H temporal process scale");
            sigma
        },
        neighbors: neighbors
            .iter()
            .map(|n| TimeNeighbor {
                separation_s: (time - n.start_utc_s).abs() as f64,
                h_fraction: z
                    .iter()
                    .map(|z| {
                        n.shape
                            .evaluate(*z, [n.shared_parameters[0], n.shared_parameters[1]])
                            .0
                    })
                    .collect(),
            })
            .collect(),
    };
    let refs: Vec<_> = prep.iter().map(|p| &p.problem).collect();
    let seeds: Vec<_> = prep.iter().map(|p| p.initial.clone()).collect();
    std::fs::create_dir_all(out)?;
    let checkpoint = out.join(format!("{time}.checkpoint.h5"));
    let solver = if std::env::var_os("SYISR_LBFGS").is_some() {
        sharedcomposition::solve_lbfgs
    } else {
        sharedcomposition::solve_checkpointed
    };
    let mut multistart_report = vec![];
    // A saturated transition can have nearly zero derivatives even when its
    // neighbors support appreciable H. Test a different basin, not an imposed
    // interpolated answer. Both candidates retain all signed lag observations.
    if std::env::var_os("SYISR_LP480_H_NEIGHBOR_START").is_some()
        && neighbors.len() == 2 && !checkpoint.exists()
    {
        let current_q = [seeds[0][0].h_fraction, seeds[0][1].h_fraction];
        let dip = z.iter().map(|height| {
            let neighbor_mean = neighbors.iter().map(|n| n.shape.evaluate(*height,
                [n.shared_parameters[0], n.shared_parameters[1]]).0).sum::<f64>() / 2.;
            neighbor_mean - reference.shape.evaluate(*height,current_q).0
        }).fold(0f64,f64::max);
        if dip > 0.15 {
            let mut alternative = seeds.clone();
            let q = [0,1].map(|i| neighbors.iter().map(|n|n.shared_parameters[i]).sum::<f64>() / 2.);
            for nodes in &mut alternative { nodes[0].h_fraction=q[0]; nodes[1].h_fraction=q[1]; }
            let mut best = f64::INFINITY;
            let mut selected = None;
            for (i,candidate) in [seeds.clone(),alternative].iter().enumerate() {
                let file = out.join(format!("{time}.temporal-seed-{i}.checkpoint.h5"));
                let solution = solver(&refs,candidate,Arc::new(reference.shape.clone()),Some(&temporal),100,Some(&file))?;
                let cost = solution.robust_objective + solution.temporal_objective;
                multistart_report.push(serde_json::json!({"temporal_seed":i,"penalized_objective":cost,"status":solution.status,"initial_neighbor_dip":dip}));
                if cost < best { best=cost; selected=Some(file); }
            }
            std::fs::copy(selected.unwrap(),&checkpoint)?;
        }
    }
    // A small local gradient at a saturated H sigmoid is not evidence that an
    // inherited near-zero basin is globally preferred by this window's data.
    let inherited_h_saturated = stabilized_previous
        && reference.shape.evaluate(1400., [seeds[0][0].h_fraction,seeds[0][1].h_fraction]).0 < 0.01
        && reference.shape.evaluate(lp480::configured_top_km() as f64,
            [seeds[0][0].h_fraction,seeds[0][1].h_fraction]).0 < 0.05;
    if std::env::var_os("SYISR_MULTISTART").is_some()
        && (!stabilized_previous || inherited_h_saturated)
        && !checkpoint.exists()
    {
        let mut cooled = seeds.clone();
        for (nodes, p) in cooled.iter_mut().zip(&prep) {
            let weights = p.spline.weights(450.);
            let anchor = |field: usize| {
                let x = coupled::encode(nodes);
                weights
                    .iter()
                    .map(|(k, w)| w * x[6 * k + field])
                    .sum::<f64>()
            };
            let ti = (anchor(1)).exp() * 1000.;
            let te = (anchor(2)).exp() * 1000.;
            let velocity = anchor(3) * 1000.;
            for (node, z) in nodes.iter_mut().zip(p.spline.controls()) {
                if z > 450. {
                    node.ti_k = ti * (z / 450.).powf(0.25);
                    node.te_k = te * (z / 450.).powf(0.4);
                    node.velocity_m_s = velocity;
                }
            }
        }
        let mut best_cooled = None;
        let mut best_score = f64::INFINITY;
        for center in [650., 800., 1000., 1250., 1550., 1800.] {
            for width in [60., 150., 300.] {
                let q = Shape::encode(center, width);
                let mut candidate = cooled.clone();
                for b in &mut candidate {
                    b[0].h_fraction = q[0];
                    b[1].h_fraction = q[1];
                }
                let cost = sharedcomposition::objective_at(
                    &refs,
                    &candidate,
                    &reference.shape,
                    Some(&temporal),
                )?;
                if cost < best_score {
                    best_score = cost;
                    best_cooled = Some(candidate);
                }
            }
        }
        let mut candidates = vec![seeds.clone(), best_cooled.unwrap()];
        if inherited_h_saturated {
            // Test broad, interior transitions independently, rather than
            // screening them only at unoptimized nuisance temperatures.
            for (center,width,cool) in [(1000.,150.,false),(1000.,150.,true),(1400.,250.,true)] {
                let mut candidate=if cool {cooled.clone()} else {seeds.clone()};
                let q=Shape::encode(center,width);
                for nodes in &mut candidate {nodes[0].h_fraction=q[0];nodes[1].h_fraction=q[1];}
                candidates.push(candidate);
            }
        }
        let mut best = f64::INFINITY;
        let mut chosen = None;
        for (i, candidate) in candidates.iter().enumerate() {
            let file = out.join(format!("{time}.seed-{i}.checkpoint.h5"));
            let solution = solver(
                &refs,
                candidate,
                Arc::new(reference.shape.clone()),
                Some(&temporal),
                100,
                Some(&file),
            )?;
            let cost = solution.robust_objective + solution.temporal_objective;
            multistart_report.push(serde_json::json!({"seed":if i==0{"previous model"}else if i==1{"lower-F anchored temperature plus H initialization grid"}else{"interior H basin check"},"inherited_h_saturated":inherited_h_saturated,"penalized_objective":cost,"status":solution.status,"shared_parameters":solution.shared}));
            if cost < best {
                best = cost;
                chosen = Some(file);
            }
        }
        std::fs::copy(chosen.unwrap(), &checkpoint)?;
    }
    let sol = solver(
        &refs,
        &seeds,
        Arc::new(reference.shape.clone()),
        Some(&temporal),
        iterations,
        Some(&checkpoint),
    )?;
    let mut beams = vec![];
    let mut data_component = 0.;
    let mut spatial_component = 0.;
    let mut profile_temporal_component = 0.;
    for (p, nodes) in prep.iter().zip(sol.nodes) {
        let (r, _) = p.problem.evaluate(&coupled::encode(&nodes), false)?;
        data_component += r
            .iter()
            .map(|v| {
                if v.abs() <= 3. {
                    v * v
                } else {
                    6. * v.abs() - 9.
                }
            })
            .sum::<f64>();
        let x = coupled::encode(&nodes);
        for pr in &p.problem.coordinate_priors {
            let z =
                (pr.coefficients.iter().map(|(c, w)| x[*c] * w).sum::<f64>() - pr.mean) / pr.sigma;
            let cost = 2. * pr.delta.powi(2) * ((1. + (z / pr.delta).powi(2)).sqrt() - 1.);
            if pr.coefficients.len() == 1 {
                profile_temporal_component += cost;
            } else {
                spatial_component += cost;
            }
        }
        let mut obs = vec![];
        let mut pred = vec![];
        let mut resid = vec![];
        let mut sig = vec![];
        for (i, a) in p.problem.products.iter().enumerate() {
            let rr = [r[2 * i], r[2 * i + 1]];
            obs.push(a.value);
            sig.push(a.sigma);
            resid.push(rr);
            pred.push([
                rr[0] * a.sigma[0] + a.value[0],
                rr[1] * a.sigma[1] + a.value[1],
            ]);
        }
        let zs: Vec<_> = (100..=lp480::beam_top_km(&p.decoded.job))
            .step_by(5)
            .map(|z| z as f64)
            .collect();
        let mut detection_by_gate = std::collections::BTreeMap::new();
        let mut lag_support = std::collections::BTreeMap::<usize, usize>::new();
        for ((a, g), l) in p.problem.products.iter().zip(&p.gate).zip(&p.lag) {
            *lag_support.entry(*g).or_default() += 1;
            if *l == 1 {
                detection_by_gate.insert(*g, a.value[0] / a.sigma[0]);
            }
        }
        let detection: Vec<f64> = zs
            .iter()
            .map(|z| {
                detection_by_gate
                    .iter()
                    .min_by(|(a, _), (b, _)| {
                        (p.decoded.gates[**a].altitude_km - z)
                            .abs()
                            .total_cmp(&(p.decoded.gates[**b].altitude_km - z).abs())
                    })
                    .map_or(0., |(_, v)| *v)
            })
            .collect();
        let sufficient_lags = zs
            .iter()
            .map(|z| {
                detection_by_gate
                    .keys()
                    .min_by(|a, b| {
                        (p.decoded.gates[**a].altitude_km - z)
                            .abs()
                            .total_cmp(&(p.decoded.gates[**b].altitude_km - z).abs())
                    })
                    .is_some_and(|g| lag_support.get(g).copied().unwrap_or(0) >= 8)
            })
            .collect::<Vec<_>>();
        let samples: Vec<_> = zs
            .iter()
            .map(|z| sample(&p.spline, &nodes, &reference.shape, sol.shared, *z))
            .collect();
        let chi = r.rows(0, 2 * p.problem.products.len()).norm_squared();
        let (pulses, kept) = pulse_counts(&p.decoded);
        beams.push(BeamFit {
            id: p.decoded.job.id.clone(),
            azimuth_deg: p.decoded.job.az,
            elevation_deg: p.decoded.job.el,
            exposure_s: kept as f64 * 0.016,
            input_pulses: pulses,
            kept_pulses: kept,
            spline: p.spline.clone(),
            controls: nodes,
            altitude_km: zs,
            ne_m3: samples.iter().map(|a| a[0]).collect(),
            ti_k: samples.iter().map(|a| a[1]).collect(),
            te_k: samples.iter().map(|a| a[2]).collect(),
            velocity_m_s: samples.iter().map(|a| a[3]).collect(),
            h_fraction: samples.iter().map(|a| a[4]).collect(),
            temperature_data_supported: samples
                .iter()
                .zip(&detection)
                .zip(&sufficient_lags)
                .map(|((s, snr), enough)| {
                    *enough
                        && *snr >= 5.
                        && s[1] > 151.
                        && s[1] < 5900.
                        && s[2] > 151.
                        && s[2] < 11800.
                })
                .collect(),
            short_lag_detection_sigma: detection,
            raw_reduced_chi_square: chi
                / (2 * p.problem.products.len() - 4 * p.spline.count()).max(1) as f64,
            residual_rms_sigma: (chi / (2 * p.problem.products.len()) as f64).sqrt(),
            measurement_gate: p.gate.clone(),
            measurement_lag: p.lag.clone(),
            residual: resid,
            observed: obs,
            predicted: pred,
            assigned_sigma: sig,
        });
    }
    let mut value = WindowFit {
        start_utc_s: time,
        end_utc_s: time + 1800,
        shape: reference.shape,
        shared_parameters: sol.shared,
        status: sol.status,
        iterations: sol.iterations,
        normalized_gradient: sol.normalized_gradient,
        objective_history: sol.objective_history,
        minimized_objective: sol.robust_objective + sol.temporal_objective,
        h_temporal_objective: sol.temporal_objective,
        beams,
        metadata: serde_json::json!({"multistart":multistart_report,"topside_temperature_gradient_prior":if std::env::var_os("SYISR_TOPSIDE_TEMPERATURE_SLOPE").is_some(){"Soft log-Ti/log-Te increments above400km, sigma0.20/0.30 per100km, pseudo-Huber delta3; no IRI temperature amplitude prior"}else{"off"},"quality_flag":"Short-lag detection>=5assigned sigma and temperatures not at bounds is only a necessary data-support flag, not calibrated parameter uncertainty","optimizer":if std::env::var_os("SYISR_LBFGS").is_some(){"L-BFGS"}else{"Levenberg-Marquardt"},"optimizer_data_stability":sol.data_stability,"unsupported_beams":unsupported_beams,"objective_components":{"data":data_component,"spatial":spatial_component,"profile_temporal":profile_temporal_component},"helium_fixed_zero":std::env::var("SYISR_FIX_HELIUM_ZERO").ok().as_deref()==Some("1"),"density":"Fixed beam-specific empirical gain anchored to IRI, not absolute system calibration","likelihood":"Signed complex products; block SEM diagonal working weights including reference SEM; correlations not fully whitened; no uncertainty intervals","gating":"Lag-expanded summation with common 480us+nu support; exact rectangular pulse/source-cell overlap; signal FIR delta, no noise-as-signal-FIR inference","temporal":"Adjacent 30-minute states; pseudo-Huber delta1.5; weak log-profile process scales2x[.7,.4,.5,.2], shared H fraction sigma.15; each edge counted once in global audit","background":bg.method,"background_amplitude":"Quiet complex ACF shape scaled by each beam-window median far-range zero-lag noise; scale SEM propagated into working weights. Potential far-range plasma contamination remains a limitation.","guard_cells":"50-1500km; parameter spline100-1400km clamped outside. No synthetic fits beyond requested altitude domain."}),
    };
    if let Ok(solar_elevation) = std::env::var("SYISR_LP480_NIGHT_TE_TI_SUN_ELEVATION_DEG") {
        value.metadata["night_temperature_ratio_prior"] = serde_json::json!({
            "solar_elevation_deg": solar_elevation.parse::<f64>()?,
            "target_log_te_over_ti": 0.,
            "sigma_log_ratio_per_100_km": 0.20,
            "altitude_ramp_km": [550, 800],
            "twilight_ramp_deg": 4.,
            "geometry": "Spherical shadow with conservative beam-displacement margin",
        });
    }
    let calibration: serde_json::Value = if root.join("calibration_metadata.h5").exists() {
        campaign::load(&root.join("calibration_metadata.h5"))?
    } else {
        serde_json::json!({"density_source":"IRI","method":"Fixed empirical gain per beam"})
    };
    value.metadata["density"] = serde_json::json!(format!(
        "Fixed empirical gain per beam anchored to {}; not an absolute system calibration",
        calibration["density_source"]
            .as_str()
            .unwrap_or("unspecified reference")
    ));
    value.metadata["density_calibration"] = calibration;
    value.metadata["brownian"] = serde_json::to_value(crate::sanya::config::configured_model()?)?;
    value.metadata["receiver_raw_delay_subtracted_us"]=serde_json::json!(manifest.raw_delay_us);
    value.metadata["fit_top_altitude_km"] = serde_json::json!(lp480::configured_top_km());
    if let Ok(width) = std::env::var("SYISR_LP480_MIN_H_WIDTH_KM") {
        value.metadata["minimum_h_width_km"] = serde_json::json!(width.parse::<f64>()?);
    }
    value.metadata["h_temporal_sigma_per_30min"] = serde_json::json!(temporal.sigma_per_30min);
    value.metadata["temporal"] = serde_json::json!(format!("Adjacent 30-minute states; pseudo-Huber delta1.5; unchanged weak log-profile process scales2x[.7,.4,.5,.2]; shared H fraction sigma{}; each edge counted once in global audit",temporal.sigma_per_30min));
    value.metadata["altitude_regularization"] = if std::env::var_os("SYISR_LP480_PROFILE_CURVATURE").is_some() {
        serde_json::json!({"version":"evaluated-curvature-v2","quadrature_km":5.,"derivative_half_step_km":2.5,"length_km":"max(45,72*sin(el))+0.06*max(z-400,0)","sigmas_logNe_logTi_logTe_vi_over1000":[0.35,0.15,0.20,0.025],"velocity_curvature":if std::env::var_os("SYISR_LP480_NO_VELOCITY_CURVATURE").is_some(){"off"}else{"on"},"robust_delta":30.,"note":"Altitude smoothness prior, not observational resolution or uncertainty"})
    } else { serde_json::json!({"version":"control-differences-v1"}) };
    value.metadata["quality_flag"]=serde_json::json!("Temperature support requires >=5 assigned-sigma short-lag detection, >=8 valid lags, and no temperature bound; preliminary support, not validated parameter uncertainty.");
    value.metadata["guard_cells"]=serde_json::json!("5km source cells from50km to100km beyond each beam's fitted top; clamped profiles in guard cells. Beam-specific top limited by valid recorded lag support.");
    value.metadata["warm_start"]=serde_json::json!("Earlier controls, when present on a different grid, are projected in logNe/logTi/logTe/velocity coordinates; clamped continuation is initialization only and all new gates are refitted.");
    value.metadata["initial_measurement_time_utc_s"]=serde_json::json!(own_previous.as_ref().map(|w|w.start_utc_s));
    value.metadata["fixed_time_context"]=serde_json::json!(fixed_context);
    if root.join("sensitivity.h5").exists(){
        value.metadata["receiver_subtraction_sensitivity"]=campaign::load(&root.join("sensitivity.h5"))?;
        value.metadata["background_amplitude"]=serde_json::json!("Isolated receiver-subtraction sensitivity; see receiver_subtraction_sensitivity metadata. Existing diagonal weights retained for controlled comparison; no calibrated uncertainty claim.");
    }
    if prep.iter().all(|p|p.decoded.schema.contains("v4-pulse-covariance")) {
        value.metadata["background_amplitude"]=serde_json::json!("Static pulse-coherent mean removed with n/(n-1) correction; independent measured receiver response subtracted within each retained10sblock with matching gate/lag weights. No plasma-fitted additive receiver amplitude. Working block/reference/calibration SEMs; correlated uncertainties not calibrated.");
        value.metadata["receiver_noise_model"]=serde_json::json!(if bg.variable_response.is_empty(){"covariance quiet response with paired continuum scaling"}else{"quiet covariance anchor plus independently calibrated incremental-noise response"});
    }
    campaign::save(&out.join(format!("{time}.h5")), &value)?;
    eprintln!("FIT_DONE {time} {} {}", value.status, value.iterations);
    Ok(())
}
fn clone_beam(x: &BeamFit) -> BeamFit {
    serde_json::from_value(serde_json::to_value(x).unwrap()).unwrap()
}
pub fn calibrate(root: &Path) -> Result<()> {
    let m: Manifest = campaign::load(&root.join("index.h5"))?;
    let b: Background = campaign::load(&root.join("background.h5"))?;
    let l2: Option<crate::lp480_l2::Profiles> = if root.join("density_reference.h5").exists() {
        Some(campaign::load(&root.join("density_reference.h5"))?)
    } else {
        None
    };
    ensure!(l2.is_some() || std::env::var_os("SYISR_REQUIRE_L2_DENSITY").is_none(),
        "import matched L2 density_reference.h5 before calibrating this recipe");
    let model = crate::sanya::config::configured_model()?;
    let mut all = BTreeMap::<String, Vec<f64>>::new();
    let mut theory_cache = BTreeMap::new();
    let mut aspect_cache = BTreeMap::new();
    let mut cache_day = None;
    for j in m.jobs.iter().filter(|j| j.start % 7200 == 0) {
        let density_profile = l2.as_ref().and_then(|v| v.get(&j.id));
        if l2.is_some() && density_profile.is_none() {
            continue;
        }
        // Share daily geometry, keeping a long campaign tied to its observation epoch.
        let day = j.start.div_euclid(86_400);
        if cache_day != Some(day) {
            theory_cache.clear();
            aspect_cache.clear();
            cache_day = Some(day);
        }
        let beam_key = (j.az.to_bits(), j.el.to_bits());
        if !aspect_cache.contains_key(&beam_key) {
            aspect_cache.insert(beam_key, minimum_aspect(j)?);
        }
        if aspect_cache[&beam_key] <= 3. && model.is_none() {
            continue;
        }
        let d: Decoded = campaign::load(&root.join("products").join(format!("{}.h5", j.id)))?;
        let r: Reference =
            campaign::load(&root.join("references").join(format!("{}.h5", j.start)))?;
        let (p, gs, ls) = observations(&d, &b);
        let mut v = vec![];
        for (i, (&g, &l)) in gs.iter().zip(&ls).enumerate() {
            let gate = &d.gates[g];
            if l != 1
                || !(250.0..=400.).contains(&gate.altitude_km)
                || p[i].value[0] <= 5. * p[i].sigma[0]
            {
                continue;
            }
            let (density_z, density_ne) =
                density_profile.map_or((&r.altitude_km, &r.ne_m3), |v| (&v.altitude_km, &v.ne_m3));
            // Require coverage over the complete calibration gate pulse support.
            if gate.altitude_km - 50. < density_z[0]
                || gate.altitude_km + 50. > *density_z.last().unwrap()
            {
                continue;
            }
            let ne = interpolate(density_z, density_ne, gate.altitude_km);
            let ti = interpolate(&r.altitude_km, &r.ti_k, gate.altitude_km);
            let te = interpolate(&r.altitude_km, &r.te_k, gate.altitude_km);
            let key = (beam_key, gate.range_km.to_bits());
            if !theory_cache.contains_key(&key) {
                theory_cache.insert(
                    key,
                    Theory::from_beam_at_year(
                        gate.range_km,
                        j.az,
                        j.el,
                        500.,
                        lp480::decimal_year(j.start)?,
                    )?,
                );
            }
            let theory = theory_cache.get_mut(&key).unwrap();
            for c in 0..4 {
                theory.heavy_ion_fractions[c] = interpolate(
                    &r.altitude_km,
                    &r.heavy_fractions.iter().map(|v| v[c]).collect::<Vec<_>>(),
                    gate.altitude_km,
                );
            }
            let mut density_weight = 0.;
            for zz in (50..1500).step_by(5) {
                let z = zz as f64 + 2.5;
                let rr = lp480::range(z, j.el);
                let edge = [
                    2. * lp480::range(zz as f64, j.el) / C_KM,
                    2. * lp480::range(zz as f64 + 5., j.el) / C_KM,
                ];
                density_weight += lp480::weight(gate, 1, j.front_us, edge)
                    * interpolate(density_z, density_ne, z)
                    / rr.powi(2);
            }
            let (s, mass) = theory.spectrum_with_mass(ti, te, 0., 0., 0., ne);
            let acf = s
                .iter()
                .zip(&theory.f)
                .map(|(s, f)| s * (std::f64::consts::TAU * f * DT).cos() * 500.)
                .sum::<f64>()
                * mass
                * density_weight;
            let gain = acf / p[i].value[0];
            if gain.is_finite() && gain > 0. {
                v.push(gain);
            }
        }
        if !v.is_empty() {
            all.entry(format!("{:.2}-{:.2}", j.az, j.el))
                .or_default()
                .push(median(&mut v));
        }
    }
    let gains: BTreeMap<_, _> = all
        .into_iter()
        .map(|(k, mut v)| (k, median(&mut v)))
        .collect();
    ensure!(!gains.is_empty(), "no density calibration support");
    campaign::save(&root.join("calibration.h5"), &gains)?;
    campaign::save(
        &root.join("calibration_metadata.h5"),
        &serde_json::json!({
            "density_source":if l2.is_some(){"Supplied L2"}else{"IRI"},
            "method":"Fixed empirical gain per beam; screened F-region short-lag samples at2-hour intervals; finite480us pulse density weighting",
            "qualification":"Not an absolute system calibration; IRI temperatures and heavy-ion proportions enter reference spectral shape",
            "calibrated_beams":gains.len(),"raw_delay_us":m.raw_delay_us,"brownian":crate::sanya::config::configured_model()?,"radar_hz":crate::theory::radar_frequency_hz()
        }),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn production_fit_rejects_legacy_receiver_and_incomplete_calibration() {
        let mut b=Background{acf:vec![],sigma:vec![],blocks:1,method:String::new(),pulse_covariance:false,variable_response:vec![],variable_response_sigma:vec![]};
        assert!(validate_fit_receiver("syisr-lp480-pooled-screen-v2", &b).is_err());
        assert!(validate_fit_receiver("v4-pulse-covariance", &b).is_err());
        b.pulse_covariance=true;
        assert!(validate_fit_receiver("v4-pulse-covariance", &b).is_err());
        b.variable_response=vec![[0.;2];NL+1];b.variable_response_sigma=vec![[0.;2];NL+1];
        assert!(validate_fit_receiver("v4-pulse-covariance", &b).is_ok());
        b.variable_response[1][0]=f64::NAN;
        assert!(validate_fit_receiver("v4-pulse-covariance", &b).is_err());
    }
    #[test]
    fn fixed_context_crosses_midnight_but_cannot_fill_missing_current_day_results()->Result<()> {
        let root=std::env::temp_dir().join(format!("lp480-context-{}",std::process::id()));let context=root.join("context");let phase=root.join("phase");std::fs::create_dir_all(&context)?;std::fs::create_dir_all(&phase)?;
        for t in [84600,86400,88200]{std::fs::write(context.join(format!("{t}.h5")),[])?;}
        assert_eq!(time_neighbor_paths(None,Some(&context),86400),vec![context.join("84600.h5")]);
        assert_eq!(time_neighbor_paths(None,Some(&context),88200),vec![context.join("84600.h5")]);
        assert!(time_neighbor_paths(None,Some(&context),90000).is_empty());
        assert!(time_neighbor_paths(None,Some(&context),172800).is_empty());
        std::fs::write(phase.join("86400.h5"),[])?;assert_eq!(time_neighbor_paths(Some(&phase),Some(&context),88200),vec![phase.join("86400.h5")]);
        std::fs::remove_dir_all(root)?;Ok(())
    }
    #[test]
    fn nearest_initial_prefers_measured_past_on_ties_and_ignores_audit()->Result<()> {
        let root=std::env::temp_dir().join(format!("lp480-warm-{}",std::process::id()));std::fs::create_dir_all(&root)?;
        for name in ["100.h5","200.h5","audit.h5"]{std::fs::write(root.join(name),[])?;}
        assert_eq!(nearest_initial(&root,150)?.unwrap(),root.join("100.h5"));assert_eq!(nearest_initial(&root,20)?.unwrap(),root.join("100.h5"));assert_eq!(nearest_initial(&root,250)?.unwrap(),root.join("200.h5"));
        std::fs::remove_dir_all(root)?;Ok(())
    }
    #[test]
    fn disjoint_pulse_means_recover_coherent_power_without_noise_variance_bias(){
        let coherent=num_complex::Complex32::new(2.,-1.);
        let noise=[num_complex::Complex32::new(3.,4.),num_complex::Complex32::new(-2.,1.)];
        let frames=(0..4).map(|i|vec![coherent+noise[i%2]*if i<2{1.}else{-1.};lp480::NS]).collect::<Vec<_>>();
        let(total,estimate,count)=coherent_far_acf(&frames,&[true;4]);
        assert_eq!(count,[2,2]);assert!(total[0][0]>5.);
        for x in estimate{assert!((x[0]-5.).abs()<1e-12);assert!(x[1].abs()<1e-12);}
    }
    #[test]
    fn variable_noise_slope_does_not_absorb_constant_far_plasma() {
        let rows=(0..20).map(|i|{let x=10.+i as f64*3.;(i,100,vec![[x,0.],[7.+0.05*x,3.-0.02*x]])}).collect::<Vec<_>>();
        let slope=noise_response_slope(&rows,false);
        assert!((slope[0][0]-1.).abs()<1e-12);
        assert!((slope[1][0]-0.05).abs()<1e-12);
        assert!((slope[1][1]+0.02).abs()<1e-12);
        let drifting=(0..3).flat_map(|window|(0..3).flat_map(move|d|(0..6).map(move|i|{
            let local=(d*660+i*10)as f64;let external=10.+20.*(local/170.).sin().powi(2);
            (window*1800+d*660+i*10,100,vec![[external+0.001*local,0.],[7.+window as f64*10.+0.02*local+0.05*external,3.-0.02*external+0.001*local]])
        }))).collect::<Vec<_>>();
        let(slope,_,groups)=detrended_noise_response(&drifting,1.);assert_eq!(groups,9);
        assert!((slope[1][0]-0.05).abs()<1e-10);assert!((slope[1][1]+0.02).abs()<1e-10);
        let changing=(0..4).flat_map(|d|(0..6).map(move|i|{let x=10.+3.*i as f64+20.*d as f64;(d*660+i*10,100,vec![[x,0.],[7.+d as f64*10.+0.05*x,3.-0.02*x]])})).collect::<Vec<_>>();
        let slope=noise_response_slope(&changing,true);
        assert!((slope[1][0]-0.05).abs()<1e-12);
        assert!((slope[1][1]+0.02).abs()<1e-12);
    }
    #[test]
    fn physical_curvature_preserves_linear_profiles_and_penalizes_ringing() {
        let spline = Spline::adaptive_to(1800.);
        let controls = spline.controls();
        let priors = profile_curvature_priors(&spline, 90.);
        for p in &priors {
            let constant = p.coefficients.iter().map(|(_, w)| w).sum::<f64>();
            let linear = p.coefficients.iter().map(|(i,w)| w * controls[i / 6]).sum::<f64>();
            assert!(constant.abs() < 1e-9);
            assert!(linear.abs() < 1e-6);
        }
        let cost = |alternating: bool| priors.iter().filter(|p|p.coefficients[0].0 % 6 == 3).map(|p| {
            let r = p.coefficients.iter().map(|(i,w)| {
                let k = i / 6;
                w * if alternating { if k % 2 == 0 {0.05} else {-0.05} }
                    else {0.05 * (controls[k] / 400.).sin()}
            }).sum::<f64>() / p.sigma;
            r*r
        }).sum::<f64>();
        assert!(cost(true) > 100. * cost(false));
    }
    #[test]
    fn changing_receiver_noise_preserves_injected_signed_acf() {
        let mut acf = vec![[-20., 10.]; NL + 1];
        acf[0] = [1000., 0.];
        let mut b = Background {
            acf: acf.clone(),
            sigma: vec![[0.1; 2]; NL + 1],
            blocks: 100,
            method: "test".into(),
            pulse_covariance:false,
            variable_response:vec![],variable_response_sigma:vec![],
        };
        let blocks = (0..3)
            .map(|i| lp480::Block {
                start: i,
                pulses: 1000,
                kept: 1000,
                range_doppler_raw: vec![],
                range_doppler_pulses: 0,
                sums: (1..=NL)
                    .map(|l| [(2. * acf[l][0] - 7.) * 1000., (2. * acf[l][1] + 4.) * 1000.])
                    .collect(),
                counts: vec![1000; NL],
                noise: acf.iter().map(|v| [v[0] * 2000., v[1] * 2000.]).collect(),
                noise_pairs: vec![1000; NL + 1],
            })
            .collect();
        let mut d = Decoded {
            schema: "test".into(),
            averaged: None,
            job: lp480::Job {
                id: "test".into(),
                start: 0,
                az: 0.,
                el: 90.,
                front_us: 767.,
                parts: vec![],
            },
            gates: vec![lp480::Gate {
                altitude_km: 300.,
                range_km: 300.,
                index: 100,
                nu: 3,
            }],
            blocks,
            lags_us: vec![],
            rejection: "test".into(),
        };
        let p = observations(&d, &b).0;
        assert_eq!(p.len(), NL);
        for p in p {
            assert!((p.value[0] + 7.).abs() < 1e-12);
            assert!((p.value[1] - 4.).abs() < 1e-12);
        }
        // Different gate/lag exposures and rapidly varying colored receiver
        // noise must not leave a median-scaling bias in the recovered signal.
        d.schema="test-v4-pulse-covariance".into();
        b.pulse_covariance=true;
        for (i,block) in d.blocks.iter_mut().enumerate(){
            let scale=[1.,8.,2.][i];let count=[100,700,200][i];
            block.noise=acf.iter().map(|v|[v[0]*scale*1000.,v[1]*scale*1000.]).collect();
            for l in 1..=NL{let k=count+(l%3)*13;block.counts[l-1]=k;
                block.sums[l-1]=[(scale*acf[l][0]-7.)*k as f64,(scale*acf[l][1]+4.)*k as f64];}
        }
        for product in observations(&d,&b).0 {
            assert!((product.value[0]+7.).abs()<1e-10);
            assert!((product.value[1]-4.).abs()<1e-10);
            assert!(product.sigma.iter().all(|v|v.is_finite()&&*v>0.));
        }
        // A fixed downstream-noise component and variable input noise need an
        // affine receiver ACF, not a uniformly rescaled quiet shape.
        b.variable_response=acf.iter().map(|v|[v[0]/1000.*1.2,v[1]/1000.*0.7]).collect();
        b.variable_response[0]=[1.,0.];b.variable_response_sigma=vec![[0.001;2];NL+1];
        for block in &mut d.blocks{let n0=block.noise[0][0]/block.noise_pairs[0]as f64;
            for l in 1..=NL{let n=block.counts[l-1]as f64;block.sums[l-1]=[(-7.+acf[l][0]+(n0-1000.)*b.variable_response[l][0])*n,(4.+acf[l][1]+(n0-1000.)*b.variable_response[l][1])*n];}}
        for p in observations(&d,&b).0{assert!((p.value[0]+7.).abs()<1e-10);assert!((p.value[1]-4.).abs()<1e-10);}
    }
    #[test]
    fn molecular_mixture_is_normalized_and_shared_fraction_is_identical() {
        let shape = Shape {
            altitude_km: vec![500., 1000., 2000.],
            scale_height_km: vec![60., 90., 150.],
            source: "test".into(),
        };
        let s = Spline::adaptive_to(1400.);
        let nodes = s
            .controls()
            .iter()
            .map(|_| Node {
                power_adu2: 1.,
                ti_k: 1000.,
                te_k: 1500.,
                velocity_m_s: 0.,
                h_fraction: 0.,
                he_fraction: 0.,
                o_fraction: 1.,
            })
            .collect::<Vec<_>>();
        let q = [0.3, 0.4, 0., 0.3, 0.4];
        let extended = Spline::adaptive_to(1800.);
        let projected = project_controls(&s, &nodes, &extended).unwrap();
        for z in [100., 500., 1400., 1800.] {
            let p = sample(&extended, &projected, &shape, q, z);
            assert!((p[0] / 1e11 - 1.).abs() < 1e-12);
            assert!((p[1] - 1000.).abs() < 1e-9);
            assert!((p[2] - 1500.).abs() < 1e-9);
        }
        for z in [100., 500., 700., 1400.] {
            let a = sample(&s, &nodes, &shape, q, z);
            assert!(a[4] >= 0. && a[4] <= 1.);
            assert_eq!(a[4], sample(&s, &nodes, &shape, q, z)[4]);
            if z <= 500. {
                assert_eq!(a[4], 0.);
            }
        }
    }
}

fn penalty(z: f64, delta: f64) -> f64 {
    2. * delta.powi(2) * ((1. + (z / delta).powi(2)).sqrt() - 1.)
}
/// A sampled H profile-cost diagnostic. Spatial priors stay fixed; all temporal
/// priors are removed and all beam Ne/Ti/Te/vi are reoptimized for each shape.
/// Width-grid profiling is approximate; these are NOT calibrated confidence limits.
/// Data-only curvature at the archived fit, with shared hydrogen coordinates.
pub fn uncertainty_normal(root: &Path, fit_path: &Path, output: &Path) -> Result<()> {
    let fit: WindowFit = campaign::load(fit_path)?;
    ensure!(fit.metadata["brownian"] == serde_json::to_value(crate::sanya::config::configured_model()?)?,
        "uncertainty replay requires the scattering model of the nominal fit");
    let reference: Reference = campaign::load(
        &root.join("references").join(format!("{}.h5", fit.start_utc_s)),
    )?;
    let background: Background = campaign::load(&root.join("background.h5"))?;
    let gains: BTreeMap<String, f64> = campaign::load(&root.join("calibration.h5"))?;
    ensure!(fit.metadata["helium_fixed_zero"] == true, "expected fixed helium");
    let mut beams = Vec::new();
    for beam in &fit.beams {
        let decoded = campaign::load(&root.join("products").join(format!("{}.h5", beam.id)))?;
        let key = format!("{:.2}-{:.2}", beam.azimuth_deg, beam.elevation_deg);
        let p = prepare(decoded, &reference, &background, gains[&key], &[])?;
        let a = p.spline.controls();
        let b = beam.spline.controls();
        ensure!(
            a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-8),
            "spline replay mismatch for {}: {} vs {} controls, ends {:?} vs {:?}",
            beam.id, a.len(), b.len(), a.last(), b.last()
        );
        ensure!(p.gate == beam.measurement_gate && p.lag == beam.measurement_lag, "ACF indexing mismatch");
        let (residual, jac) = p.problem.evaluate(&coupled::encode(&beam.controls), true)?;
        let nr = 2 * p.gate.len();
        let replay = (0..nr).map(|i| {
            (residual[i] - beam.residual[i / 2][i % 2]).abs()
        }).fold(0., f64::max);
        ensure!(replay < 1e-3, "archived ACF replay mismatch: {} {:.6}", beam.id, replay);
        let local = beam.controls.len() * 4;
        let cols: Vec<_> = (0..local).map(|i| 6*(i/4)+i%4).chain([4, 10]).collect();
        let mut design = nalgebra::DMatrix::from_fn(nr, cols.len(), |i, j| jac[(i, cols[j])]);
        // Use the same Huber weights as the archived fit, with no prior curvature.
        for i in 0..nr {
            design.row_mut(i).scale_mut((3. / residual[i].abs().max(3.)).sqrt());
        }
        let normal = design.transpose() * design;
        let weights: Vec<Vec<(usize, f64)>> = beam.altitude_km.iter()
            .map(|z| beam.spline.weights(*z)).collect();
        let h_grad: Vec<_> = beam.altitude_km.iter().map(|z| {
            let (_, g) = fit.shape.evaluate(*z, [fit.shared_parameters[0], fit.shared_parameters[1]]);
            g.map(|v| v * spline::h_weight(*z))
        }).collect();
        let flattened: Vec<_> = normal.iter().copied().collect();
        beams.push(serde_json::json!({
            "id": beam.id, "local_count":local, "normal":flattened,
            "weights":weights, "h_gradient":h_grad, "replay_max_sigma":replay,
            "residual_scale":beam.raw_reduced_chi_square.max(1.).sqrt()
        }));
    }
    campaign::save(output, &serde_json::json!({"beams":beams,"status":fit.status}))?;
    Ok(())
}
pub fn profile_h_case(root: &Path, fit_path: &Path, out: &Path, case: usize) -> Result<()> {
    ensure!(case<19,"invalid H profile case");
    let fit:WindowFit=campaign::load(fit_path)?;
    let reference:Reference=campaign::load(&root.join("references").join(format!("{}.h5",fit.start_utc_s)))?;
    let bg:Background=campaign::load(&root.join("background.h5"))?;
    let gains:BTreeMap<String,f64>=campaign::load(&root.join("calibration.h5"))?;
    let mut q=[fit.shared_parameters[0],fit.shared_parameters[1]];
    let target = if case==0 {None} else {Some([0.01,0.1,0.3,0.5,0.7,0.9][(case-1)/3])};
    let width=if case==0 {Shape::parameters(q).1} else {[20.,100.,300.][(case-1)%3]};
    let path=out.join(format!("{}-{:02}.h5",fit.start_utc_s,case));
    if path.exists(){return Ok(());}
    if let Some(target)=target {
        let mut lo=crate::h_transition::CENTER_MIN;let mut hi=crate::h_transition::CENTER_MAX;
        let f_lo=reference.shape.evaluate(1400.,Shape::encode(lo,width)).0;
        let f_hi=reference.shape.evaluate(1400.,Shape::encode(hi,width)).0;
        if target>f_lo || target<f_hi {campaign::save(&path,&serde_json::json!({"case":case,"time":fit.start_utc_s,"target_h1400":target,"width_km":width,"status":"outside_physical_transition_bounds"}))?;return Ok(());}
        for _ in 0..60{let mid=0.5*(lo+hi);if reference.shape.evaluate(1400.,Shape::encode(mid,width)).0>target{lo=mid;}else{hi=mid;}}
        q=Shape::encode(0.5*(lo+hi),width);
    }
    let mut prep=Vec::new();
    for b in &fit.beams {
        let d:Decoded=campaign::load(&root.join("products").join(format!("{}.h5",b.id)))?;
        let key=format!("{:.2}-{:.2}",b.azimuth_deg,b.elevation_deg);
        let mut p=prepare(d,&reference,&bg,gains[&key],&[])?;
        p.initial=project_initial(b,&p.spline)?;prep.push(p);
    }
    let refs=prep.iter().map(|p|&p.problem).collect::<Vec<_>>();
    let initial=prep.iter().map(|p|p.initial.clone()).collect::<Vec<_>>();
    std::fs::create_dir_all(out)?;
    let cp=out.join(format!("{}-{:02}.checkpoint.h5",fit.start_utc_s,case));
    let sol=sharedcomposition::solve_fixed_h(&refs,&initial,Arc::new(reference.shape.clone()),q,0,Some(&cp))?;
    let mut data_q=0.;
    for(p,n)in prep.iter().zip(&sol.nodes){let(r,_)=p.problem.evaluate(&coupled::encode(n),false)?;
        data_q+=r.iter().take(p.problem.products.len()*2).map(|v|if v.abs()<=3.{v*v}else{6.*v.abs()-9.}).sum::<f64>();}
    campaign::save(&path,&serde_json::json!({"case":case,"time":fit.start_utc_s,"target_h1400":target,"actual_h1400":reference.shape.evaluate(1400.,q).0,"width_km":width,"center_km":Shape::parameters(q).0,"q":q,"status":sol.status,"iterations":sol.iterations,"gradient":sol.normalized_gradient,"data_objective":data_q,"spatial_penalized_objective":sol.robust_objective,"note":"All beam Ne/Ti/Te/vi refitted; temporal priors removed, altitude regularization retained. Sampled width grid, diagonal working Huber loss; not calibrated confidence intervals."}))?;
    Ok(())
}
fn temporal_edge_objective(w:&WindowFit,next:&WindowFit)->Result<f64>{
    let mut objective=0.;
            let sigma = w.metadata["h_temporal_sigma_per_30min"].as_f64().unwrap_or(0.15);
            let next_sigma = next.metadata["h_temporal_sigma_per_30min"].as_f64().unwrap_or(0.15);
            ensure!((sigma-next_sigma).abs()<1e-12, "mixed H temporal objectives in audit");
            let sigma=sigma*((w.start_utc_s-next.start_utc_s).abs() as f64/1800.).sqrt();
            for z in (550..=lp480::configured_top_km()).step_by(100) {
                let a = w
                    .shape
                    .evaluate(z as f64, [w.shared_parameters[0], w.shared_parameters[1]])
                    .0;
                let b = next
                    .shape
                    .evaluate(
                        z as f64,
                        [next.shared_parameters[0], next.shared_parameters[1]],
                    )
                    .0;
                objective += penalty((a - b) / sigma, 1.5);
            }
            for b in &w.beams {
                if let Some(c) = next.beams.iter().find(|c| {
                    (c.azimuth_deg - b.azimuth_deg).abs() < 0.01
                        && (c.elevation_deg - b.elevation_deg).abs() < 0.01
                }) {
                    let x = coupled::encode(&b.controls);
                    let y = coupled::encode(&c.controls);
                    for k in 0..b.controls.len() {
                        for q in 0..4 {
                            objective += penalty(
                                (x[6 * k + q] - y[6 * k + q]) / (2. * [0.7, 0.4, 0.5, 0.2][q]),
                                1.5,
                            );
                        }
                    }
                }
            }
    Ok(objective)
}
pub fn audit(directory: &Path, previous: Option<&Path>) -> Result<bool> {
    let mut fits = BTreeMap::<i64, WindowFit>::new();
    for p in std::fs::read_dir(directory)? {
        let p = p?.path();
        if p.extension().is_some_and(|e| e == "h5") && !p.to_string_lossy().contains("checkpoint") {
            if let Ok(w) = campaign::load::<WindowFit>(&p) {
                fits.insert(w.start_utc_s, w);
            }
        }
    }
    ensure!(!fits.is_empty(), "no fit windows");
    let mut counts = BTreeMap::<String, usize>::new();
    let mut objective = 0.;
    let mut max_h = 0f64;
    let mut max_pred = 0f64;
    let mut comparisons = 0usize;
    for (t, w) in &fits {
        *counts.entry(w.status.clone()).or_default() += 1;
        objective += w.metadata["objective_components"]["data"]
            .as_f64()
            .unwrap_or(f64::NAN)
            + w.metadata["objective_components"]["spatial"]
                .as_f64()
                .unwrap_or(f64::NAN);
        if let Some(next)=fits.get(&(t+1800)){objective+=temporal_edge_objective(w,next)?;}
        if Some(t)==fits.keys().next(){if let Ok(context)=std::env::var("SYISR_FIXED_TIME_CONTEXT"){
            for path in time_neighbor_paths(None,Some(Path::new(&context)),*t){let n:WindowFit=campaign::load(&path)?;objective+=temporal_edge_objective(w,&n)?;}
        }}
        if let Some(dir) = previous {
            let p = dir.join(format!("{t}.h5"));
            if p.exists() {
                let old: WindowFit = campaign::load(&p)?;
                comparisons += 1;
                for z in (500..=lp480::configured_top_km()).step_by(5) {
                    let a = w
                        .shape
                        .evaluate(z as f64, [w.shared_parameters[0], w.shared_parameters[1]])
                        .0;
                    let b = old
                        .shape
                        .evaluate(
                            z as f64,
                            [old.shared_parameters[0], old.shared_parameters[1]],
                        )
                        .0;
                    max_h = max_h.max((a - b).abs());
                }
                for b in &w.beams {
                    if let Some(c) = old.beams.iter().find(|c| c.id == b.id) {
                        let value = b
                            .predicted
                            .iter()
                            .zip(&c.predicted)
                            .zip(&c.assigned_sigma)
                            .map(|((a, b), s)| {
                                (0..2).map(|i| ((a[i] - b[i]) / s[i]).powi(2)).sum::<f64>()
                            })
                            .sum::<f64>()
                            .sqrt();
                        max_pred = max_pred.max(value);
                    }
                }
            }
        }
    }
    let unresolved = counts
        .iter()
        .filter(|(s, _)| s.as_str() != "converged" && s.as_str() != "data_stable_gradient_pending")
        .map(|(_, n)| *n)
        .sum::<usize>();
    let ready = unresolved == 0 && comparisons == fits.len() && max_h < 0.005 && max_pred < 0.1;
    let v = serde_json::json!({"windows":fits.len(),"statuses":counts,"unresolved_fit_windows":unresolved,"joint_objective_edges_counted_once":objective,"compared_windows":comparisons,"maximum_h_fraction_change":max_h,"maximum_beam_prediction_change_sigma_norm":max_pred,"temporal_stable":ready,"note":"Working diagonal-likelihood objective; no covariance-calibrated confidence claim. All finite signed predictions retained."});
    campaign::save(&directory.join("audit.h5"), &v)?;
    println!("{}", v);
    Ok(ready)
}
