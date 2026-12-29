//! GeoXGBoost validation at a configurable local/global blend (alpha_geo).
//! ALPHA read from env GXGB_ALPHA (default 0.5). Writes preds to
//! paper/replication/smelt_geoxgb_test_preds_a<tag>.csv. Same data/indices
//! as validate_geoxgboost.py. Run: GXGB_ALPHA=0.5 cargo run --release --example validate_geoxgboost_blend
use ndarray::Axis;
use smelt_ml::data::CsvLoader;
use smelt_ml::prelude::*;
use std::{env, fs, time::Instant};

fn read_idx(p: &str) -> Vec<usize> {
    fs::read_to_string(p)
        .unwrap_or_else(|_| panic!("cannot read {p}"))
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| l.trim().parse().unwrap())
        .collect()
}
fn rmse(p: &[f64], a: &[f64]) -> f64 {
    (p.iter().zip(a).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / p.len() as f64).sqrt()
}
fn r2(p: &[f64], a: &[f64]) -> f64 {
    let m = a.iter().sum::<f64>() / a.len() as f64;
    let sr: f64 = p.iter().zip(a).map(|(x, y)| (x - y).powi(2)).sum();
    let st: f64 = a.iter().map(|x| (x - m).powi(2)).sum();
    1.0 - sr / st
}
fn main() {
    let alpha: f64 = env::var("GXGB_ALPHA")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.5);
    let tag = format!("{alpha}").replace('.', "");
    let task = CsvLoader::from_path("data/king_county_1k.csv")
        .target("log_price")
        .load_regress()
        .unwrap();
    let fns = task.feature_names();
    let (li, oi) = (
        fns.iter().position(|n| n == "lat").unwrap(),
        fns.iter().position(|n| n == "long").unwrap(),
    );
    let coords: Vec<(f64, f64)> = (0..task.n_samples())
        .map(|i| (task.features()[[i, li]], task.features()[[i, oi]]))
        .collect();
    let ncc: Vec<usize> = (0..task.features().ncols())
        .filter(|&j| j != li && j != oi)
        .collect();
    let features = task.features().select(Axis(1), &ncc).to_owned();
    let target = task.target().to_vec();
    let tr = read_idx("paper/replication/geoxgb_train_idx.csv");
    let te = read_idx("paper/replication/geoxgb_test_idx.csv");
    let trf = features.select(Axis(0), &tr).to_owned();
    let trt: Vec<f64> = tr.iter().map(|&i| target[i]).collect();
    let tef = features.select(Axis(0), &te).to_owned();
    let tet: Vec<f64> = te.iter().map(|&i| target[i]).collect();
    let trc: Vec<(f64, f64)> = tr.iter().map(|&i| coords[i]).collect();
    let tec: Vec<(f64, f64)> = te.iter().map(|&i| coords[i]).collect();
    let trtask = RegressionTask::new("train", trf, trt).unwrap();
    let mut g = GeoXGBoost::new(trc.clone())
        .with_bandwidth(30)
        .with_n_estimators(100)
        .with_max_depth(6)
        .with_learning_rate(0.3)
        .with_lambda(1.0)
        .with_alpha(alpha)
        .with_seed(42);
    let t0 = Instant::now();
    let m = g.train_geo(&trtask).unwrap();
    let tt = t0.elapsed().as_secs_f64();
    let pred = m.predict_spatial(&tef, &tec).unwrap();
    let v = match &pred {
        Prediction::Regression { predicted, .. } => predicted.clone(),
        _ => unreachable!(),
    };
    println!(
        "alpha_geo={alpha}  RMSE={:.4}  R2={:.4}  train={:.1}s",
        rmse(&v, &tet),
        r2(&v, &tet),
        tt
    );
    let s: String = v
        .iter()
        .map(|x| format!("{x:.6}"))
        .collect::<Vec<_>>()
        .join("\n");
    let out = format!("paper/replication/smelt_geoxgb_test_preds_a{tag}.csv");
    fs::write(&out, s).unwrap();
    println!("wrote {out}");
}
