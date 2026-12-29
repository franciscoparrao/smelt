//! CatBoost-inspired engine on a high-cardinality categorical feature.
//!
//! Synthetic data: 2,000 rows, five Gaussian features and one categorical
//! feature with 100 levels (coded 0-99); the class depends on the level
//! (level > 50) with 10% label noise. 80/20 hold-out, 100 trees, depth 6,
//! learning rate 0.3.
//!
//! Writes the split to paper/replication/catboost_categoricals_{train,test}.csv
//! so that paper/replication/catboost_categoricals.py fits the official
//! CatBoost library on exactly the same rows (replicate.sh, steps B5 and B6).
//!
//! Run with: cargo run --release --example catboost_categoricals
use ndarray::Array2;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;
use smelt_ml::prelude::*;

fn main() {
    let n = 2000;
    let mut rng = StdRng::seed_from_u64(42);

    // 5 numeric features + 1 categorical (encoded as float 0-99)
    let mut features = Array2::zeros((n, 6));
    let mut target = vec![0usize; n];

    for i in 0..n {
        let cat_val = (rng.random::<f64>() * 100.0).floor();
        features[[i, 5]] = cat_val;
        for j in 0..5 {
            let u1: f64 = rng.random::<f64>().max(1e-15);
            let u2: f64 = rng.random::<f64>();
            features[[i, j]] = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        }
        target[i] = if cat_val > 50.0 { 1 } else { 0 };
    }
    // Add 10% noise
    for _ in 0..(n / 10) {
        let idx = (rng.random::<f64>() * n as f64) as usize % n;
        target[idx] = 1 - target[idx];
    }

    // Split 80/20
    let holdout = Holdout::new(0.8).with_seed(42);
    let splits = holdout.splits(n).unwrap();
    let (train_idx, test_idx) = &splits[0];

    let train_features = features.select(ndarray::Axis(0), train_idx);
    let train_target: Vec<usize> = train_idx.iter().map(|&i| target[i]).collect();
    let test_features = features.select(ndarray::Axis(0), test_idx);
    let test_target: Vec<usize> = test_idx.iter().map(|&i| target[i]).collect();

    write_csv("catboost_categoricals_train.csv", &train_features, &train_target);
    write_csv("catboost_categoricals_test.csv", &test_features, &test_target);

    let train_task = ClassificationTask::new("train", train_features, train_target).unwrap();

    // With cat_features
    let mut cb = CatBoost::new()
        .with_n_estimators(100)
        .with_depth(6)
        .with_learning_rate(0.3)
        .with_cat_features(vec![5]);
    let model = cb.train_classif(&train_task).unwrap();
    let pred = model
        .predict(&test_features)
        .unwrap()
        .with_truth_classif(test_target.clone());
    let acc = Accuracy.score(&pred).unwrap();
    println!("smelt CatBoost (cat_features=[5]): {:.3}", acc);

    // Without cat_features
    let mut cb2 = CatBoost::new()
        .with_n_estimators(100)
        .with_depth(6)
        .with_learning_rate(0.3);
    let model2 = cb2.train_classif(&train_task).unwrap();
    let pred2 = model2
        .predict(&test_features)
        .unwrap()
        .with_truth_classif(test_target.clone());
    let acc2 = Accuracy.score(&pred2).unwrap();
    println!("smelt CatBoost (numeric only):    {:.3}", acc2);
}

/// Writes one part of the split next to the replication scripts.
fn write_csv(name: &str, features: &Array2<f64>, target: &[usize]) {
    use std::io::Write;
    let path = std::path::Path::new("paper/replication").join(name);
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path).expect("run from the repository root"));
    writeln!(f, "x0,x1,x2,x3,x4,cat,y").unwrap();
    for (row, y) in features.rows().into_iter().zip(target) {
        let x: Vec<String> = row.iter().take(5).map(|v| format!("{v:.17e}")).collect();
        writeln!(f, "{},{},{}", x.join(","), row[5] as i64, y).unwrap();
    }
}
