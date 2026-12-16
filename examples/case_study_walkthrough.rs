//! King County walkthrough: the complete spatial pipeline in one listing.
//!
//! This is the code shown in the manuscript's case-study section, verbatim
//! (lines are kept under 75 characters so that it prints unchanged): it
//! loads the data, georeferences the task, compares Geo-XGBoost with a
//! global XGBoost under a hold-out and under random vs spatial-block CV
//! (with the residual Moran's I next to the RMSE), and wraps the spatial
//! predictions in split-conformal intervals. Every number printed here is a
//! number quoted in the paper.
//!
//! Run with: cargo run --release --example case_study_walkthrough

use ndarray::Axis;
use smelt_ml::prelude::*;

fn main() -> Result<()> {
    // 1. Data: 1,000 King County sales. Coordinates are projected metres
    //    (UTM 10N), kept as task metadata, NOT as model features.
    let raw = CsvLoader::from_path("data/king_county_1k_utm.csv")
        .target("log_price")
        .load_regress()?;
    let names = raw.feature_names();
    let col = |n: &str| names.iter().position(|c| c == n).unwrap();
    let (ix, iy) = (col("X"), col("Y"));
    let coords: Vec<(f64, f64)> = (0..raw.n_samples())
        .map(|i| (raw.features()[[i, ix]], raw.features()[[i, iy]]))
        .collect();
    let keep: Vec<usize> = (0..raw.n_features())
        .filter(|&j| ![ix, iy, col("lat"), col("long")].contains(&j))
        .collect();
    let task = RegressionTask::new(
        "king_county",
        raw.features().select(Axis(1), &keep),
        raw.target().to_vec(),
    )?
    .with_feature_names(keep.iter().map(|&j| names[j].clone()).collect())?
    .with_coords(coords.clone());
    println!(
        "{} samples, {} features, coordinates attached to the task",
        task.n_samples(),
        task.n_features()
    );

    // 2. Learners. Geo-XGBoost reads the coordinates from the task.
    let xgb = || {
        XGBoost::new()
            .with_n_estimators(100)
            .with_max_depth(4)
            .with_learning_rate(0.1)
    };
    let geo = || {
        GeoXGBoost::coords_from_task()
            .with_bandwidth(50)
            .with_alpha(0.5)
            .with_n_estimators(100)
            .with_max_depth(4)
            .with_learning_rate(0.1)
    };

    // 3. Hold-out 80/20. resample_regress slices tasks internally; here
    //    the slicing is written out once, for the conformal step.
    let holdout = Holdout::new(0.8).with_seed(42);
    let (train_idx, test_idx) = &holdout.splits(task.n_samples())?[0];
    let slice = |idx: &[usize]| -> Result<RegressionTask> {
        let x = task.features().select(Axis(0), idx);
        let y = idx.iter().map(|&i| task.target()[i]).collect();
        let xy = idx.iter().map(|&i| coords[i]).collect();
        Ok(RegressionTask::new("split", x, y)?.with_coords(xy))
    };
    let (train, test) = (slice(train_idx)?, slice(test_idx)?);
    let test_coords = test.coords().unwrap();
    let rmse_of = |pred: Prediction| {
        Rmse.score(&pred.with_truth_regress(test.target().to_vec()))
    };

    let xgb_model = xgb().train_regress(&train)?;
    let geo_model = geo().train_regress(&train)?;
    let xgb_pred = xgb_model.predict(test.features())?;
    let geo_pred = geo_model.predict_spatial(test.features(), test_coords)?;
    let global_pred = geo_model.predict(test.features())?;
    println!("\nHold-out RMSE (log price)");
    println!("  XGBoost, no coordinates      {:.3}", rmse_of(xgb_pred)?);
    println!("  Geo-XGBoost, k = 50, alpha 0.5 {:.3}", rmse_of(geo_pred)?);
    println!("  Geo-XGBoost global part only {:.3}", rmse_of(global_pred)?);

    // 4. Random vs spatial-block CV: same call, same measures. The
    //    residual Moran's I says how much spatial structure is left.
    let moran = MoranResiduals::coords_from_task();
    let measures: [&dyn Measure; 2] = [&Rmse, &moran];
    let random_cv = CrossValidation::new(5).with_seed(42);
    let block_cv = SpatialBlockCV::new(5, coords.clone());
    let schemes: [(&str, &dyn Resample); 2] =
        [("random folds ", &random_cv), ("spatial blocks", &block_cv)];
    println!("\n5-fold CV: RMSE / residual Moran's I");
    for (name, cv) in schemes {
        let x =
            benchmark::resample_regress(&mut xgb(), &task, cv, &measures)?
                .mean_scores();
        let g =
            benchmark::resample_regress(&mut geo(), &task, cv, &measures)?
                .mean_scores();
        println!(
            "  {name}   XGBoost {:.3} / {:+.3}   \
             Geo-XGBoost {:.3} / {:+.3}",
            x[0], x[1], g[0], g[1]
        );
    }

    // 5. Split-conformal intervals around the spatial predictions:
    //    calibrate on a quarter of the training set, evaluate on the
    //    hold-out.
    let inner = Holdout::new(0.75).with_seed(7);
    let (fit_idx, cal_idx) = &inner.splits(train.n_samples())?[0];
    let to_global = |local: &[usize]| -> Vec<usize> {
        local.iter().map(|&i| train_idx[i]).collect()
    };
    let fit = slice(&to_global(fit_idx))?;
    let cal = slice(&to_global(cal_idx))?;
    let model = geo().train_regress(&fit)?;
    let values = |p: Prediction| match p {
        Prediction::Regression { predicted, .. } => predicted,
        _ => unreachable!(),
    };
    let cal_xy = cal.coords().unwrap();
    let cal_pred = values(model.predict_spatial(cal.features(), cal_xy)?);
    let test_pred =
        values(model.predict_spatial(test.features(), test_coords)?);
    let conformal = SplitConformal::calibrate_from_predictions(
        &cal_pred,
        cal.target(),
        0.10,
    )?;
    let intervals = conformal.intervals_for(&test_pred);
    let covered = intervals
        .iter()
        .zip(test.target())
        .filter(|(iv, y)| iv.lower <= **y && **y <= iv.upper)
        .count();
    let n = intervals.len() as f64;
    let width =
        intervals.iter().map(|iv| iv.upper - iv.lower).sum::<f64>() / n;
    println!("\nSplit-conformal 90% intervals on Geo-XGBoost");
    println!(
        "  coverage {:.1}% ({}/{}), mean width {:.2} log($)",
        100.0 * covered as f64 / n,
        covered,
        intervals.len(),
        width
    );
    Ok(())
}
