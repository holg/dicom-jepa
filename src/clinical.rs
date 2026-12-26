//! `dicom-jepa clinical`: stage and survival from one row per patient.
//!
//! `probe --out dir` writes `dir/patients.tsv`: per patient the tumour's
//! volume and, per encoder, the mean token over the body in the thorax and
//! the mean token weighted by the tumour inside it. This command reads
//! those rows beside a table of stage and survival (for NSCLC-Radiomics
//! the collection's `Lung1.clinical` table) and fits one logistic
//! regression per question and feature set, and a Cox model for the time
//! of death. No image is read.
//!
//! Each question is scored twice: out of fold on the training patients
//! (five folds, the penalty chosen inside each, the score taken inside each
//! fold and averaged), and on the held-out patients with a fit on all
//! training patients.

use crate::eval::{auroc, bootstrap, fit_with_cv, interval, Rows, FOLDS, TUMOUR_ML};
use crate::Options;
use std::collections::BTreeMap;

/// One patient of the clinical table.
#[derive(Clone, Debug, PartialEq)]
struct Case {
    age: Option<f32>,
    male: bool,
    t: Option<u8>,
    n: Option<u8>,
    /// Overall stage as written: I, II, IIIa, IIIb.
    stage: Option<String>,
    /// Days of follow-up, and whether it ended with death.
    days: Option<f64>,
    dead: bool,
}

/// The table by patient id. Columns are found by name; `NA` and empty
/// fields are missing.
fn read_table(text: &str) -> Result<BTreeMap<String, Case>, String> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<String> = lines.next().ok_or("the clinical table is empty")?.split(',').map(|h| h.trim().to_ascii_lowercase()).collect();
    let column = |name: &str| header.iter().position(|h| h == name).ok_or(format!("the clinical table has no column {name}"));
    let (id, age, t, n) = (column("patientid")?, column("age")?, column("clinical.t.stage")?, column("clinical.n.stage")?);
    let (stage, gender, days, dead) = (column("overall.stage")?, column("gender")?, column("survival.time")?, column("deadstatus.event")?);
    let mut out = BTreeMap::new();
    for line in lines {
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        let field = |at: usize| fields.get(at).copied().filter(|f| !f.is_empty() && !f.eq_ignore_ascii_case("na"));
        let Some(patient) = field(id) else { continue };
        out.insert(
            patient.to_string(),
            Case {
                age: field(age).and_then(|v| v.parse().ok()),
                male: field(gender).is_some_and(|g| g.eq_ignore_ascii_case("male")),
                t: field(t).and_then(|v| v.parse().ok()),
                n: field(n).and_then(|v| v.parse().ok()),
                stage: field(stage).map(String::from),
                days: field(days).and_then(|v| v.parse().ok()),
                dead: field(dead).and_then(|v| v.parse::<f64>().ok()).is_some_and(|v| v > 0.0),
            },
        );
    }
    Ok(out)
}

/// Days counted as two years.
const TWO_YEARS: f64 = 730.0;

/// The questions: a name and the answer for one patient, if the table
/// gives one.
fn questions() -> Vec<(&'static str, fn(&Case) -> Option<bool>)> {
    vec![
        ("dead within two years (against alive at two years)", |c| match (c.days?, c.dead) {
            (days, true) if days < TWO_YEARS => Some(true),
            (days, _) if days >= TWO_YEARS => Some(false),
            _ => None,
        }),
        ("overall stage III (against I and II)", |c| {
            let stage = c.stage.as_ref()?.to_ascii_uppercase();
            Some(stage.starts_with("III"))
        }),
        ("T3 or T4 (against T1 and T2)", |c| match c.t? {
            1 | 2 => Some(false),
            3 | 4 => Some(true),
            _ => None,
        }),
        ("lymph nodes involved, N1 to N3 (against N0)", |c| match c.n? {
            0 => Some(false),
            1..=3 => Some(true),
            _ => None,
        }),
    ]
}

/// Harrell's concordance of a risk score with survival: over the pairs in
/// which one patient is known to have died before the other's follow-up
/// ended, the share in which that patient has the higher score; ties count
/// half.
fn concordance(scores: &[f64], days: &[f64], dead: &[bool]) -> f64 {
    let (mut concordant, mut all) = (0f64, 0f64);
    for i in 0..scores.len() {
        if !dead[i] {
            continue;
        }
        for j in 0..scores.len() {
            if days[i] < days[j] {
                all += 1.0;
                concordant += match scores[i].total_cmp(&scores[j]) {
                    std::cmp::Ordering::Greater => 1.0,
                    std::cmp::Ordering::Equal => 0.5,
                    std::cmp::Ordering::Less => 0.0,
                };
            }
        }
    }
    if all == 0.0 {
        f64::NAN
    } else {
        concordant / all
    }
}

/// What `probe --out` wrote: which patients are held out, and per key the
/// row of each patient. Keys keep the order they first appear in.
#[derive(Default)]
struct Described {
    held_out: BTreeMap<String, bool>,
    keys: Vec<String>,
    rows: BTreeMap<String, BTreeMap<String, Vec<f32>>>,
}

impl Described {
    /// Add the lines of one file; a key already read keeps its rows.
    fn read(&mut self, text: &str) -> Result<(), String> {
        let known: Vec<String> = self.keys.clone();
        for (number, line) in text.lines().enumerate() {
            let fields: Vec<&str> = line.split('\t').collect();
            let [patient, side, key, values] = fields.as_slice() else {
                return Err(format!("line {}: four tab-separated fields expected", number + 1));
            };
            let held = match *side {
                "train" => false,
                "held out" => true,
                other => return Err(format!("line {}: side {other:?}", number + 1)),
            };
            if self.held_out.insert(patient.to_string(), held).is_some_and(|before| before != held) {
                return Err(format!("{patient} is held out in one file and not in another"));
            }
            if known.iter().any(|k| k == key) {
                continue;
            }
            let row: Vec<f32> = values
                .split(' ')
                .map(|v| v.parse::<f32>().ok().filter(|v| v.is_finite()))
                .collect::<Option<_>>()
                .ok_or(format!("line {}: not a row of numbers", number + 1))?;
            if !self.keys.iter().any(|k| k == key) {
                self.keys.push(key.to_string());
            }
            self.rows.entry(key.to_string()).or_default().insert(patient.to_string(), row);
        }
        Ok(())
    }
}

/// Scores of the rows `test` from a fit on the rows `train`.
fn fit_and_score(x: &Rows, labels: &[bool], train: &[usize], test: &[usize]) -> (Vec<f64>, f32) {
    let mut inside = Rows::new(x.width);
    for i in train {
        inside.data.extend_from_slice(x.row(*i));
    }
    let truth: Vec<bool> = train.iter().map(|i| labels[*i]).collect();
    let ids: Vec<usize> = (0..train.len()).collect();
    let (model, penalty, _) = fit_with_cv(&inside, &truth, &ids);
    (test.iter().map(|i| model.score(x.row(*i))).collect(), penalty)
}

pub fn clinical_command(options: Options) -> Result<(), String> {
    let table_path = options.clinical.as_deref().ok_or("clinical needs --clinical table.csv, stage and survival per patient")?;
    let table = read_table(&std::fs::read_to_string(table_path).map_err(|e| format!("{table_path}: {e}"))?)?;
    if options.study.is_empty() {
        return Err("clinical needs the patients.tsv files written by probe --out, joined by commas".into());
    }
    let mut described = Described::default();
    for path in options.study.split(',') {
        described.read(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)?;
    }
    let volumes = described.rows.get(TUMOUR_ML).ok_or("the patient rows hold no tumour volume")?;
    // Patients with every row and a line in the table; training first.
    let mut patients: Vec<&String> = described
        .held_out
        .keys()
        .filter(|p| table.contains_key(*p) && described.keys.iter().all(|k| described.rows[k].contains_key(*p)))
        .collect();
    patients.sort_by_key(|p| (described.held_out[*p], (*p).clone()));
    let held: Vec<bool> = patients.iter().map(|p| described.held_out[*p]).collect();
    let cases: Vec<&Case> = patients.iter().map(|p| &table[*p]).collect();
    let train_count = held.iter().filter(|h| !**h).count();
    println!(
        "clinical    {} patients with rows and a line in {table_path}: {train_count} for fitting, {} held out",
        patients.len(),
        patients.len() - train_count
    );
    if train_count < 2 * FOLDS || train_count == patients.len() {
        return Err("too few patients on one side".into());
    }

    // Age is missing for some: the mean of the training patients, and a
    // column that says so.
    let ages: Vec<f32> = cases.iter().zip(&held).filter(|(_, h)| !**h).filter_map(|(c, _)| c.age).collect();
    let mean_age = ages.iter().sum::<f32>() / ages.len().max(1) as f32;
    let mut sets: Vec<(String, Rows)> = Vec::new();
    let mut person = Rows::new(3);
    let mut volume = Rows::new(1);
    for (patient, case) in patients.iter().zip(&cases) {
        person.data.extend([case.age.unwrap_or(mean_age), case.age.is_none() as u8 as f32, case.male as u8 as f32]);
        volume.data.push((1.0 + volumes[*patient][0]).ln());
    }
    sets.push(("age and sex".into(), person.clone()));
    sets.push(("tumour volume (log)".into(), volume.clone()));
    sets.push(("tumour volume, age and sex".into(), volume.beside(&person)));
    const REFERENCE: usize = 2;
    for key in described.keys.iter().filter(|k| *k != TUMOUR_ML) {
        let width = described.rows[key].values().next().map_or(0, Vec::len);
        let mut rows = Rows::new(width);
        for patient in &patients {
            let row = &described.rows[key][*patient];
            if row.len() != width {
                return Err(format!("{key}: rows of different widths"));
            }
            rows.data.extend_from_slice(row);
        }
        sets.push((key.clone(), rows));
    }
    println!("rows        thorax: the mean token over the body in clips that overlap the lungs;");
    println!("            tumour: the mean token weighted by the voxels of the segment GTV-1 inside it");
    println!("protocol    logistic regression; penalty by {FOLDS}-fold cross-validation inside the patients fitted on;");
    println!("            out of fold: each training patient scored by a fit on the other four fifths, mean of the five folds;");
    println!("            held out: scored by a fit on all training patients; intervals from resampling patients");

    let seed = options.seed;
    for (name, answer) in questions() {
        let rows: Vec<usize> = (0..patients.len()).filter(|i| answer(cases[*i]).is_some()).collect();
        let labels: Vec<bool> = (0..patients.len()).map(|i| answer(cases[i]).unwrap_or(false)).collect();
        let train: Vec<usize> = rows.iter().copied().filter(|i| !held[*i]).collect();
        let test: Vec<usize> = rows.iter().copied().filter(|i| held[*i]).collect();
        let yes = |rows: &[usize]| rows.iter().filter(|i| labels[**i]).count();
        println!("{name}");
        println!("  training patients: {} of {} yes; held out: {} of {} yes", yes(&train), train.len(), yes(&test), test.len());
        let survival = name.starts_with("dead");
        let truth = |rows: &[usize]| -> Vec<bool> { rows.iter().map(|i| labels[*i]).collect() };
        let (train_truth, test_truth) = (truth(&train), truth(&test));
        let days = |rows: &[usize]| -> Vec<f64> { rows.iter().map(|i| cases[*i].days.unwrap_or(0.0)).collect() };
        let dead = |rows: &[usize]| -> Vec<bool> { rows.iter().map(|i| cases[*i].dead).collect() };
        let (train_ids, test_ids): (Vec<usize>, Vec<usize>) = ((0..train.len()).collect(), (0..test.len()).collect());

        // Per set: scores out of fold and held out.
        let mut scored: Vec<(Vec<f64>, Vec<f64>, f32)> = Vec::new();
        for (_, x) in &sets {
            let mut out_of_fold = vec![0f64; train.len()];
            for fold in 0..FOLDS {
                let inside: Vec<usize> = (0..train.len()).filter(|i| i % FOLDS != fold).map(|i| train[i]).collect();
                let outside: Vec<usize> = (0..train.len()).filter(|i| i % FOLDS == fold).collect();
                let rows: Vec<usize> = outside.iter().map(|i| train[*i]).collect();
                let (scores, _) = fit_and_score(x, &labels, &inside, &rows);
                for (at, score) in outside.iter().zip(scores) {
                    out_of_fold[*at] = score;
                }
            }
            let (scores, penalty) = fit_and_score(x, &labels, &train, &test);
            scored.push((out_of_fold, scores, penalty));
        }

        let (train_days, test_days, train_dead, test_dead) = (days(&train), days(&test), dead(&train), dead(&test));
        type Metric<'a> = Box<dyn Fn(&[f64], &[usize], bool) -> f64 + 'a>;
        let pick = |values: &[f64], rows: &[usize]| -> Vec<f64> { rows.iter().map(|i| values[*i]).collect() };
        let mut metrics: Vec<(&str, Metric)> = vec![(
            "AUROC",
            Box::new(|scores, rows, held_out| {
                let truth = if held_out { &test_truth } else { &train_truth };
                auroc(&pick(scores, rows), &rows.iter().map(|i| truth[*i]).collect::<Vec<_>>())
            }),
        )];
        if survival {
            metrics.push((
                "concordance of the same scores with the time of death",
                Box::new(|scores, rows, held_out| {
                    let (days, dead) = if held_out { (&test_days, &test_dead) } else { (&train_days, &train_dead) };
                    concordance(&pick(scores, rows), &pick(days, rows), &rows.iter().map(|i| dead[*i]).collect::<Vec<_>>())
                }),
            ));
        }
        for (metric_name, whole) in &metrics {
            // Out of fold, each fold has its own fit, and scores of two
            // fits do not compare: the metric is taken inside each fold
            // and averaged.
            let metric = |scores: &[f64], rows: &[usize], held_out: bool| -> f64 {
                if held_out {
                    return whole(scores, rows, true);
                }
                let folds: Vec<f64> = (0..FOLDS)
                    .map(|fold| whole(scores, &rows.iter().copied().filter(|i| i % FOLDS == fold).collect::<Vec<_>>(), false))
                    .filter(|v| v.is_finite())
                    .collect();
                folds.iter().sum::<f64>() / folds.len().max(1) as f64
            };
            println!("  {metric_name}");
            println!("  {:<42}{:>8}   {:<24}{}", "features", "penalty", "out of fold", "held out");
            let mut resamples: Vec<[Vec<f64>; 2]> = Vec::new();
            for ((set, _), (out_of_fold, scores, penalty)) in sets.iter().zip(&scored) {
                let a = bootstrap(&train_ids, 1000, seed, &|rows| metric(out_of_fold, rows, false));
                let b = bootstrap(&test_ids, 1000, seed, &|rows| metric(scores, rows, true));
                let ((alo, ahi), (blo, bhi)) = (interval(&a), interval(&b));
                println!(
                    "  {set:<42}{penalty:>8}   {:<24}{}",
                    format!("{:.3} [{alo:.2}, {ahi:.2}]", metric(out_of_fold, &train_ids, false)),
                    format!("{:.3} [{blo:.2}, {bhi:.2}]", metric(scores, &test_ids, true))
                );
                resamples.push([a, b]);
            }
            println!("  minus {}:", sets[REFERENCE].0);
            for (at, (set, _)) in sets.iter().enumerate().filter(|(at, _)| *at != REFERENCE) {
                let mut columns = Vec::new();
                for side in 0..2 {
                    let whole = match side {
                        0 => metric(&scored[at].0, &train_ids, false) - metric(&scored[REFERENCE].0, &train_ids, false),
                        _ => metric(&scored[at].1, &test_ids, true) - metric(&scored[REFERENCE].1, &test_ids, true),
                    };
                    let differences: Vec<f64> = resamples[at][side].iter().zip(&resamples[REFERENCE][side]).map(|(a, b)| a - b).collect();
                    let (lo, hi) = interval(&differences);
                    columns.push(format!("{whole:+.3} [{lo:+.2}, {hi:+.2}]"));
                }
                println!("  {set:<42}{:>8}   {:<24}{}", "", columns[0], columns[1]);
            }
        }
    }
    cox_report(&sets, &cases, &held, REFERENCE, seed);
    Ok(())
}

/// Penalties tried for the Cox model, largest first: of two that do
/// equally well the larger is kept.
const COX_PENALTIES: [f64; 5] = [10.0, 1.0, 0.1, 0.01, 0.001];

/// Cox's proportional hazards with a ridge penalty: a linear risk score
/// from features standardised on the patients fitted on.
struct Cox {
    mean: Vec<f64>,
    scale: Vec<f64>,
    weights: Vec<f64>,
}

impl Cox {
    fn score(&self, row: &[f32]) -> f64 {
        row.iter().zip(&self.mean).zip(&self.scale).zip(&self.weights).map(|(((x, m), s), w)| w * (*x as f64 - m) / s).sum()
    }
}

/// The negative partial log-likelihood per death, and its gradient in the
/// scores. Patients with the same day share one risk set (Breslow).
fn partial_likelihood(eta: &[f64], days: &[f64], dead: &[bool]) -> (f64, Vec<f64>) {
    let mut order: Vec<usize> = (0..eta.len()).collect();
    order.sort_by(|a, b| days[*b].total_cmp(&days[*a]));
    let top = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let risk: Vec<f64> = eta.iter().map(|e| (e - top).exp()).collect();
    let deaths = dead.iter().filter(|d| **d).count().max(1) as f64;
    // Latest day first: the sum over everybody still followed that day.
    let (mut loss, mut at_risk) = (0f64, 0f64);
    let mut groups: Vec<(usize, usize, f64)> = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let mut end = start;
        while end < order.len() && days[order[end]] == days[order[start]] {
            at_risk += risk[order[end]];
            end += 1;
        }
        let died = order[start..end].iter().filter(|i| dead[**i]).count() as f64;
        for i in order[start..end].iter().filter(|i| dead[**i]) {
            loss -= eta[*i] - top - at_risk.ln();
        }
        groups.push((start, end, died / at_risk));
        start = end;
    }
    // Earliest day first: each patient is in the risk set of every death
    // up to their own day.
    let mut gradient = vec![0f64; eta.len()];
    let mut seen = 0f64;
    for (start, end, share) in groups.iter().rev() {
        seen += share;
        for i in &order[*start..*end] {
            gradient[*i] = (risk[*i] * seen - dead[*i] as u8 as f64) / deaths;
        }
    }
    (loss / deaths, gradient)
}

/// A fit on the rows `rows` of `x`: gradient descent with a step that is
/// halved until the loss falls.
fn fit_cox(x: &Rows, rows: &[usize], days: &[f64], dead: &[bool], penalty: f64) -> Cox {
    let (n, width) = (rows.len(), x.width);
    let mut mean = vec![0f64; width];
    let mut scale = vec![0f64; width];
    for i in rows {
        for (m, v) in mean.iter_mut().zip(x.row(*i)) {
            *m += *v as f64 / n as f64;
        }
    }
    for i in rows {
        for ((s, m), v) in scale.iter_mut().zip(&mean).zip(x.row(*i)) {
            *s += (*v as f64 - m).powi(2) / n as f64;
        }
    }
    for s in &mut scale {
        *s = s.sqrt().max(1e-6);
    }
    let z: Vec<f64> = rows.iter().flat_map(|i| x.row(*i).iter().zip(&mean).zip(&scale).map(|((v, m), s)| (*v as f64 - m) / s)).collect();
    let (days, dead): (Vec<f64>, Vec<bool>) = rows.iter().map(|i| (days[*i], dead[*i])).unzip();
    let loss_at = |w: &[f64]| -> (f64, Vec<f64>) {
        let eta: Vec<f64> = z.chunks(width).map(|row| row.iter().zip(w).map(|(a, b)| a * b).sum()).collect();
        let (loss, in_eta) = partial_likelihood(&eta, &days, &dead);
        let mut gradient: Vec<f64> = w.iter().map(|w| penalty * w).collect();
        for (row, g) in z.chunks(width).zip(&in_eta) {
            for (out, v) in gradient.iter_mut().zip(row) {
                *out += g * v;
            }
        }
        (loss + 0.5 * penalty * w.iter().map(|w| w * w).sum::<f64>(), gradient)
    };
    let mut weights = vec![0f64; width];
    let (mut loss, mut gradient) = loss_at(&weights);
    let mut step = 1.0 / width as f64;
    for _ in 0..300 {
        let square: f64 = gradient.iter().map(|g| g * g).sum();
        if square < 1e-12 {
            break;
        }
        let mut moved = false;
        for _ in 0..30 {
            let trial: Vec<f64> = weights.iter().zip(&gradient).map(|(w, g)| w - step * g).collect();
            let (trial_loss, trial_gradient) = loss_at(&trial);
            if trial_loss <= loss - 0.25 * step * square {
                (weights, loss, gradient) = (trial, trial_loss, trial_gradient);
                step *= 2.0;
                moved = true;
                break;
            }
            step *= 0.5;
        }
        if !moved {
            break;
        }
    }
    Cox { mean, scale, weights }
}

/// Scores of the rows `test` from a Cox fit on the rows `train`, with the
/// penalty that gives the best mean concordance over folds of `train`.
fn cox_and_score(x: &Rows, days: &[f64], dead: &[bool], train: &[usize], test: &[usize]) -> (Vec<f64>, f64) {
    let pick = |rows: &[usize]| -> (Vec<f64>, Vec<bool>) { rows.iter().map(|i| (days[*i], dead[*i])).unzip() };
    let mut best = (f64::NEG_INFINITY, COX_PENALTIES[0]);
    for penalty in COX_PENALTIES {
        let mut folds = Vec::new();
        for fold in 0..FOLDS {
            let inside: Vec<usize> = train.iter().enumerate().filter(|(at, _)| at % FOLDS != fold).map(|(_, i)| *i).collect();
            let outside: Vec<usize> = train.iter().enumerate().filter(|(at, _)| at % FOLDS == fold).map(|(_, i)| *i).collect();
            let model = fit_cox(x, &inside, days, dead, penalty);
            let scores: Vec<f64> = outside.iter().map(|i| model.score(x.row(*i))).collect();
            let (d, e) = pick(&outside);
            let c = concordance(&scores, &d, &e);
            if c.is_finite() {
                folds.push(c);
            }
        }
        let mean = folds.iter().sum::<f64>() / folds.len().max(1) as f64;
        if mean > best.0 {
            best = (mean, penalty);
        }
    }
    let model = fit_cox(x, train, days, dead, best.1);
    (test.iter().map(|i| model.score(x.row(*i))).collect(), best.1)
}

/// The Cox section: concordance with the time of death, out of fold and
/// held out, per feature set and against the set at `reference`.
fn cox_report(sets: &[(String, Rows)], cases: &[&Case], held: &[bool], reference: usize, seed: u64) {
    let rows: Vec<usize> = (0..cases.len()).filter(|i| cases[*i].days.is_some()).collect();
    let days: Vec<f64> = cases.iter().map(|c| c.days.unwrap_or(0.0)).collect();
    let dead: Vec<bool> = cases.iter().map(|c| c.dead).collect();
    let train: Vec<usize> = rows.iter().copied().filter(|i| !held[*i]).collect();
    let test: Vec<usize> = rows.iter().copied().filter(|i| held[*i]).collect();
    let deaths = |rows: &[usize]| rows.iter().filter(|i| dead[**i]).count();
    println!("time of death, Cox model with a ridge penalty (all follow-up used; penalty by {FOLDS}-fold concordance inside the patients fitted on)");
    println!("  training patients: {}, {} died; held out: {}, {} died", train.len(), deaths(&train), test.len(), deaths(&test));
    let scored: Vec<(Vec<f64>, Vec<f64>, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = sets
            .iter()
            .map(|(_, x)| {
                let (train, test, days, dead) = (&train, &test, &days, &dead);
                scope.spawn(move || {
                    let mut out_of_fold = vec![0f64; train.len()];
                    for fold in 0..FOLDS {
                        let inside: Vec<usize> = (0..train.len()).filter(|i| i % FOLDS != fold).map(|i| train[i]).collect();
                        let outside: Vec<usize> = (0..train.len()).filter(|i| i % FOLDS == fold).collect();
                        let rows: Vec<usize> = outside.iter().map(|i| train[*i]).collect();
                        let (scores, _) = cox_and_score(x, days, dead, &inside, &rows);
                        for (at, score) in outside.iter().zip(scores) {
                            out_of_fold[*at] = score;
                        }
                    }
                    let (scores, penalty) = cox_and_score(x, days, dead, train, test);
                    (out_of_fold, scores, penalty)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a Cox fit panicked")).collect()
    });
    let (train_ids, test_ids): (Vec<usize>, Vec<usize>) = ((0..train.len()).collect(), (0..test.len()).collect());
    let whole = |scores: &[f64], rows: &[usize], side: &[usize]| -> f64 {
        let picked: Vec<f64> = rows.iter().map(|i| scores[*i]).collect();
        let (d, e): (Vec<f64>, Vec<bool>) = rows.iter().map(|i| (days[side[*i]], dead[side[*i]])).unzip();
        concordance(&picked, &d, &e)
    };
    // Out of fold each fold has its own fit: the concordance is taken
    // inside each fold and averaged.
    let folded = |scores: &[f64], rows: &[usize]| -> f64 {
        let folds: Vec<f64> = (0..FOLDS)
            .map(|fold| whole(scores, &rows.iter().copied().filter(|i| i % FOLDS == fold).collect::<Vec<_>>(), &train))
            .filter(|v| v.is_finite())
            .collect();
        folds.iter().sum::<f64>() / folds.len().max(1) as f64
    };
    println!("  concordance with the time of death");
    println!("  {:<42}{:>8}   {:<24}{}", "features", "penalty", "out of fold", "held out");
    let mut resamples: Vec<[Vec<f64>; 2]> = Vec::new();
    for ((set, _), (out_of_fold, scores, penalty)) in sets.iter().zip(&scored) {
        let a = bootstrap(&train_ids, 1000, seed, &|rows| folded(out_of_fold, rows));
        let b = bootstrap(&test_ids, 1000, seed, &|rows| whole(scores, rows, &test));
        let ((alo, ahi), (blo, bhi)) = (interval(&a), interval(&b));
        println!(
            "  {set:<42}{penalty:>8}   {:<24}{}",
            format!("{:.3} [{alo:.2}, {ahi:.2}]", folded(out_of_fold, &train_ids)),
            format!("{:.3} [{blo:.2}, {bhi:.2}]", whole(scores, &test_ids, &test))
        );
        resamples.push([a, b]);
    }
    println!("  minus {}:", sets[reference].0);
    for (at, (set, _)) in sets.iter().enumerate().filter(|(at, _)| *at != reference) {
        let mut columns = Vec::new();
        for side in 0..2 {
            let value = match side {
                0 => folded(&scored[at].0, &train_ids) - folded(&scored[reference].0, &train_ids),
                _ => whole(&scored[at].1, &test_ids, &test) - whole(&scored[reference].1, &test_ids, &test),
            };
            let differences: Vec<f64> = resamples[at][side].iter().zip(&resamples[reference][side]).map(|(a, b)| a - b).collect();
            let (lo, hi) = interval(&differences);
            columns.push(format!("{value:+.3} [{lo:+.2}, {hi:+.2}]"));
        }
        println!("  {set:<42}{:>8}   {:<24}{}", "", columns[0], columns[1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_is_read_by_column_name_and_answers_the_questions() {
        let text = "PatientID,age,clinical.T.Stage,Clinical.N.Stage,Clinical.M.Stage,Overall.Stage,Histology,gender,Survival.time,deadstatus.event\n\
                    A,78.5,2,3,0,IIIb,large cell,male,2165,1\n\
                    B,NA,4,0,0,I,nos,female,155, 1\n\
                    C,60,5,4,0,NA,NA,male,300,0\n";
        let table = read_table(text).unwrap();
        assert_eq!(table.len(), 3);
        assert_eq!(table["A"], Case { age: Some(78.5), male: true, t: Some(2), n: Some(3), stage: Some("IIIb".into()), days: Some(2165.0), dead: true });
        assert_eq!(table["B"].age, None);
        assert!(table["B"].dead && !table["B"].male);
        let answers = |name: &str| -> Vec<Option<bool>> { questions().iter().map(|(_, answer)| answer(&table[name])).collect() };
        // A lived past two years and died later; B died early; C left
        // follow-up alive before two years and has values outside the scale.
        assert_eq!(answers("A"), [Some(false), Some(true), Some(false), Some(true)]);
        assert_eq!(answers("B"), [Some(true), Some(false), Some(true), Some(false)]);
        assert_eq!(answers("C"), [None, None, None, None]);
    }

    #[test]
    fn concordance_counts_the_pairs_death_orders() {
        // Deaths at 10 and 20 days, one patient alive at 15, one at 30.
        let (days, dead) = ([10.0, 20.0, 15.0, 30.0], [true, true, false, false]);
        // Pairs: 10 before 20, 15 and 30; 20 before 30. The patient alive
        // at 15 is not known to outlive the death at 20.
        assert_eq!(concordance(&[4.0, 3.0, 2.0, 1.0], &days, &dead), 1.0);
        assert_eq!(concordance(&[1.0, 2.0, 3.0, 4.0], &days, &dead), 0.0);
        assert_eq!(concordance(&[1.0, 1.0, 1.0, 1.0], &days, &dead), 0.5);
        assert_eq!(concordance(&[4.0, 1.0, 2.0, 3.0], &days, &dead), 0.75);
        assert!(concordance(&[1.0, 2.0], &[5.0, 6.0], &[false, false]).is_nan());
    }

    #[test]
    fn cox_finds_the_feature_that_orders_the_deaths() {
        // Forty patients; the first feature orders the days of death, the
        // second is the same for everybody but one. Every fourth patient
        // leaves follow-up alive.
        let mut x = Rows::new(2);
        let (mut days, mut dead) = (Vec::new(), Vec::new());
        for i in 0..40 {
            x.data.extend([i as f32, (i == 7) as u8 as f32]);
            days.push(400.0 - 10.0 * i as f64);
            dead.push(i % 4 != 0);
        }
        let rows: Vec<usize> = (0..40).collect();
        let model = fit_cox(&x, &rows, &days, &dead, 0.01);
        assert!(model.weights[0] > 1.0 && model.weights[0] > 10.0 * model.weights[1].abs(), "{:?}", model.weights);
        let scores: Vec<f64> = rows.iter().map(|i| model.score(x.row(*i))).collect();
        assert_eq!(concordance(&scores, &days, &dead), 1.0);
        // A heavier penalty gives a smaller weight.
        assert!(fit_cox(&x, &rows, &days, &dead, 10.0).weights[0] < model.weights[0]);
        // The gradient in the scores sums to zero, and matches a difference.
        let eta: Vec<f64> = (0..40).map(|i| (i as f64 * 0.37).sin()).collect();
        let (loss, gradient) = partial_likelihood(&eta, &days, &dead);
        assert!(gradient.iter().sum::<f64>().abs() < 1e-12);
        let mut moved = eta.clone();
        moved[5] += 1e-6;
        let numeric = (partial_likelihood(&moved, &days, &dead).0 - loss) / 1e-6;
        assert!((numeric - gradient[5]).abs() < 1e-5, "{numeric} {}", gradient[5]);
        // Scores on rows left out come from the fit on the others.
        let (train, test): (Vec<usize>, Vec<usize>) = rows.iter().partition(|i| *i % 5 != 0);
        let (scores, _) = cox_and_score(&x, &days, &dead, &train, &test);
        let (d, e): (Vec<f64>, Vec<bool>) = test.iter().map(|i| (days[*i], dead[*i])).unzip();
        assert_eq!(concordance(&scores, &d, &e), 1.0);
    }

    #[test]
    fn patient_rows_are_read_once_per_key() {
        let mut described = Described::default();
        described.read("A\ttrain\ttumour volume, ml\t12.5\nA\ttrain\tm: thorax\t1 2\nB\theld out\tm: thorax\t3 4\n").unwrap();
        described.read("A\ttrain\tm: thorax\t9 9\nA\ttrain\tv: tumour\t5\n").unwrap();
        assert_eq!(described.keys, ["tumour volume, ml", "m: thorax", "v: tumour"]);
        assert_eq!(described.rows["m: thorax"]["A"], [1.0, 2.0]);
        assert_eq!(described.rows["v: tumour"]["A"], [5.0]);
        assert!(described.held_out["B"] && !described.held_out["A"]);
        assert!(described.read("B\ttrain\tx\t1\n").is_err());
        assert!(described.read("A\ttrain\ty\tone\n").is_err());
    }
}
