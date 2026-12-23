//! `dicom-jepa paired`: encoders compared patient by patient.
//!
//! `probe --out dir` writes `dir/brick-dice.tsv` and, with a large
//! encoder, `dir/fine-brick-dice.tsv`: per held-out patient the Dice and
//! the average precision of each feature set. Two encoders scored in two
//! runs can then be compared on the same patients: this command takes the
//! last feature set of each file (the large encoder when there is one)
//! and gives the mean difference of every pair with an interval from
//! resampling patients. No image is read.

use crate::eval::{bootstrap, interval};
use crate::Options;
use std::collections::BTreeMap;

/// The last feature set of a per-patient file: its name and, per
/// patient, Dice and average precision.
fn last_columns(text: &str) -> Result<(String, BTreeMap<String, [f64; 2]>), String> {
    let mut lines = text.lines().filter(|l| !l.is_empty());
    let header: Vec<&str> = lines.next().ok_or("empty file")?.split('\t').collect();
    let (dice, precision) = match header.as_slice() {
        [.., dice, precision] => (dice.strip_prefix("Dice: "), precision.strip_prefix("AP: ")),
        _ => (None, None),
    };
    let name = match (dice, precision) {
        (Some(a), Some(b)) if a == b && header.len() >= 4 => a.to_string(),
        _ => return Err("the last two columns are not the Dice and AP of one feature set".into()),
    };
    let mut rows = BTreeMap::new();
    for line in lines {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() != header.len() {
            return Err(format!("a row of {} fields under {} headings", fields.len(), header.len()));
        }
        let value = |at: usize| fields[at].parse::<f64>().map_err(|_| format!("not a number: {}", fields[at]));
        rows.insert(fields[0].to_string(), [value(fields.len() - 2)?, value(fields.len() - 1)?]);
    }
    Ok((name, rows))
}

/// The mean of the finite values among `rows`.
fn mean_of(values: &[f64], rows: &[usize]) -> f64 {
    let finite: Vec<f64> = rows.iter().map(|i| values[*i]).filter(|v| v.is_finite()).collect();
    finite.iter().sum::<f64>() / finite.len().max(1) as f64
}

pub fn paired_command(options: Options) -> Result<(), String> {
    let paths: Vec<&str> = options.study.split(',').filter(|p| !p.is_empty()).collect();
    if paths.len() < 2 {
        return Err("paired needs two or more per-patient files written by probe --out, joined by commas".into());
    }
    let mut sets = Vec::new();
    for path in &paths {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        sets.push(last_columns(&text).map_err(|e| format!("{path}: {e}"))?);
    }
    let patients: Vec<&String> = sets[0].1.keys().filter(|p| sets.iter().all(|(_, rows)| rows.contains_key(*p))).collect();
    if patients.len() < 2 {
        return Err("the files share fewer than two patients".into());
    }
    let ids: Vec<usize> = (0..patients.len()).collect();
    println!("paired      {} patients in every file; mean over patients, intervals from resampling them", patients.len());
    let summary = |values: &[f64], signed: bool| -> String {
        let (lo, hi) = interval(&bootstrap(&ids, 2000, options.seed, &|rows| mean_of(values, rows)));
        match signed {
            true => format!("{:+.3} [{lo:+.3}, {hi:+.3}]", mean_of(values, &ids)),
            false => format!("{:.3} [{lo:.3}, {hi:.3}]", mean_of(values, &ids)),
        }
    };
    for (metric, title) in ["Dice", "average precision"].iter().enumerate() {
        println!("{title}");
        let columns: Vec<Vec<f64>> = sets.iter().map(|(_, rows)| patients.iter().map(|p| rows[*p][metric]).collect()).collect();
        for ((name, _), values) in sets.iter().zip(&columns) {
            let judged = values.iter().filter(|v| v.is_finite()).count();
            println!("  {name:<54}{}   ({judged} patients)", summary(values, false));
        }
        for a in 0..sets.len() {
            for b in a + 1..sets.len() {
                // A patient without a value in one of the two is left out.
                let difference: Vec<f64> = columns[a].iter().zip(&columns[b]).map(|(x, y)| x - y).collect();
                let ahead = difference.iter().filter(|d| **d > 0.0).count();
                let judged = difference.iter().filter(|d| d.is_finite()).count();
                println!(
                    "  {:<54}{}   (first ahead in {ahead} of {judged})",
                    format!("{} minus {}", sets[a].0, sets[b].0),
                    summary(&difference, true)
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_feature_set_of_a_file_is_read() {
        let text = "patient\tceiling\tDice: position\tAP: position\tDice: big, frozen\tAP: big, frozen\n\
                    A\t0.5\t0.01\t0.02\t0.30\t0.60\n\
                    B\t0.4\t0.03\t0.04\t0.10\tNaN\n";
        let (name, rows) = last_columns(text).unwrap();
        assert_eq!(name, "big, frozen");
        assert_eq!(rows["A"], [0.30, 0.60]);
        assert_eq!(rows["B"][0], 0.10);
        assert!(rows["B"][1].is_nan());
        // A patient without a value is left out of the mean.
        assert_eq!(mean_of(&[0.6, f64::NAN, 0.2], &[0, 1, 2]), 0.4);
        assert!(last_columns("patient\tceiling\tDice: a\tAP: b\nA\t1\t2\t3\n").is_err());
        assert!(last_columns("patient\tceiling\tDice: a\tAP: a\nA\t1\t2\n").is_err());
    }
}
