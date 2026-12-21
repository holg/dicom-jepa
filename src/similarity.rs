//! How embeddings relate along the scan axis: the check that a model has
//! picked up anatomy rather than nothing (collapse) or only its own
//! positional signal.

/// One embedding at a slice index. `group` names embeddings that share a
/// systematic offset unrelated to anatomy, such as the frame index inside a
/// video model's clip; the mean of each group is removed before comparing.
pub struct Row {
    pub slice: usize,
    pub group: usize,
    pub values: Vec<f32>,
}

pub struct Report {
    /// Positions, in slice order.
    pub slices: Vec<usize>,
    /// `n * n` cosines of the centred embeddings.
    pub cosine: Vec<f32>,
    /// Variance across positions, per dimension, before normalising. Near
    /// zero means every position got the same embedding.
    pub variance: f32,
}

pub fn analyse(mut rows: Vec<Row>) -> Report {
    rows.sort_by_key(|r| r.slice);
    let n = rows.len();
    let width = rows.first().map_or(0, |r| r.values.len());
    let groups = rows.iter().map(|r| r.group).max().map_or(0, |g| g + 1);
    let mut means = vec![vec![0f32; width]; groups];
    let mut counts = vec![0usize; groups];
    for r in &rows {
        counts[r.group] += 1;
        for (m, v) in means[r.group].iter_mut().zip(&r.values) {
            *m += v;
        }
    }
    for (mean, count) in means.iter_mut().zip(&counts) {
        mean.iter_mut().for_each(|m| *m /= (*count).max(1) as f32);
    }
    let mut variance = 0f32;
    let centred: Vec<Vec<f32>> = rows
        .iter()
        .map(|r| {
            let c: Vec<f32> = r.values.iter().zip(&means[r.group]).map(|(v, m)| v - m).collect();
            let square: f32 = c.iter().map(|x| x * x).sum();
            variance += square;
            let norm = square.sqrt().max(1e-12);
            c.into_iter().map(|x| x / norm).collect()
        })
        .collect();
    let mut cosine = vec![0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            cosine[i * n + j] = centred[i].iter().zip(&centred[j]).map(|(a, b)| a * b).sum();
        }
    }
    Report {
        slices: rows.iter().map(|r| r.slice).collect(),
        cosine,
        variance: variance / (n * width).max(1) as f32,
    }
}

impl Report {
    /// Mean cosine for pairs `distance` slices apart, and the pair count.
    pub fn at_distance(&self, distance: usize) -> (f32, usize) {
        let n = self.slices.len();
        let (mut sum, mut count) = (0f32, 0usize);
        for i in 0..n {
            for j in i + 1..n {
                if self.slices[j] - self.slices[i] == distance {
                    sum += self.cosine[i * n + j];
                    count += 1;
                }
            }
        }
        (sum / count.max(1) as f32, count)
    }

    /// Up to `rows` distances spread from the nearest to the farthest.
    pub fn print(&self, step_mm: f64, rows: usize) {
        let n = self.slices.len();
        println!(
            "positions   {n} along the scan axis; variance across positions {:.4} per dimension",
            self.variance
        );
        let mut distances: Vec<usize> = (0..n)
            .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
            .map(|(i, j)| self.slices[j] - self.slices[i])
            .filter(|d| *d > 0)
            .collect();
        distances.sort_unstable();
        distances.dedup();
        if distances.is_empty() {
            return;
        }
        let shown: Vec<usize> = if distances.len() > rows {
            (0..rows).map(|k| distances[k * (distances.len() - 1) / (rows - 1)]).collect()
        } else {
            distances
        };
        println!("similarity  mean cosine of centred embeddings by distance along the axis:");
        for d in shown {
            let (mean, count) = self.at_distance(d);
            println!("  {:>7.1} mm  {mean:+.3}  ({count} pairs)", d as f64 * step_mm);
        }
    }

    /// Grey PNG, one cell per pair of positions, -1 black to +1 white, the
    /// first slice at the top left.
    pub fn write_png(&self, path: &str) -> Result<(), String> {
        let n = self.slices.len();
        let scale = (512 / n.max(1)).max(1);
        let side = n * scale;
        let mut pixels = vec![0u8; side * side];
        for y in 0..side {
            for x in 0..side {
                let v = self.cosine[(y / scale) * n + x / scale];
                pixels[y * side + x] = ((v + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            }
        }
        let file = std::fs::File::create(path).map_err(|e| format!("{path}: {e}"))?;
        let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), side as u32, side as u32);
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::Eight);
        encoder
            .write_header()
            .and_then(|mut w| w.write_image_data(&pixels))
            .map_err(|e| format!("{path}: {e}"))?;
        println!("map         {path}: {n} x {n} positions");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_offsets_are_removed_and_neighbours_score_higher() {
        // Value = position along one axis, plus a large per-group offset.
        let rows: Vec<Row> = (0..8)
            .map(|i| Row {
                slice: i,
                group: i % 2,
                values: vec![i as f32 - 3.5, if i < 4 { 1.0 } else { -1.0 }, 100.0 * (i % 2) as f32],
            })
            .collect();
        let report = analyse(rows);
        assert!(report.variance > 0.1);
        assert!(report.at_distance(1).0 > report.at_distance(7).0);
        assert!(report.cosine[1] > 0.5, "groups 0 and 1 compare after centring");
    }
}
