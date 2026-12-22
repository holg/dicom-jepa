//! SADL, the Supply And Demand Loss of Sun et al., "SADL: On the
//! Demand-Supply Geometry of Representation Collapse" (arXiv:2611.21596),
//! as an optional regulariser on the MiniJepa3D context encoder.
//!
//! The idea: read a *demand* capacity `q` from the representation the loss
//! is taken at (`Z`, never differentiated), measure the *supply* capacity
//! `k` of the encoder representation `H`, and penalise the encoder only
//! when supply is short:
//!
//! ```text
//! S = max(0, log(q + eps) - log(k + eps))^2          (paper Eq. 9)
//! L = L_task + lambda_s * S(H, sg(Z))                (paper Eq. 10)
//! ```
//!
//! # The math, as implemented
//!
//! Rows are samples: `U` is `n x d`, `mu` its column mean, `Sigma_U` the
//! covariance of the centred rows (divided by `n`), `e_U` the mean square
//! of all entries of the *uncentred* `U`, `m = min(d, n - 1)`.
//!
//! * Excitation (Eq. 3): how much of the energy is variation between
//!   samples, and over how many directions.
//!   `F_exc(U) = logdet(I + g Sigma_U / e_U) / (m log(1 + g d / m))`
//! * Transmission (Eqs. 4, 5): regularised canonical correlations between
//!   `H` and `Z`. With `A_U = Sigma_U + r t_U I`, `t_U = tr(Sigma_U) / d`
//!   and `K = A_H^-1/2 Sigma_HZ A_Z^-1/2`:
//!   `F_tr(H, Z) = logdet(I + g K' K) / (m log(1 + g))`
//! * Demand (Eq. 7): `q = q_reg^(1 - a) * F_exc(sg(Z))^a`
//! * Supply (Eq. 8): `k = min(F_exc(H), F_tr(H, sg(Z)))`
//!
//! Defaults are the reference code's: `g` (snr) 9, `r` (ridge) 1e-3,
//! `a` 0.5, `eps` 1e-6.
//!
//! # Where this differs from the paper and from `zju3dv/SADL`
//!
//! * **No demand regulariser.** The paper trains with a regulariser `D` on
//!   `Z` (SIGReg, VISReg) and takes `q_reg = clip(1 - D(Z) / D(0), 0, 1)`
//!   from it. MiniJepa3D has none: its collapse guard is the
//!   moving-average target encoder. So `q_reg` is 1 and the demand is
//!   `F_exc(Z)^a` alone. Nothing then holds the demand up: if the targets
//!   themselves lose variation, the demand falls with them and the penalty
//!   switches off. `--sadl-target-q` pins the demand to a fixed value for
//!   that reason.
//! * **What `Z` is.** The paper's `Z` is a projector output. Here the loss
//!   is taken against the target encoder's tokens, normalised per token,
//!   so those are `Z`: all tokens of the batch for the demand, and the
//!   tokens at the visible positions, row for row with `H`, for the
//!   transmission. The predictor's output is not used: its rows are the
//!   hidden tokens and do not line up with the rows of `H`.
//! * **Rows are tokens, not pooled frames.** The paper pools one vector
//!   per frame and has 2,048 rows per step. A batch of 16 clips would give
//!   16 rows for a width of 192, where every canonical correlation is 1 by
//!   construction; tokens give `batch * visible tokens` rows. Tokens of one
//!   clip are not independent samples, so the capacities are optimistic.
//! * **Normalisation** follows the paper (`m = min(d, n - 1)`); the code
//!   divides by `d`, which is the same whenever `n - 1 >= d`.
//! * **How the log-determinants are differentiated.** Burn has no
//!   differentiable factorisation, so each `logdet(M)` is evaluated on the
//!   CPU in f64 (Cholesky) together with `M^-1`, and enters the graph as
//!   `sum(sg(M^-1) * M) + constant`, whose gradient `tr(M^-1 dM)` is the
//!   exact gradient of `logdet(M)`. The transmission term uses
//!   `logdet(I + g K' K) = logdet(A_H + g B) - logdet(A_H)` with
//!   `B = Sigma_HZ A_Z^-1 Sigma_ZH`, which needs no matrix square root.
//!   The relative ridge `r t_H` stays in the graph, as the reference code
//!   insists.
//!   The matrix `A_H + g B` is formed a second time on the CPU in f64 for
//!   its value and inverse: in f32 it stops being positive definite once
//!   `H` is close to one direction, which is the case this loss is for.
//!
//! Gradients reach `H` only; `Z` is detached on entry.

use burn::tensor::{Tensor, TensorData};

#[derive(Debug, Clone, Copy)]
pub struct SadlConfig {
    pub snr: f64,
    pub ridge: f64,
    /// Exponent of the excitation of `Z` in the demand.
    pub alpha: f64,
    pub eps: f64,
    /// A fixed demand instead of the one read from `Z`.
    pub target_q: Option<f64>,
}

impl SadlConfig {
    pub const DEFAULT: SadlConfig = SadlConfig { snr: 9.0, ridge: 1e-3, alpha: 0.5, eps: 1e-6, target_q: None };
}

/// The penalty and what it was computed from.
pub struct Sadl {
    /// `S`, one value, with gradient into `H`.
    pub loss: Tensor<1>,
    pub demand_q: f64,
    pub supply_k: f64,
    pub k_exc: f64,
    pub k_tr: f64,
    /// Share of the energy of `H` that is variation between rows, the rest
    /// being the mean all rows share: `tr(Sigma_H) / (d e_H)`.
    pub centred_energy: f64,
    /// Participation ratio of the covariance of `H`,
    /// `tr(Sigma)^2 / tr(Sigma^2)`: an effective rank between 1 and `d`.
    pub effective_rank: f64,
}

/// Inverse and log-determinant of a symmetric positive definite matrix,
/// by Cholesky; `None` if it is not positive definite. Only the lower
/// triangle of `a` is read, so a matrix that rounding left slightly
/// asymmetric is taken as symmetric.
pub fn spd_inverse_logdet(a: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(sum > 0.0) || !sum.is_finite() {
                    return None;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let logdet = 2.0 * (0..n).map(|i| l[i * n + i].ln()).sum::<f64>();
    // Invert L by forward substitution, then A^-1 = L^-T L^-1.
    let mut li = vec![0f64; n * n];
    for c in 0..n {
        for i in c..n {
            let mut sum = if i == c { 1.0 } else { 0.0 };
            for k in c..i {
                sum -= l[i * n + k] * li[k * n + c];
            }
            li[i * n + c] = sum / l[i * n + i];
        }
    }
    let mut inverse = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in i..n {
                sum += li[k * n + i] * li[k * n + j];
            }
            inverse[i * n + j] = sum;
            inverse[j * n + i] = sum;
        }
    }
    Some((inverse, logdet))
}

fn read(t: Tensor<3>) -> Result<Vec<f64>, String> {
    let values: Vec<f32> = t.detach().into_data().try_to_vec().map_err(|e| format!("{e:?}"))?;
    Ok(values.into_iter().map(f64::from).collect())
}

/// Covariance of the rows of `x` (`[n, d]`), centred, divided by `n`, with
/// the centred rows.
fn covariance(x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
    let n = x.dims()[0];
    let centred = x.clone() - x.mean_dim(0);
    (centred.clone().transpose().matmul(centred.clone()) / n as f32, centred)
}

/// `logdet(m)` as a one-value tensor whose gradient is exact: the value
/// and the inverse come from the CPU.
fn logdet(m: Tensor<2>, values: &[f64], d: usize, what: &str) -> Result<(Tensor<1>, f64), String> {
    let (inverse, value) = spd_inverse_logdet(values, d).ok_or_else(|| format!("SADL: {what} is not positive definite"))?;
    let inverse = Tensor::<2>::from_data(
        TensorData::new(inverse.iter().map(|v| *v as f32).collect::<Vec<f32>>(), [d, d]),
        &m.device(),
    );
    let linear = (m * inverse).sum();
    Ok((linear.clone() - linear.detach() + value as f32, value))
}

/// The SADL penalty.
///
/// * `h`: `[batch, tokens, d]`, the context encoder's output, with
///   gradient.
/// * `z_aligned`: `[batch, tokens, d_z]`, the endpoint at the same tokens.
/// * `z_all`: `[batch, any, d_z]`, the endpoint the demand is read from.
///
/// Both `z` tensors are detached here.
pub fn sadl(h: Tensor<3>, z_aligned: Tensor<3>, z_all: Tensor<3>, config: &SadlConfig) -> Result<Sadl, String> {
    let [batch, tokens, d] = h.dims();
    let [zb, zt, dz] = z_aligned.dims();
    if (zb, zt) != (batch, tokens) {
        return Err("SADL: H and the aligned Z must have the same rows".into());
    }
    let n = batch * tokens;
    if n < 2 {
        return Err("SADL needs at least two rows".into());
    }
    let device = h.device();
    let eye = |size: usize| {
        let mut values = vec![0f32; size * size];
        for i in 0..size {
            values[i * size + i] = 1.0;
        }
        Tensor::<2>::from_data(TensorData::new(values, [size, size]), &device)
    };
    let (g, r, eps) = (config.snr as f32, config.ridge as f32, config.eps as f32);

    // The Z side: no gradient anywhere.
    let z = z_aligned.detach().reshape([n, dz]);
    let (sigma_z, z_centred) = covariance(z);
    let tau_z = ((sigma_z.clone() * eye(dz)).sum() / dz as f32).clamp_min(eps);
    let a_z = sigma_z + eye(dz) * tau_z.unsqueeze::<2>() * r;
    let [ab, at, _] = z_all.dims();
    let all = z_all.detach().reshape([ab * at, dz]);
    let energy_all = all.clone().powi_scalar(2).mean().clamp_min(eps);
    let (sigma_all, _) = covariance(all);
    let m_demand = eye(dz) + sigma_all / energy_all.unsqueeze::<2>() * g;
    let z_side = read(Tensor::stack::<3>(vec![a_z, m_demand], 0))?;
    let (a_z_values, m_demand_values) = z_side.split_at(dz * dz);
    let (a_z_inverse, _) = spd_inverse_logdet(a_z_values, dz).ok_or("SADL: the covariance of Z is not positive definite")?;
    let demand_rows = ab * at;
    let m_z = dz.min(demand_rows.saturating_sub(1)).max(1) as f64;
    let q_exc = match spd_inverse_logdet(m_demand_values, dz) {
        Some((_, value)) => (value / (m_z * (1.0 + config.snr * dz as f64 / m_z).ln())).clamp(0.0, 1.0),
        None => return Err("SADL: the excitation matrix of Z is not positive definite".into()),
    };
    // No demand regulariser: q_reg is 1.
    let demand_q = config.target_q.unwrap_or_else(|| q_exc.powf(config.alpha));

    // The H side, in the graph.
    let h2 = h.reshape([n, d]);
    let energy = h2.clone().powi_scalar(2).mean().clamp_min(eps);
    let (sigma_h, h_centred) = covariance(h2);
    let trace = (sigma_h.clone() * eye(d)).sum();
    let m_exc = eye(d) + sigma_h.clone() / energy.clone().unsqueeze::<2>() * g;
    let tau_h = (trace.clone() / d as f32).clamp_min(eps);
    let a_h = sigma_h.clone() + eye(d) * tau_h.unsqueeze::<2>() * r;
    let cross = h_centred.transpose().matmul(z_centred) / n as f32;
    let w = Tensor::<2>::from_data(
        TensorData::new(a_z_inverse.iter().map(|v| *v as f32).collect::<Vec<f32>>(), [dz, dz]),
        &device,
    );
    let cross_values = cross.clone();
    let b = cross.clone().matmul(w).matmul(cross.transpose());
    let p = a_h.clone() + b * g;
    let squares = sigma_h.clone().powi_scalar(2).sum();
    if d != dz {
        return Err("SADL: H and Z must have the same width here".into());
    }
    let h_side = read(Tensor::stack::<3>(vec![m_exc.clone(), a_h.clone(), cross_values], 0))?;
    // P is formed again on the CPU in f64 from A_H and the cross-covariance:
    // in f32, Sigma_HZ A_Z^-1 Sigma_ZH loses its positive definiteness to
    // rounding once H is close to one direction.
    let (a_h_values, cross_values) = (&h_side[d * d..2 * d * d], &h_side[2 * d * d..]);
    let mut cw = vec![0f64; d * dz];
    for i in 0..d {
        for k in 0..dz {
            let c = cross_values[i * dz + k];
            if c != 0.0 {
                for j in 0..dz {
                    cw[i * dz + j] += c * a_z_inverse[k * dz + j];
                }
            }
        }
    }
    let mut p_values = vec![0f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let b: f64 = (0..dz).map(|k| cw[i * dz + k] * cross_values[j * dz + k]).sum();
            let value = (a_h_values[i * d + j] + a_h_values[j * d + i]) / 2.0 + config.snr * b;
            p_values[i * d + j] = value;
            p_values[j * d + i] = value;
        }
    }
    let scalars: Vec<f32> = Tensor::cat(vec![trace, energy, squares], 0)
        .detach()
        .into_data()
        .try_to_vec()
        .map_err(|e| format!("{e:?}"))?;
    let (trace, energy, squares) = (scalars[0] as f64, scalars[1] as f64, scalars[2] as f64);

    let m = d.min(n - 1) as f64;
    let (exc, _) = logdet(m_exc, &h_side[..d * d], d, "the excitation matrix of H")?;
    let (ld_a, _) = logdet(a_h, &h_side[d * d..2 * d * d], d, "the covariance of H")?;
    let (ld_p, _) = logdet(p, &p_values, d, "the transmission matrix")?;
    let k_exc_t = (exc / (m * (1.0 + config.snr * d as f64 / m).ln()) as f32).clamp(0.0, 1.0);
    let m_tr = (d.min(dz).min(n - 1)) as f64;
    let k_tr_t = ((ld_p - ld_a) / (m_tr * (1.0 + config.snr).ln()) as f32).clamp(0.0, 1.0);
    let value = |t: &Tensor<1>| -> Result<f64, String> {
        let v: Vec<f32> = t.clone().detach().into_data().try_to_vec().map_err(|e| format!("{e:?}"))?;
        Ok(v[0] as f64)
    };
    let (k_exc, k_tr) = (value(&k_exc_t)?, value(&k_tr_t)?);
    let supply = if k_exc <= k_tr { k_exc_t } else { k_tr_t };
    let supply_k = k_exc.min(k_tr);
    let gap = ((supply + eps).log().neg() + ((demand_q + config.eps).ln() as f32)).clamp_min(0.0);
    Ok(Sadl {
        loss: gap.powi_scalar(2),
        demand_q,
        supply_k,
        k_exc,
        k_tr,
        centred_energy: (trace / (d as f64 * energy)).clamp(0.0, 1.0),
        effective_rank: if squares > 0.0 { trace * trace / squares } else { 0.0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mini::Rng;

    fn noise(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.below(20001) as f32 / 10000.0 - 1.0).collect()
    }

    fn tensor(values: Vec<f32>, shape: [usize; 3], device: &burn::tensor::Device) -> Tensor<3> {
        Tensor::<3>::from_data(TensorData::new(values, shape), device)
    }

    fn scalar(t: &Tensor<1>) -> f32 {
        t.clone().into_data().try_to_vec::<f32>().unwrap()[0]
    }

    #[test]
    fn cholesky_inverse_and_logdet() {
        // [[4, 2], [2, 3]]: determinant 8, inverse [[3, -2], [-2, 4]] / 8.
        let (inverse, logdet) = spd_inverse_logdet(&[4.0, 2.0, 2.0, 3.0], 2).unwrap();
        assert!((logdet - 8f64.ln()).abs() < 1e-12);
        for (got, want) in inverse.iter().zip([0.375, -0.25, -0.25, 0.5]) {
            assert!((got - want).abs() < 1e-12);
        }
        assert!(spd_inverse_logdet(&[1.0, 2.0, 2.0, 1.0], 2).is_none());
    }

    #[test]
    fn no_penalty_when_supply_meets_demand() {
        let (device, _) = crate::device();
        let mut rng = Rng(11);
        // H is Z: it transmits everything and is as excited as Z.
        let z = tensor(noise(&mut rng, 4 * 50 * 6), [4, 50, 6], &device);
        let config = SadlConfig { alpha: 1.0, ..SadlConfig::DEFAULT };
        let s = sadl(z.clone(), z.clone(), z.clone(), &config).unwrap();
        // Supply equals demand here up to f32 rounding of the same number.
        assert!(scalar(&s.loss) < 1e-10, "q {} k {}", s.demand_q, s.supply_k);
        assert!(s.supply_k >= s.demand_q - 1e-6);
        assert!(s.k_tr > 0.99, "H is Z: everything is transmitted, got {}", s.k_tr);
        // Supply clearly above a pinned demand: exactly zero.
        let below = SadlConfig { target_q: Some(0.5), ..SadlConfig::DEFAULT };
        assert_eq!(scalar(&sadl(z.clone(), z.clone(), z, &below).unwrap().loss), 0.0);
        assert!(s.effective_rank > 4.0 && s.effective_rank <= 6.0 + 1e-6);
    }

    #[test]
    fn penalty_when_all_rows_share_one_direction() {
        let (device, _) = crate::device();
        let mut rng = Rng(12);
        let z = tensor(noise(&mut rng, 4 * 50 * 6), [4, 50, 6], &device);
        // Near collapse: one large shared vector plus a little variation.
        let shared = [5.0, -3.0, 4.0, 2.0, -6.0, 1.0];
        let h: Vec<f32> = noise(&mut rng, 4 * 50 * 6).iter().enumerate().map(|(i, v)| shared[i % 6] + 0.01 * v).collect();
        let s = sadl(tensor(h, [4, 50, 6], &device), z.clone(), z, &SadlConfig::DEFAULT).unwrap();
        let loss = scalar(&s.loss);
        assert!(loss > 0.0 && loss.is_finite(), "{loss}");
        assert!(s.supply_k < s.demand_q);
        assert!(s.centred_energy < 0.01, "{}", s.centred_energy);
        // A fixed demand below the supply switches the penalty off.
        let mut rng = Rng(12);
        let z = tensor(noise(&mut rng, 4 * 50 * 6), [4, 50, 6], &device);
        let h = tensor(noise(&mut rng, 4 * 50 * 6), [4, 50, 6], &device);
        let pinned = SadlConfig { target_q: Some(1e-4), ..SadlConfig::DEFAULT };
        assert_eq!(scalar(&sadl(h, z.clone(), z, &pinned).unwrap().loss), 0.0);
    }

    #[test]
    fn gradient_reaches_h_only_and_matches_finite_differences() {
        let (plain, _) = crate::device();
        let device = plain.autodiff();
        let mut rng = Rng(13);
        let shape = [2, 30, 4];
        let z_values = noise(&mut rng, 2 * 30 * 4);
        let shared = [2.0, -1.0, 1.5, 0.5];
        let h_values: Vec<f32> = noise(&mut rng, 2 * 30 * 4).iter().enumerate().map(|(i, v)| shared[i % 4] + 0.3 * v).collect();
        let config = SadlConfig::DEFAULT;
        let loss_at = |values: Vec<f32>| -> f32 {
            let z = tensor(z_values.clone(), shape, &device);
            scalar(&sadl(tensor(values, shape, &device), z.clone(), z, &config).unwrap().loss)
        };

        let h = tensor(h_values.clone(), shape, &device).require_grad();
        let z = tensor(z_values.clone(), shape, &device).require_grad();
        let s = sadl(h.clone(), z.clone(), z.clone(), &config).unwrap();
        assert!(scalar(&s.loss) > 0.0, "the test needs an active penalty");
        let grads = s.loss.backward();
        let dh: Vec<f32> = h.grad(&grads).expect("H has a gradient").into_data().try_to_vec().unwrap();
        assert!(dh.iter().any(|v| v.abs() > 0.0));
        let dz = z.grad(&grads).map(|g| g.into_data().try_to_vec::<f32>().unwrap());
        assert!(dz.is_none_or(|g| g.iter().all(|v| *v == 0.0)), "Z must get no gradient");

        // Central differences on a few entries, in f32: loose tolerance.
        for index in [0usize, 7, 101, 239] {
            let step = 1e-2;
            let (mut up, mut down) = (h_values.clone(), h_values.clone());
            up[index] += step;
            down[index] -= step;
            let numeric = (loss_at(up) - loss_at(down)) / (2.0 * step);
            let scale = numeric.abs().max(dh[index].abs()).max(1e-3);
            assert!(
                (numeric - dh[index]).abs() / scale < 0.15,
                "entry {index}: autodiff {} against finite differences {numeric}",
                dh[index]
            );
        }
    }
}
