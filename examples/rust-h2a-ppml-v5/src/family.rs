//! Canonical-link quasi-likelihood families used by the general GLM and ETWFE layer.

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// A differentiable inverse-link specification.
pub trait Link: Send + Sync {
    fn kind(&self) -> LinkKind;
    fn inverse(&self, eta: f64) -> f64;
    fn derivative(&self, eta: f64) -> f64;
    fn second_derivative(&self, eta: f64) -> f64;
}

/// An observation-level quasi-likelihood family.
pub trait Family: Send + Sync {
    fn kind(&self) -> FamilyKind;
    fn canonical_link(&self) -> LinkKind;
    fn validate_response(&self, y: f64, trials: f64) -> Result<()>;
    fn observation(&self, eta: f64, y: f64, trials: f64) -> Observation;
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LinkKind {
    Identity,
    Log,
    Logit,
    Softmax,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FamilyKind {
    Gaussian,
    #[default]
    Poisson,
    Bernoulli,
    Binomial,
    Multinomial,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Observation {
    /// Conditional mean on the outcome scale (success count for binomial).
    pub mean: f64,
    /// Derivative of the conditional mean with respect to the index.
    pub mean_derivative: f64,
    /// Negative quasi-log likelihood, excluding constants independent of parameters.
    pub loss: f64,
    /// First derivative of `loss` with respect to the index.
    pub score: f64,
    /// Fisher/observed curvature for the canonical families.
    pub curvature: f64,
}

#[inline]
pub fn logistic(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let exp_eta = eta.exp();
        exp_eta / (1.0 + exp_eta)
    }
}

#[inline]
pub fn softplus(eta: f64) -> f64 {
    if eta > 0.0 {
        eta + (-eta).exp().ln_1p()
    } else {
        eta.exp().ln_1p()
    }
}

impl Link for LinkKind {
    fn kind(&self) -> LinkKind {
        *self
    }

    fn inverse(&self, eta: f64) -> f64 {
        match self {
            Self::Identity => eta,
            Self::Log => eta.clamp(-745.0, 700.0).exp(),
            Self::Logit => logistic(eta),
            Self::Softmax => f64::NAN,
        }
    }

    fn derivative(&self, eta: f64) -> f64 {
        match self {
            Self::Identity => 1.0,
            Self::Log => self.inverse(eta),
            Self::Logit => {
                let probability = logistic(eta);
                probability * (1.0 - probability)
            }
            Self::Softmax => f64::NAN,
        }
    }

    fn second_derivative(&self, eta: f64) -> f64 {
        match self {
            Self::Identity => 0.0,
            Self::Log => self.inverse(eta),
            Self::Logit => {
                let probability = logistic(eta);
                probability * (1.0 - probability) * (1.0 - 2.0 * probability)
            }
            Self::Softmax => f64::NAN,
        }
    }
}

impl FamilyKind {
    pub fn validate_link(self, link: LinkKind) -> Result<()> {
        ensure!(
            self.canonical_link() == link,
            "family {self:?} requires its canonical {:?} link, got {link:?}",
            self.canonical_link()
        );
        Ok(())
    }

    pub fn is_scalar(self) -> bool {
        self != Self::Multinomial
    }
}

impl Family for FamilyKind {
    fn kind(&self) -> FamilyKind {
        *self
    }

    fn canonical_link(&self) -> LinkKind {
        match self {
            Self::Gaussian => LinkKind::Identity,
            Self::Poisson => LinkKind::Log,
            Self::Bernoulli | Self::Binomial => LinkKind::Logit,
            Self::Multinomial => LinkKind::Softmax,
        }
    }

    fn validate_response(&self, y: f64, trials: f64) -> Result<()> {
        ensure!(y.is_finite(), "response is not finite");
        ensure!(
            trials.is_finite() && trials > 0.0,
            "trials must be positive"
        );
        match self {
            Self::Gaussian => Ok(()),
            Self::Poisson => {
                ensure!(y >= 0.0, "Poisson response must be nonnegative");
                Ok(())
            }
            Self::Bernoulli => {
                ensure!(
                    (0.0..=1.0).contains(&y),
                    "Bernoulli/fractional response must lie in [0, 1]"
                );
                Ok(())
            }
            Self::Binomial => {
                ensure!(
                    y >= 0.0 && y <= trials,
                    "binomial successes must lie in [0, trials]"
                );
                Ok(())
            }
            Self::Multinomial => bail!("multinomial responses use MultinomialData"),
        }
    }

    fn observation(&self, eta: f64, y: f64, trials: f64) -> Observation {
        match self {
            Self::Gaussian => {
                let residual = eta - y;
                Observation {
                    mean: eta,
                    mean_derivative: 1.0,
                    loss: 0.5 * residual * residual,
                    score: residual,
                    curvature: 1.0,
                }
            }
            Self::Poisson => {
                let bounded = eta.clamp(-745.0, 700.0);
                let mean = bounded.exp();
                Observation {
                    mean,
                    mean_derivative: mean,
                    loss: mean - y * bounded,
                    score: mean - y,
                    curvature: mean,
                }
            }
            Self::Bernoulli => {
                let probability = logistic(eta);
                let curvature = probability * (1.0 - probability);
                Observation {
                    mean: probability,
                    mean_derivative: curvature,
                    loss: softplus(eta) - y * eta,
                    score: probability - y,
                    curvature,
                }
            }
            Self::Binomial => {
                let probability = logistic(eta);
                let curvature = trials * probability * (1.0 - probability);
                Observation {
                    mean: trials * probability,
                    mean_derivative: curvature,
                    loss: trials * softplus(eta) - y * eta,
                    score: trials * probability - y,
                    curvature,
                }
            }
            Self::Multinomial => Observation {
                mean: f64::NAN,
                mean_derivative: f64::NAN,
                loss: f64::NAN,
                score: f64::NAN,
                curvature: f64::NAN,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_logit_derivatives_match_finite_differences() {
        for eta in [-50.0, -2.0, 0.0, 3.0, 50.0] {
            let h = 1e-5;
            let analytic = LinkKind::Logit.derivative(eta);
            let numeric =
                (LinkKind::Logit.inverse(eta + h) - LinkKind::Logit.inverse(eta - h)) / (2.0 * h);
            assert!((analytic - numeric).abs() < 2e-8);
        }
    }

    #[test]
    fn fractional_bernoulli_has_canonical_score() {
        let observation = FamilyKind::Bernoulli.observation(0.4, 0.25, 1.0);
        assert!((observation.score - (logistic(0.4) - 0.25)).abs() < 1e-14);
        FamilyKind::Bernoulli.validate_response(0.25, 1.0).unwrap();
    }
}
