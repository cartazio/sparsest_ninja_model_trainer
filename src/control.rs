//! Controllers for CML regularization pressure.
//!
//! The density schedule in the current experiment is imposed exactly by top-k
//! decimation. Therefore lambda is not a density actuator. It only sets the
//! relative strength of the CML1 penalty. A PID loop over that ratio adds an
//! unnecessary dynamic plant, integral windup, and a noisy derivative term.
//!
//! `RatioController` instead solves the measured relation
//!
//!     lambda * raw_penalty / task_loss = target_ratio
//!
//! algebraically, then approaches that solution in log space with a bounded
//! per-step slew. This preserves positivity and is scale invariant.

#[derive(Clone, Copy, Debug)]
pub struct RatioController {
    log_lambda: f32,
    target_ratio: f32,
    smoothing: f32,
    max_log_step: f32,
    lambda_min: f32,
    lambda_max: f32,
    penalty_ema: f32,
    task_ema: f32,
    ema_beta: f32,
}

impl RatioController {
    pub fn new(
        initial_lambda: f32,
        target_ratio: f32,
        smoothing: f32,
        max_log_step: f32,
        lambda_min: f32,
        lambda_max: f32,
        ema_beta: f32,
    ) -> Self {
        assert!(initial_lambda > 0.0);
        assert!(target_ratio > 0.0);
        assert!((0.0..=1.0).contains(&smoothing));
        assert!(max_log_step > 0.0);
        assert!(lambda_min > 0.0 && lambda_min <= lambda_max);
        assert!((0.0..1.0).contains(&ema_beta));
        Self {
            log_lambda: initial_lambda.clamp(lambda_min, lambda_max).ln(),
            target_ratio,
            smoothing,
            max_log_step,
            lambda_min,
            lambda_max,
            penalty_ema: 0.0,
            task_ema: 0.0,
            ema_beta,
        }
    }

    #[inline]
    pub fn lambda(&self) -> f32 {
        self.log_lambda.exp()
    }

    /// Replace the ratio setpoint (bounded positive). Enables the outer density loop of
    /// a cascade controller to steer the inner λ regulator.
    #[inline]
    pub fn set_target_ratio(&mut self, r: f32) {
        self.target_ratio = r.max(1e-9);
    }

    /// Reset the EMA state after a structural discontinuity (prune/regrow), so the
    /// observation window does not carry pre-prune penalty statistics.
    /// Do NOT reset λ itself.
    #[inline]
    pub fn reset_observation_ema(&mut self) {
        self.penalty_ema = 0.0;
        self.task_ema = 0.0;
    }

    /// Loop-state (ckpt): (log_lambda, target_ratio, penalty_ema, task_ema).
    pub fn ckpt_state(&self) -> (f32, f32, f32, f32) {
        (
            self.log_lambda,
            self.target_ratio,
            self.penalty_ema,
            self.task_ema,
        )
    }
    pub fn ckpt_restore(&mut self, st: (f32, f32, f32, f32)) {
        self.log_lambda = st.0;
        self.target_ratio = st.1;
        self.penalty_ema = st.2;
        self.task_ema = st.3;
    }

    /// Observe the lambda-free raw penalty and task loss, then update lambda.
    /// Returns the measured regularization/task ratio before the update.
    pub fn update(&mut self, raw_penalty: f32, task_loss: f32) -> f32 {
        let penalty = raw_penalty.max(1e-30);
        let task = task_loss.max(1e-30);

        if self.penalty_ema == 0.0 {
            self.penalty_ema = penalty;
            self.task_ema = task;
        } else {
            let a = 1.0 - self.ema_beta;
            self.penalty_ema = self.ema_beta * self.penalty_ema + a * penalty;
            self.task_ema = self.ema_beta * self.task_ema + a * task;
        }

        let measured_ratio = self.lambda() * penalty / task;
        let desired_log_lambda = (self.target_ratio * self.task_ema / self.penalty_ema)
            .clamp(self.lambda_min, self.lambda_max)
            .ln();

        let delta = ((desired_log_lambda - self.log_lambda) * self.smoothing)
            .clamp(-self.max_log_step, self.max_log_step);
        self.log_lambda =
            (self.log_lambda + delta).clamp(self.lambda_min.ln(), self.lambda_max.ln());

        measured_ratio
    }
}

#[cfg(test)]
mod tests {
    use super::RatioController;

    #[test]
    fn converges_to_requested_ratio() {
        let mut c = RatioController::new(1e-6, 0.1, 0.25, 1.0, 1e-12, 1e3, 0.9);
        let penalty = 2.0;
        let task = 4.0;
        for _ in 0..200 {
            c.update(penalty, task);
        }
        let ratio = c.lambda() * penalty / task;
        assert!((ratio - 0.1).abs() < 1e-4, "ratio={ratio}");
    }

    #[test]
    fn remains_positive_and_bounded() {
        let mut c = RatioController::new(1e-6, 0.1, 1.0, 0.5, 1e-8, 10.0, 0.9);
        for _ in 0..1000 {
            c.update(1e-30, 1e30);
            assert!((1e-8..=10.0).contains(&c.lambda()));
        }
    }
}
