use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveSchedule {
    AllNextTokens,
    FinalNextToken,
    RollingPrefixes,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CmlProgram {
    Off,
    SparseMaps,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TrainerPlan {
    pub objective: ObjectiveSchedule,
    pub batch: usize,
    pub cml: CmlProgram,
}

impl TrainerPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.batch == 0 {
            return Err("trainer.batch must be positive".to_owned());
        }
        Ok(())
    }
}
