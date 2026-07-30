use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttentionKernel {
    MaterializedReference,
    OnlineReference,
    StaticPrime8,
    StaticPagedMr6Nr16,
    SgemmReference,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearKernel {
    ScalarReference,
    SparsePanel,
    DenseStaticPacked,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionPlan {
    pub attention: AttentionKernel,
    pub linear: LinearKernel,
    pub workers: usize,
}

impl ExecutionPlan {
    pub fn validate(&self) -> Result<(), String> {
        if self.workers == 0 {
            return Err("execution.workers must be positive".to_owned());
        }
        Ok(())
    }
}
