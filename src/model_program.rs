use crate::execution_plan::{AttentionKernel, ExecutionPlan, LinearKernel};
use crate::trainer_plan::{CmlProgram, ObjectiveSchedule, TrainerPlan};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentProgram {
    pub name: String,
    pub model: TransformerProgram,
    pub execution: ExecutionPlan,
    pub trainer: TrainerPlan,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TransformerProgram {
    pub shape: ModelShape,
    pub block: BlockProgram,
    pub sparse_pool: Option<SparsePoolProgram>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelShape {
    pub d_model: usize,
    pub layers: usize,
    pub vocab: usize,
    pub sequence_length: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BlockProgram {
    pub attention: AttentionProgram,
    pub mlp: MlpProgram,
    pub law: BlockLaw,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AttentionProgram {
    pub heads: HeadProgram,
    pub relation: AttentionRelation,
    pub qkv: LinearMapProgram,
    pub output: LinearMapProgram,
    pub rope: RopeProgram,
    pub qk_norm: QkNormProgram,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HeadProgram {
    pub query: usize,
    pub key_value: usize,
    pub width: usize,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum AttentionRelation {
    Causal {
        window: Option<usize>,
    },
    DenseBidirectional,
    PrimeChunks {
        widths: [usize; 5],
        within_chunk: ChunkRelation,
    },
    RegularExpander {
        degree: usize,
        local_radius: usize,
        switches_per_edge: usize,
    },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkRelation {
    Causal,
    Bidirectional,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LinearMapProgram {
    Dense { init: DenseInit },
    SparsePlusLowRank { rank: usize },
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum DenseInit {
    Gaussian { std: f32 },
    OrthogonalGaussian { std: f32 },
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SparsePoolProgram {
    pub live: usize,
    pub support: SparseSupportInit,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SparseSupportInit {
    Random,
    Structured,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RopeProgram {
    pub theta_bits: u32,
    pub dimensions: usize,
}

impl RopeProgram {
    pub fn theta(&self) -> f32 {
        f32::from_bits(self.theta_bits)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum QkNormProgram {
    None,
    UnitRms,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MlpProgram {
    pub hidden: usize,
    pub activation: GatedActivation,
    pub gate_up: LinearMapProgram,
    pub down: LinearMapProgram,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GatedActivation {
    Silu,
    GeluTanh,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BlockLaw {
    pub attention: ResidualBranchLaw,
    pub mlp: ResidualBranchLaw,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResidualBranchLaw {
    pub input_norm: NormProgram,
    pub output_norm: Option<NormProgram>,
    pub merge: ResidualMerge,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum NormProgram {
    Rms { epsilon_bits: u32 },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualMerge {
    Add,
}

impl ExperimentProgram {
    pub fn load_named(repo: &Path, name: &str) -> Result<Self, String> {
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(format!("invalid program name {name:?}"));
        }
        let path = repo
            .join("configs")
            .join("transformers")
            .join(format!("{name}.toml"));
        Self::load(&path)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let source = std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read program {}: {error}", path.display()))?;
        let program: Self = toml::from_str(&source)
            .map_err(|error| format!("invalid program {}: {error}", path.display()))?;
        program.validate()?;
        Ok(program)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.name.is_empty() {
            return Err("program.name must not be empty".to_owned());
        }
        self.execution.validate()?;
        self.trainer.validate()?;
        self.model.validate(&self.execution, &self.trainer)
    }

    pub fn legacy_cli_defaults(&self) -> Result<Vec<(String, String)>, String> {
        self.validate()?;
        self.model
            .legacy_cli_defaults(&self.execution, &self.trainer)
    }
}

impl TransformerProgram {
    fn legacy_cli_defaults(
        &self,
        execution: &ExecutionPlan,
        trainer: &TrainerPlan,
    ) -> Result<Vec<(String, String)>, String> {
        let attention = &self.block.attention;
        let AttentionRelation::PrimeChunks {
            widths,
            within_chunk: ChunkRelation::Causal,
        } = attention.relation
        else {
            return Err(
                "legacy runtime resolver currently supports causal prime chunks only".into(),
            );
        };
        if execution.attention != AttentionKernel::StaticPrime8 {
            return Err("legacy runtime resolver requires static_prime8 attention".into());
        }
        if execution.linear == LinearKernel::DenseStaticPacked {
            return Err(
                "learned dense maps are design-only; dense execution is not implemented".into(),
            );
        }
        if execution.linear != LinearKernel::SparsePanel {
            return Err("legacy runtime resolver requires sparse_panel linear maps".into());
        }
        if trainer.objective != ObjectiveSchedule::AllNextTokens || trainer.cml != CmlProgram::Off {
            return Err("legacy runtime resolver requires all_next_tokens with CML off".into());
        }
        if attention.qk_norm != QkNormProgram::None
            || self.block.mlp.activation != GatedActivation::Silu
        {
            return Err("legacy runtime resolver requires unnormalized QK and SiLU MLP".into());
        }
        if attention.rope.dimensions != attention.heads.width {
            return Err("legacy runtime resolver requires full-head RoPE".into());
        }
        let rank = match (
            &attention.qkv,
            &attention.output,
            &self.block.mlp.gate_up,
            &self.block.mlp.down,
        ) {
            (
                LinearMapProgram::SparsePlusLowRank { rank: qkv },
                LinearMapProgram::SparsePlusLowRank { rank: output },
                LinearMapProgram::SparsePlusLowRank { rank: gate_up },
                LinearMapProgram::SparsePlusLowRank { rank: down },
            ) if qkv == output && qkv == gate_up && qkv == down => *qkv,
            (
                LinearMapProgram::SparsePlusLowRank { .. },
                LinearMapProgram::SparsePlusLowRank { .. },
                LinearMapProgram::SparsePlusLowRank { .. },
                LinearMapProgram::SparsePlusLowRank { .. },
            ) => return Err("legacy runtime has one shared rank; configured ranks differ".into()),
            _ => return Err("learned dense maps are not implemented in the legacy runtime".into()),
        };
        let sparse_pool = self
            .sparse_pool
            .as_ref()
            .ok_or_else(|| "legacy sparse runtime requires model.sparse_pool".to_owned())?;
        let structured = match sparse_pool.support {
            SparseSupportInit::Random => "0",
            SparseSupportInit::Structured => "1",
        };
        let shape = &self.shape;
        if shape.vocab != 256 {
            return Err("legacy runtime vocabulary is fixed at 256 bytes".into());
        }
        let defaults = [
            ("--transformer", "1".to_owned()),
            ("--arch", "prime-chunks".to_owned()),
            ("--attention_impl", "prime_chunks_causal".to_owned()),
            (
                "--prime_chunk_cycle",
                widths.map(|width| width.to_string()).join(","),
            ),
            ("--prime_kernel", "static8".to_owned()),
            ("--projection_impl", "panel".to_owned()),
            ("--workers", execution.workers.to_string()),
            ("--d_model", shape.d_model.to_string()),
            ("--n_layer", shape.layers.to_string()),
            ("--seq_len", shape.sequence_length.to_string()),
            ("--n_head", attention.heads.query.to_string()),
            ("--n_kv_head", attention.heads.key_value.to_string()),
            ("--d_head", attention.heads.width.to_string()),
            ("--d_ff", self.block.mlp.hidden.to_string()),
            ("--sparse_budget", sparse_pool.live.to_string()),
            ("--rank", rank.to_string()),
            ("--rope_theta", attention.rope.theta().to_string()),
            ("--structured", structured.to_owned()),
            ("--batch", trainer.batch.to_string()),
            ("--cml", "0".to_owned()),
        ];
        Ok(defaults
            .into_iter()
            .map(|(option, value)| (option.to_owned(), value))
            .collect())
    }

    fn validate(&self, execution: &ExecutionPlan, trainer: &TrainerPlan) -> Result<(), String> {
        let shape = &self.shape;
        if [
            shape.d_model,
            shape.layers,
            shape.vocab,
            shape.sequence_length,
        ]
        .contains(&0)
        {
            return Err("all model.shape extents must be positive".to_owned());
        }
        let attention = &self.block.attention;
        let heads = &attention.heads;
        if heads.query == 0 || heads.key_value == 0 || heads.width == 0 {
            return Err("attention head extents must be positive".to_owned());
        }
        if heads.query * heads.width != shape.d_model {
            return Err("query heads × head width must equal d_model".to_owned());
        }
        if heads.query % heads.key_value != 0 {
            return Err("query heads must divide evenly over key/value heads".to_owned());
        }
        if attention.rope.dimensions > heads.width || attention.rope.dimensions % 2 != 0 {
            return Err("RoPE dimensions must be even and no larger than head width".to_owned());
        }
        if attention.rope.theta() <= 0.0 || !attention.rope.theta().is_finite() {
            return Err("RoPE theta must be finite and positive".to_owned());
        }
        if self.block.mlp.hidden == 0 {
            return Err("MLP hidden width must be positive".to_owned());
        }
        let maps = [
            &attention.qkv,
            &attention.output,
            &self.block.mlp.gate_up,
            &self.block.mlp.down,
        ];
        let sparse_maps = maps
            .iter()
            .filter(|map| matches!(map, LinearMapProgram::SparsePlusLowRank { .. }))
            .count();
        if sparse_maps > 0 && self.sparse_pool.is_none() {
            return Err("sparse linear maps require model.sparse_pool".to_owned());
        }
        if sparse_maps == 0 && self.sparse_pool.is_some() {
            return Err("model.sparse_pool exists but no linear map uses it".to_owned());
        }
        if trainer.cml == CmlProgram::SparseMaps && sparse_maps == 0 {
            return Err("trainer CML targets sparse maps, but the model has none".to_owned());
        }
        if let AttentionRelation::PrimeChunks {
            widths,
            within_chunk,
        } = attention.relation
        {
            if widths.contains(&0) {
                return Err("prime chunk widths must be positive".to_owned());
            }
            if execution.attention == AttentionKernel::StaticPrime8
                && widths != [29, 37, 53, 71, 89]
            {
                return Err(
                    "static_prime8 currently compiles exactly widths [29,37,53,71,89]".to_owned(),
                );
            }
            match (within_chunk, trainer.objective) {
                (ChunkRelation::Causal, ObjectiveSchedule::AllNextTokens)
                | (ChunkRelation::Bidirectional, ObjectiveSchedule::RollingPrefixes)
                | (ChunkRelation::Bidirectional, ObjectiveSchedule::FinalNextToken) => {}
                _ => {
                    return Err(
                        "trainer objective is incompatible with prime chunk relation".to_owned(),
                    )
                }
            }
        }
        if execution.linear == LinearKernel::DenseStaticPacked
            && maps
                .iter()
                .any(|map| matches!(map, LinearMapProgram::SparsePlusLowRank { .. }))
        {
            return Err("dense_static_packed cannot execute sparse_plus_low_rank maps".to_owned());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_programs_parse_and_validate() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
        for name in ["prime-causal-sparse-v1", "prime-causal-dense-v1"] {
            let program = ExperimentProgram::load_named(repo, name).unwrap();
            assert_eq!(program.name, name);
        }
    }

    #[test]
    fn sparse_program_resolves_to_current_causal_runtime_defaults() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
        let program = ExperimentProgram::load_named(repo, "prime-causal-sparse-v1").unwrap();
        let defaults = program.legacy_cli_defaults().unwrap();
        let defaults = defaults
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>();
        assert_eq!(defaults["--attention_impl"], "prime_chunks_causal");
        assert_eq!(defaults["--prime_chunk_cycle"], "29,37,53,71,89");
        assert_eq!(defaults["--sparse_budget"], "8142848");
        assert_eq!(defaults["--seq_len"], "1024");
    }

    #[test]
    fn dense_design_is_not_misrepresented_as_executable() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
        let program = ExperimentProgram::load_named(repo, "prime-causal-dense-v1").unwrap();
        let error = program.legacy_cli_defaults().unwrap_err();
        assert!(error.contains("dense"));
    }

    #[test]
    fn program_name_cannot_escape_registry() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert!(ExperimentProgram::load_named(repo, "../Cargo").is_err());
    }
}
