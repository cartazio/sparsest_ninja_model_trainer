use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::str::FromStr;

pub const OPTIONS: &[&str] = &[
    "--arch",
    "--arm",
    "--attention_degree",
    "--attention_impl",
    "--attention_local_radius",
    "--attention_probe",
    "--attention_probe_budgets",
    "--attention_probe_control_seed",
    "--attention_probe_head",
    "--attention_probe_layer",
    "--attention_probe_query",
    "--attention_probe_reconstruct",
    "--attention_switches_per_edge",
    "--base_ratio",
    "--batch",
    "--check_every",
    "--churn_every",
    "--ckpt",
    "--ckpt_every",
    "--cml",
    "--corpus_digest",
    "--corpus_spans",
    "--ctl",
    "--d_ff",
    "--d_head",
    "--d_model",
    "--data",
    "--data_seed",
    "--de",
    "--dynamics_seed",
    "--electrical_seed",
    "--evict_boost",
    "--exactcheck",
    "--g8_ac_k",
    "--g8_bridge_tiles",
    "--g8_conductance_span",
    "--g8_leverage_tiles",
    "--g8_paths",
    "--g8_quiet_tiles",
    "--g8_resistance_dims",
    "--g8_solver",
    "--g8_tile",
    "--grace",
    "--grad_check",
    "--guided",
    "--h",
    "--init_seed",
    "--k_evict",
    "--l2_spread",
    "--lam",
    "--live1",
    "--live2",
    "--live_div",
    "--lr",
    "--n_head",
    "--n_kv_head",
    "--n_layer",
    "--perf_events",
    "--projection_impl",
    "--program",
    "--prime_chunk_cycle",
    "--prime_kernel",
    "--rank",
    "--reap_cap",
    "--reap_rate",
    "--regrow",
    "--regularization_ramp",
    "--report_every",
    "--resume",
    "--rope_theta",
    "--sample_stride",
    "--sample_temporal_lists",
    "--seed",
    "--seq_len",
    "--sparse_budget",
    "--stem",
    "--steps",
    "--stride",
    "--structured",
    "--t",
    "--target_density",
    "--transformer",
    "--val_every",
    "--val_windows",
    "--warmup_steps",
    "--workers",
];

const ALIASES: &[(&str, &str)] = &[
    ("--attention", "--attention_impl"),
    ("--expander_degree", "--attention_degree"),
    ("--expander_local", "--attention_local_radius"),
    ("--expander_switches", "--attention_switches_per_edge"),
    ("--gradcheck", "--grad_check"),
    ("--projection_kernel", "--projection_impl"),
    ("--ramp_steps", "--regularization_ramp"),
    ("--run_seed", "--seed"),
    ("--span_index", "--corpus_spans"),
];

pub enum ParseOutcome {
    Run(Args),
    Help,
}

#[derive(Clone)]
pub struct Args {
    values: HashMap<String, String>,
    aliases_used: Vec<(String, String)>,
}

impl Args {
    pub fn parse(arguments: impl IntoIterator<Item = String>) -> Result<ParseOutcome, String> {
        let mut arguments = arguments.into_iter();
        let _program = arguments.next();
        let raw: Vec<String> = arguments.collect();
        if raw
            .iter()
            .any(|argument| argument == "--help" || argument == "-h")
        {
            return Ok(ParseOutcome::Help);
        }
        let known: HashSet<&str> = OPTIONS.iter().copied().collect();
        let mut values = HashMap::new();
        let mut aliases_used = Vec::new();
        let mut index = 0;
        while index < raw.len() {
            let supplied = &raw[index];
            if !supplied.starts_with("--") {
                return Err(format!("unexpected positional argument {supplied:?}"));
            }
            if supplied == "--panel_stride" {
                return Err("unknown option --panel_stride; panel width is layout-derived and has no CLI knob".into());
            }
            let canonical = ALIASES
                .iter()
                .find_map(|(alias, canonical)| (*alias == supplied).then_some(*canonical))
                .unwrap_or(supplied);
            if !known.contains(canonical) {
                let suggestion = nearest_option(supplied);
                return Err(match suggestion {
                    Some(option) => format!("unknown option {supplied}; did you mean {option}?"),
                    None => format!("unknown option {supplied}"),
                });
            }
            let value = raw
                .get(index + 1)
                .ok_or_else(|| format!("option {supplied} requires a value"))?;
            if value.starts_with("--") {
                return Err(format!(
                    "option {supplied} requires a value; found option {value}"
                ));
            }
            if values
                .insert(canonical.to_string(), value.clone())
                .is_some()
            {
                return Err(format!("option {canonical} was supplied more than once"));
            }
            if canonical != supplied {
                aliases_used.push((supplied.clone(), canonical.to_string()));
            }
            index += 2;
        }
        Ok(ParseOutcome::Run(Self {
            values,
            aliases_used,
        }))
    }

    pub fn print_aliases(&self) {
        for (alias, canonical) in &self.aliases_used {
            eprintln!("# CLI alias {alias} -> {canonical}");
        }
    }

    pub fn value(&self, option: &str) -> Option<&str> {
        self.values.get(option).map(String::as_str)
    }

    pub fn with_defaults(mut self, defaults: impl IntoIterator<Item = (String, String)>) -> Self {
        for (option, value) in defaults {
            self.values.entry(option).or_insert(value);
        }
        self
    }

    pub fn string(&self, option: &str, default: &str) -> String {
        self.values
            .get(option)
            .cloned()
            .unwrap_or_else(|| default.to_string())
    }

    pub fn i64(&self, option: &str, default: i64) -> i64 {
        self.number(option, default)
    }
    pub fn u64(&self, option: &str, default: u64) -> u64 {
        self.number(option, default)
    }
    pub fn f32(&self, option: &str, default: f32) -> f32 {
        self.number(option, default)
    }

    fn number<T>(&self, option: &str, default: T) -> T
    where
        T: FromStr,
        T::Err: Display,
    {
        match self.values.get(option) {
            None => default,
            Some(value) => value.parse::<T>().unwrap_or_else(|error| {
                eprintln!("error: invalid value {value:?} for {option}: {error}");
                std::process::exit(2);
            }),
        }
    }
}

fn nearest_option(input: &str) -> Option<&'static str> {
    OPTIONS
        .iter()
        .copied()
        .map(|option| (levenshtein(input, option), option))
        .min_by_key(|(distance, _)| *distance)
        .and_then(|(distance, option)| (distance <= 4).then_some(option))
}

fn levenshtein(left: &str, right: &str) -> usize {
    let mut previous: Vec<usize> = (0..=right.len()).collect();
    let mut current = vec![0; right.len() + 1];
    for (i, a) in left.bytes().enumerate() {
        current[0] = i + 1;
        for (j, b) in right.bytes().enumerate() {
            current[j + 1] = (previous[j + 1] + 1)
                .min(current[j] + 1)
                .min(previous[j] + usize::from(a != b));
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[right.len()]
}

pub fn help() -> &'static str {
    "NightRoad sparse_cml\n\n\
Usage: sparse_cml --transformer 1 --data CORPUS [OPTIONS]\n\n\
Experiment identity:\n\
  --seed U64  --init_seed U64  --data_seed U64\n\
  --dynamics_seed U64  --electrical_seed U64  --arm g1|g2|g3|g4|g5|g6|g8\n\n\
Corpus sampling:\n\
  --corpus_digest sha3-256:HEX  --corpus_spans FILE\n\
  --sample_temporal_lists 0|1  --sample_stride BYTES\n\
  sample_stride=0 selects independent uniform windows; positive stride rolls with overlap.\n\n\
Attention and projection:\n\
  --program NAME  select typed model/execution/trainer defaults from configs/transformers/NAME.toml\n\
                  explicitly supplied CLI options override program defaults\n\
  --arch mini|prime-chunks|gemma4-31b\n\
--attention_impl materialized|online|dense_bidi|prime_chunks_rolling|prime_chunks_causal|expander\n\
  --attention_degree K  --attention_local_radius R  --attention_switches_per_edge N\n\
  --projection_impl scalar|panel\n\n\
Validation and diagnostics:\n\
  --val_every STEPS  --val_windows N  --report_every STEPS  --grad_check 0|1\n\
  Use --val_windows 0 to disable validation during a profiling run.\n\n\
Unknown options, missing values, duplicate options, and malformed numbers are fatal.\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<ParseOutcome, String> {
        Args::parse(args.iter().map(|value| value.to_string()))
    }

    #[test]
    fn unknown_option_is_fatal_with_suggestion() {
        let error = match parse(&["sparse_cml", "--attention_imlp", "expander"]) {
            Err(error) => error,
            _ => panic!("unknown option was accepted"),
        };
        assert!(error.contains("--attention_impl"));
    }

    #[test]
    fn historical_aliases_are_explicitly_canonicalized() {
        let ParseOutcome::Run(args) = parse(&[
            "sparse_cml",
            "--span_index",
            "spans.tsv",
            "--attention",
            "expander",
        ])
        .unwrap() else {
            panic!("unexpected help")
        };
        assert_eq!(args.string("--corpus_spans", ""), "spans.tsv");
        assert_eq!(args.string("--attention_impl", ""), "expander");
        assert_eq!(args.aliases_used.len(), 2);
    }

    #[test]
    fn corpus_digest_is_explicit_and_legacy_sha_name_is_rejected() {
        let digest = "sha3-256:a7ffc6f8";
        let ParseOutcome::Run(args) = parse(&["sparse_cml", "--corpus_digest", digest]).unwrap()
        else {
            panic!("unexpected help")
        };
        assert_eq!(args.string("--corpus_digest", ""), digest);
        assert!(parse(&["sparse_cml", "--corpus_sha", digest]).is_err());
    }

    #[test]
    fn missing_and_duplicate_values_are_fatal() {
        assert!(parse(&["sparse_cml", "--steps"]).is_err());
        assert!(parse(&["sparse_cml", "--steps", "1", "--steps", "2"]).is_err());
    }
}
