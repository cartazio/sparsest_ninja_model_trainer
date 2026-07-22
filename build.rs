// Embed reproducible source identity into the binary. The Git commit identifies the
// clean ancestor; SOURCE_SHA3_256 identifies the exact effective build inputs, including
// staged, unstaged, and untracked source files.
#[allow(dead_code)]
#[path = "src/keccak.rs"]
mod keccak;

use std::path::PathBuf;
use std::process::Command;

const BUILD_INPUTS: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "build.rs",
    ".cargo",
    "src",
    "crates",
    "vendor",
];

fn git(args: &[&str]) -> Option<Vec<u8>> {
    let output = Command::new("git").args(args).output().ok()?;
    output.status.success().then_some(output.stdout)
}

fn git_text(args: &[&str]) -> Option<String> {
    git(args).map(|bytes| String::from_utf8_lossy(&bytes).trim().to_string())
}

fn source_paths() -> Option<Vec<PathBuf>> {
    let mut args = vec![
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
        "--",
    ];
    args.extend(BUILD_INPUTS);
    let output = git(&args)?;
    let mut paths: Vec<PathBuf> = output
        .split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
        .map(|path| PathBuf::from(String::from_utf8_lossy(path).into_owned()))
        .collect();
    paths.sort();
    paths.dedup();
    Some(paths)
}

fn source_sha3_256(paths: &[PathBuf]) -> String {
    let mut framed = Vec::new();
    framed.extend_from_slice(b"sparsest-ninja/effective-build-source/v1\0");
    for path in paths {
        let name = path.to_string_lossy();
        let contents = std::fs::read(path)
            .unwrap_or_else(|error| panic!("read build input {}: {error}", path.display()));
        framed.extend_from_slice(&(name.len() as u64).to_le_bytes());
        framed.extend_from_slice(name.as_bytes());
        framed.extend_from_slice(&(contents.len() as u64).to_le_bytes());
        framed.extend_from_slice(&contents);
    }
    keccak::sha3_256(&framed)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn main() {
    let commit = git_text(&["rev-parse", "HEAD"]).unwrap_or_else(|| "nogit".into());
    let short = commit.get(..12).unwrap_or(&commit);
    let paths = source_paths().unwrap_or_else(|| {
        println!("cargo:warning=Git source inventory unavailable; source digest is incomplete");
        BUILD_INPUTS
            .iter()
            .map(PathBuf::from)
            .filter(|path| path.is_file())
            .collect()
    });
    for path in &paths {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let source_digest = source_sha3_256(&paths);

    let mut status_args = vec!["status", "--porcelain", "--untracked-files=all", "--"];
    status_args.extend(BUILD_INPUTS);
    let source_state = match git_text(&status_args) {
        Some(status) if status.is_empty() => "clean",
        Some(_) => "dirty",
        None => "nogit",
    };
    println!("cargo:rustc-env=CODE_VERSION={short}-{source_state}");
    println!("cargo:rustc-env=GIT_COMMIT={commit}");
    println!("cargo:rustc-env=SOURCE_SHA3_256={source_digest}");

    println!("cargo:rerun-if-changed=.git/HEAD");
    if let Some(head_ref) = git_text(&["symbolic-ref", "-q", "HEAD"]) {
        if let Some(path) = git_text(&["rev-parse", "--git-path", &head_ref]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    println!("cargo:rerun-if-changed=.git/index");
}
