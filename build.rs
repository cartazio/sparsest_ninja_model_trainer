// Embed code-repo version into the binary so every artifact (ckpt, trace meta,
// snapshots, banner) carries provenance. std-only; degrades to "nogit" gracefully.
use std::process::Command;
fn sh(args: &[&str]) -> Option<String> {
    let o = Command::new(args[0]).args(&args[1..]).output().ok()?;
    if !o.status.success() { return None; }
    Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
}
fn main() {
    let commit = sh(&["git", "rev-parse", "--short=12", "HEAD"]).unwrap_or("nogit".into());
    let dirty = match sh(&["git", "status", "--porcelain"]) {
        Some(s) if !s.is_empty() => "-dirty",
        Some(_) => "",
        None => "-nogit",
    };
    println!("cargo:rustc-env=CODE_VERSION={commit}{dirty}");
    println!("cargo:rerun-if-changed=.git/HEAD");
    // HEAD normally contains only `ref: refs/heads/<branch>`; watching HEAD alone misses
    // later commits on that branch. Ask Git for the actual ref file and watch it too.
    if let Some(head_ref) = sh(&["git", "symbolic-ref", "-q", "HEAD"]) {
        if let Some(path) = sh(&["git", "rev-parse", "--git-path", &head_ref]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    println!("cargo:rerun-if-changed=.git/index");
}
