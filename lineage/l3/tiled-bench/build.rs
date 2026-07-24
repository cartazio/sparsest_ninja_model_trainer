fn main() {
    println!("cargo:rustc-link-search=native=/home/claude/llama.cpp/build/bin");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/home/claude/llama.cpp/build/bin");
}
