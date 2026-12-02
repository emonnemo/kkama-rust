use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/kernels/qwen35_moe.cu");
    println!("cargo:rerun-if-env-changed=KKAMA_CUDA_ARCH");

    if env::var("CARGO_FEATURE_CUDA").is_err() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let ptx_path = out_dir.join("qwen35_moe.ptx");
    let cu_path = PathBuf::from("src/kernels/qwen35_moe.cu");
    let arch = env::var("KKAMA_CUDA_ARCH").unwrap_or_else(|_| "sm_89".to_string());

    let status = Command::new("nvcc")
        .args([
            &format!("-arch={arch}"),
            "-O3",
            "--use_fast_math",
            "--ptx",
            "--allow-unsupported-compiler",
            "-lineinfo",
        ])
        .arg(&cu_path)
        .arg("-o")
        .arg(&ptx_path)
        .status()
        .expect("failed to execute `nvcc` — ensure CUDA toolkit is installed and on PATH");

    if !status.success() {
        panic!("nvcc failed compiling {} for {arch}", cu_path.display());
    }

    println!("cargo:rustc-link-lib=cuda");
}
