use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=csrc/trt_shim.cpp");
    if env::var("CARGO_FEATURE_TENSORRT").is_err() {
        // Pure-Rust default: zero C++, zero CMake, zero TensorRT requirement.
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let obj_path = out_dir.join("trt_shim.o");
    let lib_path = out_dir.join("libert_trt_shim.a");

    let cxx = env::var("CXX").unwrap_or_else(|_| "g++".to_string());
    let mut cmd = Command::new(&cxx);
    cmd.args([
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-c",
        "csrc/trt_shim.cpp",
        "-I/usr/local/cuda/include",
        "-I/usr/include/aarch64-linux-gnu",
        "-I/usr/include/x86_64-linux-gnu",
        "-o",
    ])
    .arg(&obj_path);

    let status = cmd.status().expect("failed to invoke C++ compiler for ert-trt-sys");
    assert!(status.success(), "g++ failed compiling csrc/trt_shim.cpp");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed archiving libert_trt_shim.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native=/usr/lib/aarch64-linux-gnu");
    println!("cargo:rustc-link-search=native=/usr/lib/x86_64-linux-gnu");
    println!("cargo:rustc-link-lib=static=ert_trt_shim");
    println!("cargo:rustc-link-lib=dylib=nvinfer");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
