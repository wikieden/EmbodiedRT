//! Zero-overhead `safetensors 0.8` weight loader supporting F32, BF16, and F16 tensors.
//! Decodes directly into pre-allocated slices or uploads to `ert-tensor::CudaRuntime` under `cuda-nvrtc`.

use std::path::Path;

use half::{bf16, f16};
use safetensors::{Dtype as StDtype, SafeTensors};

#[derive(Debug, Clone)]
pub enum WeightError {
    Io(String),
    Parse(String),
    MissingTensor(String),
    UnsupportedDtype(String),
    ShapeMismatch { name: String, expected: usize, actual: usize },
    Device(String),
}

impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WeightError::Io(e) => write!(f, "weight I/O error: {e}"),
            WeightError::Parse(e) => write!(f, "safetensors parse error: {e}"),
            WeightError::MissingTensor(n) => write!(f, "missing required tensor: {n}"),
            WeightError::UnsupportedDtype(d) => write!(f, "unsupported safetensors dtype: {d}"),
            WeightError::ShapeMismatch { name, expected, actual } => {
                write!(f, "tensor `{name}` element count mismatch: expected {expected}, got {actual}")
            }
            WeightError::Device(e) => write!(f, "device upload error: {e}"),
        }
    }
}

impl std::error::Error for WeightError {}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub num_elems: usize,
}

/// Encodes an FP32 value to IEEE FP8 E4M3 (1 sign, 4 exp bias 7, 3 mantissa, max=448.0).
pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    let v = val.clamp(-448.0, 448.0);
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let mut exp = ((bits >> 23) & 0xff) as i32 - 127 + 7;
    let mant = bits & 0x7fffff;
    if exp <= 0 {
        if exp < -3 {
            return sign;
        }
        let m = (0x800000u32 | mant) >> (1 - exp);
        let r = (m + 0x80000u32) >> 20;
        return sign | ((r & 0x7f) as u8);
    }
    if exp > 15 {
        return sign | 0x7e;
    }
    let round_bit = (mant >> 19) & 1;
    let mut m3 = (mant >> 20) + round_bit;
    if m3 == 8 {
        m3 = 0;
        exp += 1;
    }
    if exp > 15 || (exp == 15 && m3 >= 7) {
        return sign | 0x7e;
    }
    sign | (((exp as u8) << 3) | ((m3 & 0x7) as u8))
}

/// Quantizes an FP32 slice to per-tensor FP8 E4M3 `(bytes, scale)` where `orig ≈ fp8 * scale`.
pub fn quantize_f32_to_fp8_e4m3(data: &[f32]) -> (Vec<u8>, f32) {
    let amax = data.iter().fold(0.0_f32, |acc, &v| acc.max(v.abs()));
    let scale = (amax / 448.0).max(1e-6);
    let inv = 1.0 / scale;
    let bytes: Vec<u8> = data.iter().map(|&v| f32_to_fp8_e4m3(v * inv)).collect();
    (bytes, scale)
}

/// Quantized per-tensor FP8 E4M3 weight on GPU (`data: [out, in]` + scalar `scale: [1]`).
#[cfg(feature = "cuda-nvrtc")]
pub struct Fp8Weight {
    pub data: cudarc::driver::CudaSlice<u8>,
    pub scale: cudarc::driver::CudaSlice<f32>,
}

/// Quantized Blackwell Block-Scaled MXFP8 (`VEC32_UE8M0`) weight on GPU (`data: [out, in]` + 128×4 swizzled `scales_ue8m0`).
#[cfg(feature = "cuda-nvrtc")]
pub struct Mxfp8Weight {
    pub data: cudarc::driver::CudaSlice<u8>,
    pub scales_ue8m0: cudarc::driver::CudaSlice<u8>,
}

/// Quantizes a `[rows, k]` FP32 matrix to Blackwell MXFP8 (`E4M3` + 128×4 swizzled `UE8M0` scales).
#[cfg(feature = "cuda-nvrtc")]
pub fn quantize_f32_to_mxfp8_vec32(data: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(k % 32, 0, "MXFP8 VEC32_UE8M0 requires k % 32 == 0");
    assert_eq!(data.len(), rows * k);
    let k_blocks = k / 32;
    let mut q = vec![0u8; rows * k];
    let mut sc = vec![0u8; ert_tensor::CudaRuntime::mxfp8_swizzled_scale_len(rows, k)];
    for r in 0..rows {
        for kb in 0..k_blocks {
            let base = r * k + kb * 32;
            let amax = data[base..base + 32].iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
            let e_raw = if amax <= 1e-30 {
                0u8
            } else {
                let req = amax / 448.0;
                (req.log2().ceil() as i32 + 127).clamp(1, 254) as u8
            };
            let scale = if e_raw == 0 { 1.0 } else { f32::from_bits((e_raw as u32) << 23) };
            let inv = 1.0 / scale;
            sc[ert_tensor::CudaRuntime::mxfp8_swizzle_offset(r, kb, k_blocks)] = e_raw;
            for j in 0..32 {
                q[base + j] = f32_to_fp8_e4m3(data[base + j] * inv);
            }
        }
    }
    (q, sc)
}

/// Precision-selectable GPU linear weight (BF16 or Blackwell FP8 E4M3).
#[cfg(feature = "cuda-nvrtc")]
pub enum LinearWeight {
    Bf16(cudarc::driver::CudaSlice<bf16>),
    Fp8(Fp8Weight),
}

#[cfg(feature = "cuda-nvrtc")]
impl LinearWeight {
    /// Executes `out_bf16[m, n] = x_bf16[m, k] @ W[n, k]^T (+ bias)` in BF16 or dynamically-quantized FP8 E4M3.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        rt: &ert_tensor::CudaRuntime,
        kernels: &ert_kernels::CudaKernelContext,
        x_bf16: &cudarc::driver::CudaSlice<bf16>,
        x_fp8_scratch: &mut cudarc::driver::CudaSlice<u8>,
        x_scale_scratch: &mut cudarc::driver::CudaSlice<f32>,
        bias_bf16: Option<&cudarc::driver::CudaSlice<bf16>>,
        out_bf16: &mut cudarc::driver::CudaSlice<bf16>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), ert_tensor::TensorError> {
        match self {
            LinearWeight::Bf16(w) => rt.linear_bf16(x_bf16, w, bias_bf16, out_bf16, m, k, n),
            LinearWeight::Fp8(w) => {
                kernels
                    .quantize_bf16_to_fp8_e4m3_cuda(x_bf16, x_fp8_scratch, x_scale_scratch, m * k)
                    .map_err(ert_tensor::TensorError::CudaDriver)?;
                rt.linear_fp8_e4m3(x_fp8_scratch, x_scale_scratch, &w.data, &w.scale, bias_bf16, out_bf16, m, k, n)
            }
        }
    }
}

/// Owned `.safetensors` archive buffer (can be loaded from disk or in-memory bytes).
pub struct SafetensorsArchive {
    bytes: Vec<u8>,
}

impl SafetensorsArchive {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, WeightError> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| WeightError::Io(e.to_string()))?;
        // Validate header immediately at startup.
        SafeTensors::deserialize(&bytes).map_err(|e| WeightError::Parse(e.to_string()))?;
        Ok(Self { bytes })
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, WeightError> {
        SafeTensors::deserialize(&bytes).map_err(|e| WeightError::Parse(e.to_string()))?;
        Ok(Self { bytes })
    }

    /// Lists all tensor metadata in the archive without decoding weights.
    pub fn list_tensors(&self) -> Result<Vec<TensorMeta>, WeightError> {
        let st = SafeTensors::deserialize(&self.bytes).map_err(|e| WeightError::Parse(e.to_string()))?;
        let mut out = Vec::new();
        for (name, view) in st.tensors() {
            let shape = view.shape().to_vec();
            let num_elems = shape.iter().product();
            out.push(TensorMeta {
                name,
                shape,
                dtype: format!("{:?}", view.dtype()),
                num_elems,
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    pub fn contains(&self, name: &str) -> bool {
        SafeTensors::deserialize(&self.bytes)
            .map(|st| st.tensor(name).is_ok())
            .unwrap_or(false)
    }

    /// Decodes a tensor (`F32`, `BF16`, or `F16`) into a pre-allocated `out` slice (zero alloc).
    pub fn load_f32_into(&self, name: &str, out: &mut [f32]) -> Result<Vec<usize>, WeightError> {
        let st = SafeTensors::deserialize(&self.bytes).map_err(|e| WeightError::Parse(e.to_string()))?;
        let view = st
            .tensor(name)
            .map_err(|_| WeightError::MissingTensor(name.to_string()))?;
        let shape = view.shape().to_vec();
        let num_elems: usize = shape.iter().product();
        if out.len() != num_elems {
            return Err(WeightError::ShapeMismatch {
                name: name.to_string(),
                expected: out.len(),
                actual: num_elems,
            });
        }
        let raw = view.data();
        match view.dtype() {
            StDtype::F32 => {
                for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            StDtype::BF16 => {
                for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *dst = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                }
            }
            StDtype::F16 => {
                for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *dst = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                }
            }
            other => return Err(WeightError::UnsupportedDtype(format!("{other:?}"))),
        }
        Ok(shape)
    }

    /// Convenience loader returning `(shape, Vec<f32>)`.
    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), WeightError> {
        let st = SafeTensors::deserialize(&self.bytes).map_err(|e| WeightError::Parse(e.to_string()))?;
        let view = st
            .tensor(name)
            .map_err(|_| WeightError::MissingTensor(name.to_string()))?;
        let num_elems: usize = view.shape().iter().product();
        let mut buf = vec![0.0_f32; num_elems];
        let shape = self.load_f32_into(name, &mut buf)?;
        Ok((shape, buf))
    }

    #[cfg(feature = "cuda-nvrtc")]
    pub fn upload_f32(
        &self,
        name: &str,
        rt: &ert_tensor::CudaRuntime,
    ) -> Result<(Vec<usize>, cudarc::driver::CudaSlice<f32>), WeightError> {
        let (shape, host) = self.load_f32(name)?;
        let dev = rt
            .stream()
            .clone_htod(&host)
            .map_err(|e| WeightError::Device(format!("clone_htod({name}): {e}")))?;
        Ok((shape, dev))
    }

    #[cfg(feature = "cuda-nvrtc")]
    pub fn upload_bf16(
        &self,
        name: &str,
        rt: &ert_tensor::CudaRuntime,
    ) -> Result<(Vec<usize>, cudarc::driver::CudaSlice<bf16>), WeightError> {
        let (shape, host_f32) = self.load_f32(name)?;
        let host_bf16: Vec<bf16> = host_f32.into_iter().map(bf16::from_f32).collect();
        let dev = rt
            .stream()
            .clone_htod(&host_bf16)
            .map_err(|e| WeightError::Device(format!("clone_htod_bf16({name}): {e}")))?;
        Ok((shape, dev))
    }

    /// Concatenates multiple tensors along axis 0 (e.g. `[q_w; k_w; v_w]` or `[gate_w; up_w]`)
    /// and uploads once as contiguous BF16 for fused `CudaBlasLT` GEMM.
    #[cfg(feature = "cuda-nvrtc")]
    pub fn upload_concat_bf16(
        &self,
        names: &[&str],
        rt: &ert_tensor::CudaRuntime,
    ) -> Result<cudarc::driver::CudaSlice<bf16>, WeightError> {
        let mut combined = Vec::new();
        for &name in names {
            let (_, host_f32) = self.load_f32(name)?;
            combined.extend(host_f32.into_iter().map(bf16::from_f32));
        }
        rt.stream()
            .clone_htod(&combined)
            .map_err(|e| WeightError::Device(format!("clone_htod_concat_bf16: {e}")))
    }

    /// Quantizes one or more concatenated tensors along axis 0 into per-tensor FP8 E4M3 on GPU.
    #[cfg(feature = "cuda-nvrtc")]
    pub fn upload_concat_fp8_e4m3(
        &self,
        names: &[&str],
        rt: &ert_tensor::CudaRuntime,
    ) -> Result<Fp8Weight, WeightError> {
        let mut combined = Vec::new();
        for &name in names {
            let (_, host_f32) = self.load_f32(name)?;
            combined.extend(host_f32);
        }
        let (bytes, scale) = quantize_f32_to_fp8_e4m3(&combined);
        let data = rt
            .stream()
            .clone_htod(&bytes)
            .map_err(|e| WeightError::Device(format!("clone_htod_fp8: {e}")))?;
        let scale_dev = rt
            .stream()
            .clone_htod(&[scale])
            .map_err(|e| WeightError::Device(format!("clone_htod_fp8_scale: {e}")))?;
        Ok(Fp8Weight { data, scale: scale_dev })
    }
}

/// Multi-shard `.safetensors` directory archive (supports `GR00T-N1.7-3B`, `pi0.5`, `Motus 2.0`, `DreamZero`).
pub struct ShardedSafetensors {
    shards: Vec<SafetensorsArchive>,
    index: std::collections::HashMap<String, usize>,
}

impl ShardedSafetensors {
    /// Opens all `*.safetensors` files in `dir` (or a single `.safetensors` file).
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, WeightError> {
        let path = dir.as_ref();
        let mut files = Vec::new();
        if path.is_file() {
            files.push(path.to_path_buf());
        } else {
            let entries = std::fs::read_dir(path).map_err(|e| WeightError::Io(e.to_string()))?;
            for entry in entries {
                let p = entry.map_err(|e| WeightError::Io(e.to_string()))?.path();
                if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    files.push(p);
                }
            }
            files.sort();
        }
        if files.is_empty() {
            return Err(WeightError::Io(format!("no .safetensors files found in {}", path.display())));
        }

        let mut shards = Vec::with_capacity(files.len());
        let mut index = std::collections::HashMap::new();
        for (shard_idx, file) in files.iter().enumerate() {
            let archive = SafetensorsArchive::from_file(file)?;
            for meta in archive.list_tensors()? {
                index.insert(meta.name, shard_idx);
            }
            shards.push(archive);
        }
        Ok(Self { shards, index })
    }

    pub fn num_tensors(&self) -> usize {
        self.index.len()
    }

    fn shard_for(&self, name: &str) -> Result<&SafetensorsArchive, WeightError> {
        let &idx = self
            .index
            .get(name)
            .ok_or_else(|| WeightError::MissingTensor(name.to_string()))?;
        Ok(&self.shards[idx])
    }

    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), WeightError> {
        self.shard_for(name)?.load_f32(name)
    }

    #[cfg(feature = "cuda-nvrtc")]
    pub fn upload_bf16(
        &self,
        name: &str,
        rt: &ert_tensor::CudaRuntime,
    ) -> Result<(Vec<usize>, cudarc::driver::CudaSlice<bf16>), WeightError> {
        self.shard_for(name)?.upload_bf16(name, rt)
    }

    /// Concatenates multiple tensors along axis 0 across shards and uploads as contiguous BF16.
    #[cfg(feature = "cuda-nvrtc")]
    pub fn upload_concat_bf16(
        &self,
        names: &[&str],
        rt: &ert_tensor::CudaRuntime,
    ) -> Result<cudarc::driver::CudaSlice<bf16>, WeightError> {
        let mut combined = Vec::new();
        for &name in names {
            let (_, host_f32) = self.load_f32(name)?;
            combined.extend(host_f32.into_iter().map(bf16::from_f32));
        }
        rt.stream()
            .clone_htod(&combined)
            .map_err(|e| WeightError::Device(format!("clone_htod_concat_bf16: {e}")))
    }

    /// Quantizes one or more concatenated tensors along axis 0 across shards into per-tensor FP8 E4M3 on GPU.
    #[cfg(feature = "cuda-nvrtc")]
    pub fn upload_concat_fp8_e4m3(
        &self,
        names: &[&str],
        rt: &ert_tensor::CudaRuntime,
    ) -> Result<Fp8Weight, WeightError> {
        let mut combined = Vec::new();
        for &name in names {
            let (_, host_f32) = self.load_f32(name)?;
            combined.extend(host_f32);
        }
        let (bytes, scale) = quantize_f32_to_fp8_e4m3(&combined);
        let data = rt
            .stream()
            .clone_htod(&bytes)
            .map_err(|e| WeightError::Device(format!("clone_htod_fp8: {e}")))?;
        let scale_dev = rt
            .stream()
            .clone_htod(&[scale])
            .map_err(|e| WeightError::Device(format!("clone_htod_fp8_scale: {e}")))?;
        Ok(Fp8Weight { data, scale: scale_dev })
    }

    /// Extracts one embodiment slice `[emb_id, in_dim, out_dim]` from a `CategorySpecificLinear`
    /// tensor `[num_embodiments, in_dim, out_dim]` and transposes it to `[out_dim, in_dim]` BF16
    /// for `CudaBlasLT::linear_bf16`.
    #[cfg(feature = "cuda-nvrtc")]
    pub fn upload_embodiment_linear_bf16(
        &self,
        name: &str,
        emb_id: usize,
        rt: &ert_tensor::CudaRuntime,
    ) -> Result<cudarc::driver::CudaSlice<bf16>, WeightError> {
        let (shape, data) = self.load_f32(name)?;
        if shape.len() != 3 || emb_id >= shape[0] {
            return Err(WeightError::ShapeMismatch {
                name: name.to_string(),
                expected: 3,
                actual: shape.len(),
            });
        }
        let (in_dim, out_dim) = (shape[1], shape[2]);
        let base = emb_id * in_dim * out_dim;
        let mut transposed = vec![bf16::from_f32(0.0); out_dim * in_dim];
        for i in 0..in_dim {
            for o in 0..out_dim {
                transposed[o * in_dim + i] = bf16::from_f32(data[base + i * out_dim + o]);
            }
        }
        rt.stream()
            .clone_htod(&transposed)
            .map_err(|e| WeightError::Device(format!("upload_embodiment_linear_bf16({name}): {e}")))
    }

    /// Extracts one embodiment bias slice `[emb_id, out_dim]` as BF16.
    #[cfg(feature = "cuda-nvrtc")]
    pub fn upload_embodiment_bias_bf16(
        &self,
        name: &str,
        emb_id: usize,
        rt: &ert_tensor::CudaRuntime,
    ) -> Result<cudarc::driver::CudaSlice<bf16>, WeightError> {
        let (shape, data) = self.load_f32(name)?;
        if shape.len() != 2 || emb_id >= shape[0] {
            return Err(WeightError::ShapeMismatch {
                name: name.to_string(),
                expected: 2,
                actual: shape.len(),
            });
        }
        let out_dim = shape[1];
        let base = emb_id * out_dim;
        let slice_bf16: Vec<bf16> = data[base..base + out_dim].iter().map(|&v| bf16::from_f32(v)).collect();
        rt.stream()
            .clone_htod(&slice_bf16)
            .map_err(|e| WeightError::Device(format!("upload_embodiment_bias_bf16({name}): {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    #[test]
    fn safetensors_roundtrip_f32_and_bf16() {
        let f32_vals = [1.25_f32, -0.5, 3.0, 0.125];
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bf16_vals = [bf16::from_f32(2.0), bf16::from_f32(-4.5)];
        let bf16_bytes: Vec<u8> = bf16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        let t1 = TensorView::new(StDtype::F32, vec![2, 2], &f32_bytes).unwrap();
        let t2 = TensorView::new(StDtype::BF16, vec![2], &bf16_bytes).unwrap();
        let serialized = safetensors::serialize([("w_proj", t1), ("norm.weight", t2)], None).unwrap();

        let archive = SafetensorsArchive::from_bytes(serialized).unwrap();
        assert!(archive.contains("w_proj"));
        assert!(archive.contains("norm.weight"));
        assert_eq!(archive.list_tensors().unwrap().len(), 2);

        let (s1, d1) = archive.load_f32("w_proj").unwrap();
        assert_eq!(s1, vec![2, 2]);
        assert_eq!(d1, f32_vals);

        let mut d2 = [0.0_f32; 2];
        let s2 = archive.load_f32_into("norm.weight", &mut d2).unwrap();
        assert_eq!(s2, vec![2]);
        assert!((d2[0] - 2.0).abs() < 1e-2 && (d2[1] + 4.5).abs() < 1e-2);
    }
}
