//! Declarative multi-model configuration, zero-dependency `config.json` parser,
//! runtime `--override` support (vLLM `--hf-overrides` equivalent), `WeightMap`
//! (`WeightsMapper` + SGLang `packed_modules_mapping`), and prefix-aware `QuantPolicy`.

use std::collections::BTreeMap;
use std::fmt;

use crate::adapter::{KvMode, ModelManifest, ParadigmKind};
use ert_kernels::PreprocessConfig;

/// Supported runtime linear/weight precisions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecisionDtype {
    Fp32,
    Bf16,
    Fp16,
    Fp8E4m3,
    Mxfp8Vec32,
    Nvfp4Vec16,
}

impl PrecisionDtype {
    pub fn parse(s: &str) -> Result<Self, ConfigError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp32" | "f32" => Ok(Self::Fp32),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp16" | "f16" => Ok(Self::Fp16),
            "fp8" | "fp8_e4m3" | "fp8-e4m3" | "fp8-mixed" => Ok(Self::Fp8E4m3),
            "mxfp8" | "mxfp8_vec32" | "mxfp8-vec32" | "mxfp8-mix" => Ok(Self::Mxfp8Vec32),
            "nvfp4" | "nvfp4_vec16" | "nvfp4-vec16" | "fp4" => Ok(Self::Nvfp4Vec16),
            other => Err(ConfigError::InvalidOverride(format!(
                "unknown precision '{other}' (expected fp32|bf16|fp16|fp8|mxfp8|nvfp4)"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fp32 => "FP32",
            Self::Bf16 => "BF16",
            Self::Fp16 => "FP16",
            Self::Fp8E4m3 => "FP8-E4M3",
            Self::Mxfp8Vec32 => "MXFP8-VEC32",
            Self::Nvfp4Vec16 => "NVFP4-VEC16",
        }
    }
}

impl fmt::Display for PrecisionDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Model capability flags (inspired by vLLM `SupportsMultiModal` / `SupportsQuant` mixins).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ModelCapabilities {
    pub frozen_kv: bool,
    pub rolling_kv: bool,
    pub multi_camera: bool,
    pub tactile: bool,
    pub cuda_graph_ode: bool,
    pub block_quant_mxfp8: bool,
    pub block_quant_nvfp4: bool,
    pub speculative_ar: bool,
}

/// Prefix-aware mixed-precision quantization policy (vLLM `QuantizationConfig` + ignore list).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantPolicy {
    pub default_dtype: PrecisionDtype,
    /// Number of leading transformer/DiT blocks kept in `BF16` for outlier stability.
    pub boundary_bf16_first: usize,
    /// Number of trailing transformer/DiT blocks kept in `BF16` for action head parity.
    pub boundary_bf16_last: usize,
    /// Substring or simple `*` wildcard patterns forced to `BF16` (e.g. `"adarms"`, `"action_out_proj"`).
    pub ignore_patterns: Vec<String>,
}

impl QuantPolicy {
    pub fn uniform(dtype: PrecisionDtype) -> Self {
        Self {
            default_dtype: dtype,
            boundary_bf16_first: 0,
            boundary_bf16_last: 0,
            ignore_patterns: Vec::new(),
        }
    }

    pub fn boundary_protected(
        dtype: PrecisionDtype,
        first_bf16: usize,
        last_bf16: usize,
        ignore: &[&str],
    ) -> Self {
        Self {
            default_dtype: dtype,
            boundary_bf16_first: first_bf16,
            boundary_bf16_last: last_bf16,
            ignore_patterns: ignore.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    /// Resolves the effective precision for a given module `prefix` and optional block index.
    pub fn resolve_layer_dtype(
        &self,
        prefix: &str,
        layer_idx: Option<usize>,
        total_layers: usize,
    ) -> PrecisionDtype {
        if let Some(idx) = layer_idx {
            if idx < self.boundary_bf16_first
                || (self.boundary_bf16_last > 0 && idx + self.boundary_bf16_last >= total_layers)
            {
                return PrecisionDtype::Bf16;
            }
        }
        for pat in &self.ignore_patterns {
            if wildcard_matches(pat, prefix) {
                return PrecisionDtype::Bf16;
            }
        }
        self.default_dtype
    }
}

fn wildcard_matches(pattern: &str, text: &str) -> bool {
    if !pattern.contains('*') {
        return text.contains(pattern);
    }
    let parts: Vec<&str> = pattern.split('*').collect();
    let mut pos = 0usize;
    for (i, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if i == 0 && !pattern.starts_with('*') {
            if !text.starts_with(part) {
                return false;
            }
            pos = part.len();
        } else if let Some(found) = text[pos..].find(part) {
            pos += found + part.len();
        } else {
            return false;
        }
    }
    if !pattern.ends_with('*') {
        if let Some(last) = parts.last() {
            if !last.is_empty() && !text.ends_with(last) {
                return false;
            }
        }
    }
    true
}

/// Declarative weight name remapping & fused module packing table
/// (combines vLLM `WeightsMapper` and SGLang `packed_modules_mapping`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WeightMap {
    /// `(runtime_prefix, checkpoint_prefix)` rewrites (first match wins).
    pub prefix_renames: Vec<(String, String)>,
    /// `(fused_runtime_module, [source_shard_names...])`, e.g. `"qkv_proj" -> ["q_proj", "k_proj", "v_proj"]`.
    pub packed_modules: Vec<(String, Vec<String>)>,
}

impl WeightMap {
    pub fn with_prefix(runtime_prefix: &str, ckpt_prefix: &str) -> Self {
        Self {
            prefix_renames: vec![(runtime_prefix.to_string(), ckpt_prefix.to_string())],
            packed_modules: Vec::new(),
        }
    }

    pub fn add_packed(mut self, fused: &str, shards: &[&str]) -> Self {
        self.packed_modules.push((
            fused.to_string(),
            shards.iter().map(|s| (*s).to_string()).collect(),
        ));
        self
    }

    /// Maps a runtime tensor prefix (e.g. `expert.layers.0.q_proj.weight`) to the checkpoint tensor name.
    pub fn resolve_source_name(&self, runtime_name: &str) -> String {
        for (rt_pref, ckpt_pref) in &self.prefix_renames {
            if let Some(rest) = runtime_name.strip_prefix(rt_pref.as_str()) {
                return format!("{ckpt_pref}{rest}");
            }
        }
        runtime_name.to_string()
    }

    /// If `runtime_name` references a fused module (e.g. `expert.layers.0.qkv_proj.weight`),
    /// returns the ordered checkpoint tensor names to pack together.
    pub fn resolve_packed_sources(&self, runtime_name: &str) -> Option<Vec<String>> {
        for (fused, shards) in &self.packed_modules {
            if runtime_name.contains(fused.as_str()) {
                let mapped = shards
                    .iter()
                    .map(|s| self.resolve_source_name(&runtime_name.replacen(fused.as_str(), s, 1)))
                    .collect();
                return Some(mapped);
            }
        }
        None
    }
}

/// Normalized, model-agnostic runtime specification (vLLM/SGLang `ModelConfig` equivalent).
#[derive(Debug, Clone)]
pub struct ModelSpec {
    pub arch_key: String,
    pub model_id: String,
    pub paradigm: ParadigmKind,
    pub kv_mode: KvMode,
    pub num_cameras: usize,
    pub tactile_channels: usize,
    pub vlm_hidden: usize,
    pub expert_hidden: usize,
    pub expert_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub action_horizon: usize,
    pub action_dim: usize,
    pub ode_steps: usize,
    pub vlm_hz: u32,
    pub control_hz: u32,
    pub state_relative_actions: bool,
    pub preproc: PreprocessConfig,
    pub capabilities: ModelCapabilities,
    pub quant_policy: QuantPolicy,
    pub weight_map: WeightMap,
}

impl ModelSpec {
    pub fn from_manifest(
        arch_key: &str,
        m: &ModelManifest,
        capabilities: ModelCapabilities,
        quant_policy: QuantPolicy,
        weight_map: WeightMap,
    ) -> Self {
        Self {
            arch_key: arch_key.to_string(),
            model_id: m.id.to_string(),
            paradigm: m.paradigm,
            kv_mode: m.kv_mode,
            num_cameras: m.num_cameras,
            tactile_channels: m.tactile_channels,
            vlm_hidden: m.vlm_hidden,
            expert_hidden: m.expert_hidden,
            expert_layers: m.expert_layers,
            num_heads: m.num_heads,
            num_kv_heads: m.num_kv_heads,
            action_horizon: m.action_horizon,
            action_dim: m.action_dim,
            ode_steps: m.ode_steps,
            vlm_hz: m.vlm_hz,
            control_hz: m.control_hz,
            state_relative_actions: m.state_relative_actions,
            preproc: m.preproc,
            capabilities,
            quant_policy,
            weight_map,
        }
    }

    /// Converts this normalized `ModelSpec` into a `ModelManifest` for `EmbodiedOptimizer`.
    pub fn to_manifest(&self, static_id: &'static str) -> ModelManifest {
        ModelManifest {
            id: static_id,
            paradigm: self.paradigm,
            num_cameras: self.num_cameras,
            tactile_channels: self.tactile_channels,
            vlm_hidden: self.vlm_hidden,
            expert_hidden: self.expert_hidden,
            expert_layers: self.expert_layers,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            action_horizon: self.action_horizon,
            action_dim: self.action_dim,
            ode_steps: self.ode_steps,
            vlm_hz: self.vlm_hz,
            control_hz: self.control_hz,
            state_relative_actions: self.state_relative_actions,
            kv_mode: self.kv_mode,
            preproc: self.preproc,
        }
    }
}

/// Runtime key-value overrides (vLLM `--hf-overrides` equivalent).
#[derive(Debug, Clone, Default)]
pub struct ConfigOverrides {
    pub values: BTreeMap<String, String>,
}

impl ConfigOverrides {
    pub fn parse_pairs(pairs: &[String]) -> Result<Self, ConfigError> {
        let mut out = Self::default();
        for p in pairs {
            let (k, v) = p.split_once('=').ok_or_else(|| {
                ConfigError::InvalidOverride(format!("expected key=value, got '{p}'"))
            })?;
            out.values
                .insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
        Ok(out)
    }

    pub fn set(mut self, key: &str, value: &str) -> Self {
        self.values
            .insert(key.trim().to_ascii_lowercase(), value.trim().to_string());
        self
    }

    pub fn arch_override(&self) -> Option<&str> {
        self.values
            .get("arch")
            .or_else(|| self.values.get("architecture"))
            .map(String::as_str)
    }

    pub fn apply(&self, spec: &mut ModelSpec) -> Result<(), ConfigError> {
        for (k, v) in &self.values {
            match k.as_str() {
                "arch" | "architecture" => {
                    spec.arch_key = v.clone();
                }
                "precision" | "dtype" | "quant" => {
                    spec.quant_policy.default_dtype = PrecisionDtype::parse(v)?;
                }
                "boundary_bf16" => {
                    let n = parse_usize(k, v)?;
                    spec.quant_policy.boundary_bf16_first = n;
                    spec.quant_policy.boundary_bf16_last = n;
                }
                "boundary_bf16_first" => {
                    spec.quant_policy.boundary_bf16_first = parse_usize(k, v)?;
                }
                "boundary_bf16_last" => {
                    spec.quant_policy.boundary_bf16_last = parse_usize(k, v)?;
                }
                "ignore" | "quant_ignore" => {
                    for pat in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                        spec.quant_policy.ignore_patterns.push(pat.to_string());
                    }
                }
                "horizon" | "action_horizon" | "chunk_size" => {
                    let h = parse_usize(k, v)?;
                    if h == 0 {
                        return Err(ConfigError::InvalidOverride(
                            "action_horizon must be > 0".to_string(),
                        ));
                    }
                    spec.action_horizon = h;
                }
                "action_dim" => {
                    let d = parse_usize(k, v)?;
                    if d == 0 {
                        return Err(ConfigError::InvalidOverride(
                            "action_dim must be > 0".to_string(),
                        ));
                    }
                    spec.action_dim = d;
                }
                "ode_steps" | "num_steps" => {
                    let s = parse_usize(k, v)?;
                    if (spec.paradigm == ParadigmKind::FlowActionExpert
                        || spec.capabilities.cuda_graph_ode)
                        && s == 0
                    {
                        return Err(ConfigError::InvalidOverride(
                            "ode_steps must be > 0 for ODE-based models".to_string(),
                        ));
                    }
                    spec.ode_steps = s;
                }
                "expert_layers" | "num_layers" => {
                    spec.expert_layers = parse_usize(k, v)?;
                }
                "expert_hidden" | "hidden_size" => {
                    spec.expert_hidden = parse_usize(k, v)?;
                }
                "control_hz" => {
                    spec.control_hz = parse_usize(k, v)? as u32;
                }
                "vlm_hz" => {
                    spec.vlm_hz = parse_usize(k, v)? as u32;
                }
                other => {
                    return Err(ConfigError::InvalidOverride(format!(
                        "unsupported override key '{other}'"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn parse_usize(k: &str, v: &str) -> Result<usize, ConfigError> {
    v.parse::<usize>()
        .map_err(|_| ConfigError::InvalidOverride(format!("'{k}' expects integer, got '{v}'")))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    Io(String),
    JsonParse(String),
    InvalidOverride(String),
    UnknownArchitecture(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "config I/O error: {e}"),
            Self::JsonParse(e) => write!(f, "config JSON parse error: {e}"),
            Self::InvalidOverride(e) => write!(f, "invalid config override: {e}"),
            Self::UnknownArchitecture(a) => write!(f, "unknown model architecture: {a}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Lightweight zero-dependency JSON AST for parsing Hugging Face / LeRobot / NVIDIA `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn parse(input: &str) -> Result<Self, ConfigError> {
        let mut p = JsonParser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(ConfigError::JsonParse(format!(
                "trailing bytes at offset {}",
                p.pos
            )));
        }
        Ok(val)
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Walks a dotted path like `"action_head_cfg.diffusion_model_cfg.num_layers"`.
    pub fn get_path(&self, path: &str) -> Option<&JsonValue> {
        let mut cur = self;
        for seg in path.split('.') {
            cur = cur.get(seg)?;
        }
        Some(cur)
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            JsonValue::Number(n) if *n >= 0.0 && n.is_finite() => Some(*n as usize),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    /// Extracts candidate architecture strings from standard HF / LeRobot / NVIDIA config fields.
    pub fn extract_arch_candidates(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(arr) = self.get("architectures").and_then(JsonValue::as_array) {
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push(s.to_string());
                }
            }
        }
        for key in ["model_type", "type", "policy_type", "architecture", "model_name"] {
            if let Some(s) = self.get(key).and_then(JsonValue::as_str) {
                out.push(s.to_string());
            }
        }
        for nested in ["vlm_model_name", "backbone_type", "action_head_type"] {
            if let Some(s) = self.get(nested).and_then(JsonValue::as_str) {
                out.push(s.to_string());
            }
        }
        out
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, ConfigError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => self.expect_lit(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonValue::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            other => Err(ConfigError::JsonParse(format!(
                "unexpected byte {:?} at offset {}",
                other, self.pos
            ))),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, ConfigError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(ConfigError::JsonParse(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, ConfigError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let k = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(ConfigError::JsonParse(format!(
                    "expected ':' at offset {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let v = self.parse_value()?;
            map.insert(k, v);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(ConfigError::JsonParse(format!(
                        "expected ',' or '}}' at offset {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_array(&mut self) -> Result<JsonValue, ConfigError> {
        self.pos += 1; // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(arr));
        }
        loop {
            arr.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(arr));
                }
                _ => {
                    return Err(ConfigError::JsonParse(format!(
                        "expected ',' or ']' at offset {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, ConfigError> {
        if self.peek() != Some(b'"') {
            return Err(ConfigError::JsonParse(format!(
                "expected '\"' at offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    if self.pos >= self.bytes.len() {
                        return Err(ConfigError::JsonParse("unterminated escape".to_string()));
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err(ConfigError::JsonParse("short \\u escape".to_string()));
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|_| ConfigError::JsonParse("invalid utf8 in \\u".to_string()))?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| ConfigError::JsonParse("invalid hex in \\u".to_string()))?;
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                            self.pos += 4;
                        }
                        _ => out.push(esc as char),
                    }
                }
                _ => out.push(b as char),
            }
        }
        Err(ConfigError::JsonParse("unterminated string".to_string()))
    }

    fn parse_number(&mut self) -> Result<JsonValue, ConfigError> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E'
            )
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| ConfigError::JsonParse("invalid number utf8".to_string()))?;
        let n = s
            .parse::<f64>()
            .map_err(|_| ConfigError::JsonParse(format!("invalid number '{s}'")))?;
        Ok(JsonValue::Number(n))
    }
}
