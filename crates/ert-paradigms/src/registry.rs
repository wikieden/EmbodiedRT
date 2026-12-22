//! Central `ModelRegistry` (vLLM `ModelRegistry` + SGLang `EntryClass` auto-discovery
//! equivalent for embodied AI): resolves Hugging Face / LeRobot / NVIDIA / Motus
//! checkpoint directories or `config.json` files into a normalized `ModelSpec`,
//! `QuantPolicy`, `WeightMap`, and `CompiledExecutionPlan`.

use std::path::Path;

use crate::adapter::{CompiledExecutionPlan, EmbodiedOptimizer, ModelAdapter};
use crate::adapters::{
    ActEdgeAdapter, CosmosPolicyAdapter, DreamZeroAdapter, FastRuaAdapter, Groot2Adapter,
    GrootN17Adapter, Motus2Adapter, NativeRuaAdapter, OpenRuaHybridAdapter, OpenVlaOftAdapter,
    Pi05Adapter, Pi0FastAdapter, SmolVlaAdapter,
};
use crate::config::{
    ConfigError, ConfigOverrides, JsonValue, ModelCapabilities, ModelSpec, PrecisionDtype,
    QuantPolicy, WeightMap,
};

/// Registration record for a single embodied model family (built-in or out-of-tree plugin).
#[derive(Clone)]
pub struct ModelRegistration {
    pub canonical_key: &'static str,
    pub static_model_id: &'static str,
    /// Case-insensitive aliases matched against `config.json` (`architectures`, `model_type`, `type`)
    /// or checkpoint directory names.
    pub arch_aliases: &'static [&'static str],
    pub default_spec: fn() -> ModelSpec,
    /// Optional hook to hydrate `ModelSpec` fields from a parsed `config.json`.
    pub hydrate_from_json: fn(&JsonValue, &mut ModelSpec),
}

/// Resolved model ready for runtime execution or inspection.
#[derive(Debug, Clone)]
pub struct ResolvedModel {
    pub matched_alias: String,
    pub spec: ModelSpec,
    pub plan: CompiledExecutionPlan,
}

/// Central registry of embodied model families. Supports built-in adapters plus
/// out-of-tree runtime registration via [`ModelRegistry::register`].
#[derive(Default)]
pub struct ModelRegistry {
    entries: Vec<ModelRegistration>,
}

impl ModelRegistry {
    pub fn empty() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Returns a registry pre-populated with all 10 built-in EmbodiedRT model families.
    pub fn builtin() -> Self {
        let mut reg = Self::empty();
        reg.register(ModelRegistration {
            canonical_key: "SmolVLA",
            static_model_id: "lerobot/smolvla_base",
            arch_aliases: &["smolvla", "smolvlapolicy", "smolvla_base", "smolvlaforaction"],
            default_spec: smolvla_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "GR00T-N1.7",
            static_model_id: "nvidia/GR00T-N1.7-3B",
            arch_aliases: &[
                "gr00t_n1_7",
                "gr00t-n1.7",
                "groot_n17",
                "gr00tn17",
                "gr00t_n1_5",
                "gr00t_n1_6",
            ],
            default_spec: groot_n17_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "pi0.5",
            static_model_id: "lerobot/pi05_base",
            arch_aliases: &["pi05", "pi0.5", "pi05policy", "pi05_base", "paligemmawithexpert"],
            default_spec: pi05_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "Cosmos-Policy",
            static_model_id: "nvidia/Cosmos-Policy-Predict2-2B",
            arch_aliases: &[
                "cosmos_policy",
                "cosmos-policy",
                "cosmospolicy",
                "predict2",
                "minimalv1lvgdit",
            ],
            default_spec: cosmos_policy_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "Motus-2.0",
            static_model_id: "GensPI/Motubrain2.0-Nano-Base",
            arch_aliases: &["motus", "motus2", "motus-2.0", "motus_2", "motubrain", "motubrain2"],
            default_spec: motus2_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "GR00T-2",
            static_model_id: "nvidia/GR00T-2",
            arch_aliases: &["gr00t_2", "gr00t-2", "groot2", "gr00t2"],
            default_spec: groot2_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "OpenVLA-OFT",
            static_model_id: "openvla/openvla-7b-oft",
            arch_aliases: &[
                "openvla-oft",
                "openvla_oft",
                "openvla",
                "openvlaforactionprediction",
            ],
            default_spec: openvla_oft_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "pi0-FAST",
            static_model_id: "openpi/pi0-fast-droid",
            arch_aliases: &["pi0-fast", "pi0_fast", "pi0fast"],
            default_spec: pi0_fast_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "ACT",
            static_model_id: "lerobot/act_aloha_sim",
            arch_aliases: &["act", "actpolicy", "act_aloha"],
            default_spec: act_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "DreamZero",
            static_model_id: "dreamzero/dreamzero-wan-14b",
            arch_aliases: &["dreamzero", "wandit", "wan2.1-14b"],
            default_spec: dreamzero_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "Fast-RUA",
            static_model_id: "Haodong082399/Fast-RUA-4B-SFT",
            arch_aliases: &[
                "fast-rua",
                "fast_rua",
                "fastrua",
                "fast_rua_4b",
                "roboterax/fast-rua",
                "qwen3_5",
                "qwen3_5forconditionalgeneration",
                "qwen4_moe",
                "qwen4moeforconditionalgeneration",
            ],
            default_spec: fast_rua_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "Native-RUA-9B",
            static_model_id: "Good-Fellow/NativeRUA-9B-RoboDojo",
            arch_aliases: &["native-rua", "native_rua", "nativerua", "nativerua-9b"],
            default_spec: native_rua_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg.register(ModelRegistration {
            canonical_key: "OpenRUA-Hybrid",
            static_model_id: "Open-RUA/uni-robot-agent-hybrid",
            arch_aliases: &["openrua", "open-rua", "uni-robot-agent", "openrua-hybrid"],
            default_spec: openrua_hybrid_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        reg
    }

    /// Registers a built-in or out-of-tree plugin model family.
    /// Re-registering the same `canonical_key` replaces the previous entry.
    pub fn register(&mut self, reg: ModelRegistration) {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.canonical_key.eq_ignore_ascii_case(reg.canonical_key))
        {
            self.entries[pos] = reg;
        } else {
            self.entries.push(reg);
        }
    }

    pub fn list(&self) -> &[ModelRegistration] {
        &self.entries
    }

    /// Finds the first registration whose canonical key or aliases match `candidate`.
    pub fn find(&self, candidate: &str) -> Option<&ModelRegistration> {
        let needle = candidate.trim().to_ascii_lowercase();
        if needle.is_empty() {
            return None;
        }
        // Pass 1: exact canonical key or alias match.
        for e in &self.entries {
            if e.canonical_key.to_ascii_lowercase() == needle
                || e.arch_aliases.iter().any(|a| a.to_ascii_lowercase() == needle)
            {
                return Some(e);
            }
        }
        // Pass 2: substring match (e.g. directory name "Cosmos-Policy-LIBERO-Predict2-2B" or "Motubrain2.0-Nano-Base").
        for e in &self.entries {
            if needle.contains(&e.canonical_key.to_ascii_lowercase())
                || e.arch_aliases
                    .iter()
                    .any(|a| a.len() >= 4 && needle.contains(&a.to_ascii_lowercase()))
            {
                return Some(e);
            }
        }
        None
    }

    /// Resolves a model directly by architecture name / alias (no `config.json` required).
    pub fn resolve_by_name(
        &self,
        name: &str,
        overrides: &ConfigOverrides,
        prefix_bucket: usize,
    ) -> Result<ResolvedModel, ConfigError> {
        let lookup = overrides.arch_override().unwrap_or(name);
        let reg = self
            .find(lookup)
            .ok_or_else(|| ConfigError::UnknownArchitecture(lookup.to_string()))?;
        let mut spec = (reg.default_spec)();
        overrides.apply(&mut spec)?;
        let manifest = spec.to_manifest(reg.static_model_id);
        let plan = EmbodiedOptimizer::compile(&manifest, prefix_bucket);
        Ok(ResolvedModel {
            matched_alias: lookup.to_string(),
            spec,
            plan,
        })
    }

    /// Resolves a model from raw `config.json` text (plus optional directory/path hint).
    pub fn resolve_from_json(
        &self,
        json_str: &str,
        path_hint: Option<&str>,
        overrides: &ConfigOverrides,
        prefix_bucket: usize,
    ) -> Result<ResolvedModel, ConfigError> {
        let json = JsonValue::parse(json_str)?;
        let mut candidates: Vec<String> = Vec::new();
        if let Some(ov) = overrides.arch_override() {
            candidates.push(ov.to_string());
        }
        candidates.extend(json.extract_arch_candidates());
        if let Some(hint) = path_hint {
            candidates.push(hint.to_string());
        }

        let mut matched: Option<(&ModelRegistration, String)> = None;
        for c in &candidates {
            if let Some(reg) = self.find(c) {
                matched = Some((reg, c.clone()));
                break;
            }
        }
        let (reg, matched_alias) = matched.ok_or_else(|| {
            ConfigError::UnknownArchitecture(format!("no match in candidates {candidates:?}"))
        })?;

        let mut spec = (reg.default_spec)();
        (reg.hydrate_from_json)(&json, &mut spec);
        overrides.apply(&mut spec)?;
        let manifest = spec.to_manifest(reg.static_model_id);
        let plan = EmbodiedOptimizer::compile(&manifest, prefix_bucket);
        Ok(ResolvedModel {
            matched_alias,
            spec,
            plan,
        })
    }

    /// Resolves a model from a checkpoint directory (`dir/config.json` if present,
    /// otherwise falls back to directory basename matching).
    pub fn resolve_from_dir(
        &self,
        dir: &Path,
        overrides: &ConfigOverrides,
        prefix_bucket: usize,
    ) -> Result<ResolvedModel, ConfigError> {
        let dir_hint = dir
            .file_name()
            .and_then(|s| s.to_str())
            .or_else(|| dir.to_str());
        let cfg_path = dir.join("config.json");
        if cfg_path.is_file() {
            let text = std::fs::read_to_string(&cfg_path)
                .map_err(|e| ConfigError::Io(format!("read {}: {e}", cfg_path.display())))?;
            self.resolve_from_json(&text, dir_hint, overrides, prefix_bucket)
        } else if let Some(hint) = dir_hint {
            self.resolve_by_name(hint, overrides, prefix_bucket)
        } else {
            Err(ConfigError::Io(format!(
                "no config.json found in {}",
                dir.display()
            )))
        }
    }
}

/// Extracts common architectural fields from Hugging Face / LeRobot / NVIDIA `config.json`.
fn hydrate_common_json(json: &JsonValue, spec: &mut ModelSpec) {
    // Horizon / chunk size
    for path in [
        "action_horizon",
        "chunk_size",
        "n_action_steps",
        "action_chunk_size",
        "action_head_cfg.action_horizon",
    ] {
        if let Some(v) = json.get_path(path).and_then(JsonValue::as_usize) {
            if v > 0 {
                spec.action_horizon = v;
                break;
            }
        }
    }
    // Action dim
    for path in [
        "action_dim",
        "max_action_dim",
        "action_head_cfg.action_dim",
        "action_head_cfg.max_action_dim",
    ] {
        if let Some(v) = json.get_path(path).and_then(JsonValue::as_usize) {
            if v > 0 {
                spec.action_dim = v;
                break;
            }
        }
    }
    // ODE / denoising steps
    for path in [
        "num_steps",
        "ode_steps",
        "num_inference_timesteps",
        "action_head_cfg.num_inference_timesteps",
    ] {
        if let Some(v) = json.get_path(path).and_then(JsonValue::as_usize) {
            if v > 0 {
                spec.ode_steps = v;
                break;
            }
        }
    }
    // Expert layer count
    for path in [
        "expert_layers",
        "num_hidden_layers",
        "num_layers",
        "text_config.num_hidden_layers",
        "action_head_cfg.diffusion_model_cfg.num_layers",
        "expert_config.num_hidden_layers",
    ] {
        if let Some(v) = json.get_path(path).and_then(JsonValue::as_usize) {
            if v > 0 {
                spec.expert_layers = v;
                break;
            }
        }
    }
    // Expert hidden size
    for path in [
        "expert_hidden",
        "hidden_size",
        "text_config.hidden_size",
        "action_head_cfg.hidden_size",
        "expert_config.hidden_size",
    ] {
        if let Some(v) = json.get_path(path).and_then(JsonValue::as_usize) {
            if v > 0 {
                spec.expert_hidden = v;
                break;
            }
        }
    }
    // Heads
    for path in [
        "num_attention_heads",
        "text_config.num_attention_heads",
        "action_head_cfg.diffusion_model_cfg.num_attention_heads",
    ] {
        if let Some(v) = json.get_path(path).and_then(JsonValue::as_usize) {
            if v > 0 {
                spec.num_heads = v;
                break;
            }
        }
    }
    for path in [
        "num_key_value_heads",
        "text_config.num_key_value_heads",
        "expert_config.num_key_value_heads",
    ] {
        if let Some(v) = json.get_path(path).and_then(JsonValue::as_usize) {
            if v > 0 {
                spec.num_kv_heads = v;
                break;
            }
        }
    }
}

fn smolvla_default_spec() -> ModelSpec {
    let adapter = SmolVlaAdapter::base();
    ModelSpec::from_manifest(
        "SmolVLA",
        adapter.manifest(),
        ModelCapabilities {
            frozen_kv: true,
            multi_camera: true,
            cuda_graph_ode: true,
            block_quant_mxfp8: true,
            block_quant_nvfp4: true,
            ..Default::default()
        },
        QuantPolicy::boundary_protected(
            PrecisionDtype::Fp8E4m3,
            2,
            2,
            &["action_out_proj", "action_in_proj", "norm"],
        ),
        WeightMap::with_prefix("expert.", "model.vlm_with_expert.lm_expert.")
            .add_packed("qkv_proj", &["q_proj", "k_proj", "v_proj"])
            .add_packed("gate_up_proj", &["gate_proj", "up_proj"]),
    )
}

fn groot_n17_default_spec() -> ModelSpec {
    let adapter = GrootN17Adapter::base_3b();
    ModelSpec::from_manifest(
        "GR00T-N1.7",
        adapter.manifest(),
        ModelCapabilities {
            frozen_kv: true,
            multi_camera: true,
            cuda_graph_ode: true,
            block_quant_mxfp8: true,
            block_quant_nvfp4: true,
            ..Default::default()
        },
        QuantPolicy::boundary_protected(
            PrecisionDtype::Fp8E4m3,
            0,
            0,
            &["action_decoder", "state_encoder", "timestep_encoder"],
        ),
        WeightMap::with_prefix("expert.", "action_head.model.transformer_blocks.")
            .add_packed("qkv_proj", &["to_q", "to_k", "to_v"]),
    )
}

fn pi05_default_spec() -> ModelSpec {
    let adapter = Pi05Adapter::base_3b();
    ModelSpec::from_manifest(
        "pi0.5",
        adapter.manifest(),
        ModelCapabilities {
            frozen_kv: true,
            multi_camera: true,
            cuda_graph_ode: true,
            block_quant_mxfp8: true,
            ..Default::default()
        },
        QuantPolicy::uniform(PrecisionDtype::Bf16),
        WeightMap::with_prefix(
            "expert.",
            "paligemma_with_expert.gemma_expert.model.layers.",
        )
        .add_packed("qkv_proj", &["q_proj", "k_proj", "v_proj"])
        .add_packed("gate_up_proj", &["gate_proj", "up_proj"]),
    )
}

fn cosmos_policy_default_spec() -> ModelSpec {
    let adapter = CosmosPolicyAdapter::predict2_2b();
    ModelSpec::from_manifest(
        "Cosmos-Policy",
        adapter.manifest(),
        ModelCapabilities {
            rolling_kv: true,
            multi_camera: true,
            cuda_graph_ode: true,
            block_quant_mxfp8: true,
            block_quant_nvfp4: true,
            ..Default::default()
        },
        QuantPolicy::boundary_protected(
            PrecisionDtype::Fp8E4m3,
            2,
            2,
            &["final_layer", "t_embedder", "adaln"],
        ),
        WeightMap::with_prefix("expert.", "net.blocks.")
            .add_packed("qkv_proj", &["q_proj", "k_proj", "v_proj"]),
    )
}

fn motus2_default_spec() -> ModelSpec {
    let adapter = Motus2Adapter::base();
    ModelSpec::from_manifest(
        "Motus-2.0",
        adapter.manifest(),
        ModelCapabilities {
            rolling_kv: true,
            multi_camera: true,
            tactile: true,
            cuda_graph_ode: true,
            block_quant_mxfp8: true,
            block_quant_nvfp4: true,
            ..Default::default()
        },
        QuantPolicy::boundary_protected(
            PrecisionDtype::Mxfp8Vec32,
            2,
            2,
            &["action_out_proj", "tactile_encoder", "norm"],
        ),
        WeightMap::with_prefix("expert.", "streams.1.blocks.")
            .add_packed("qkv_proj", &["q_proj", "k_proj", "v_proj"])
            .add_packed("gate_up_proj", &["gate_proj", "up_proj"]),
    )
}

fn groot2_default_spec() -> ModelSpec {
    let adapter = Groot2Adapter::day1_bimanual();
    ModelSpec::from_manifest(
        "GR00T-2",
        adapter.manifest(),
        ModelCapabilities {
            rolling_kv: true,
            multi_camera: true,
            tactile: true,
            cuda_graph_ode: true,
            block_quant_mxfp8: true,
            block_quant_nvfp4: true,
            ..Default::default()
        },
        QuantPolicy::boundary_protected(
            PrecisionDtype::Mxfp8Vec32,
            2,
            2,
            &["bimanual_out_proj", "tactile_encoder"],
        ),
        WeightMap::with_prefix("expert.", "action_head.dit.blocks.")
            .add_packed("qkv_proj", &["to_q", "to_k", "to_v"]),
    )
}

fn openvla_oft_default_spec() -> ModelSpec {
    let adapter = OpenVlaOftAdapter::base_7b();
    ModelSpec::from_manifest(
        "OpenVLA-OFT",
        adapter.manifest(),
        ModelCapabilities {
            multi_camera: true,
            speculative_ar: true,
            block_quant_mxfp8: true,
            ..Default::default()
        },
        QuantPolicy::uniform(PrecisionDtype::Bf16),
        WeightMap::with_prefix("expert.", "language_model.model.layers.")
            .add_packed("qkv_proj", &["q_proj", "k_proj", "v_proj"])
            .add_packed("gate_up_proj", &["gate_proj", "up_proj"]),
    )
}

fn pi0_fast_default_spec() -> ModelSpec {
    let adapter = Pi0FastAdapter::base_3b();
    ModelSpec::from_manifest(
        "pi0-FAST",
        adapter.manifest(),
        ModelCapabilities {
            frozen_kv: true,
            multi_camera: true,
            speculative_ar: true,
            block_quant_mxfp8: true,
            ..Default::default()
        },
        QuantPolicy::uniform(PrecisionDtype::Bf16),
        WeightMap::with_prefix("expert.", "paligemma.language_model.model.layers.")
            .add_packed("qkv_proj", &["q_proj", "k_proj", "v_proj"])
            .add_packed("gate_up_proj", &["gate_proj", "up_proj"]),
    )
}

fn act_default_spec() -> ModelSpec {
    let adapter = ActEdgeAdapter::base();
    ModelSpec::from_manifest(
        "ACT",
        adapter.manifest(),
        ModelCapabilities {
            cuda_graph_ode: true,
            ..Default::default()
        },
        QuantPolicy::uniform(PrecisionDtype::Bf16),
        WeightMap::with_prefix("expert.", "model.decoder.layers."),
    )
}

fn dreamzero_default_spec() -> ModelSpec {
    let adapter = DreamZeroAdapter::wan_14b();
    ModelSpec::from_manifest(
        "DreamZero",
        adapter.manifest(),
        ModelCapabilities {
            rolling_kv: true,
            multi_camera: true,
            cuda_graph_ode: true,
            block_quant_mxfp8: true,
            block_quant_nvfp4: true,
            ..Default::default()
        },
        QuantPolicy::boundary_protected(PrecisionDtype::Fp8E4m3, 2, 2, &["head", "time_embedding"]),
        WeightMap::with_prefix("expert.", "dit.blocks.")
            .add_packed("qkv_proj", &["q", "k", "v"]),
    )
}

fn fast_rua_default_spec() -> ModelSpec {
    let adapter = FastRuaAdapter::qwen_realtime();
    ModelSpec::from_manifest(
        "Fast-RUA",
        adapter.manifest(),
        ModelCapabilities {
            multi_camera: true,
            block_quant_mxfp8: true,
            block_quant_nvfp4: true,
            speculative_ar: true,
            ..Default::default()
        },
        QuantPolicy::boundary_protected(
            PrecisionDtype::Mxfp8Vec32,
            2,
            2,
            &["lm_head", "embed_tokens", "visual", "norm"],
        ),
        WeightMap::with_prefix("expert.", "model.layers.")
            .add_packed("qkv_proj", &["q_proj", "k_proj", "v_proj"])
            .add_packed("gate_up_proj", &["gate_proj", "up_proj"]),
    )
}

fn native_rua_default_spec() -> ModelSpec {
    let adapter = NativeRuaAdapter::qwen35_9b();
    ModelSpec::from_manifest(
        "Native-RUA-9B",
        adapter.manifest(),
        ModelCapabilities {
            multi_camera: true,
            block_quant_mxfp8: true,
            block_quant_nvfp4: true,
            speculative_ar: true,
            ..Default::default()
        },
        QuantPolicy::boundary_protected(
            PrecisionDtype::Mxfp8Vec32,
            2,
            2,
            &["lm_head", "embed_tokens", "visual", "norm"],
        ),
        WeightMap::with_prefix("expert.", "model.layers.")
            .add_packed("qkv_proj", &["q_proj", "k_proj", "v_proj"])
            .add_packed("gate_up_proj", &["gate_proj", "up_proj"]),
    )
}

fn openrua_hybrid_default_spec() -> ModelSpec {
    let adapter = OpenRuaHybridAdapter::hybrid_vla();
    ModelSpec::from_manifest(
        "OpenRUA-Hybrid",
        adapter.manifest(),
        ModelCapabilities {
            frozen_kv: true,
            multi_camera: true,
            cuda_graph_ode: true,
            block_quant_mxfp8: true,
            block_quant_nvfp4: true,
            ..Default::default()
        },
        QuantPolicy::boundary_protected(
            PrecisionDtype::Fp8E4m3,
            2,
            2,
            &["action_out_proj", "lm_head", "norm"],
        ),
        WeightMap::with_prefix("expert.", "model.vlm_with_expert.lm_expert.")
            .add_packed("qkv_proj", &["q_proj", "k_proj", "v_proj"])
            .add_packed("gate_up_proj", &["gate_proj", "up_proj"]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_resolves_all_builtin_models_and_overrides() {
        let reg = ModelRegistry::builtin();
        assert_eq!(reg.list().len(), 13);

        // 1. Resolve from realistic LeRobot SmolVLA config.json + --override
        let smolvla_json = r#"{
            "type": "smolvla",
            "chunk_size": 50,
            "n_action_steps": 50,
            "max_action_dim": 32,
            "num_steps": 10
        }"#;
        let ov = ConfigOverrides::default()
            .set("precision", "nvfp4")
            .set("ode_steps", "4")
            .set("boundary_bf16", "2");
        let resolved = reg.resolve_from_json(smolvla_json, None, &ov, 256).unwrap();
        assert_eq!(resolved.spec.arch_key, "SmolVLA");
        assert_eq!(resolved.spec.action_horizon, 50);
        assert_eq!(resolved.spec.action_dim, 32);
        assert_eq!(resolved.spec.ode_steps, 4); // overridden from 10
        assert_eq!(
            resolved.spec.quant_policy.resolve_layer_dtype("expert.layers.0.qkv_proj", Some(0), 16),
            PrecisionDtype::Bf16
        );
        assert_eq!(
            resolved.spec.quant_policy.resolve_layer_dtype("expert.layers.8.qkv_proj", Some(8), 16),
            PrecisionDtype::Nvfp4Vec16
        );
        assert_eq!(
            resolved.spec.quant_policy.resolve_layer_dtype("expert.layers.15.qkv_proj", Some(15), 16),
            PrecisionDtype::Bf16
        );
        assert_eq!(
            resolved.spec.quant_policy.resolve_layer_dtype("expert.action_out_proj", Some(8), 16),
            PrecisionDtype::Bf16
        );

        // 2. WeightMap prefix remap + packed_modules_mapping
        assert_eq!(
            resolved.spec.weight_map.resolve_source_name("expert.layers.3.o_proj.weight"),
            "model.vlm_with_expert.lm_expert.layers.3.o_proj.weight"
        );
        let packed = resolved
            .spec
            .weight_map
            .resolve_packed_sources("expert.layers.3.qkv_proj.weight")
            .unwrap();
        assert_eq!(
            packed,
            vec![
                "model.vlm_with_expert.lm_expert.layers.3.q_proj.weight",
                "model.vlm_with_expert.lm_expert.layers.3.k_proj.weight",
                "model.vlm_with_expert.lm_expert.layers.3.v_proj.weight",
            ]
        );

        // 3. Resolve GR00T N1.7 nested config.json
        let groot_json = r#"{
            "architectures": ["GR00T_N1_7"],
            "action_head_cfg": {
                "action_horizon": 40,
                "action_dim": 132,
                "num_inference_timesteps": 4,
                "diffusion_model_cfg": { "num_layers": 32 }
            }
        }"#;
        let g = reg
            .resolve_from_json(groot_json, None, &ConfigOverrides::default(), 512)
            .unwrap();
        assert_eq!(g.spec.arch_key, "GR00T-N1.7");
        assert_eq!(g.spec.expert_layers, 32);
        assert_eq!(g.spec.action_horizon, 40);
        assert_eq!(g.spec.action_dim, 132);
        assert_eq!(g.spec.ode_steps, 4);
        assert!(g.plan.cuda_graph_ode_eligible);
    }

    #[test]
    fn registry_rejects_invalid_overrides_and_unknown_arch_and_supports_oot_plugin() {
        let mut reg = ModelRegistry::builtin();
        // Unknown architecture
        assert!(matches!(
            reg.resolve_by_name("NonExistentVla", &ConfigOverrides::default(), 128),
            Err(ConfigError::UnknownArchitecture(_))
        ));
        // Invalid precision override
        let bad_ov = ConfigOverrides::default().set("precision", "int3_magic");
        assert!(matches!(
            reg.resolve_by_name("smolvla", &bad_ov, 128),
            Err(ConfigError::InvalidOverride(_))
        ));
        // Boundary condition: ode_steps=0 rejected for FlowActionExpert
        let zero_ode = ConfigOverrides::default().set("ode_steps", "0");
        assert!(matches!(
            reg.resolve_by_name("smolvla", &zero_ode, 128),
            Err(ConfigError::InvalidOverride(_))
        ));

        // Out-of-tree plugin registration
        reg.register(ModelRegistration {
            canonical_key: "CustomRobotVLA",
            static_model_id: "acme/custom-robot-vla-1b",
            arch_aliases: &["custom_robot_vla", "acmevla"],
            default_spec: smolvla_default_spec,
            hydrate_from_json: hydrate_common_json,
        });
        let custom = reg
            .resolve_by_name("acmevla", &ConfigOverrides::default(), 128)
            .unwrap();
        assert_eq!(custom.plan.model_id, "acme/custom-robot-vla-1b");
    }
}
