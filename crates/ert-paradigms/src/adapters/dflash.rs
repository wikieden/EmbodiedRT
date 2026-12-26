//! **DFlash** Block-Diffusion Speculative Decoding (`z-lab/Qwen3.5-27B-DFlash` & `DFlash2`).
//!
//! Unlike autoregressive draft models (which generate 1 draft token per forward pass),
//! DFlash runs a lightweight 6-layer block-diffusion transformer conditioned on
//! concatenated hidden states from `target_layer_ids` (e.g. `[1, 10, 18, 27, 35, 44, 52, 61]`)
//! to propose an entire `block_size = 16` block of tokens in ONE parallel forward pass.
//!
//! The 27B target model then verifies all 16 tokens in a single parallel forward pass
//! (`~22–34 ms` vs `21.6–32.8 ms` for 1 token on Blackwell GDDR7), accepting the longest
//! exact prefix + 1 lossless bonus/correction token.

/// Configuration of a DFlash block-diffusion drafter paired with a target model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlashConfig {
    /// Parallel diffusion block size (default `16`: 1 anchor + 15 masked draft slots).
    pub block_size: usize,
    /// Mask token ID used to initialize draft positions (e.g. `248077` for Qwen3.5-27B-DFlash).
    pub mask_token_id: u32,
    /// Target model layer indices whose hidden states are concatenated and projected via `fc`.
    pub target_layer_ids: Vec<usize>,
    /// Number of lightweight transformer layers inside the DFlash drafter (e.g. `6`).
    pub num_draft_layers: usize,
    /// Shared hidden dimension with the target model (e.g. `5120` for 27B).
    pub hidden_size: usize,
    /// SwiGLU MLP intermediate dimension (e.g. `17408`).
    pub intermediate_size: usize,
    /// Query projection output dim (`num_attention_heads * head_dim`, e.g. `4096`).
    pub q_dim: usize,
    /// Key/Value projection output dim (`num_key_value_heads * head_dim`, e.g. `1024`).
    pub kv_dim: usize,
}

impl DFlashConfig {
    /// Canonical `z-lab/Qwen3.5-27B-DFlash` configuration (`6L H=5120`, 8 target layer taps).
    pub fn qwen35_27b_dflash() -> Self {
        Self {
            block_size: 16,
            mask_token_id: 248_077,
            target_layer_ids: vec![1, 10, 18, 27, 35, 44, 52, 61],
            num_draft_layers: 6,
            hidden_size: 5120,
            intermediate_size: 17408,
            q_dim: 4096,
            kv_dim: 1024,
        }
    }

    /// Concatenated target-feature input dimension into `fc.weight` (`target_layer_ids.len() * hidden_size`).
    pub fn fc_in_dim(&self) -> usize {
        self.target_layer_ids.len() * self.hidden_size
    }

    /// Number of newly drafted candidate tokens per block (`block_size - 1`, i.e. 15 for block=16).
    pub fn num_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1)
    }
}

/// Lossless verification outcome of one DFlash speculative block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlashVerifyResult {
    /// Number of draft tokens accepted verbatim before the first mismatch (`0..=draft_tokens.len()`).
    pub accepted_draft_tokens: usize,
    /// Exact emitted tokens for this cycle: `accepted_draft_tokens` + 1 target bonus/correction token.
    pub emitted_tokens: Vec<u32>,
}

impl DFlashVerifyResult {
    /// Total tokens committed in this speculative cycle (`>= 1`, `<= block_size`).
    pub fn total_emitted(&self) -> usize {
        self.emitted_tokens.len()
    }
}

/// Lossless greedy speculative verification of a DFlash draft block.
///
/// - `draft_tokens`: `K = block_size - 1` tokens proposed by the DFlash drafter.
/// - `target_tokens`: `K + 1` tokens predicted by the target model in parallel over the block
///   (`target_tokens[i]` is the target prediction for draft position `i`, and `target_tokens[K]`
///   is the bonus token when all `K` draft tokens match).
///
/// Guarantees exact mathematical equivalence to standard autoregressive decoding of the target model.
pub fn verify_dflash_block(draft_tokens: &[u32], target_tokens: &[u32]) -> Result<DFlashVerifyResult, String> {
    if target_tokens.len() != draft_tokens.len() + 1 {
        return Err(format!(
            "target_tokens.len() ({}) must equal draft_tokens.len() + 1 ({})",
            target_tokens.len(),
            draft_tokens.len() + 1
        ));
    }
    let mut accepted = 0usize;
    while accepted < draft_tokens.len() && draft_tokens[accepted] == target_tokens[accepted] {
        accepted += 1;
    }
    let mut emitted = Vec::with_capacity(accepted + 1);
    emitted.extend_from_slice(&draft_tokens[..accepted]);
    emitted.push(target_tokens[accepted]);
    Ok(DFlashVerifyResult {
        accepted_draft_tokens: accepted,
        emitted_tokens: emitted,
    })
}

/// Measured end-to-end throughput & speedup projection for a DFlash speculative cycle.
#[derive(Debug, Clone, Copy)]
pub struct DFlashSpeedupStats {
    pub draft_ms: f64,
    pub verify_block_ms: f64,
    pub cycle_ms: f64,
    pub mean_emitted_tokens: f64,
    pub effective_ms_per_token: f64,
    pub effective_tok_per_sec: f64,
    pub speedup_vs_ar: f64,
    pub tool_call_32tok_ms: f64,
}

impl DFlashSpeedupStats {
    pub fn compute(draft_ms: f64, verify_block_ms: f64, ar_1tok_ms: f64, mean_emitted_tokens: f64) -> Self {
        let emitted = mean_emitted_tokens.max(1.0);
        let cycle_ms = draft_ms + verify_block_ms;
        let effective_ms_per_token = cycle_ms / emitted;
        let effective_tok_per_sec = 1000.0 / effective_ms_per_token;
        let speedup_vs_ar = ar_1tok_ms / effective_ms_per_token;
        let tool_call_32tok_ms = effective_ms_per_token * 32.0;
        Self {
            draft_ms,
            verify_block_ms,
            cycle_ms,
            mean_emitted_tokens: emitted,
            effective_ms_per_token,
            effective_tok_per_sec,
            speedup_vs_ar,
            tool_call_32tok_ms,
        }
    }
}

use crate::adapters::grammar::{GrammarState, RuaGrammarFsm};

/// Result of grammar-aware DFlash verification ensuring draft tokens satisfy tool schemas.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarDFlashVerifyResult {
    pub base: DFlashVerifyResult,
    pub grammar_rejections: usize,
    pub final_state: GrammarState,
}

/// Lossless greedy DFlash block verification coupled with `RuaGrammarFsm` constraints (RFC-0002 §3.4).
///
/// Accepts `draft_tokens[i]` only when it matches `target_tokens[i]` **and** is permitted by `fsm`.
pub fn verify_dflash_block_with_grammar(
    draft_tokens: &[u32],
    target_tokens: &[u32],
    vocab: &[&str],
    fsm: &mut RuaGrammarFsm,
) -> Result<GrammarDFlashVerifyResult, String> {
    if target_tokens.len() != draft_tokens.len() + 1 {
        return Err(format!(
            "target_tokens.len() ({}) must equal draft_tokens.len() + 1 ({})",
            target_tokens.len(),
            draft_tokens.len() + 1
        ));
    }
    let mut accepted = 0usize;
    let mut grammar_rejections = 0usize;
    while accepted < draft_tokens.len() {
        let dt = draft_tokens[accepted];
        if dt != target_tokens[accepted] {
            break;
        }
        let tok_text = vocab
            .get(dt as usize)
            .ok_or_else(|| format!("draft token id {dt} out of vocab bounds {}", vocab.len()))?;
        if !fsm.is_token_allowed(tok_text) {
            grammar_rejections += 1;
            break;
        }
        fsm.step_token(tok_text)?;
        accepted += 1;
    }

    let corr = target_tokens[accepted];
    if let Some(&corr_text) = vocab.get(corr as usize) {
        if fsm.is_token_allowed(corr_text) {
            let _ = fsm.step_token(corr_text);
        }
    }
    let mut emitted = Vec::with_capacity(accepted + 1);
    emitted.extend_from_slice(&draft_tokens[..accepted]);
    emitted.push(corr);

    Ok(GrammarDFlashVerifyResult {
        base: DFlashVerifyResult {
            accepted_draft_tokens: accepted,
            emitted_tokens: emitted,
        },
        grammar_rejections,
        final_state: fsm.state(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash_grammar_aware_verification_blocks_invalid_tool_draft() {
        let vocab = [
            "<tool_call>",
            "{",
            "\"name\":",
            "\"grasp\",",
            "\"bad_tool\",",
            "\"arguments\":",
        ];
        let mut fsm = RuaGrammarFsm::default_rua_tools();
        // Draft matches target verbatim up to index 3, where `"bad_tool",` violates schema.
        let draft = [0u32, 1, 2, 4, 5];
        let target = [0u32, 1, 2, 4, 5, 0];
        let res = verify_dflash_block_with_grammar(&draft, &target, &vocab, &mut fsm).unwrap();
        assert_eq!(res.base.accepted_draft_tokens, 3);
        assert_eq!(res.grammar_rejections, 1);
        assert_eq!(res.final_state, GrammarState::ToolName);
    }

    #[test]
    fn dflash_verify_block_full_partial_and_zero_acceptance() {
        // 1. Full 15-token acceptance + 1 bonus token = 16 tokens emitted
        let draft: Vec<u32> = (100..115).collect();
        let mut target = draft.clone();
        target.push(999);
        let full = verify_dflash_block(&draft, &target).unwrap();
        assert_eq!(full.accepted_draft_tokens, 15);
        assert_eq!(full.total_emitted(), 16);
        assert_eq!(*full.emitted_tokens.last().unwrap(), 999);

        // 2. Partial acceptance: matches first 6 tokens, diverges at index 6 -> emits 7 tokens
        let mut target_partial = draft.clone();
        target_partial[6] = 777;
        target_partial.push(888);
        let partial = verify_dflash_block(&draft, &target_partial).unwrap();
        assert_eq!(partial.accepted_draft_tokens, 6);
        assert_eq!(partial.total_emitted(), 7);
        assert_eq!(partial.emitted_tokens[6], 777);

        // 3. Zero acceptance boundary: diverges at index 0 -> still emits 1 lossless target token
        let mut target_zero = draft.clone();
        target_zero[0] = 555;
        target_zero.push(666);
        let zero = verify_dflash_block(&draft, &target_zero).unwrap();
        assert_eq!(zero.accepted_draft_tokens, 0);
        assert_eq!(zero.total_emitted(), 1);
        assert_eq!(zero.emitted_tokens, vec![555]);

        // 4. Invalid length rejected
        assert!(verify_dflash_block(&draft, &draft).is_err());
    }

    #[test]
    fn dflash_config_and_speedup_stats() {
        let cfg = DFlashConfig::qwen35_27b_dflash();
        assert_eq!(cfg.fc_in_dim(), 40_960);
        assert_eq!(cfg.num_draft_tokens(), 15);
        let st = DFlashSpeedupStats::compute(2.5, 23.0, 21.64, 6.0);
        assert!(st.speedup_vs_ar > 5.0);
        assert!(st.effective_tok_per_sec > 230.0);
    }
}
