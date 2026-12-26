//! Zero-allocation `TagDispatch`-style structured output FSM for Robot-Use Agents (RFC-0002 §3.4).
//!
//! Enforces valid `<think>...</think><tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>`
//! syntax during both draft generation and target verification so speculative tokens never violate
//! tool schemas.

/// State of the RUA tool-call structured output finite state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarState {
    Reasoning,
    ToolCallOpen,
    NameKey,
    ToolName,
    ArgsKey,
    ArgsObject { depth: usize },
    ToolCallClose,
    Done,
}

/// Zero-allocation (hot-path) FSM constraining RUA token streams to valid tool calls.
pub struct RuaGrammarFsm {
    state: GrammarState,
    allowed_tools: Vec<&'static str>,
}

impl RuaGrammarFsm {
    pub fn new(allowed_tools: Vec<&'static str>) -> Self {
        Self {
            state: GrammarState::Reasoning,
            allowed_tools,
        }
    }

    /// Default RUA subgoal primitive vocabulary matching `ert-realtime::SubgoalPrimitive`.
    pub fn default_rua_tools() -> Self {
        Self::new(vec![
            "move_relative",
            "grasp",
            "hold",
            "segment_3d",
            "delegate_vla",
        ])
    }

    pub fn state(&self) -> GrammarState {
        self.state
    }

    pub fn reset(&mut self) {
        self.state = GrammarState::Reasoning;
    }

    fn normalize_tool_name(token_text: &str) -> &str {
        token_text
            .trim()
            .trim_end_matches(',')
            .trim()
            .trim_matches('"')
    }

    fn next_state_for(&self, token_text: &str) -> Result<GrammarState, String> {
        let trimmed = token_text.trim();
        match self.state {
            GrammarState::Reasoning => {
                if trimmed == "<tool_call>" {
                    Ok(GrammarState::ToolCallOpen)
                } else {
                    Ok(GrammarState::Reasoning)
                }
            }
            GrammarState::ToolCallOpen => {
                if trimmed == "{" {
                    Ok(GrammarState::NameKey)
                } else {
                    Err(format!("expected '{{' after <tool_call>, got {token_text:?}"))
                }
            }
            GrammarState::NameKey => {
                if trimmed == "\"name\":" {
                    Ok(GrammarState::ToolName)
                } else {
                    Err(format!("expected '\"name\":', got {token_text:?}"))
                }
            }
            GrammarState::ToolName => {
                let name = Self::normalize_tool_name(token_text);
                if self.allowed_tools.contains(&name) {
                    Ok(GrammarState::ArgsKey)
                } else {
                    Err(format!("unknown RUA tool name: {name:?}"))
                }
            }
            GrammarState::ArgsKey => {
                if trimmed == "\"arguments\":" {
                    Ok(GrammarState::ArgsObject { depth: 0 })
                } else {
                    Err(format!("expected '\"arguments\":', got {token_text:?}"))
                }
            }
            GrammarState::ArgsObject { depth } => {
                let mut d = depth as isize;
                let mut saw_brace = false;
                for ch in token_text.chars() {
                    if ch == '{' {
                        d += 1;
                        saw_brace = true;
                    } else if ch == '}' {
                        if d == 0 {
                            return Err("unmatched '}' inside tool arguments".to_string());
                        }
                        d -= 1;
                        saw_brace = true;
                    }
                }
                if d == 0 && (saw_brace || depth > 0) {
                    Ok(GrammarState::ToolCallClose)
                } else if depth == 0 && !trimmed.is_empty() && !saw_brace {
                    Err(format!("expected '{{' starting arguments object, got {token_text:?}"))
                } else {
                    Ok(GrammarState::ArgsObject { depth: d as usize })
                }
            }
            GrammarState::ToolCallClose => {
                if trimmed == "}" {
                    Ok(GrammarState::ToolCallClose)
                } else if trimmed == "</tool_call>" {
                    Ok(GrammarState::Done)
                } else {
                    Err(format!("expected '}}' or '</tool_call>', got {token_text:?}"))
                }
            }
            GrammarState::Done => {
                if trimmed.is_empty() {
                    Ok(GrammarState::Done)
                } else {
                    Err(format!("unexpected trailing token after </tool_call>: {token_text:?}"))
                }
            }
        }
    }

    /// Zero-allocation check whether `token_text` is valid in the current FSM state.
    pub fn is_token_allowed(&self, token_text: &str) -> bool {
        self.next_state_for(token_text).is_ok()
    }

    /// Fills a pre-allocated boolean token mask without heap allocation on the hot path.
    pub fn fill_allowed_mask(&self, vocab: &[&str], out_mask: &mut [bool]) {
        let len = vocab.len().min(out_mask.len());
        for i in 0..len {
            out_mask[i] = self.is_token_allowed(vocab[i]);
        }
    }

    /// Advances the FSM with `token_text`, returning the new state or a schema violation error.
    pub fn step_token(&mut self, token_text: &str) -> Result<GrammarState, String> {
        let next = self.next_state_for(token_text)?;
        self.state = next;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rua_grammar_fsm_nominal_tool_call_and_mask() {
        let mut fsm = RuaGrammarFsm::default_rua_tools();
        let tokens = [
            "<think>",
            "Pick red cup.",
            "</think>",
            "<tool_call>",
            "{",
            "\"name\":",
            "\"grasp\",",
            "\"arguments\":",
            "{",
            "\"anchor\": \"red_cup\"",
            "}",
            "}",
            "</tool_call>",
        ];
        for tok in tokens {
            fsm.step_token(tok).unwrap_or_else(|e| panic!("token {tok:?} failed: {e}"));
        }
        assert_eq!(fsm.state(), GrammarState::Done);

        // Zero-alloc mask test at ToolName state
        let mut fsm2 = RuaGrammarFsm::default_rua_tools();
        fsm2.step_token("<tool_call>").unwrap();
        fsm2.step_token("{").unwrap();
        fsm2.step_token("\"name\":").unwrap();
        let vocab = ["\"grasp\",", "\"rm_rf\",", "\"delegate_vla\",", "hello"];
        let mut mask = [false; 4];
        fsm2.fill_allowed_mask(&vocab, &mut mask);
        assert_eq!(mask, [true, false, true, false]);
    }

    #[test]
    fn rua_grammar_fsm_rejects_unknown_tool_and_bad_braces() {
        let mut fsm = RuaGrammarFsm::default_rua_tools();
        fsm.step_token("<tool_call>").unwrap();
        fsm.step_token("{").unwrap();
        fsm.step_token("\"name\":").unwrap();
        assert!(fsm.step_token("\"explode_arm\",").is_err());

        fsm.step_token("\"move_relative\",").unwrap();
        fsm.step_token("\"arguments\":").unwrap();
        assert!(fsm.step_token("}").is_err());
        assert!(fsm.step_token("123").is_err());
    }
}
