use axum::response::sse::{Event, KeepAlive};
use serde::Serialize;
use tokio_stream::Stream;

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<ChunkUsage>,
}

#[derive(Debug, Serialize)]
pub struct ChunkUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: ChunkDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    /// Reasoning-block text (Qwen reasoning_content convention): emitted
    /// before content when the template opens a think block.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChunkToolCall>>,
}

#[derive(Debug, Serialize)]
pub struct ChunkToolCall {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(rename = "type")]
    pub call_type: Option<String>,
    pub function: ChunkFunction,
}

#[derive(Debug, Serialize)]
pub struct ChunkFunction {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

pub fn keep_alive() -> KeepAlive {
    KeepAlive::default()
}

/// Prefix-delta stream assembler: the PD decode-role SSE contract,
/// extracted verbatim from the decode-role stream loop
/// (pd.rs `stream_decode_sse`) so it is testable without NIXL.
///
/// Contract: each chunk carries the bytes the new token ADDED to the
/// full-sequence decode, so the concatenated stream equals the
/// non-streaming completion text exactly (what
/// scripts/pd-server-equivalence.sh checks end-to-end). A step whose
/// decoded text is not a prefix-extension of the accumulated text is
/// SKIPPED (state untouched) -- the stream drops it rather than
/// corrupting the assembly.
#[derive(Debug, Default)]
pub struct PrefixDeltaAssembler {
    prev: String,
}

impl PrefixDeltaAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed the accumulated decode after a new token. Returns the delta,
    /// or `None` when the new text is not a prefix-extension (skip).
    pub fn push(&mut self, decoded: &str) -> Option<String> {
        if !decoded.starts_with(&self.prev) {
            return None;
        }
        let delta = decoded[self.prev.len()..].to_string();
        self.prev = decoded.to_string();
        Some(delta)
    }

    /// The assembled full text so far (the concat of accepted deltas).
    pub fn text(&self) -> &str {
        &self.prev
    }
}

pub fn chunk_to_event(chunk: &ChatCompletionChunk) -> Result<Event, serde_json::Error> {
    let data = serde_json::to_string(chunk)?;
    Ok(Event::default().data(data))
}

pub fn done_event() -> Event {
    Event::default().data("[DONE]")
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn sample_chunk(content: Option<&str>, finish_reason: Option<&str>) -> ChatCompletionChunk {
        ChatCompletionChunk {
            id: "chatcmpl-test".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1700000000,
            model: "test-model".to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: None,
                    content: content.map(|s| s.to_string()),
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: finish_reason.map(|s| s.to_string()),
            }],
            usage: None,
        }
    }

    #[test]
    fn test_chunk_serialization_with_content() {
        let chunk = sample_chunk(Some("Hello"), None);
        let json = serde_json::to_string(&chunk).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["id"], "chatcmpl-test");
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["model"], "test-model");
        assert_eq!(v["choices"][0]["delta"]["content"], "Hello");
        assert!(v["choices"][0]["delta"]["role"].is_null());
        assert!(v["choices"][0]["finish_reason"].is_null());
    }

    #[test]
    fn test_chunk_serialization_with_role() {
        let chunk = ChatCompletionChunk {
            id: "chatcmpl-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1700000000,
            model: "m".to_string(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: ChunkDelta {
                    role: Some("assistant".to_string()),
                    content: None,
                    reasoning_content: None,
                    tool_calls: None,
                },
                finish_reason: None,
            }],
            usage: None,
        };
        let json = serde_json::to_string(&chunk).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["choices"][0]["delta"]["role"], "assistant");
        assert!(v["choices"][0]["delta"].get("content").is_none());
    }

    #[test]
    fn test_chunk_serialization_with_finish_reason() {
        let chunk = sample_chunk(None, Some("stop"));
        let json = serde_json::to_string(&chunk).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }

    #[test]
    fn test_chunk_to_event_succeeds() {
        let chunk = sample_chunk(Some("token"), None);
        let event = chunk_to_event(&chunk);
        assert!(event.is_ok());
    }

    #[test]
    fn test_done_event_does_not_panic() {
        let _event = done_event();
    }

    // -- PrefixDeltaAssembler (E2d: the PD prefix-delta contract) --------

    fn byte_token(i: u8) -> String {
        format!("<0x{i:02X}>")
    }

    #[test]
    fn prefix_delta_monotone_stream_reassembles() {
        let mut asm = PrefixDeltaAssembler::new();
        // three tokens' accumulated decodes, per-token growth
        assert_eq!(asm.push("a").as_deref(), Some("a"));
        assert_eq!(asm.push("ab").as_deref(), Some("b"));
        assert_eq!(asm.push("abc").as_deref(), Some("c"));
        assert_eq!(asm.text(), "abc");
    }

    #[test]
    fn prefix_delta_non_extension_step_is_skipped_state_intact() {
        let mut asm = PrefixDeltaAssembler::new();
        assert_eq!(asm.push("hello").as_deref(), Some("hello"));
        // a decoder that fuses across a token boundary can produce text
        // that is not an extension: skipped, state untouched
        assert_eq!(asm.push("he").is_none(), true);
        assert_eq!(asm.text(), "hello");
        // the next extension resumes from the preserved state
        assert_eq!(asm.push("hello world").as_deref(), Some(" world"));
        assert_eq!(asm.text(), "hello world");
    }

    #[test]
    fn prefix_delta_empty_delta_is_reported_not_dropped() {
        // the TextCompletion shape skips empty deltas at the call site
        // (Chat does not) -- the assembler itself reports them
        let mut asm = PrefixDeltaAssembler::new();
        assert_eq!(asm.push("x").as_deref(), Some("x"));
        assert_eq!(asm.push("x").as_deref(), Some(""));
    }

    /// The prefix-delta contract as a property: for ANY sequence of
    /// prefix-monotone decodes (what the plain-BPE decoder produces --
    /// each token appends its literal string), the concatenated deltas
    /// equal the final accumulated text, and every step reports its own
    /// tail extension.
    proptest! {
        #[test]
        fn prop_prefix_delta_reassembly(toks in prop::collection::vec(0u8..=255, 0..24)) {
            let mut asm = PrefixDeltaAssembler::new();
            let mut full = String::new();
            for t in &toks {
                full.push_str(&byte_token(*t));
                let delta = asm.push(&full).expect("monotone step must extend");
                prop_assert!(full.ends_with(&delta));
                prop_assert_eq!(asm.text(), full.as_str());
            }
            prop_assert_eq!(asm.text(), full);
        }
    }
}
