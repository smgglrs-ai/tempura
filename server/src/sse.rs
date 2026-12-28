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

/// Streaming stop-sequence matcher (issue #43): applies the non-streaming
/// `check_stop_sequences` truncation semantics to a content-delta stream.
/// Neither the monolithic SSE relay nor the PD stream loop consulted
/// `req.stop` -- only non-streaming paths truncated.
///
/// Feed it every CONTENT delta (post thinking-split, matching where the
/// non-streaming paths run `check_stop_sequences`). It returns the text
/// that may be emitted to the client and holds back the tail that could
/// still complete a stop sequence -- a stop spanning a chunk boundary
/// must never leak past the truncation point. The second field of the
/// tuple is `true` once a stop sequence has completed: the caller ends
/// the stream (finish chunk + tail) and stops feeding. `finish()` flushes
/// the held tail when the stream ends without a match.
///
/// Equivalence: for a SINGLE stop sequence the concatenated emissions
/// (including `finish()`) are exactly `check_stop_sequences`'s truncated
/// text, at every chunk-boundary split of the same text (pinned by the
/// property test). With multiple stops the earliest-COMPLETING match wins
/// -- the non-streaming path resolves two matches by list order on the
/// full text, which a relay cannot see; pinned by the multi-stop unit
/// test.
#[derive(Debug, Default)]
pub struct StopSequenceFilter {
    stops: Vec<String>,
    acc: String,
    emitted: usize,
    matched: bool,
}

impl StopSequenceFilter {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            acc: String::new(),
            emitted: 0,
            matched: false,
        }
    }

    /// Feed one content delta. Returns `(emittable, stopped)`.
    pub fn feed(&mut self, delta: &str) -> (String, bool) {
        if self.matched {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (delta.to_string(), false);
        }
        self.acc.push_str(delta);

        // Earliest-completing match wins. Before this feed no stop had a
        // full occurrence (we would have fired), so any occurrence found
        // now completes inside the new delta.
        let mut fire: Option<(usize, usize)> = None;
        for seq in &self.stops {
            if let Some(pos) = self.acc.find(seq.as_str()) {
                let end = pos + seq.len();
                if fire.is_none_or(|(_, e)| end < e) {
                    fire = Some((pos, end));
                }
            }
        }

        if let Some((pos, _)) = fire {
            self.matched = true;
            let out = self.acc[self.emitted..pos].to_string();
            self.emitted = pos;
            return (out, true);
        }

        let hold = self.holdback_len();
        let cut = self.acc.len() - hold;
        let out = self.acc[self.emitted..cut].to_string();
        self.emitted = cut;
        (out, false)
    }

    /// End of stream without a match: the held-back tail is real content.
    /// After a match the stream was truncated at the stop position, so
    /// there is nothing left to flush.
    pub fn finish(&mut self) -> String {
        if self.matched {
            return String::new();
        }
        let out = self.acc[self.emitted..].to_string();
        self.emitted = self.acc.len();
        out
    }

    pub fn matched(&self) -> bool {
        self.matched
    }

    /// Longest suffix of `acc` that is a proper prefix of any stop
    /// sequence: those bytes may yet complete a stop, so they are held
    /// back instead of emitted.
    fn holdback_len(&self) -> usize {
        let mut hold = 0;
        for seq in &self.stops {
            if seq.is_empty() {
                continue;
            }
            let max_k = (seq.len() - 1).min(self.acc.len());
            for k in (1..=max_k).rev() {
                if self.acc.ends_with(&seq[..k]) {
                    hold = hold.max(k);
                    break;
                }
            }
        }
        hold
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

    // -- StopSequenceFilter (issue #43: streaming stop truncation) ------

    fn one_stop(s: &str) -> StopSequenceFilter {
        StopSequenceFilter::new(vec![s.to_string()])
    }

    #[test]
    fn stop_filter_without_stops_is_passthrough() {
        let mut f = StopSequenceFilter::new(vec![]);
        assert_eq!(f.feed("hello").0, "hello");
        assert!(!f.matched());
        assert_eq!(f.finish(), "");
    }

    #[test]
    fn stop_filter_match_inside_a_single_chunk_truncates_that_chunk() {
        // mid-chunk: the stop completes strictly inside one delta -- the
        // delta's tail past the match is never emitted
        let mut f = one_stop("END");
        let (out, stopped) = f.feed("abcENDxyz");
        assert_eq!(out, "abc");
        assert!(stopped);
        assert!(f.matched());
        assert_eq!(f.finish(), "");
    }

    #[test]
    fn stop_filter_match_at_chunk_edge_emits_nothing_for_the_completing_chunk() {
        // the stop completes exactly at the chunk edge -- the chunk that
        // completed it is swallowed whole
        let mut f = one_stop("c");
        assert_eq!(f.feed("ab").0, "ab");
        let (out, stopped) = f.feed("c");
        assert_eq!(out, "");
        assert!(stopped);
    }

    #[test]
    fn stop_filter_holds_partial_prefix_across_chunk_boundaries() {
        // a stop spanning a chunk boundary: the partial prefix is held
        // back (never client-visible) and dropped when the match fires
        let mut f = one_stop("END");
        assert_eq!(f.feed("hello EN").0, "hello ");
        assert!(!f.matched());
        let (out, stopped) = f.feed("D and more");
        assert_eq!(out, "");
        assert!(stopped);
    }

    #[test]
    fn stop_filter_partial_prefix_that_diverges_is_released() {
        // the held prefix turns out NOT to complete the stop: it is real
        // content and flows through on the next feed
        let mut f = one_stop("END");
        assert_eq!(f.feed("hello EN").0, "hello ");
        assert_eq!(f.feed("ergy").0, "ENergy");
        assert!(!f.matched());
        assert_eq!(f.finish(), "");
    }

    #[test]
    fn stop_filter_finish_flushes_held_tail_when_stream_ends_unmatched() {
        let mut f = one_stop("END");
        assert_eq!(f.feed("aEN").0, "a");
        assert!(!f.matched());
        assert_eq!(f.finish(), "EN");
    }

    #[test]
    fn stop_filter_multi_stop_two_matches_is_earliest_completion() {
        // documented corner: both stops match in the final text -- the
        // stream truncates at the earliest COMPLETING match ("A",
        // completing in chunk 1); the non-streaming full-text check
        // would pick the first LISTED match. Single-stop streams are
        // exact at every split (see the property test below).
        let mut f = StopSequenceFilter::new(vec!["B".to_string(), "A".to_string()]);
        let (out, stopped) = f.feed("A");
        assert_eq!(out, "");
        assert!(stopped);
    }

    /// The streaming stop contract as a property (issue #43): for ANY
    /// sequence of per-token deltas and ANY single stop sequence, the
    /// filter's emissions (finish() included) are EXACTLY the
    /// non-streaming check_stop_sequences truncation of the full text,
    /// at every chunk-boundary split of that text -- and the fire
    /// decision equals the non-streaming finish_reason.
    proptest! {
        #[test]
        fn prop_stop_filter_matches_non_streaming_check(
            toks in prop::collection::vec(0u8..=255, 0..24),
            stop_len in 1usize..6,
            stop_start in 0usize..24,
        ) {
            let mut full = String::new();
            for t in &toks {
                full.push_str(&byte_token(*t));
            }
            // a stop drawn from the text itself (occurs, at an arbitrary
            // offset that may split chunks) -- or an arbitrary window
            // (may not occur)
            let stop = if full.is_empty() {
                "<0x00>".to_string()
            } else {
                let b = stop_start.min(full.len() - 1);
                let e = (b + stop_len).min(full.len());
                full[b..e].to_string()
            };
            let mut f = StopSequenceFilter::new(vec![stop.clone()]);
            let mut emitted = String::new();
            let mut fired = false;
            for t in &toks {
                let (out, stopped) = f.feed(&byte_token(*t));
                emitted.push_str(&out);
                if stopped {
                    fired = true;
                    break;
                }
            }
            if !fired {
                emitted.push_str(&f.finish());
            }
            let (expected_text, expected_reason) =
                crate::api::check_stop_sequences(&full, &[stop]);
            prop_assert_eq!(emitted.as_str(), expected_text);
            prop_assert_eq!(fired, expected_reason == "stop");
        }
    }
}
