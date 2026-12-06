//! Think-block stream handling for chat templates that open a reasoning
//! block in the generation prompt (Qwen4/Qwen3-style think tags).
//!
//! The boundary tags are special tokens, so the chat path must decode with
//! specials KEPT to see them; the filter then routes text before the
//! think-end tag to `reasoning_content` and text after to `content`,
//! holding back a tail while the boundary could still be split across
//! decode chunks.

// Built via concat!: the literal tag text is load-bearing (must match the
// tokenizer's special token bytes exactly).
const THINK_END: &str = concat!("</", "think", ">");
const THINK_END_LEN: usize = THINK_END.len();
const IM_END: &str = "<|im_end|>";

#[derive(Debug, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
}

#[derive(Debug)]
pub struct ThinkingStreamFilter {
    in_thinking: bool,
    buffer: String,
}

impl ThinkingStreamFilter {
    /// `expect_thinking`: the rendered prompt ended inside an open think
    /// block, so generation starts in reasoning mode.
    pub fn new(expect_thinking: bool) -> Self {
        Self {
            in_thinking: expect_thinking,
            buffer: String::new(),
        }
    }

    pub fn feed(&mut self, chunk: &str) -> Delta {
        self.buffer.push_str(chunk);
        if self.in_thinking {
            if let Some(pos) = self.buffer.find(THINK_END) {
                let reasoning = self.buffer[..pos].to_string();
                self.buffer.drain(..pos + THINK_END_LEN);
                self.in_thinking = false;
                let content = std::mem::take(&mut self.buffer);
                Delta::Content(strip_specials(&content))
            } else {
                // Hold back a tail that could be the start of the boundary
                // tag split across chunks, clamped to a char boundary.
                let holdback = THINK_END_LEN.saturating_sub(1).min(self.buffer.len());
                let mut emit_to = self.buffer.len() - holdback;
                while emit_to > 0 && !self.buffer.is_char_boundary(emit_to) {
                    emit_to -= 1;
                }
                let reasoning = self.buffer[..emit_to].to_string();
                self.buffer.drain(..emit_to);
                Delta::Reasoning(reasoning)
            }
        } else {
            let content = strip_specials(&self.buffer);
            self.buffer.clear();
            Delta::Content(content)
        }
    }

    /// Flush at end of generation: whatever is still buffered is the tail
    /// of the current mode.
    pub fn finish(&mut self) -> Delta {
        let rest = std::mem::take(&mut self.buffer);
        if self.in_thinking {
            Delta::Reasoning(rest)
        } else {
            Delta::Content(strip_specials(&rest))
        }
    }
}

/// Remove terminal special-token text the skipping decoder would have
/// dropped (the EOS token reaches the chat layer when specials are kept).
fn strip_specials(text: &str) -> String {
    text.replace(IM_END, "")
}

/// Non-streaming split of a full completion (decoded with specials kept)
/// into (reasoning, content). `expect_thinking` comes from the rendered
/// prompt shape.
pub fn split_thinking(full: &str, expect_thinking: bool) -> (Option<String>, String) {
    let trimmed = full.trim_end().trim_end_matches(IM_END).trim_end();
    if !expect_thinking {
        return (None, trimmed.to_string());
    }
    match trimmed.find(THINK_END) {
        Some(pos) => {
            let reasoning = trimmed[..pos].to_string();
            let content = trimmed[pos + THINK_END_LEN..].to_string();
            (Some(reasoning), content)
        }
        None => (Some(trimmed.to_string()), String::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_routes_reasoning_then_content() {
        let mut f = ThinkingStreamFilter::new(true);
        assert_eq!(f.feed("let me "), Delta::Reasoning("let me ".into()));
        assert_eq!(f.feed("think"), Delta::Reasoning("think".into()));
        // boundary tag split across two chunks
        assert_eq!(f.feed(concat!("</", "thi")), Delta::Reasoning(String::new()));
        let d = f.feed(concat!("nk", ">", "Answer!"));
        assert_eq!(d, Delta::Content("Answer!".into()));
        assert_eq!(f.feed(" More."), Delta::Content(" More.".into()));
        assert_eq!(f.finish(), Delta::Content(String::new()));
    }

    #[test]
    fn filter_strips_im_end_in_content() {
        let mut f = ThinkingStreamFilter::new(false);
        assert_eq!(f.feed("hi<|im_end|>"), Delta::Content("hi".into()));
    }

    #[test]
    fn filter_whole_tag_one_chunk() {
        let mut f = ThinkingStreamFilter::new(true);
        assert_eq!(f.feed("reasoning"), Delta::Reasoning("reasoning".into()));
        let d = f.feed(&format!("{THINK_END}answer"));
        assert_eq!(d, Delta::Content("answer".into()));
    }

    #[test]
    fn filter_never_closes() {
        let mut f = ThinkingStreamFilter::new(true);
        f.feed("only reasoning");
        assert_eq!(f.finish(), Delta::Reasoning("only reasoning".into()));
    }

    #[test]
    fn filter_holdback_never_splits_char() {
        let mut f = ThinkingStreamFilter::new(true);
        // 'é' is 2 bytes; the holdback must not cut it mid-char
        assert_eq!(f.feed("café"), Delta::Reasoning("caf".into()));
        assert_eq!(f.feed("é"), Delta::Reasoning("é".into()));
    }

    #[test]
    fn split_full_completion() {
        let (r, c) = split_thinking(&format!("step by step{}42", THINK_END), true);
        assert_eq!(r.as_deref(), Some("step by step"));
        assert_eq!(c, "42");
    }

    #[test]
    fn split_strips_im_end() {
        let (r, c) = split_thinking(&format!("r{}done<|im_end|>\n", THINK_END), true);
        assert_eq!(r.as_deref(), Some("r"));
        assert_eq!(c, "done");
    }

    #[test]
    fn split_no_thinking_expected() {
        let (r, c) = split_thinking("plain answer<|im_end|>", false);
        assert!(r.is_none());
        assert_eq!(c, "plain answer");
    }
}
