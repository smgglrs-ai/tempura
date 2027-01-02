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
                // The pre-tag segment is reasoning (held back by the
                // boundary-prefix holdback, or a same-chunk prefix): the
                // module contract routes everything before the tag to
                // reasoning_content -- surface it. The pre-fix code bound
                // and DISCARDED it, silently losing up to THINK_END_LEN-1
                // bytes of reasoning at every think-end (a tag-prefix
                // suffix of the reasoning, e.g. "...x<"), unbounded for
                // multi-token chunks -- inconsistent with finish(), which
                // surfaces held-back text.
                let reasoning = self.buffer[..pos].to_string();
                self.buffer.drain(..pos + THINK_END_LEN);
                self.in_thinking = false;
                // The post-tag content stays buffered and flushes on the
                // next feed()/finish(). Both serving callers feed exactly
                // one token per chunk (pd.rs / tp.rs
                // decode_keep_special(&[t])), so the boundary tag arrives
                // alone and per-token timing is unchanged: the tag's feed
                // returns Reasoning("") (client-filtered, same as today's
                // Content("")) and the first content token flushes on its
                // own feed, as today.
                Delta::Reasoning(reasoning)
            } else {
                // Hold back only a tail that could still grow into the
                // boundary tag (its proper prefix), clamped to a char
                // boundary.
                let holdback = boundary_prefix_len(&self.buffer);
                let emit_to = self.buffer.len() - holdback;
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

/// Length of the longest suffix of `tail` that is a proper prefix of the
/// think-end tag (the bytes that must be held back because a later chunk
/// could complete them into the boundary).
fn boundary_prefix_len(tail: &str) -> usize {
    let n = tail.len();
    let max = THINK_END_LEN - 1;
    for l in (1..=max.min(n)).rev() {
        if tail.is_char_boundary(n - l) && THINK_END.starts_with(&tail[n - l..]) {
            return l;
        }
    }
    0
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
        assert_eq!(
            f.feed(concat!("</", "thi")),
            Delta::Reasoning(String::new())
        );
        let d = f.feed(concat!("nk", ">", "Answer!"));
        // The held-back "</thi" was the tag's own prefix, so the surfaced
        // reasoning tail is empty; the post-tag content flushes next feed.
        assert_eq!(d, Delta::Reasoning(String::new()));
        assert_eq!(f.feed(" More."), Delta::Content("Answer! More.".into()));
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
        assert_eq!(d, Delta::Reasoning(String::new()));
        assert_eq!(f.feed(" more"), Delta::Content("answer more".into()));
    }

    #[test]
    fn think_end_surfaces_held_back_reasoning_suffix() {
        // The #69 item-7 pin: reasoning ending in a boundary-tag prefix
        // ("<") was silently DROPPED when the real tag arrived (the
        // THINK_END branch discarded buffer[..pos]). The held-back suffix
        // is reasoning and must surface.
        let mut f = ThinkingStreamFilter::new(true);
        assert_eq!(f.feed("so x<"), Delta::Reasoning("so x".into()));
        // buffer holds "<" (a proper tag prefix); the tag token then arrives
        assert_eq!(f.feed(THINK_END), Delta::Reasoning("<".into()));
        assert_eq!(f.feed("Hi"), Delta::Content("Hi".into()));
        assert_eq!(f.finish(), Delta::Content(String::new()));
    }

    #[test]
    fn think_end_chunk_with_reasoning_and_content() {
        // A chunk carrying reasoning + tag + content together: the
        // reasoning prefix ("wer") must surface as Reasoning -- the
        // pre-fix code silently discarded it -- and the post-tag content
        // flushes on the next feed.
        let mut f = ThinkingStreamFilter::new(true);
        assert_eq!(f.feed("ans"), Delta::Reasoning("ans".into()));
        assert_eq!(
            f.feed(&format!("wer{THINK_END}Hello")),
            Delta::Reasoning("wer".into())
        );
        assert_eq!(f.feed(" world"), Delta::Content("Hello world".into()));
        assert_eq!(f.finish(), Delta::Content(String::new()));
    }

    #[test]
    fn filter_never_closes() {
        let mut f = ThinkingStreamFilter::new(true);
        assert_eq!(
            f.feed("only reasoning"),
            Delta::Reasoning("only reasoning".into())
        );
        assert_eq!(f.finish(), Delta::Reasoning(String::new()));
    }

    #[test]
    fn filter_holdback_never_splits_char() {
        let mut f = ThinkingStreamFilter::new(true);
        // 'é' is 2 bytes and no prefix of the boundary tag: emitted whole
        assert_eq!(f.feed("café"), Delta::Reasoning("café".into()));
        // a lone '<' could grow into the tag: held back, not emitted
        assert_eq!(f.feed("abc<"), Delta::Reasoning("abc".into()));
        assert_eq!(f.finish(), Delta::Reasoning("<".into()));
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
