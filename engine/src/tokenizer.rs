use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::gguf_loader::GgufValue;

#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("failed to load tokenizer: {0}")]
    Load(String),
    #[error("encoding error: {0}")]
    Encode(String),
    #[error("decoding error: {0}")]
    Decode(String),
    #[error("chat template error: {0}")]
    Template(String),
}

#[derive(Debug, Clone, Deserialize)]
struct TokenizerConfig {
    chat_template: Option<String>,
    bos_token: Option<StringOrToken>,
    eos_token: Option<StringOrToken>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum StringOrToken {
    Simple(String),
    Object { content: String },
}

impl StringOrToken {
    fn as_str(&self) -> &str {
        match self {
            StringOrToken::Simple(s) => s,
            StringOrToken::Object { content } => content,
        }
    }
}

/// Qwen4 (GGUF arch `qwen4exp`/`qwen4`) chat template, verbatim from
/// Qwen/Qwen4-35B-A3B `tokenizer-compat/chat_template.jinja` (commit
/// 849378c, 2026-12-04). The GGUF conversions ship no
/// `tokenizer.chat_template` key, so this is the arch-keyed fallback.
/// Semantics: always emits a `Reasoning effort is set to {effort}.`
/// system preamble, renders assistant turns as an im_start/assistant block
/// wrapping a think block (reasoning) followed by content, and the
/// generation prompt opens the think block (closing it immediately when
/// effort=off). Rendering is oracle-pinned to transformers'
/// apply_chat_template by `test_qwen4_template_golden`.
const QWEN4_TEMPLATE: &str = include_str!("templates/qwen4.jinja");

const CHATML_TEMPLATE: &str = "\
{%- for message in messages %}\
<|im_start|>{{ message.role }}\n\
{{ message.content }}<|im_end|>\n\
{%- endfor %}\
{%- if add_generation_prompt %}\
<|im_start|>assistant\n\
{% if enable_thinking %}<think>\n{% endif %}\
{% endif %}";

const CHATML_TEMPLATE_PLAIN: &str = "\
{%- for message in messages %}\
<|im_start|>{{ message.role }}\n\
{{ message.content }}<|im_end|>\n\
{%- endfor %}\
{%- if add_generation_prompt %}\
<|im_start|>assistant\n\
{% endif %}";

pub struct ChatTemplate {
    inner: hf_chat_template::ChatTemplate,
    source: String,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate").finish()
    }
}

impl ChatTemplate {
    pub fn new(template: String, bos_token: String, eos_token: String) -> Self {
        let cfg = hf_chat_template::TokenizerConfig {
            bos_token: Some(hf_chat_template::TokenField::Str(bos_token)),
            eos_token: Some(hf_chat_template::TokenField::Str(eos_token)),
            ..Default::default()
        };
        let built = hf_chat_template::ChatTemplate::builder(&template)
            .special_tokens_from(&cfg)
            .build();
        let (inner, source) = match built {
            Ok(inner) => (inner, template),
            Err(e) => {
                eprintln!("[chat-template] GGUF template failed: {e}, falling back to ChatML");
                (
                    hf_chat_template::ChatTemplate::from_str(CHATML_TEMPLATE).unwrap(),
                    CHATML_TEMPLATE.to_string(),
                )
            }
        };
        Self { inner, source }
    }

    pub fn chatml() -> Self {
        Self {
            inner: hf_chat_template::ChatTemplate::from_str(CHATML_TEMPLATE).unwrap(),
            source: CHATML_TEMPLATE.to_string(),
        }
    }

    /// The raw Jinja source this template was built from (for downstream
    /// format detection, e.g. the tool-call parser family).
    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn apply(
        &self,
        messages: &[ChatMessageInput],
        add_generation_prompt: bool,
    ) -> Result<String, TokenizerError> {
        self.apply_with_opts(messages, add_generation_prompt, &[], Some(true), None)
    }

    /// Full-control render: tool definitions, thinking toggles and extra
    /// kwargs flow into the template context. `enable_thinking` /
    /// `reasoning_effort` are only inserted into the context when `Some`
    /// (templates like Qwen4's treat an absent `enable_thinking` as
    /// "default effort", and reject conflicting combinations).
    pub fn apply_with_opts(
        &self,
        messages: &[ChatMessageInput],
        add_generation_prompt: bool,
        tools: &[serde_json::Value],
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<String, TokenizerError> {
        let msgs: Vec<hf_chat_template::Message> = messages.iter().map(map_message).collect();
        let mut input = hf_chat_template::RenderInput {
            messages: msgs,
            add_generation_prompt,
            tools: tools.to_vec(),
            ..Default::default()
        };
        if let Some(et) = enable_thinking {
            input
                .extra
                .insert("enable_thinking".into(), serde_json::Value::Bool(et));
        }
        if let Some(effort) = reasoning_effort {
            input.extra.insert(
                "reasoning_effort".into(),
                serde_json::Value::String(effort.to_string()),
            );
        }
        self.inner
            .render(&input)
            .map_err(|e| TokenizerError::Template(e.to_string()))
    }
}

/// Map our message struct onto the crate's open message shape. OpenAI-style
/// tool_calls carry `function.arguments` as a JSON *string*; Qwen4's template
/// iterates `arguments | items` and raises on non-dict values, so parse the
/// string into an object before rendering (round-trips through the parser on
/// the way out).
fn map_message(m: &ChatMessageInput) -> hf_chat_template::Message {
    let mut msg = hf_chat_template::Message::new(&m.role, &m.content);
    if let Some(tc) = &m.tool_calls {
        let mapped: Vec<serde_json::Value> = tc
            .as_array()
            .map(|calls| {
                calls
                    .iter()
                    .map(|call| {
                        let mut call = call.clone();
                        if let Some(arguments) = call
                            .get("function")
                            .and_then(|f| f.get("arguments"))
                            .and_then(|a| a.as_str())
                        {
                            let parsed: serde_json::Value =
                                serde_json::from_str(arguments).unwrap_or_default();
                            if parsed.is_object() {
                                call["function"]["arguments"] = parsed;
                            }
                        }
                        call
                    })
                    .collect()
            })
            .unwrap_or_default();
        msg.tool_calls = mapped;
    }
    if let Some(id) = &m.tool_call_id {
        msg.extra
            .insert("tool_call_id".into(), serde_json::Value::String(id.clone()));
    }
    if let Some(reasoning) = &m.reasoning_content {
        msg.extra.insert(
            "reasoning_content".into(),
            serde_json::Value::String(reasoning.clone()),
        );
    }
    msg
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct ChatMessageInput {
    pub role: String,
    pub content: String,
    /// OpenAI-style tool_calls payload (JSON array of
    /// `{id, type, function: {name, arguments}}`), rendered by templates
    /// that support them (Qwen4, Hermes).
    #[serde(default)]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    /// Prior-turn assistant reasoning (Qwen reasoning_content), re-rendered
    /// inside the template's think block for multi-turn fidelity.
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

pub struct Tokenizer {
    /// HF tokenizers pipeline (BPE-family vocabs). `None` for SPM vocabs,
    /// which use the self-contained llama.cpp port in `spm` instead (the
    /// HF Tokenizer cannot host a custom Model: closed ModelWrapper enum).
    inner: Option<tokenizers::Tokenizer>,
    spm: Option<crate::spm_tokenizer::SpmModel>,
    chat_template: ChatTemplate,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    add_bos: bool,
}

impl Tokenizer {
    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| TokenizerError::Load(e.to_string()))?;

        let chat_template = if let Some(parent) = path.parent() {
            let config_path = parent.join("tokenizer_config.json");
            if config_path.exists() {
                Self::load_chat_template(&config_path)?
            } else {
                ChatTemplate::chatml()
            }
        } else {
            ChatTemplate::chatml()
        };

        Ok(Self {
            inner: Some(inner),
            spm: None,
            chat_template,
            bos_token_id: None,
            eos_token_id: None,
            add_bos: false,
        })
    }

    pub fn from_gguf_metadata(
        metadata: &HashMap<String, GgufValue>,
    ) -> Result<Self, TokenizerError> {
        let tokens = metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
            .ok_or_else(|| {
                TokenizerError::Load("missing tokenizer.ggml.tokens in GGUF metadata".into())
            })?;

        if tokens.is_empty() {
            return Err(TokenizerError::Load(
                "empty token list in GGUF metadata".into(),
            ));
        }

        let merges = metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_string_array());

        let scores = metadata
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_f32_array());

        let model_type = metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| match v {
                GgufValue::String(s) => Some(s.as_str()),
                _ => None,
            })
            .unwrap_or("");

        // SentencePiece path (tokenizer.ggml.model == "llama" with scores,
        // no merges): llama.cpp tokenizes SPM vocabs with score-greedy
        // bigram merges over escaped-space text (llama-vocab.cpp
        // llm_tokenizer_spm_session) -- i.e. unigram segmentation. The HF
        // tokenizers equivalent is Unigram + Metaspace + byte_fallback. The
        // previous always-BPE construction could NEVER form multi-char
        // pieces for these vocabs (no merges), so every character fell to
        // byte fallback: Mistral-7B v0.3 corpus tokenized to 1.29M tokens
        // vs llama.cpp's 329k and perplexity came out 8641 vs 5.96
        // (found 2026-11-06; Llama-3.1 masked it -- real BPE with merges).
        let is_spm = model_type == "llama" && scores.is_some();

        // SPM: self-contained llama.cpp port (see spm_tokenizer.rs for why
        // neither BPE-without-merges nor HF Unigram is correct here).
        let spm = if is_spm {
            let token_types_slice = metadata
                .get("tokenizer.ggml.token_type")
                .and_then(|v| v.as_u32_array());
            // llama.cpp's key is add_space_prefix (LLM_KV_TOKENIZER_ADD_PREFIX,
            // SPM default true). Gemma GGUFs carry add_space_prefix=0 -- without
            // this the dummy "▁" is prepended mid-stream and every tokenization
            // drifts (Gemma-2-9B: 292552 vs llama.cpp's 291828 corpus tokens,
            // ppl 10.75 vs 7.73 despite 0.9994 probe corr, 2026-11-09).
            let add_dummy_prefix = match metadata.get("tokenizer.ggml.add_space_prefix") {
                Some(GgufValue::Bool(b)) => *b,
                _ => match metadata.get("tokenizer.ggml.add_dummy_prefix") {
                    Some(GgufValue::Bool(b)) => *b,
                    _ => true,
                },
            };
            Some(
                crate::spm_tokenizer::SpmModel::new(
                    &tokens,
                    scores.as_deref(),
                    token_types_slice.as_deref(),
                )
                .with_add_dummy_prefix(add_dummy_prefix),
            )
        } else {
            None
        };

        let mut inner = if is_spm {
            None
        } else {
            let mut vocab = tokenizers::models::bpe::Vocab::new();
            for (id, token) in tokens.iter().enumerate() {
                vocab.insert((*token).to_string(), id as u32);
            }

            let merge_pairs: tokenizers::models::bpe::Merges = merges
                .unwrap_or_default()
                .iter()
                .filter_map(|m| {
                    let (a, b) = m.split_once(' ')?;
                    Some((a.to_string(), b.to_string()))
                })
                .collect();

            let bpe = tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, merge_pairs)
                .byte_fallback(true)
                .build()
                .map_err(|e| TokenizerError::Load(format!("failed to build BPE from GGUF: {e}")))?;

            Some(tokenizers::Tokenizer::new(bpe))
        };

        // Register special tokens (type != 1) so they're matched as whole strings
        // before the pre-tokenizer splits them. BYTE tokens (type 6) are
        // excluded: byte_fallback emits their ids internally, and matching
        // the literal "<0xNN>" text to them is not SPM semantics.
        let token_types = metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_u32_array());
        if let Some(ref types) = token_types {
            if let Some(ref mut inner) = inner {
                let mut special_tokens = Vec::new();
                for (id, &tt) in types.iter().enumerate() {
                    if tt != 1 && tt != 6 && id < tokens.len() {
                        let tok_str = tokens[id].to_string();
                        if !tok_str.is_empty() {
                            let mut at = tokenizers::AddedToken::from(tok_str, true);
                            at = at.normalized(false);
                            special_tokens.push(at);
                        }
                    }
                }
                if !special_tokens.is_empty() {
                    inner.add_special_tokens(&special_tokens);
                }
            }
        }

        let is_gpt2_bpe = model_type == "gpt2";
        let is_gemma4_bpe = model_type == "gemma4";

        if let Some(ref mut inner) = inner {
            if is_gpt2_bpe {
                inner.with_pre_tokenizer(Some(
                    tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
                ));
                inner.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
            }
            if is_gemma4_bpe {
                // Gemma-4 SPM-style BPE (llama.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4
                // / HF tokenizer.json): the normalizer replaces ' ' with ▁
                // (NO dummy prefix, NO GPT-2 byte encoding); BPE merges run
                // over whole newline-split segments. Decoder: ▁ -> ' ' +
                // byte fallback + fuse.
                let normalizer =
                    tokenizers::normalizers::Replace::new(" ", "▁").expect("gemma4 normalizer");
                let pre = tokenizers::pre_tokenizers::split::Split::new(
                    "\n",
                    tokenizers::SplitDelimiterBehavior::MergedWithPrevious,
                    false,
                )
                .expect("gemma4 pre-tokenizer");
                let decoder = tokenizers::decoders::sequence::Sequence::new(vec![
                    tokenizers::normalizers::Replace::new("▁", " ")
                        .expect("gemma4 decoder")
                        .into(),
                    tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
                    tokenizers::decoders::fuse::Fuse::new().into(),
                ]);
                inner.with_normalizer(Some(normalizer));
                inner.with_pre_tokenizer(Some(pre));
                inner.with_decoder(Some(decoder));
            }
        }

        let bos_token = metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .and_then(|id| tokens.get(id as usize))
            .map(|s| s.to_string())
            .unwrap_or_default();

        let eos_token = metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .and_then(|id| tokens.get(id as usize))
            .map(|s| s.to_string())
            .unwrap_or_default();

        let bos_token_id = metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32());
        let eos_token_id = metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32());

        let arch = metadata
            .get("general.architecture")
            .and_then(|v| match v {
                GgufValue::String(s) => Some(s.as_str()),
                _ => None,
            })
            .unwrap_or("");

        // BOS prepending: honour the explicit GGUF flag; when it is absent,
        // default per architecture the way llama.cpp does (llama.cpp's
        // LLM_ARCH defaults). Llama-3.1 HF GGUFs ship bos_token_id without
        // add_bos_token -- without this default the prompt loses its BOS and
        // generation degrades (worst on short prompts; found via the llama.cpp
        // arbiter in the bench-quality small-m prefill hunt, 2026-10-28).
        let add_bos = match metadata.get("tokenizer.ggml.add_bos_token") {
            Some(GgufValue::Bool(b)) => *b,
            _ => {
                matches!(
                    arch,
                    "llama" | "mistral" | "gemma" | "gemma2" | "gemma3" | "gemma4"
                )
            }
        };

        let gguf_template = metadata
            .get("tokenizer.chat_template")
            .and_then(|v| match v {
                GgufValue::String(s) => Some(s.clone()),
                _ => None,
            });
        // Detect thinking model: has <think> as a special token
        let is_thinking = token_types.as_ref().is_some_and(|types| {
            tokens
                .iter()
                .enumerate()
                .any(|(id, tok)| *tok == "<think>" && id < types.len() && types[id] != 1)
        });

        let template_str = gguf_template.unwrap_or_else(|| {
            if matches!(arch, "qwen4exp" | "qwen4") {
                QWEN4_TEMPLATE.to_string()
            } else if is_thinking {
                CHATML_TEMPLATE.to_string()
            } else {
                CHATML_TEMPLATE_PLAIN.to_string()
            }
        });
        let chat_template = ChatTemplate::new(template_str, bos_token, eos_token);

        Ok(Self {
            inner,
            spm,
            chat_template,
            bos_token_id,
            eos_token_id,
            add_bos,
        })
    }

    fn load_chat_template(config_path: &Path) -> Result<ChatTemplate, TokenizerError> {
        let data = std::fs::read_to_string(config_path)
            .map_err(|e| TokenizerError::Load(format!("tokenizer_config.json: {e}")))?;
        let config: TokenizerConfig = serde_json::from_str(&data)
            .map_err(|e| TokenizerError::Load(format!("tokenizer_config.json parse: {e}")))?;

        let template = config
            .chat_template
            .unwrap_or_else(|| CHATML_TEMPLATE.to_string());
        let bos = config
            .bos_token
            .map(|t| t.as_str().to_string())
            .unwrap_or_default();
        let eos = config
            .eos_token
            .map(|t| t.as_str().to_string())
            .unwrap_or_default();

        Ok(ChatTemplate::new(template, bos, eos))
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let ids: Vec<u32> = if let Some(spm) = &self.spm {
            spm.tokenize_text(text)
        } else {
            self.inner
                .as_ref()
                .expect("tokenizer has neither HF inner nor SPM model")
                .encode(text, false)
                .map_err(|e| TokenizerError::Encode(e.to_string()))?
                .get_ids()
                .to_vec()
        };
        if self.add_bos {
            if let Some(bos) = self.bos_token_id {
                let mut result = Vec::with_capacity(ids.len() + 1);
                result.push(bos);
                result.extend_from_slice(&ids);
                return Ok(result);
            }
        }
        Ok(ids)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        if let Some(spm) = &self.spm {
            return Ok(spm.decode(ids));
        }
        self.inner
            .as_ref()
            .expect("tokenizer has neither HF inner nor SPM model")
            .decode(ids, true)
            .map_err(|e| TokenizerError::Decode(e.to_string()))
    }

    /// Decode keeping special tokens as text. The chat path needs this to
    /// see think-block boundary tags, which are special tokens that the
    /// skipping decoder erases.
    pub fn decode_keep_special(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        if let Some(spm) = &self.spm {
            return Ok(spm.decode_keep_special(ids));
        }
        self.inner
            .as_ref()
            .expect("tokenizer has neither HF inner nor SPM model")
            .decode(ids, false)
            .map_err(|e| TokenizerError::Decode(e.to_string()))
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn vocab_size(&self) -> usize {
        if let Some(spm) = &self.spm {
            return spm.vocab_len();
        }
        self.inner
            .as_ref()
            .expect("tokenizer has neither HF inner nor SPM model")
            .get_vocab_size(true)
    }

    pub fn vocab_strings(&self) -> Vec<String> {
        let size = self.vocab_size();
        (0..size as u32)
            .map(|id| self.decode(&[id]).unwrap_or_default())
            .collect()
    }

    pub fn chat_template(&self) -> &ChatTemplate {
        &self.chat_template
    }

    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessageInput],
        add_generation_prompt: bool,
    ) -> Result<String, TokenizerError> {
        self.chat_template.apply(messages, add_generation_prompt)
    }

    /// Full-control render (see [`ChatTemplate::apply_with_opts`]).
    pub fn apply_chat_template_with_opts(
        &self,
        messages: &[ChatMessageInput],
        add_generation_prompt: bool,
        tools: &[serde_json::Value],
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<String, TokenizerError> {
        self.chat_template.apply_with_opts(
            messages,
            add_generation_prompt,
            tools,
            enable_thinking,
            reasoning_effort,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chatml_fallback_single_turn() {
        let tmpl = ChatTemplate::chatml();
        let messages = vec![ChatMessageInput {
            role: "user".to_string(),
            content: "Hello".to_string(),
            ..Default::default()
        }];
        let result = tmpl.apply(&messages, true).unwrap();
        assert!(result.contains("<|im_start|>user"));
        assert!(result.contains("Hello<|im_end|>"));
        assert!(result.contains("<|im_start|>assistant"));
    }

    #[test]
    fn test_chatml_multi_turn() {
        let tmpl = ChatTemplate::chatml();
        let messages = vec![
            ChatMessageInput {
                role: "system".to_string(),
                content: "You are helpful.".to_string(),
                ..Default::default()
            },
            ChatMessageInput {
                role: "user".to_string(),
                content: "Hi".to_string(),
                ..Default::default()
            },
            ChatMessageInput {
                role: "assistant".to_string(),
                content: "Hello!".to_string(),
                ..Default::default()
            },
            ChatMessageInput {
                role: "user".to_string(),
                content: "How are you?".to_string(),
                ..Default::default()
            },
        ];
        let result = tmpl.apply(&messages, true).unwrap();
        assert!(result.contains("<|im_start|>system"));
        assert!(result.contains("You are helpful.<|im_end|>"));
        assert!(result.contains("<|im_start|>assistant\nHello!<|im_end|>"));
        assert!(result.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn test_chatml_no_generation_prompt() {
        let tmpl = ChatTemplate::chatml();
        let messages = vec![ChatMessageInput {
            role: "user".to_string(),
            content: "Hello".to_string(),
            ..Default::default()
        }];
        let result = tmpl.apply(&messages, false).unwrap();
        assert!(!result.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_llama3_style_template() {
        let llama3_template = "\
{%- set ns = namespace(found=false) -%}\
{%- for message in messages -%}\
{%- if message['role'] == 'system' -%}\
{{ bos_token }}system\n{{ message['content'] }}\n\
{%- endif -%}\
{%- endfor -%}\
{%- for message in messages -%}\
{%- if message['role'] == 'user' -%}\
{{ bos_token }}user\n{{ message['content'] }}\n\
{%- elif message['role'] == 'assistant' -%}\
{{ bos_token }}assistant\n{{ message['content'] }}{{ eos_token }}\n\
{%- endif -%}\
{%- endfor -%}\
{%- if add_generation_prompt %}\
{{ bos_token }}assistant\n\
{% endif %}";

        let tmpl = ChatTemplate::new(
            llama3_template.to_string(),
            "<|begin|>".to_string(),
            "<|end|>".to_string(),
        );
        let messages = vec![
            ChatMessageInput {
                role: "system".to_string(),
                content: "Be concise.".to_string(),
                ..Default::default()
            },
            ChatMessageInput {
                role: "user".to_string(),
                content: "Hello".to_string(),
                ..Default::default()
            },
        ];
        let result = tmpl.apply(&messages, true).unwrap();
        assert!(result.contains("<|begin|>system\nBe concise."));
        assert!(result.contains("<|begin|>user\nHello"));
        assert!(result.ends_with("<|begin|>assistant\n"));
    }

    #[test]
    fn test_special_tokens_in_template() {
        let tmpl = ChatTemplate::new(
            "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}{{ eos_token }}"
                .to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
        );
        let messages = vec![ChatMessageInput {
            role: "user".to_string(),
            content: "test".to_string(),
            ..Default::default()
        }];
        let result = tmpl.apply(&messages, false).unwrap();
        assert_eq!(result, "<s>test</s>");
    }

    #[test]
    fn test_from_gguf_metadata_basic() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(vec![
                GgufValue::String("hello".to_string()),
                GgufValue::String("world".to_string()),
                GgufValue::String("<s>".to_string()),
                GgufValue::String("</s>".to_string()),
            ]),
        );
        metadata.insert("tokenizer.ggml.bos_token_id".to_string(), GgufValue::U32(2));
        metadata.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(3));

        let tok = Tokenizer::from_gguf_metadata(&metadata).unwrap();
        assert_eq!(tok.vocab_size(), 4);
    }

    #[test]
    fn test_from_gguf_metadata_with_merges() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(vec![
                GgufValue::String("h".to_string()),
                GgufValue::String("e".to_string()),
                GgufValue::String("l".to_string()),
                GgufValue::String("o".to_string()),
                GgufValue::String("he".to_string()),
            ]),
        );
        metadata.insert(
            "tokenizer.ggml.merges".to_string(),
            GgufValue::Array(vec![GgufValue::String("h e".to_string())]),
        );

        let tok = Tokenizer::from_gguf_metadata(&metadata).unwrap();
        assert_eq!(tok.vocab_size(), 5);

        let ids = tok.encode("he").unwrap();
        assert_eq!(ids, vec![4]);
    }

    #[test]
    fn test_from_gguf_metadata_missing_tokens() {
        let metadata = HashMap::new();
        let result = Tokenizer::from_gguf_metadata(&metadata);
        assert!(result.is_err());
    }

    #[test]
    fn test_from_gguf_metadata_empty_tokens() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(vec![]),
        );
        let result = Tokenizer::from_gguf_metadata(&metadata);
        assert!(result.is_err());
    }

    fn qwen4_template() -> ChatTemplate {
        ChatTemplate::new(
            QWEN4_TEMPLATE.to_string(),
            String::new(),
            "<|im_end|>".to_string(),
        )
    }

    fn msg(role: &str, content: &str) -> ChatMessageInput {
        ChatMessageInput {
            role: role.to_string(),
            content: content.to_string(),
            ..Default::default()
        }
    }

    /// Oracle-pinned rendering: every case in the golden fixture was
    /// produced by transformers' apply_chat_template on fishtank with the
    /// same template bytes (scripts/gen-qwen4-golden.py).
    #[test]
    fn test_qwen4_template_golden() {
        #[derive(serde::Deserialize)]
        struct GoldenCase {
            name: String,
            messages: Vec<ChatMessageInput>,
            kwargs: serde_json::Value,
            expected: String,
        }
        #[derive(serde::Deserialize)]
        struct Golden {
            cases: Vec<GoldenCase>,
        }
        let golden: Golden =
            serde_json::from_str(include_str!("templates/qwen4_golden.json")).unwrap();
        assert!(!golden.cases.is_empty());

        let tmpl = qwen4_template();
        for case in &golden.cases {
            let add_gen = case
                .kwargs
                .get("add_generation_prompt")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let tools: Vec<serde_json::Value> = case
                .kwargs
                .get("tools")
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
            let enable_thinking = case.kwargs.get("enable_thinking").and_then(|v| v.as_bool());
            let reasoning_effort = case.kwargs.get("reasoning_effort").and_then(|v| v.as_str());

            let rendered = tmpl
                .apply_with_opts(
                    &case.messages,
                    add_gen,
                    &tools,
                    enable_thinking,
                    reasoning_effort,
                )
                .unwrap_or_else(|e| panic!("case {}: render failed: {e}", case.name));
            assert_eq!(
                rendered, case.expected,
                "case {} diverged from the transformers oracle",
                case.name
            );
        }
    }

    #[test]
    fn test_qwen4_template_basic_shape() {
        let tmpl = qwen4_template();
        let rendered = tmpl
            .apply_with_opts(&[msg("user", "Hello")], true, &[], None, None)
            .unwrap();
        assert!(rendered.contains("Reasoning effort is set to high."));
        assert!(rendered.contains("<|im_start|>user\nHello<|im_end|>"));
        // thinking on: the generation prompt leaves the think block OPEN
        assert!(rendered.ends_with(concat!("assistant\n<", "think", ">")));
        // no-think: the generation prompt closes the block immediately
        let off = tmpl
            .apply_with_opts(&[msg("user", "Hello")], true, &[], Some(false), None)
            .unwrap();
        assert!(off.contains("Reasoning effort is set to off."));
        assert!(off.ends_with(concat!("<", "think", ">", "</", "think", ">")));
    }

    #[test]
    fn test_qwen4_template_tool_calls_string_arguments() {
        // The server path carries OpenAI-style arguments as a JSON string;
        // map_message must parse it to a dict (the template raises on
        // strings). The rendered result must equal the dict form.
        let dict_form = serde_json::json!([{
            "id": "call_0",
            "type": "function",
            "function": {"name": "get_weather", "arguments": {"location": "Paris"}}
        }]);
        let string_form = serde_json::json!([{
            "id": "call_0",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"location\": \"Paris\"}"}
        }]);
        let tmpl = qwen4_template();
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a location",
                "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}
            }
        })];
        let with_dict = ChatMessageInput {
            tool_calls: Some(dict_form),
            ..msg("assistant", "")
        };
        let with_string = ChatMessageInput {
            tool_calls: Some(string_form),
            ..msg("assistant", "")
        };
        let a = tmpl
            .apply_with_opts(
                &[msg("user", "weather?"), with_dict.clone()],
                true,
                &tools,
                None,
                None,
            )
            .unwrap();
        let b = tmpl
            .apply_with_opts(
                &[msg("user", "weather?"), with_string],
                true,
                &tools,
                None,
                None,
            )
            .unwrap();
        assert_eq!(a, b);
        assert!(a.contains("<function=get_weather>"));
        assert!(a.contains("<parameter=location>\nParis\n</parameter>"));
    }

    #[test]
    fn test_from_gguf_metadata_qwen4_arch_fallback() {
        let mut metadata = HashMap::new();
        metadata.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(vec![
                GgufValue::String("hello".to_string()),
                GgufValue::String("<|im_end|>".to_string()),
            ]),
        );
        metadata.insert("tokenizer.ggml.eos_token_id".to_string(), GgufValue::U32(1));
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("qwen4exp".to_string()),
        );
        let tok = Tokenizer::from_gguf_metadata(&metadata).unwrap();
        assert!(tok
            .chat_template()
            .source()
            .contains("Reasoning effort is set to"));
        // non-qwen4 archs keep the ChatML fallback
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String("llama".to_string()),
        );
        let tok = Tokenizer::from_gguf_metadata(&metadata).unwrap();
        assert!(!tok
            .chat_template()
            .source()
            .contains("Reasoning effort is set to"));
    }

    /// Property tests (issue #38 class E6): the golden tests above pin one
    /// fixture per construction path; these pin the properties that must
    /// hold for EVERY input a tokenizer sees -- round-trip where the code
    /// guarantees it (and the documented weaker property where it does
    /// not), special-token boundaries, and chat-template determinism.
    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        const IM_START_ID: u32 = 256;
        const IM_END_ID: u32 = 257;
        /// Vocab chars the plain-BPE fixture carries as single-token
        /// entries (ids 258..263).
        const VOCAB_CHARS: [char; 6] = ['a', 'b', 'c', 'm', 'z', ' '];

        /// The GPT-2 byte-level alphabet: byte b maps to the char at the
        /// same index (bytes 33..126, 161..172, 174..255 map to
        /// themselves; the rest map to 256+n). `tokenizer.ggml.model ==
        /// "gpt2"` attaches the ByteLevel pre-tokenizer + decoder, so this
        /// vocab covers EVERY byte -- the real production class for GGUF
        /// BPE models (Llama-3 / Qwen / Mistral-NeMo carry model "gpt2").
        fn byte_level_alphabet() -> Vec<String> {
            let initial: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
            let mut cs: Vec<u32> = initial.clone();
            let mut n = 0u32;
            for b in 0..256u32 {
                if !initial.contains(&b) {
                    cs.push(256 + n);
                    n += 1;
                }
            }
            cs.iter()
                .map(|c| char::from_u32(*c).expect("byte-level char").to_string())
                .collect()
        }

        /// GGUF BPE fixture with model "gpt2": 256 byte-level chars plus
        /// two registered specials. Built entirely in code -- no model
        /// file.
        fn gguf_bpe_gpt2_metadata() -> HashMap<String, GgufValue> {
            let mut tokens: Vec<GgufValue> = byte_level_alphabet()
                .into_iter()
                .map(GgufValue::String)
                .collect();
            tokens.push(GgufValue::String("<|im_start|>".to_string()));
            tokens.push(GgufValue::String("<|im_end|>".to_string()));
            let mut types: Vec<GgufValue> = (0..256).map(|_| GgufValue::U32(1)).collect();
            types.push(GgufValue::U32(3)); // CONTROL
            types.push(GgufValue::U32(3)); // CONTROL
            let mut md = HashMap::new();
            md.insert(
                "tokenizer.ggml.tokens".to_string(),
                GgufValue::Array(tokens),
            );
            md.insert(
                "tokenizer.ggml.token_type".to_string(),
                GgufValue::Array(types),
            );
            md.insert(
                "tokenizer.ggml.bos_token_id".to_string(),
                GgufValue::U32(IM_START_ID),
            );
            md.insert(
                "tokenizer.ggml.eos_token_id".to_string(),
                GgufValue::U32(IM_END_ID),
            );
            md.insert(
                "tokenizer.ggml.model".to_string(),
                GgufValue::String("gpt2".to_string()),
            );
            md
        }

        /// GGUF BPE fixture WITHOUT a model key: the plain path attaches
        /// no pre-tokenizer and no decoder, so byte-fallback renders as
        /// literal "<0xNN>" text and decode space-joins token strings --
        /// the documented weaker class.
        fn gguf_bpe_plain_metadata() -> HashMap<String, GgufValue> {
            let mut tokens: Vec<GgufValue> = (0..256u32)
                .map(|i| GgufValue::String(format!("<0x{i:02X}>")))
                .collect();
            tokens.push(GgufValue::String("<|im_start|>".to_string()));
            tokens.push(GgufValue::String("<|im_end|>".to_string()));
            for c in VOCAB_CHARS {
                tokens.push(GgufValue::String(c.to_string()));
            }
            let mut types: Vec<GgufValue> = (0..256).map(|_| GgufValue::U32(6)).collect();
            types.push(GgufValue::U32(3));
            types.push(GgufValue::U32(3));
            for _ in VOCAB_CHARS {
                types.push(GgufValue::U32(1));
            }
            let mut md = HashMap::new();
            md.insert(
                "tokenizer.ggml.tokens".to_string(),
                GgufValue::Array(tokens),
            );
            md.insert(
                "tokenizer.ggml.token_type".to_string(),
                GgufValue::Array(types),
            );
            md.insert(
                "tokenizer.ggml.eos_token_id".to_string(),
                GgufValue::U32(IM_END_ID),
            );
            md
        }

        /// Plain fixture plus a registered think-open special token: the
        /// `is_thinking` detection must switch to the ChatML thinking
        /// template (built via concat! -- the literal is load-bearing).
        fn gguf_thinking_metadata() -> HashMap<String, GgufValue> {
            let mut md = gguf_bpe_plain_metadata();
            let think = concat!("<", "think", ">");
            if let Some(GgufValue::Array(existing)) = md.get_mut("tokenizer.ggml.tokens") {
                existing.push(GgufValue::String(think.to_string()));
            }
            if let Some(GgufValue::Array(existing)) = md.get_mut("tokenizer.ggml.token_type") {
                existing.push(GgufValue::U32(3));
            }
            md
        }

        fn bpe_tokenizer_gpt2() -> Tokenizer {
            Tokenizer::from_gguf_metadata(&gguf_bpe_gpt2_metadata()).unwrap()
        }

        fn bpe_tokenizer_plain() -> Tokenizer {
            Tokenizer::from_gguf_metadata(&gguf_bpe_plain_metadata()).unwrap()
        }

        fn vocab_text(max: usize) -> impl Strategy<Value = String> {
            prop::collection::vec(prop::sample::select(VOCAB_CHARS.to_vec()), 0..max)
                .prop_map(|cs| cs.into_iter().collect())
        }

        fn arb_string(max: usize) -> impl Strategy<Value = String> {
            prop::collection::vec(any::<char>(), 0..max).prop_map(|cs| cs.into_iter().collect())
        }

        /// Arbitrary text that must not contain a registered special
        /// substring (kept out so the skipping-decode property has a
        /// clean expected value).
        fn arb_plain_string(max: usize) -> impl Strategy<Value = String> {
            arb_string(max).prop_filter("no special substrings", |s| {
                !s.contains("<|im_start|>") && !s.contains("<|im_end|>")
            })
        }

        fn arb_messages() -> impl Strategy<Value = Vec<ChatMessageInput>> {
            prop::collection::vec(
                (
                    prop::sample::select(vec!["user", "assistant", "system"]),
                    arb_string(16),
                ),
                0..4,
            )
            .prop_map(|msgs| {
                msgs.into_iter()
                    .map(|(role, content)| ChatMessageInput {
                        role: role.to_string(),
                        content,
                        ..Default::default()
                    })
                    .collect()
            })
        }

        /// SPM fixture (llama.cpp port, model "llama" + scores): 256 byte
        /// tokens, the escaped-space piece, single chars, two specials.
        fn spm_fixture() -> crate::spm_tokenizer::SpmModel {
            let mut owned: Vec<String> = (0..256).map(|i| format!("<0x{i:02X}>")).collect();
            owned.push("\u{2581}".to_string());
            for c in 'a'..='z' {
                owned.push(c.to_string());
            }
            owned.push("<|im_start|>".to_string());
            owned.push("<|im_end|>".to_string());
            let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
            let mut types: Vec<u32> = vec![6; 256];
            types.push(1);
            for _ in 'a'..='z' {
                types.push(1);
            }
            types.push(3);
            types.push(3);
            let scores: Vec<f32> = vec![0.0; owned.len()];
            crate::spm_tokenizer::SpmModel::new(&refs, Some(&scores), Some(&types))
        }

        proptest! {
            /// (b) Round-trip where the code guarantees it, strongest
            /// form: the gpt2 (byte-level) class covers every byte, so
            /// ARBITRARY text round-trips byte-exactly through the
            /// keep-special decoder -- including multi-byte UTF-8 and
            /// interleaved specials.
            #[test]
            fn prop_roundtrip_exact_arbitrary_text(text in arb_string(48)) {
                let tok = bpe_tokenizer_gpt2();
                let ids = tok.encode(&text).unwrap();
                prop_assert_eq!(&tok.decode_keep_special(&ids).unwrap(), &text);
                // deterministic function of the input
                prop_assert_eq!(&tok.encode(&text).unwrap(), &ids);
            }

            /// (a) Special-token boundaries: a registered special is
            /// never split across ids (matched as one whole id, wherever
            /// it appears) and never merges with neighboring text -- the
            /// keep-special decode is byte-exact, and the skipping
            /// decoder removes exactly the special and nothing else.
            #[test]
            fn prop_special_tokens_never_split_or_merged(
                left in arb_plain_string(16),
                right in arb_plain_string(16),
                special in prop::sample::select(vec!["<|im_start|>", "<|im_end|>"]),
            ) {
                let tok = bpe_tokenizer_gpt2();
                let text = format!("{left}{special}{right}");
                let ids = tok.encode(&text).unwrap();
                let special_id = if special == "<|im_start|>" { IM_START_ID } else { IM_END_ID };
                prop_assert!(ids.contains(&special_id), "special split across ids: {ids:?}");
                prop_assert_eq!(&tok.decode_keep_special(&ids).unwrap(), &text);
                prop_assert_eq!(&tok.decode(&ids).unwrap(), &format!("{left}{right}"));
            }

            /// (b) Documented NON-guarantee (the plain GGUF BPE class, no
            /// model key): no decoder is attached, so decode space-joins
            /// the per-token strings and byte-fallback renders literally
            /// ("<0xC3><0xA9>"). The promised weaker properties: encode
            /// never fails on arbitrary text, encode/decode are
            /// deterministic, and vocab-covered text is reconstructed
            /// exactly by the PER-TOKEN concatenation the chat stream
            /// relay relies on.
            #[test]
            fn prop_plain_bpe_decode_is_space_joined(text in vocab_text(32)) {
                let tok = bpe_tokenizer_plain();
                let ids = tok.encode(&text).unwrap();
                let ids2 = tok.encode(&text).unwrap();
                prop_assert_eq!(&ids, &ids2);
                // per-token concatenation reconstructs the text exactly
                // (the monolithic chat stream relay's assembly contract)
                let per_token: String =
                    ids.iter().map(|i| tok.decode(&[*i]).unwrap()).collect();
                prop_assert_eq!(&per_token, &text);
                // the batch decode space-joins token strings: the
                // documented weaker decode of this construction
                let joined = tok.decode(&ids).unwrap();
                let expected: Vec<String> =
                    ids.iter().map(|i| tok.decode(&[*i]).unwrap()).collect();
                prop_assert_eq!(&joined, &expected.join(" "));
                // encode never fails on arbitrary text either
                tok.encode(&"\u{1F600}\u{00E9}<wired>").unwrap();
            }

            /// (c) Chat-template determinism: rendering is a pure
            /// function of its inputs -- same messages + options produce
            /// byte-identical output on every call, through both the
            /// Tokenizer wrapper and the ChatTemplate handle.
            #[test]
            fn prop_chat_template_render_is_deterministic(
                msgs in arb_messages(),
                add_gen in any::<bool>(),
                thinking in proptest::option::of(any::<bool>()),
            ) {
                let tok = bpe_tokenizer_plain();
                let a = tok
                    .apply_chat_template_with_opts(&msgs, add_gen, &[], thinking, None);
                let b = tok
                    .apply_chat_template_with_opts(&msgs, add_gen, &[], thinking, None);
                prop_assert!(a.is_err() == b.is_err());
                if let (Ok(a), Ok(b)) = (a, b) {
                    prop_assert_eq!(&a, &b);
                    let c = tok
                        .chat_template()
                        .apply_with_opts(&msgs, add_gen, &[], thinking, None)
                        .unwrap();
                    prop_assert_eq!(&a, &c);
                }
            }

            /// (c) Construction determinism: the same GGUF metadata
            /// always produces the same tokenizer surface -- vocab size,
            /// eos/bos ids, template source, and encode behavior.
            #[test]
            fn prop_from_gguf_metadata_is_deterministic(text in vocab_text(24)) {
                let md = gguf_bpe_plain_metadata();
                let a = Tokenizer::from_gguf_metadata(&md).unwrap();
                let b = Tokenizer::from_gguf_metadata(&md).unwrap();
                prop_assert_eq!(a.vocab_size(), b.vocab_size());
                prop_assert_eq!(a.eos_token_id(), b.eos_token_id());
                prop_assert_eq!(a.bos_token_id(), b.bos_token_id());
                prop_assert_eq!(a.chat_template().source(), b.chat_template().source());
                prop_assert_eq!(&a.encode(&text).unwrap(), &b.encode(&text).unwrap());
                prop_assert_eq!(
                    &a.decode_keep_special(&a.encode(&text).unwrap()).unwrap(),
                    &b.decode_keep_special(&b.encode(&text).unwrap()).unwrap()
                );
            }

            /// (c) The thinking-template variant renders deterministically
            /// too, and its generation prompt opens the think block
            /// exactly as the ChatML contract requires.
            #[test]
            fn prop_thinking_template_is_deterministic(
                msgs in arb_messages(),
                thinking in proptest::option::of(any::<bool>()),
            ) {
                let tok = Tokenizer::from_gguf_metadata(&gguf_thinking_metadata()).unwrap();
                let think = concat!("<", "think", ">");
                let a = tok
                    .apply_chat_template_with_opts(&msgs, true, &[], thinking, None);
                let b = tok
                    .apply_chat_template_with_opts(&msgs, true, &[], thinking, None);
                prop_assert!(a.is_err() == b.is_err());
                if let (Ok(a), Ok(b)) = (a, b) {
                    prop_assert_eq!(&a, &b);
                    // enable_thinking only opens the block when
                    // explicitly true (absent renders falsy, matching
                    // the non-thinking tail)
                    if thinking == Some(true) {
                        prop_assert!(
                            a.trim_end().ends_with(think),
                            "open think block missing: {a:?}"
                        );
                    }
                }
            }

            /// SPM path (llama.cpp port): decode(encode(x)) == x is the
            /// documented SentencePiece round-trip guarantee, exact for
            /// text without special tokens.
            #[test]
            fn prop_spm_roundtrip(text in vocab_text(32)) {
                let spm = spm_fixture();
                let ids = spm.tokenize_text(&text);
                prop_assert_eq!(&spm.decode(&ids), &text);
            }

            /// SPM special-token boundaries: specials partition as single
            /// ids and the decode drops exactly them (never a neighbor).
            ///
            /// ARBITER RESOLVED (issue #44): llama.cpp -- the designated
            /// ground truth for this module -- RE-PREFIXES every
            /// post-special fragment with the escaped-space dummy prefix
            /// (llama.cpp 279ba5e9 `tokenize`: `prepend_space` is re-armed
            /// after every TOKEN fragment because plain SPM's
            /// metaspace_prepend_scheme defaults to NEVER; empirically
            /// 'left</s>right' -> [' left', '</s>', ' right'] on
            /// Mistral-7B-v0.3 at both the pinned and current checkouts)
            /// -- so `decode(encode(left + special + right))` yields
            /// `left + " " + right`, and the round-trip property across
            /// special boundaries does NOT hold in the reference either.
            /// The decode side now matches the arbiter's lstrip too: the
            /// dummy space strips from the FIRST token's piece only, so a
            /// LEADING special forfeits the strip and `decode(encode(
            /// special + right))` keeps one leading space (empirical
            /// arbiter: [</s>, ' right'] -> " right").
            #[test]
            fn prop_spm_special_partition(
                left in vocab_text(12),
                right in vocab_text(12),
                special in prop::sample::select(vec!["<|im_start|>", "<|im_end|>"]),
            ) {
                let spm = spm_fixture();
                let text = format!("{left}{special}{right}");
                let ids = spm.tokenize_text(&text);
                let n = spm.vocab_len() as u32;
                let special_id = if special == "<|im_start|>" {
                    n - 2
                } else {
                    n - 1
                };
                prop_assert!(ids.contains(&special_id), "special split: {ids:?}");
                let decoded = spm.decode(&ids);
                let expected = match (left.is_empty(), right.is_empty()) {
                    (true, true) => String::new(),
                    // the leading special forfeits the dummy-space strip
                    (true, false) => format!(" {right}"),
                    (false, true) => left.clone(),
                    // the post-special fragment re-receives the dummy prefix
                    (false, false) => format!("{left} {right}"),
                };
                prop_assert_eq!(&decoded, &expected);
            }

            /// The leading-special round-trip shape as its own property
            /// (the arm prop_spm_special_partition only samples randomly):
            /// decode(encode(special + x)) == " " + x for every non-empty
            /// x -- the arbiter's forfeiture case, at every vocab text.
            #[test]
            fn prop_spm_leading_special_keeps_the_dummy_space(
                text in vocab_text(16).prop_filter("non-empty", |s| !s.is_empty()),
                special in prop::sample::select(vec!["<|im_start|>", "<|im_end|>"]),
            ) {
                let spm = spm_fixture();
                let ids = spm.tokenize_text(&format!("{special}{text}"));
                let n = spm.vocab_len() as u32;
                let special_id = if special == "<|im_start|>" {
                    n - 2
                } else {
                    n - 1
                };
                prop_assert!(ids.contains(&special_id));
                prop_assert_eq!(&spm.decode(&ids), &format!(" {text}"));
            }

            /// Byte-fallback UTF-8 reassembly as a property (the #44
            /// routed finding): every char the fixture vocab does NOT
            /// cover falls back to its raw bytes, and decode reassembles
            /// them as UTF-8 exactly -- llama.cpp appends raw bytes
            /// (`_try_copy((char*)&byte, 1)`, llama-vocab.cpp
            /// token_to_piece), so `<0xC3><0xA9>` decodes to "é", never
            /// Latin-1 "Ã©". Arbiter-pinned on Mistral-7B-v0.3 @ 786da859
            /// (byte ids 966/940 -> hex c3 a9) and on real fallback
            /// tokenization ("ᚠ" -> ids [29473, 996, 925, 931] -> e1 9a a0).
            ///
            /// Leading spaces are excluded: the first piece's dummy-space
            /// strip is the arbiter-ruled encode/decode contract (#44),
            /// not a byte-fallback concern.
            #[test]
            fn prop_spm_byte_fallback_reassembles_utf8(
                text in prop::collection::vec(
                    prop::sample::select(vec![
                        'a', 'm', 'z', ' ', 'é', '€', '中', '😀', '\u{16a0}',
                    ]),
                    0..24,
                )
                .prop_map(|cs| cs.into_iter().collect::<String>())
                .prop_filter("no leading space", |s| !s.starts_with(' ')),
            ) {
                let spm = spm_fixture();
                let ids = spm.tokenize_text(&text);
                prop_assert_eq!(&spm.decode(&ids), &text);
            }

            /// The keep-special boundary classes (the #44 routed finding:
            /// the SPM arm of `Tokenizer::decode_keep_special` routed to
            /// the SKIPPING decode, so think-boundary tags -- single
            /// special tokens -- never rendered for SPM-vocab models).
            /// Arbiter semantics (llama.cpp detokenize unparse_special=true
            /// @ 786da859, Mistral-7B-v0.3): specials render their token
            /// text verbatim, no ▁ unescaping; the index-0 lstrip is
            /// consumed by the FIRST token whatever it is
            /// ("left</s>right" -> "left</s> right"; "</s>right" ->
            /// "</s> right"; [BOS,' right'] -> "<s> right").
            #[test]
            fn prop_spm_keep_special_renders_specials_verbatim(
                left in vocab_text(12),
                right in vocab_text(12),
                special in prop::sample::select(vec!["<|im_start|>", "<|im_end|>"]),
            ) {
                let spm = spm_fixture();
                let ids = spm.tokenize_text(&format!("{left}{special}{right}"));
                let n = spm.vocab_len() as u32;
                let special_id = if special == "<|im_start|>" {
                    n - 2
                } else {
                    n - 1
                };
                prop_assert!(ids.contains(&special_id));
                let decoded = spm.decode_keep_special(&ids);
                let expected = match (left.is_empty(), right.is_empty()) {
                    (true, true) => special.to_string(),
                    // the leading special renders AND consumes the
                    // index-0 strip: the next piece keeps its dummy space
                    (true, false) => format!("{special} {right}"),
                    (false, true) => format!("{left}{special}"),
                    // the post-special fragment re-receives the dummy
                    // prefix (the #44 encode arbiter), which now renders
                    (false, false) => format!("{left}{special} {right}"),
                };
                prop_assert_eq!(&decoded, &expected);
            }
        }

        /// Outside special boundaries the two decoders are identical:
        /// byte fallback, piece unescaping and the index-0 strip are
        /// shared (arbiter: "café"/"ᚠ" render identically under both
        /// detokenize flags).
        #[test]
        fn spm_keep_special_matches_skipping_decode_outside_specials() {
            let spm = spm_fixture();
            for text in ["abc mz", "é x", "\u{16a0} a"] {
                let ids = spm.tokenize_text(text);
                assert_eq!(
                    spm.decode(&ids),
                    spm.decode_keep_special(&ids),
                    "in {text:?}"
                );
            }
        }

        /// llama.cpp token_to_piece: the attr_special | USER_DEFINED
        /// branch precedes NORMAL regardless of the `special` flag -- a ▁
        /// inside a user-defined piece's text stays literal in BOTH
        /// decode arms (normal pieces unescape it to a space).
        #[test]
        fn spm_user_defined_pieces_render_verbatim_like_llama_cpp() {
            let mut owned: Vec<String> = (0..256).map(|i| format!("<0x{i:02X}>")).collect();
            owned.push("\u{2581}".to_string());
            owned.push("\u{2581}U\u{2581}".to_string()); // USER_DEFINED, ▁ inside
            owned.push("a".to_string());
            let refs: Vec<&str> = owned.iter().map(|s| s.as_str()).collect();
            let mut types = vec![6u32; 256];
            types.extend([1, 4, 1]);
            let scores = vec![0.0f32; owned.len()];
            let spm = crate::spm_tokenizer::SpmModel::new(&refs, Some(&scores), Some(&types));
            let ud_id = 257; // 256 byte tokens + ▁, then the user-defined piece
            assert_eq!(spm.decode(&[ud_id]), "\u{2581}U\u{2581}");
            assert_eq!(spm.decode_keep_special(&[ud_id]), "\u{2581}U\u{2581}");
            // contrast: a NORMAL piece's ▁ unescapes to a space (at a
            // non-first position; the lone leading ▁ dies to the index-0
            // strip)
            assert_eq!(spm.decode(&[258, 256]), "a ");
        }

        /// THE ROUTED FINDING end to end: `Tokenizer::decode_keep_special`
        /// on the SPM path must render think-boundary-class specials (it
        /// previously routed to the skipping decode and dropped them).
        #[test]
        fn tokenizer_decode_keep_special_renders_specials_on_the_spm_path() {
            let mut tokens: Vec<GgufValue> = (0..256)
                .map(|i| GgufValue::String(format!("<0x{i:02X}>")))
                .collect();
            tokens.push(GgufValue::String("\u{2581}".to_string()));
            for c in 'a'..='c' {
                tokens.push(GgufValue::String(c.to_string()));
            }
            tokens.push(GgufValue::String("<|im_start|>".to_string()));
            let mut types: Vec<GgufValue> = (0..256).map(|_| GgufValue::U32(6)).collect();
            types.push(GgufValue::U32(1));
            for _ in 'a'..='c' {
                types.push(GgufValue::U32(1));
            }
            types.push(GgufValue::U32(3));
            let scores: Vec<GgufValue> = vec![GgufValue::F32(0.0); tokens.len()];
            let mut md = HashMap::new();
            md.insert(
                "tokenizer.ggml.tokens".to_string(),
                GgufValue::Array(tokens),
            );
            md.insert(
                "tokenizer.ggml.token_type".to_string(),
                GgufValue::Array(types),
            );
            md.insert(
                "tokenizer.ggml.scores".to_string(),
                GgufValue::Array(scores),
            );
            md.insert(
                "tokenizer.ggml.model".to_string(),
                GgufValue::String("llama".to_string()),
            );
            let tok = Tokenizer::from_gguf_metadata(&md).expect("spm tokenizer");

            let ids = tok.encode("<|im_start|>ab").expect("encode");
            assert!(ids.contains(&(tok.vocab_size() as u32 - 1)));
            assert_eq!(tok.decode_keep_special(&ids).unwrap(), "<|im_start|> ab");
            assert_eq!(tok.decode(&ids).unwrap(), " ab");
        }

        /// The arbiter's explicit byte-token rows, at the byte level
        /// (no tokenizer round trip): byte ids in this fixture are
        /// their own byte values (tokens 0..255 are `<0x00>`..`<0xFF>`).
        #[test]
        fn spm_byte_fallback_explicit_sequences_match_the_arbiter() {
            let spm = spm_fixture();
            // <0xC3><0xA9> -> "é" (llama.cpp hex c3 a9), not "Ã©"
            assert_eq!(spm.decode(&[0xC3, 0xA9]), "é");
            // <0xE2><0x82><0xAC> -> "€"
            assert_eq!(spm.decode(&[0xE2, 0x82, 0xAC]), "€");
            // pieces and bytes interleave in order: x<C3><A9>!A
            assert_eq!(spm.decode(&[0x78, 0xC3, 0xA9, 0x21, 0x41]), "xé!A");
            // an invalid sequence: llama.cpp keeps raw bytes c3 41 in
            // its std::string; a Rust String cannot -- the documented
            // lossy degradation is U+FFFD + the valid tail
            assert_eq!(spm.decode(&[0xC3, 0x41]), "\u{FFFD}A");
            // a leading <0x20> byte token dies to the index-0 lstrip
            // (llama.cpp strips one leading space of the first piece;
            // arbiter row: ids [803, 836] -> "A")
            assert_eq!(spm.decode(&[0x20, 0x41]), "A");
        }
    }
}
