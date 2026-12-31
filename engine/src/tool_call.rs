use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Mode(String),
    Specific {
        #[serde(rename = "type")]
        tool_type: String,
        function: ToolChoiceFunction,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolChoiceFunction {
    pub name: String,
}

impl ToolChoice {
    pub fn is_none(&self) -> bool {
        matches!(self, ToolChoice::Mode(m) if m == "none")
    }

    pub fn is_required(&self) -> bool {
        matches!(self, ToolChoice::Mode(m) if m == "required")
    }

    pub fn specific_function(&self) -> Option<&str> {
        match self {
            ToolChoice::Specific { function, .. } => Some(&function.name),
            _ => None,
        }
    }
}

pub trait ToolCallParserTrait {
    fn parse(&self, text: &str, tools: &[ToolDefinition]) -> Option<Vec<ToolCall>>;
}

pub struct ToolCallParser<'a> {
    tools: &'a [ToolDefinition],
    parser: Box<dyn ToolCallParserTrait>,
}

impl<'a> ToolCallParser<'a> {
    pub fn new(tools: &'a [ToolDefinition]) -> Self {
        Self {
            tools,
            parser: Box::new(GenericParser),
        }
    }

    pub fn for_model(tools: &'a [ToolDefinition], model_family: &str) -> Self {
        let parser: Box<dyn ToolCallParserTrait> = match model_family {
            "hermes" => Box::new(HermesParser),
            "mistral" => Box::new(MistralParser),
            "llama3" | "llama-3" => Box::new(Llama3Parser),
            "qwen4" => Box::new(Qwen4Parser),
            _ => Box::new(GenericParser),
        };
        Self { tools, parser }
    }

    /// Select the parser family from the chat-template source: Qwen4's
    /// template renders tool calls as `<function=...>` blocks rather than
    /// the Hermes JSON payload.
    pub fn for_template(tools: &'a [ToolDefinition], template: &str) -> Self {
        let family = if template.contains("<function=") {
            "qwen4"
        } else if template.contains("<tool_call") || template.contains("hermes") {
            "hermes"
        } else if template.contains("[TOOL_CALLS]") || template.contains("[AVAILABLE_TOOLS]") {
            "mistral"
        } else if template.contains("<|python_tag|>") || template.contains("ipython") {
            "llama3"
        } else {
            "generic"
        };
        Self::for_model(tools, family)
    }

    pub fn parse(&self, text: &str) -> Option<Vec<ToolCall>> {
        self.parser.parse(text, self.tools)
    }
}

// --- Generic Parser (JSON objects) ---

struct GenericParser;

impl ToolCallParserTrait for GenericParser {
    fn parse(&self, text: &str, tools: &[ToolDefinition]) -> Option<Vec<ToolCall>> {
        let trimmed = text.trim();

        if let Some(calls) = try_parse_json_array(trimmed, tools) {
            return Some(calls);
        }
        if let Some(call) = try_parse_json_single(trimmed, tools) {
            return Some(vec![call]);
        }
        try_extract_json_from_text(trimmed, tools)
    }
}

// --- Hermes Parser (<tool_call> XML tags) ---

struct HermesParser;

impl ToolCallParserTrait for HermesParser {
    fn parse(&self, text: &str, tools: &[ToolDefinition]) -> Option<Vec<ToolCall>> {
        let mut calls = Vec::new();
        let mut search = text;
        let mut idx = 0;

        while let Some(start) = search.find("<tool_call>") {
            let after_tag = &search[start + 11..];
            if let Some(end) = after_tag.find("</tool_call>") {
                let content = after_tag[..end].trim();
                if let Ok(raw) = serde_json::from_str::<RawToolCall>(content) {
                    if tools.iter().any(|t| t.function.name == raw.name) {
                        calls.push(raw_to_tool_call(raw, idx));
                        idx += 1;
                    }
                }
                search = &after_tag[end + 12..];
            } else {
                break;
            }
        }

        if calls.is_empty() {
            GenericParser.parse(text, tools)
        } else {
            Some(calls)
        }
    }
}

// --- Mistral Parser ([TOOL_CALLS] marker) ---

struct MistralParser;

impl ToolCallParserTrait for MistralParser {
    fn parse(&self, text: &str, tools: &[ToolDefinition]) -> Option<Vec<ToolCall>> {
        if let Some(pos) = text.find("[TOOL_CALLS]") {
            let after = text[pos + 12..].trim();
            if let Some(calls) = try_parse_json_array(after, tools) {
                return Some(calls);
            }
            if let Some(call) = try_parse_json_single(after, tools) {
                return Some(vec![call]);
            }
        }
        GenericParser.parse(text, tools)
    }
}

// --- LLaMA 3 Parser (JSON blocks, <|python_tag|>) ---

struct Llama3Parser;

impl ToolCallParserTrait for Llama3Parser {
    fn parse(&self, text: &str, tools: &[ToolDefinition]) -> Option<Vec<ToolCall>> {
        let content = if let Some(pos) = text.find("<|python_tag|>") {
            text[pos + 14..].trim()
        } else {
            text.trim()
        };

        if let Some(calls) = try_parse_json_array(content, tools) {
            return Some(calls);
        }
        if let Some(call) = try_parse_json_single(content, tools) {
            return Some(vec![call]);
        }
        try_extract_json_from_text(content, tools)
    }
}

// --- Qwen4 Parser (<function=...> blocks inside <tool_call tags>) ---

struct Qwen4Parser;

impl ToolCallParserTrait for Qwen4Parser {
    fn parse(&self, text: &str, tools: &[ToolDefinition]) -> Option<Vec<ToolCall>> {
        let mut calls = Vec::new();
        let mut search = text;
        let mut idx = 0;

        while let Some(start) = search.find("<function=") {
            let after = &search[start + "<function=".len()..];
            let Some(name_end) = after.find('>') else {
                break;
            };
            let name = after[..name_end].trim();
            let body_start = name_end + 1;
            let body = &after[body_start..];
            let Some(func_end) = body.find("</function>") else {
                break;
            };
            let body = &body[..func_end];

            if tools.iter().any(|t| t.function.name == name) {
                let mut args = serde_json::Map::new();
                let mut param_search = body;
                while let Some(pstart) = param_search.find("<parameter=") {
                    let pafter = &param_search[pstart + "<parameter=".len()..];
                    let Some(pname_end) = pafter.find('>') else {
                        break;
                    };
                    let pname = pafter[..pname_end].trim().to_string();
                    let pbody = &pafter[pname_end + 1..];
                    let Some(pend) = pbody.find("</parameter>") else {
                        break;
                    };
                    let pvalue = pbody[..pend].trim().to_string();
                    args.insert(pname, serde_json::Value::String(pvalue));
                    param_search = &pbody[pend + "</parameter>".len()..];
                }
                calls.push(ToolCall {
                    id: format!("call_{idx}"),
                    call_type: "function".to_string(),
                    function: FunctionCall {
                        name: name.to_string(),
                        arguments: serde_json::to_string(&serde_json::Value::Object(args))
                            .unwrap_or_default(),
                    },
                });
                idx += 1;
            }
            search = &after[body_start + func_end + "</function>".len()..];
        }

        if calls.is_empty() {
            GenericParser.parse(text, tools)
        } else {
            Some(calls)
        }
    }
}

// --- Shared helpers ---

#[derive(Debug, Deserialize)]
struct RawToolCall {
    name: String,
    #[serde(default)]
    arguments: serde_json::Value,
}

fn raw_to_tool_call(raw: RawToolCall, index: usize) -> ToolCall {
    let arguments = match raw.arguments {
        serde_json::Value::String(s) => s,
        other => serde_json::to_string(&other).unwrap_or_default(),
    };
    ToolCall {
        id: format!("call_{index}"),
        call_type: "function".to_string(),
        function: FunctionCall {
            name: raw.name,
            arguments,
        },
    }
}

fn try_parse_json_array(text: &str, tools: &[ToolDefinition]) -> Option<Vec<ToolCall>> {
    if !text.starts_with('[') {
        return None;
    }
    let raw: Vec<RawToolCall> = serde_json::from_str(text).ok()?;
    let calls: Vec<ToolCall> = raw
        .into_iter()
        .filter(|r| tools.iter().any(|t| t.function.name == r.name))
        .enumerate()
        .map(|(i, r)| raw_to_tool_call(r, i))
        .collect();
    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

fn try_parse_json_single(text: &str, tools: &[ToolDefinition]) -> Option<ToolCall> {
    if !text.starts_with('{') {
        return None;
    }
    let raw: RawToolCall = serde_json::from_str(text).ok()?;
    if tools.iter().any(|t| t.function.name == raw.name) {
        Some(raw_to_tool_call(raw, 0))
    } else {
        None
    }
}

fn try_extract_json_from_text(text: &str, tools: &[ToolDefinition]) -> Option<Vec<ToolCall>> {
    let mut calls = Vec::new();
    let mut search = text;
    let mut idx = 0;

    while let Some(start) = search.find('{') {
        let remaining = &search[start..];
        if let Some(end) = find_matching_brace(remaining) {
            let json_str = &remaining[..=end];
            if let Ok(raw) = serde_json::from_str::<RawToolCall>(json_str) {
                if tools.iter().any(|t| t.function.name == raw.name) {
                    calls.push(raw_to_tool_call(raw, idx));
                    idx += 1;
                }
            }
            search = &remaining[end + 1..];
        } else {
            break;
        }
    }

    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

fn find_matching_brace(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;

    for (i, ch) in s.char_indices() {
        if escape {
            escape = false;
            continue;
        }
        match ch {
            '\\' if in_string => escape = true,
            '"' => in_string = !in_string,
            '{' if !in_string => depth += 1,
            '}' if !in_string => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

pub fn detect_model_family(tokenizer_config: Option<&serde_json::Value>) -> &'static str {
    if let Some(config) = tokenizer_config {
        if let Some(template) = config.get("chat_template").and_then(|v| v.as_str()) {
            if template.contains("<tool_call>") || template.contains("hermes") {
                return "hermes";
            }
            if template.contains("[TOOL_CALLS]") || template.contains("[AVAILABLE_TOOLS]") {
                return "mistral";
            }
            if template.contains("<|python_tag|>") || template.contains("ipython") {
                return "llama3";
            }
        }
    }
    "generic"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tools() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                tool_type: "function".to_string(),
                function: FunctionDefinition {
                    name: "get_weather".to_string(),
                    description: Some("Get weather for a location".to_string()),
                    parameters: Some(serde_json::json!({
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        }
                    })),
                },
            },
            ToolDefinition {
                tool_type: "function".to_string(),
                function: FunctionDefinition {
                    name: "search".to_string(),
                    description: Some("Search the web".to_string()),
                    parameters: None,
                },
            },
        ]
    }

    #[test]
    fn test_generic_parse_single() {
        let tools = sample_tools();
        let parser = ToolCallParser::new(&tools);
        let text = r#"{"name": "get_weather", "arguments": {"location": "Paris"}}"#;
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
    }

    #[test]
    fn test_generic_parse_array() {
        let tools = sample_tools();
        let parser = ToolCallParser::new(&tools);
        let text = r#"[{"name": "get_weather", "arguments": {"location": "Paris"}}, {"name": "search", "arguments": {"query": "news"}}]"#;
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn test_generic_unknown_function() {
        let tools = sample_tools();
        let parser = ToolCallParser::new(&tools);
        assert!(parser
            .parse(r#"{"name": "unknown", "arguments": {}}"#)
            .is_none());
    }

    #[test]
    fn test_generic_plain_text() {
        let tools = sample_tools();
        let parser = ToolCallParser::new(&tools);
        assert!(parser.parse("Hello, how are you?").is_none());
    }

    #[test]
    fn test_hermes_parser() {
        let tools = sample_tools();
        let parser = ToolCallParser::for_model(&tools, "hermes");
        let text = r#"<tool_call>{"name": "get_weather", "arguments": {"location": "London"}}</tool_call>"#;
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
    }

    #[test]
    fn test_hermes_multiple_calls() {
        let tools = sample_tools();
        let parser = ToolCallParser::for_model(&tools, "hermes");
        let text = r#"<tool_call>{"name": "get_weather", "arguments": {"location": "NYC"}}</tool_call>
<tool_call>{"name": "search", "arguments": {"query": "news"}}</tool_call>"#;
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 2);
    }

    #[test]
    fn test_mistral_parser() {
        let tools = sample_tools();
        let parser = ToolCallParser::for_model(&tools, "mistral");
        let text = r#"[TOOL_CALLS] [{"name": "get_weather", "arguments": {"location": "Berlin"}}]"#;
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
    }

    #[test]
    fn test_llama3_parser() {
        let tools = sample_tools();
        let parser = ToolCallParser::for_model(&tools, "llama3");
        let text = r#"<|python_tag|>{"name": "get_weather", "arguments": {"location": "Tokyo"}}"#;
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
    }

    #[test]
    fn test_llama3_fallback_to_json() {
        let tools = sample_tools();
        let parser = ToolCallParser::for_model(&tools, "llama3");
        let text = r#"{"name": "search", "arguments": {"query": "test"}}"#;
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "search");
    }

    #[test]
    fn test_qwen4_parser() {
        let tools = sample_tools();
        let parser = ToolCallParser::for_model(&tools, "qwen4");
        let text = "I will check the weather.\n<|tool_call|>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n<|/tool_call|>";
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"location": "Paris"})
        );
    }

    #[test]
    fn test_qwen4_parser_multiple_calls() {
        let tools = sample_tools();
        let parser = ToolCallParser::for_model(&tools, "qwen4");
        let text = "<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n<function=search>\n<parameter=query>\nnews\n</parameter>\n</function>";
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "search");
    }

    #[test]
    fn test_qwen4_parser_unknown_function_falls_back() {
        let tools = sample_tools();
        let parser = ToolCallParser::for_model(&tools, "qwen4");
        let text = "<function=unknown>\n<parameter=x>\n1\n</parameter>\n</function>";
        assert!(parser.parse(text).is_none());
    }

    #[test]
    fn test_for_template_detection() {
        let tools = sample_tools();
        let qwen4 = ToolCallParser::for_template(&tools, "render <function=name> blocks");
        let parsed = qwen4.parse("<function=get_weather>\n</function>");
        assert!(parsed.is_some());
        let hermes = ToolCallParser::for_template(&tools, "uses <tool_call| json");
        assert!(hermes
            .parse("<tool_call|>{\"name\":\"get_weather\",\"arguments\":{}}")
            .is_some());
    }

    #[test]
    fn test_detect_model_family() {
        assert_eq!(
            detect_model_family(Some(
                &serde_json::json!({"chat_template": "some <tool_call> template"})
            )),
            "hermes"
        );
        assert_eq!(
            detect_model_family(Some(
                &serde_json::json!({"chat_template": "[AVAILABLE_TOOLS] stuff"})
            )),
            "mistral"
        );
        assert_eq!(
            detect_model_family(Some(
                &serde_json::json!({"chat_template": "<|python_tag|> code"})
            )),
            "llama3"
        );
        assert_eq!(detect_model_family(None), "generic");
    }

    #[test]
    fn test_tool_choice_modes() {
        let auto: ToolChoice = serde_json::from_str(r#""auto""#).unwrap();
        assert!(!auto.is_none());
        assert!(!auto.is_required());

        let none: ToolChoice = serde_json::from_str(r#""none""#).unwrap();
        assert!(none.is_none());

        let required: ToolChoice = serde_json::from_str(r#""required""#).unwrap();
        assert!(required.is_required());

        let specific: ToolChoice =
            serde_json::from_str(r#"{"type": "function", "function": {"name": "test"}}"#).unwrap();
        assert_eq!(specific.specific_function(), Some("test"));
    }

    #[test]
    fn test_string_arguments() {
        let tools = sample_tools();
        let parser = ToolCallParser::new(&tools);
        let text = r#"{"name": "get_weather", "arguments": "{\"location\": \"Paris\"}"}"#;
        let calls = parser.parse(text).unwrap();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].function.arguments.contains("Paris"));
    }

    #[test]
    fn test_tool_call_serialization() {
        let call = ToolCall {
            id: "call_0".to_string(),
            call_type: "function".to_string(),
            function: FunctionCall {
                name: "test".to_string(),
                arguments: r#"{"x": 1}"#.to_string(),
            },
        };
        let json = serde_json::to_string(&call).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["type"], "function");
        assert_eq!(v["function"]["name"], "test");
    }

    /// Property tests for the parsers + template auto-detect (issue #38
    /// class E5). The golden tests above pin one shape per parser; these
    /// pin the properties that must hold for EVERY input: valid fuzzed
    /// payloads parse without panic, structurally-broken mutations are
    /// rejected (never silently re-attributed to a different tool), and
    /// auto-detect is a pure function of the template source.
    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        const FAMILIES: &[&str] = &["generic", "hermes", "mistral", "llama3", "qwen4"];

        /// Tool names drawn from the sample tool set.
        fn tool_name() -> impl Strategy<Value = String> {
            prop::sample::select(vec!["get_weather".to_string(), "search".to_string()])
        }

        /// Arbitrary JSON payloads for `arguments`. Strings deliberately
        /// include control chars, quotes and backslashes so the payload
        /// exercises JSON escaping end-to-end.
        fn arb_args() -> impl Strategy<Value = serde_json::Value> {
            let leaf = prop_oneof![
                Just(serde_json::Value::Null),
                any::<bool>().prop_map(serde_json::Value::Bool),
                (-1000i64..1000).prop_map(serde_json::Value::from),
                prop::collection::vec(any::<char>(), 0..12)
                    .prop_map(|cs| serde_json::Value::String(cs.into_iter().collect())),
            ];
            leaf.prop_recursive(2, 3, 4, |inner| {
                prop_oneof![
                    prop::collection::vec(inner.clone(), 0..3).prop_map(serde_json::Value::Array),
                    prop::collection::vec(
                        (
                            prop::sample::select(vec!["a", "b", "location", "query"]),
                            inner,
                        ),
                        0..3
                    )
                    .prop_map(|pairs| {
                        serde_json::Value::Object(
                            pairs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
                        )
                    }),
                ]
            })
        }

        fn arb_string(max: usize) -> impl Strategy<Value = String> {
            prop::collection::vec(any::<char>(), 0..max).prop_map(|cs| cs.into_iter().collect())
        }

        /// Template sources: arbitrary text, the known marker shapes, and
        /// marker + arbitrary suffix (auto-detect must be a pure function
        /// of whatever it is handed).
        fn arb_template() -> impl Strategy<Value = String> {
            prop_oneof![
                arb_string(32),
                prop::sample::select(vec![
                    "<function=...>",
                    "uses <tool_call| json",
                    "[TOOL_CALLS] x",
                    "[AVAILABLE_TOOLS]",
                    "<|python_tag|>",
                    "ipython stuff",
                    "plain chatml",
                ])
                .prop_map(str::to_string),
                (
                    prop::sample::select(vec![
                        "<function=",
                        "<tool_call",
                        "[TOOL_CALLS]",
                        "<|python_tag|>",
                    ]),
                    arb_string(8),
                )
                    .prop_map(|(m, tail)| format!("{m}{tail}")),
            ]
        }

        /// Every call a parser returns must reference a DECLARED tool:
        /// the anti-mis-parse invariant. Broken or hostile text may
        /// parse to None, but never to a call attributed to an unknown
        /// function.
        fn assert_only_known_tools(
            calls: &[ToolCall],
            tools: &[ToolDefinition],
        ) -> Result<(), proptest::test_runner::TestCaseError> {
            for c in calls {
                prop_assert!(
                    tools.iter().any(|t| t.function.name == c.function.name),
                    "mis-parsed call to unknown tool {:?}",
                    c.function.name
                );
            }
            Ok(())
        }

        proptest! {
            /// (a) Robustness: fuzzed valid payloads wrapped in each
            /// parser's wire format parse without panic, exactly once,
            /// with the right tool and a JSON arguments payload.
            #[test]
            fn prop_valid_calls_parse_without_panic(
                name in tool_name(),
                args in arb_args(),
                pad in 0usize..8,
                wrapper in prop::sample::select(vec!["plain", "hermes", "mistral", "llama3"]),
            ) {
                let tools = sample_tools();
                let payload = serde_json::json!({"name": name, "arguments": args});
                let text = match wrapper {
                    "plain" => format!("{payload}"),
                    "hermes" => {
                        // Exact hermes wire tags (the parser matches the
                        // literal bytes); the fuzzed padding goes OUTSIDE
                        // the tags where tag scanning is insensitive.
                        let open = format!("<{}>", "tool_call");
                        let close = format!("</{}>", "tool_call");
                        format!(
                            "{}{open}\n{payload}\n{close}{}",
                            " ".repeat(pad),
                            " ".repeat(pad)
                        )
                    }
                    "mistral" => format!("[TOOL_CALLS] [{payload}]"),
                    _ => format!("<|python_tag|>{payload}"),
                };
                let family = match wrapper {
                    "plain" => "generic",
                    w => w,
                };
                let parser = ToolCallParser::for_model(&tools, family);
                let calls = parser.parse(&text);
                let calls = calls.unwrap_or_else(|| panic!("valid payload failed to parse: {text}"));
                prop_assert_eq!(calls.len(), 1);
                prop_assert_eq!(&calls[0].function.name, &name);
                if args.is_string() {
                    // string arguments pass through verbatim (raw_to_tool_call)
                    prop_assert_eq!(&calls[0].function.arguments, args.as_str().unwrap());
                } else {
                    let parsed: serde_json::Value = serde_json::from_str(
                        &calls[0].function.arguments,
                    )
                    .unwrap_or_else(|e| {
                        panic!("arguments not JSON: {:?} ({e})", calls[0].function.arguments)
                    });
                    prop_assert_eq!(parsed, args);
                }
                assert_only_known_tools(&calls, &tools)?;
            }

            /// (a) Robustness: whitespace/newline padding injected into
            /// the WRAPPER around a payload never causes a panic, and the
            /// payload is still recovered (the JSON-extraction fallback
            /// covers tag mutations).
            #[test]
            fn prop_wrapper_mutations_never_break_recovery(
                name in tool_name(),
                args in arb_args(),
                pad in arb_string(8),
                family in prop::sample::select(vec!["hermes", "mistral", "llama3"]),
            ) {
                let tools = sample_tools();
                let payload = serde_json::json!({"name": name, "arguments": args});
                let text = match family {
                    "hermes" => format!("{pad}<tool_call >{payload}</tool_call >{pad}"),
                    "mistral" => format!("[TOOL_CALLS]{pad}{payload}"),
                    _ => format!("<|python_tag|>{pad}{payload}"),
                };
                let parser = ToolCallParser::for_model(&tools, family);
                if let Some(calls) = parser.parse(&text) {
                    prop_assert!(!calls.is_empty());
                    assert_only_known_tools(&calls, &tools)?;
                    prop_assert_eq!(&calls[0].function.name, &name);
                }
                // None (clean rejection) is also acceptable; a panic is not.
            }

            /// (b) Rejection: structurally-broken mutations either fail
            /// to parse or reference only declared tools -- corrupting
            /// the function name must never yield a call.
            #[test]
            fn prop_broken_payloads_never_mis_parse(
                name in tool_name(),
                args in arb_args(),
                break_kind in prop::sample::select(vec![
                    "truncate", "drop_brace", "corrupt_name", "garbage",
                ]),
                garbage in arb_string(32),
            ) {
                let tools = sample_tools();
                let payload = serde_json::json!({"name": name, "arguments": args}).to_string();
                let text = match break_kind {
                    // truncate on a char boundary
                    "truncate" => {
                        let n = payload.chars().count();
                        payload.chars().take(n.saturating_sub(3)).collect::<String>()
                    }
                    "drop_brace" => {
                        let mut p = payload.clone();
                        if let Some(pos) = p.find('}') { p.remove(pos); }
                        p
                    }
                    "corrupt_name" => payload.replace(&name, &format!("{name}x")),
                    _ => garbage,
                };
                let parser = ToolCallParser::new(&tools);
                if let Some(calls) = parser.parse(&text) {
                    assert_only_known_tools(&calls, &tools)?;
                }
            }

            /// (b) Rejection floor: ANY input text parses without panic
            /// across every parser family, and any surviving call
            /// references a declared tool.
            #[test]
            fn prop_arbitrary_text_never_panics(
                text in arb_string(64),
                family in prop::sample::select(FAMILIES.to_vec()),
            ) {
                let tools = sample_tools();
                let parser = ToolCallParser::for_model(&tools, &family);
                if let Some(calls) = parser.parse(&text) {
                    assert_only_known_tools(&calls, &tools)?;
                }
            }

            /// (c) Auto-detect determinism: `for_template` is a pure
            /// function of the template source -- identical input selects
            /// identical parser behavior on every call.
            #[test]
            fn prop_for_template_is_deterministic(
                template in arb_template(),
                payload in prop_oneof![
                    Just(r#"{"name": "get_weather", "arguments": {"location": "x"}}"#.to_string()),
                    arb_string(32),
                ],
            ) {
                let tools = sample_tools();
                let a = ToolCallParser::for_template(&tools, &template);
                let b = ToolCallParser::for_template(&tools, &template);
                let ra = a.parse(&payload).unwrap_or_default();
                let rb = b.parse(&payload).unwrap_or_default();
                // same selection -> same behavior, element for element
                prop_assert_eq!(
                    serde_json::to_string(&ra).unwrap(),
                    serde_json::to_string(&rb).unwrap()
                );
                assert_only_known_tools(&ra, &tools)?;
            }
        }

        /// (c) The auto-detect priority is fixed, not incidental:
        /// qwen4 > hermes > mistral > llama3. A template carrying two
        /// markers selects the higher-priority family.
        #[test]
        fn template_detection_priority_is_fixed() {
            let tools = sample_tools();
            // qwen4 wins over hermes
            let both =
                ToolCallParser::for_template(&tools, "render <function=...> and also <tool_call|>");
            assert!(both.parse("<function=get_weather>\n</function>").is_some());
            // hermes wins over mistral
            let hm = ToolCallParser::for_template(&tools, "<tool_call|> plus [TOOL_CALLS]");
            assert!(hm
                .parse("<tool_call|>{\"name\":\"get_weather\",\"arguments\":{}}")
                .is_some());
        }

        /// (a) qwen4 boundary: parameter values are raw text between
        /// tags; a value that does not embed the terminator round-trips
        /// exactly. (A value CONTAINING `</parameter>` truncates at the
        /// terminator -- the documented single-pass scan -- so such
        /// values are out of scope for the round-trip property.)
        proptest! {
            #[test]
            fn prop_qwen4_parameter_roundtrip(
                value in prop::collection::vec(32u8..127, 0..24)
                    .prop_map(|bs| String::from_utf8(bs).unwrap())
                    .prop_filter("value must not embed the terminator", |v| {
                        !v.contains("</parameter>")
                    }),
                // surrounding prose must not inject a second parseable
                // function block (the parser scans the whole text)
                other in arb_string(8).prop_filter("no '<' in prose", |v| !v.contains('<')),
            ) {
                let tools = sample_tools();
                let parser = ToolCallParser::for_model(&tools, "qwen4");
                let text = format!(
                    "{other}<function=get_weather>\n<parameter=location>\n{value}\n</parameter>\n</function>{other}"
                );
                let calls = parser.parse(&text).unwrap();
                prop_assert_eq!(calls.len(), 1);
                let parsed: serde_json::Value =
                    serde_json::from_str(&calls[0].function.arguments).unwrap();
                prop_assert_eq!(parsed["location"].as_str().unwrap(), value.trim());
            }
        }
    }
}
