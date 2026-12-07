#!/usr/bin/env python3
"""Render the Qwen4 chat template battery with transformers'
apply_chat_template and emit the golden fixture consumed by the Rust test
`test_qwen4_template_golden` (engine/src/tokenizer.rs).

Usage: python3 gen_qwen4_golden.py > engine/src/templates/qwen4_golden.json

The battery mirrors the server path: messages as OpenAI-style dicts
(tool_calls arguments as dicts, matching what tempura's map_message
produces after parsing the string form), kwargs as apply_chat_template
arguments.
"""
import json
import sys

TEMPLATE_PATH = sys.argv[1] if len(sys.argv) > 1 else "engine/src/templates/qwen4.jinja"

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)

with open(TEMPLATE_PATH) as f:
    template = f.read()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a location",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}},
                "required": ["location"],
            },
        },
    }
]

cases = [
    {"name": "single_user", "messages": [{"role": "user", "content": "Hello"}], "kwargs": {"add_generation_prompt": True}},
    {"name": "multi_turn", "messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "How are you?"},
    ], "kwargs": {"add_generation_prompt": True}},
    {"name": "multi_turn_no_gen_prompt", "messages": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ], "kwargs": {"add_generation_prompt": False}},
    {"name": "enable_thinking_false", "messages": [
        {"role": "user", "content": "Hi"},
    ], "kwargs": {"add_generation_prompt": True, "enable_thinking": False}},
    {"name": "enable_thinking_true", "messages": [
        {"role": "user", "content": "Hi"},
    ], "kwargs": {"add_generation_prompt": True, "enable_thinking": True}},
    {"name": "effort_low", "messages": [
        {"role": "user", "content": "Hi"},
    ], "kwargs": {"add_generation_prompt": True, "reasoning_effort": "low"}},
    {"name": "effort_off", "messages": [
        {"role": "user", "content": "Hi"},
    ], "kwargs": {"add_generation_prompt": True, "reasoning_effort": "off"}},
    {"name": "tools", "messages": [
        {"role": "user", "content": "What is the weather in Paris?"},
    ], "kwargs": {"add_generation_prompt": True, "tools": TOOLS}},
    {"name": "tool_roundtrip", "messages": [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": {"location": "Paris"}}}
        ]},
        {"role": "tool", "content": "18C, rainy", "tool_call_id": "call_0"},
    ], "kwargs": {"add_generation_prompt": True, "tools": TOOLS}},
    {"name": "assistant_reasoning", "messages": [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "Simple arithmetic."},
        {"role": "user", "content": "And 3+3?"},
    ], "kwargs": {"add_generation_prompt": True}},
]

out = []
for case in cases:
    # The hub's tokenizer_config.json carries no chat_template key (the
    # template ships separately in tokenizer-compat/); render with the
    # repo's pinned copy explicitly so the oracle and the Rust side use
    # byte-identical template source.
    rendered = tok.apply_chat_template(
        case["messages"], tokenize=False, chat_template=template, **case["kwargs"]
    )
    out.append({
        "name": case["name"],
        "messages": case["messages"],
        "kwargs": case["kwargs"],
        "expected": rendered,
    })

json.dump({"cases": out}, sys.stdout, indent=1, ensure_ascii=False)
print()
