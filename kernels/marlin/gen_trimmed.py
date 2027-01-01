import importlib.util
import os
import sys

# kernels/marlin/gen_trimmed.py -- generate the marlin kernel TUs from the
# byte-faithful vendored generator, with tempura's trimmed QUANT_CONFIGS
# (u4 [AWQ], u4b8 [GPTQ-sym], fe2m1f+e4m3 [NVFP4], fe2m1f+e8m0 [MXFP4];
# int8/fp8/mxfp8 stay out -- one config edit away if a round needs them).
# Usage: gen_trimmed.py <output_dir>

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, ".gen")

# The generator parses sys.argv at MODULE level: argv[1] is the arch list
# ("12.0" -> SUPPORT_SM80 only: the sm75 2-stage variants stay out) and
# argv[2] is the output dir (defaulting to its own dir -- the leak that
# once polluted src/; both are pinned explicitly here).
sys.argv = [sys.argv[0], "12.0", OUT]

spec = importlib.util.spec_from_file_location(
    "gen", os.path.join(HERE, "src", "generate_kernels.py"))
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)  # the __main__ guard does not fire on import

gen.QUANT_CONFIGS = [
    # AWQ-INT4 (also the GPTQ-asym class: has_zp <=> b_type in {u4, u8})
    {"b_type": "kU4", "thread_configs": gen.THREAD_CONFIGS,
     "thread_m_blocks": gen.THREAD_M_BLOCKS, "group_blocks": [-1, 2, 4, 8]},
    # GPTQ-INT4 symmetric
    {"b_type": "kU4B8", "thread_configs": gen.THREAD_CONFIGS,
     "thread_m_blocks": gen.THREAD_M_BLOCKS, "group_blocks": [-1, 2, 4, 8]},
    # NVFP4 weight-only (fp16 or bf16 activations)
    {"b_type": "kFE2M1f", "s_type": "kFE4M3fn",
     "thread_configs": gen.THREAD_CONFIGS,
     "thread_m_blocks": gen.THREAD_M_BLOCKS, "group_blocks": [1]},
    # MXFP4 weight-only (bf16 activations only, per vLLM's QUANT_CONFIGS)
    {"a_type": ["kBFloat16"], "b_type": "kFE2M1f", "s_type": "kFE8M0fnu",
     "thread_configs": gen.THREAD_CONFIGS, "thread_m_blocks": gen.THREAD_M_BLOCKS,
     "group_blocks": [2]},
]

os.makedirs(OUT, exist_ok=True)
gen.remove_old_kernels()
gen.generate_new_kernels()
print(f"generated kernel TUs in {OUT}")
