+++
title = "Foundations"
description = "The mathematics behind tempura's kernel implementations, with links to source code and verification proofs."
sort_by = "weight"
weight = 50
template = "docs/section.html"

[extra]
toc = false
+++

The mathematics that tempura kernels implement, connected to the Rust source
and the Kani proofs that verify them.

Each page covers one kernel family: the theory with proper notation,
numerical considerations, a worked example, and links to the implementation
in `kernels/src/`. These are the deep-dive chapters (15–19) of the
[Learn track](/docs/learn/) — the tutorial's progressive numbering continues
there.

The verification-method pages (bounded model checking, reading Kani
harnesses, compositionality, DualPipeline, verification tiers) moved to the
org-level method curriculum:
[smgglrs-ai.github.io/org/docs/method/](https://smgglrs-ai.github.io/org/docs/method/)
— the method is taught once, org-wide, with tempura as the worked instance.

