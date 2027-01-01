// #57 vendor-lift shim: scalar_type.hpp includes this for STD_TORCH_CHECK
// (host-side validation only; the device path never reaches it).
#pragma once
#include <cstdio>
#include <cstdlib>
#define STD_TORCH_CHECK(cond, ...)                                    \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::fprintf(stderr, "marlin-shim check failed: %s\n", #cond);  \
      std::abort();                                                   \
    }                                                                 \
  } while (0)
