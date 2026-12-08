#pragma once

#include <cstdint>


using ftype = float;

using tensorDim_t = std::uint16_t;
using tensorSize_t = std::uint32_t;

static_assert(sizeof(tensorSize_t) >= sizeof(tensorDim_t));