#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include "config.h"

namespace WarpBitmap
{
	static_assert(BLOCK_X == 16 && BLOCK_Y == 16, "Bitmap rounds require eight full warps");
	constexpr int BITMAP_MAX_GAUSSIANS = 16384;
	constexpr int WORDS_PER_WARP = BITMAP_MAX_GAUSSIANS / 32;

	__device__ __forceinline__ uint32_t warpReduceMax(uint32_t x)
	{
		#pragma unroll
		for (int d = 16; d > 0; d >>= 1)
			x = max(x, __shfl_xor_sync(0xffffffffu, x, d));
		return x;
	}

	// Lanes 0..7 each hold one word until it is broadcast to the whole warp.
	// Never fetch padding, unproduced rounds, or bits beyond the warp's prefix.
	// A null map supplies a dense prefix for the reference traversal.
	template<bool USE_GLOBAL_BMP>
	__device__ __forceinline__ uint32_t loadWord(const uint32_t* bitmap,
		size_t word_base, int warp_id, int lane, uint32_t g_base, uint32_t end)
	{
		const uint32_t first = g_base + (lane << 5);
		if (lane >= 8 || first >= end)
			return 0u;
		const uint32_t prefix = 0xffffffffu >> (32u - min(32u, end - first));
		if constexpr (!USE_GLOBAL_BMP)
			return prefix;
		return bitmap[(word_base + (first >> 5)) * 8 + warp_id] & prefix;
	}

	// Backward also supports dynamically selected maps.
	__device__ __forceinline__ uint32_t loadWord(const uint32_t* bitmap,
		size_t word_base, int warp_id, int lane, uint32_t g_base, uint32_t end)
	{
		return bitmap ? loadWord<true>(bitmap, word_base, warp_id, lane, g_base, end)
		              : loadWord<false>(nullptr, word_base, warp_id, lane, g_base, end);
	}

	// A warp must call next() in lockstep, including lanes outside the image.
	// The dense path uses the original shared-memory order in both kernels.
	template<bool REVERSE>
	struct RoundIterator
	{
		uint32_t lane_word;
		uint32_t mask = 0;
		int w = REVERSE ? 8 : -1;
		int dense_pos, dense_end;

		__device__ __forceinline__ RoundIterator(uint32_t word, int begin, int end)
			: lane_word(word), dense_pos(begin), dense_end(end) {}

		__device__ __forceinline__ int next()
		{
			if (dense_end >= 0)
				return dense_pos < dense_end ? dense_pos++ : -1;
			while (!mask)
			{
				w += REVERSE ? -1 : 1;
				if ((unsigned)w >= 8u)
					return -1;
				mask = __shfl_sync(0xffffffffu, lane_word, w);
			}
			int b;
			if constexpr (REVERSE)
			{
				b = 31 - __clz(mask);
				mask ^= 1u << b;
			}
			else
			{
				b = __ffs(mask) - 1;
				mask &= mask - 1;
			}
			return (w << 5) + b;
		}
	};
}
