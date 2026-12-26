/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#pragma once

#include <cstdint>
#include <iostream>
#include <vector>
#include "rasterizer.h"
#include <cuda_runtime_api.h>

namespace CudaRasterizer
{
	template <typename T>
	static void obtain(char*& chunk, T*& ptr, std::size_t count, std::size_t alignment)
	{
		std::size_t offset = (reinterpret_cast<std::uintptr_t>(chunk) + alignment - 1) & ~(alignment - 1);
		ptr = reinterpret_cast<T*>(offset);
		chunk = reinterpret_cast<char*>(ptr + count);
	}

	struct GeometryState
	{
		size_t scan_size;
		float* depths;
		char* scanning_space;
		bool* clamped;
		int* internal_radii;
		float2* means2D;
		float3* means3D;
		float* cov3D;
		float4* conic_opacity;
		float* rgb;
		float* normal;
		uint32_t* point_offsets;
		uint32_t* tiles_touched;
		// --- appended for GGGS median depth / Mip-Splatting (keeps the byte
		// --- offsets of every pre-existing field unchanged) ---------------
		// Mip-Splatting opacity compensation factor (== 1.0f when kernel_size
		// is 0, which is the default).
		float* coefs;
		// GGGS ray parameterisation { px, py, tc, rsigma } per Gaussian.
		float4* ray_planes;
		// GGGS analytic ray-plane normal per Gaussian (CAMERA space, unit
		// length, camera facing - see ray_plane.h::computeRayPlane).  Only
		// written when `use_analytic_normal` is set.
		float3* ray_plane_normals;

		static GeometryState fromChunk(char*& chunk, size_t P);
	};

	struct ImageState
	{
		uint2* ranges;
		uint32_t* n_contrib;
		float* accum_alpha;
		// --- appended for GGGS median depth -------------------------------
		// Per-TILE maximum of n_contrib (only the first grid.x*grid.y entries
		// are used), lets the backward walk the same prefix as the forward.
		uint32_t* max_contrib;
		// Per-pixel euclidean median ray parameter t_med and the analytic
		// transmittance slope dT/dt at t_med (cached by the forward so that the
		// backward does not have to re-derive it).
		float* median_t;
		float* median_dTdt;
		// --- appended for LPT tile load-balancing -------------------------
		size_t tile_sort_size;
		uint32_t* tile_keys_unsorted;
		uint32_t* tile_keys_sorted;
		uint32_t* tile_ids_unsorted;
		uint32_t* sorted_tile_ids;
		char* tile_sort_space;

		static ImageState fromChunk(char*& chunk, size_t N, size_t num_tiles);
	};

	struct BinningState
	{
		size_t sorting_size;
		uint64_t* point_list_keys_unsorted;
		uint64_t* point_list_keys;
		uint32_t* point_list_unsorted;
		uint32_t* point_list;
		char* list_sorting_space;

		static BinningState fromChunk(char*& chunk, size_t P);
	};

	// --- appended for the forward-only Marching-Tetrahedra transmittance query
	// --- (transmittance.cu).  These are NEW structs: no existing state layout
	// --- is touched, so the trained render/backward buffers keep their offsets.
	struct PointState
	{
		size_t scan_size;
		// point_ts[p] = ||p_cam|| (euclidean ray parameter, NOT camera-z).
		float* point_ts;
		float2* points2D;
		char* scanning_space;
		uint32_t* point_offsets;
		uint32_t* tiles_touched;

		static PointState fromChunk(char*& chunk, size_t P);
	};

	struct TransmittanceTileState
	{
		size_t scan_size;
		uint2* gaussian_ranges;
		uint2* point_ranges;
		uint32_t* tile_rounds;
		uint32_t* tile_offsets;
		char* scanning_space;

		static TransmittanceTileState fromChunk(char*& chunk, size_t N);
	};

	struct DuplicatedTileState
	{
		uint32_t* tile_id;

		static DuplicatedTileState fromChunk(char*& chunk, size_t N);
	};

	template<typename T>
	size_t required(size_t P)
	{
		char* size = nullptr;
		T::fromChunk(size, P);
		return ((size_t)size) + 128;
	}

	template<typename T>
	size_t required(size_t P, size_t Q)
	{
		char* size = nullptr;
		T::fromChunk(size, P, Q);
		return ((size_t)size) + 128;
	}
};