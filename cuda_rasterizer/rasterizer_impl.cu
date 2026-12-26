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

#include <cstdlib>
#include "rasterizer_impl.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#include "auxiliary.h"
#include "forward.h"
#include "backward.h"
#include "transmittance.h"

// Helper function to find the next-highest bit of the MSB
// on the CPU.
uint32_t getHigherMsb(uint32_t n)
{
	uint32_t msb = sizeof(n) * 4;
	uint32_t step = msb;
	while (step > 1)
	{
		step /= 2;
		if (n >> msb)
			msb += step;
		else
			msb -= step;
	}
	if (n >> msb)
		msb++;
	return msb;
}

// Wrapper method to call auxiliary coarse frustum containment test.
// Mark all Gaussians that pass it.
__global__ void checkFrustum(int P,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool* present)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	float3 p_view;
	present[idx] = in_frustum(idx, orig_points, viewmatrix, projmatrix, false, p_view);
}

// Generates one key/value pair for all Gaussian / tile overlaps. 
// Run once per Gaussian (1:N mapping).
__global__ void duplicateWithKeys(
	int P,
	const float2* points_xy,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	int* radii,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Generate no key/value pair for invisible Gaussians
	if (radii[idx] > 0)
	{
		// Find this Gaussian's offset in buffer for writing keys/values.
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		uint2 rect_min, rect_max;

		getRect(points_xy[idx], radii[idx], rect_min, rect_max, grid);

		// For each tile that the bounding rect overlaps, emit a 
		// key/value pair. The key is |  tile ID  |      depth      |,
		// and the value is the ID of the Gaussian. Sorting the values 
		// with this key yields Gaussian IDs in a list, such that they
		// are first sorted by tile and then by depth. 
		for (int y = rect_min.y; y < rect_max.y; y++)
		{
			for (int x = rect_min.x; x < rect_max.x; x++)
			{
				uint64_t key = y * grid.x + x;
				key <<= 32;
				key |= *((uint32_t*)&depths[idx]);
				gaussian_keys_unsorted[off] = key;
				gaussian_values_unsorted[off] = idx;
				off++;
			}
		}
	}
}

// Exact anisotropic AABB + quadratic ellipse-tile key generator matching
// FORWARD::preprocess's tight tile count 1:1 (bitwise identical rendering).
__global__ void duplicateWithKeysSnug(
	int P,
	const float2* points_xy,
	const float4* conic_opacity,
	const float* depths,
	const uint32_t* offsets,
	uint64_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	int* radii,
	int W, int H,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	if (radii[idx] > 0)
	{
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		const float2 p = points_xy[idx];
		const float4 con_o = conic_opacity[idx];
		uint2 rect_min, rect_max;
		float tau_safe;
		computeAnisoTileRect(p, con_o, radii[idx], grid, rect_min, rect_max, tau_safe);

		const uint32_t depth_bits = *((const uint32_t*)&depths[idx]);
		for (uint32_t y = rect_min.y; y < rect_max.y; y++)
		{
			for (uint32_t x = rect_min.x; x < rect_max.x; x++)
			{
				if (tileHitsGaussian(p, con_o, (int)x, (int)y, W, H, tau_safe))
				{
					uint64_t key = (uint64_t)(y * grid.x + x);
					key <<= 32;
					key |= depth_bits;
					gaussian_keys_unsorted[off] = key;
					gaussian_values_unsorted[off] = idx;
					off++;
				}
			}
		}
	}
}

// Check keys to see if it is at the start/end of one tile's range in 
// the full sorted list. If yes, write start/end of this tile. 
// Run once per instanced (duplicated) Gaussian ID.
__global__ void identifyTileRanges(int L, uint64_t* point_list_keys, uint2* ranges)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;

	// Read tile ID from key. Update start/end of tile range if at limit.
	uint64_t key = point_list_keys[idx];
	uint32_t currtile = key >> 32;
	if (idx == 0)
		ranges[currtile].x = 0;
	else
	{
		uint32_t prevtile = point_list_keys[idx - 1] >> 32;
		if (currtile != prevtile)
		{
			ranges[prevtile].y = idx;
			ranges[currtile].x = idx;
		}
	}
	if (idx == L - 1)
		ranges[currtile].y = L;
}

__global__ void prepareLptTilesCUDA(int num_tiles, const uint2* __restrict__ ranges,
	uint32_t* __restrict__ tile_keys, uint32_t* __restrict__ tile_ids)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= num_tiles)
		return;
	const uint2 r = ranges[idx];
	tile_keys[idx] = 0xFFFFFFFFu - (r.y - r.x);
	tile_ids[idx] = (uint32_t)idx;
}

static int getSort32BitFlag()
{
	static int flag = -1;
	if (flag < 0)
	{
		const char* e = std::getenv("VCR_SORT_32BIT");
		flag = (e && e[0] == '1') ? 1 : 0;
	}
	return flag;
}

__global__ void duplicateWithKeysSnug32(
	int P,
	const float2* points_xy,
	const float4* conic_opacity,
	const float* depths,
	const uint32_t* offsets,
	uint32_t* gaussian_keys_unsorted,
	uint32_t* gaussian_values_unsorted,
	int* radii,
	int W, int H,
	dim3 grid)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	if (radii[idx] > 0)
	{
		uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
		uint2 rect_min, rect_max;
		float tau_safe;
		const float2 p = points_xy[idx];
		const float4 con_o = conic_opacity[idx];
		computeAnisoTileRect(p, con_o, radii[idx], grid, rect_min, rect_max, tau_safe);
		const uint32_t depth_hi16 = (*((uint32_t*)&depths[idx])) >> 16;

		for (uint32_t y = rect_min.y; y < rect_max.y; y++)
		{
			for (uint32_t x = rect_min.x; x < rect_max.x; x++)
			{
				if (tileHitsGaussian(p, con_o, (int)x, (int)y, W, H, tau_safe))
				{
					uint32_t key = ((y * grid.x + x) << 16) | depth_hi16;
					gaussian_keys_unsorted[off] = key;
					gaussian_values_unsorted[off] = idx;
					off++;
				}
			}
		}
	}
}

__global__ void identifyTileRanges32(int L, const uint32_t* point_list_keys, uint2* ranges)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= L)
		return;
	const uint32_t currtile = point_list_keys[idx] >> 16;
	if (idx == 0)
		ranges[currtile].x = 0;
	else
	{
		const uint32_t prevtile = point_list_keys[idx - 1] >> 16;
		if (currtile != prevtile)
		{
			ranges[prevtile].y = idx;
			ranges[currtile].x = idx;
		}
	}
	if (idx == L - 1)
		ranges[currtile].y = L;
}

// Mark Gaussians as visible/invisible, based on view frustum testing
void CudaRasterizer::Rasterizer::markVisible(
	int P,
	float* means3D,
	float* viewmatrix,
	float* projmatrix,
	bool* present)
{
	checkFrustum << <(P + 255) / 256, 256 >> > (
		P,
		means3D,
		viewmatrix, projmatrix,
		present);
}

CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(char*& chunk, size_t P)
{
	GeometryState geom;
	obtain(chunk, geom.depths, P, 128);
	obtain(chunk, geom.clamped, P * 3, 128);
	obtain(chunk, geom.internal_radii, P, 128);
	obtain(chunk, geom.means2D, P, 128);
	obtain(chunk, geom.means3D, P, 128);
	obtain(chunk, geom.cov3D, P * 6, 128);
	obtain(chunk, geom.conic_opacity, P, 128);
	obtain(chunk, geom.rgb, P * 3, 128);
	obtain(chunk, geom.tiles_touched, P, 128);
	cub::DeviceScan::InclusiveSum(nullptr, geom.scan_size, geom.tiles_touched, geom.tiles_touched, P);
	obtain(chunk, geom.scanning_space, geom.scan_size, 128);
	obtain(chunk, geom.point_offsets, P, 128);
	// Appended last on purpose: every field above keeps its original offset.
	obtain(chunk, geom.coefs, P, 128);
	obtain(chunk, geom.ray_planes, P, 128);
	obtain(chunk, geom.ray_plane_normals, P, 128);
	return geom;
}

CudaRasterizer::ImageState CudaRasterizer::ImageState::fromChunk(char*& chunk, size_t N, size_t num_tiles)
{
	ImageState img;
	const size_t T = (num_tiles > 0) ? num_tiles : 1;
	obtain(chunk, img.accum_alpha, N, 128);
	obtain(chunk, img.n_contrib, N, 128);
	obtain(chunk, img.ranges, T, 128);
	obtain(chunk, img.max_contrib, T, 128);
	obtain(chunk, img.median_t, N, 128);
	obtain(chunk, img.median_dTdt, N, 128);
	// Exact 2D tile count LPT scheduling buffers (fixes ceil(WH/256)+64 under-allocation).
	obtain(chunk, img.tile_keys_unsorted, T, 128);
	obtain(chunk, img.tile_keys_sorted, T, 128);
	obtain(chunk, img.tile_ids_unsorted, T, 128);
	obtain(chunk, img.sorted_tile_ids, T, 128);
	cub::DeviceRadixSort::SortPairs(
		nullptr, img.tile_sort_size,
		img.tile_keys_unsorted, img.tile_keys_sorted,
		img.tile_ids_unsorted, img.sorted_tile_ids, T);
	obtain(chunk, img.tile_sort_space, img.tile_sort_size, 128);
	return img;
}

CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(char*& chunk, size_t P)
{
	BinningState binning;
	obtain(chunk, binning.point_list, P, 128);
	obtain(chunk, binning.point_list_unsorted, P, 128);
	obtain(chunk, binning.point_list_keys, P, 128);
	obtain(chunk, binning.point_list_keys_unsorted, P, 128);
	cub::DeviceRadixSort::SortPairs(
		nullptr, binning.sorting_size,
		binning.point_list_keys_unsorted, binning.point_list_keys,
		binning.point_list_unsorted, binning.point_list, P);
	obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
	return binning;
}

CudaRasterizer::PointState CudaRasterizer::PointState::fromChunk(char*& chunk, size_t P)
{
	PointState points;
	obtain(chunk, points.point_ts, P, 128);
	obtain(chunk, points.points2D, P, 128);
	obtain(chunk, points.tiles_touched, P, 128);
	cub::DeviceScan::InclusiveSum(nullptr, points.scan_size, points.tiles_touched, points.tiles_touched, P);
	obtain(chunk, points.scanning_space, points.scan_size, 128);
	obtain(chunk, points.point_offsets, P, 128);
	return points;
}

CudaRasterizer::TransmittanceTileState CudaRasterizer::TransmittanceTileState::fromChunk(char*& chunk, size_t N)
{
	TransmittanceTileState tiles;
	obtain(chunk, tiles.gaussian_ranges, N, 128);
	obtain(chunk, tiles.point_ranges, N, 128);
	obtain(chunk, tiles.tile_rounds, N, 128);
	obtain(chunk, tiles.tile_offsets, N, 128);
	cub::DeviceScan::InclusiveSum(nullptr, tiles.scan_size, tiles.tile_rounds, tiles.tile_rounds, N);
	obtain(chunk, tiles.scanning_space, tiles.scan_size, 128);
	return tiles;
}

CudaRasterizer::DuplicatedTileState CudaRasterizer::DuplicatedTileState::fromChunk(char*& chunk, size_t N)
{
	DuplicatedTileState duplicated_tiles;
	obtain(chunk, duplicated_tiles.tile_id, N, 128);
	return duplicated_tiles;
}

// Forward rendering procedure for differentiable rasterization
// of Gaussians.
int CudaRasterizer::Rasterizer::forward(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	const int P, int D, int M,
	const float* background,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* normals_precomp,
	const float* sh_objs,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* dirs,
	const float* cam_pos,
	const float tan_fovx, float tan_fovy,
	const float kernel_size,
	const bool prefiltered,
	float* out_color,
	float* out_median_depth,
	float* out_median_valid,
	int* radii,
	const bool* inside,
	const bool return_median_depth,
	const bool use_analytic_normal,
	bool debug,
	const float* sh_dc,
	const float* sh_rest,
	int M_rest,
	const bool geo_only)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Dynamically resize image-based auxiliary buffers during training
	const size_t num_tiles_sz = (size_t)tile_grid.x * (size_t)tile_grid.y;
	size_t img_chunk_size = required<ImageState>((size_t)width * (size_t)height, num_tiles_sz);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, (size_t)width * (size_t)height, num_tiles_sz);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		kernel_size,
		radii,
		geomState.means2D,
		geomState.means3D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		geomState.coefs,
		// The analytic normal is derived from the very same ray parameterisation,
		// so it needs ray_planes to be filled in as well.
		(return_median_depth || use_analytic_normal) ? geomState.ray_planes : nullptr,
		use_analytic_normal ? geomState.ray_plane_normals : nullptr,
		tile_grid,
		geomState.tiles_touched,
		prefiltered,
		sh_dc,
		sh_rest,
		M_rest,
		geo_only
	), debug)

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	// Retrieve total number of Gaussian instances to launch and resize aux buffers
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	const int num_tiles = (int)(tile_grid.x * tile_grid.y);
	const bool use_32bit_sort = getSort32BitFlag() && (num_tiles < 65536);
	int bit = getHigherMsb(num_tiles);

	if (use_32bit_sort)
	{
		uint32_t* keys_in_32 = reinterpret_cast<uint32_t*>(binningState.point_list_keys_unsorted);
		uint32_t* keys_out_32 = reinterpret_cast<uint32_t*>(binningState.point_list_keys);
		duplicateWithKeysSnug32 << <(P + 255) / 256, 256 >> > (
			P,
			geomState.means2D,
			geomState.conic_opacity,
			geomState.depths,
			geomState.point_offsets,
			keys_in_32,
			binningState.point_list_unsorted,
			radii,
			width, height,
			tile_grid);
		CHECK_CUDA(, debug)

		CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
			binningState.list_sorting_space,
			binningState.sorting_size,
			keys_in_32, keys_out_32,
			binningState.point_list_unsorted, binningState.point_list,
			num_rendered, 0, 16 + bit), debug)

		CHECK_CUDA(cudaMemset(imgState.ranges, 0, num_tiles * sizeof(uint2)), debug);
		CHECK_CUDA(cudaMemset(imgState.max_contrib, 0, num_tiles * sizeof(uint32_t)), debug);
		if (num_rendered > 0)
			identifyTileRanges32 << <(num_rendered + 255) / 256, 256 >> > (
				num_rendered, keys_out_32, imgState.ranges);
		CHECK_CUDA(, debug);
	}
	else
	{
		// For each instance to be rendered, produce adequate [ tile | depth ] key
		// and corresponding duplicated Gaussian indices to be sorted (tight ellipse-tile culling)
		duplicateWithKeysSnug << <(P + 255) / 256, 256 >> > (
			P,
			geomState.means2D,
			geomState.conic_opacity,
			geomState.depths,
			geomState.point_offsets,
			binningState.point_list_keys_unsorted,
			binningState.point_list_unsorted,
			radii,
			width, height,
			tile_grid)
		CHECK_CUDA(, debug)

		// Sort complete list of (duplicated) Gaussian indices by keys
		CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
			binningState.list_sorting_space,
			binningState.sorting_size,
			binningState.point_list_keys_unsorted, binningState.point_list_keys,
			binningState.point_list_unsorted, binningState.point_list,
			num_rendered, 0, 32 + bit), debug)

		CHECK_CUDA(cudaMemset(imgState.ranges, 0, num_tiles * sizeof(uint2)), debug);
		// Always clear max_contrib so BACKWARD::renderCUDA can safely skip occluded tail batches.
		CHECK_CUDA(cudaMemset(imgState.max_contrib, 0, num_tiles * sizeof(uint32_t)), debug);

		// Identify start and end of per-tile workloads in sorted list
		if (num_rendered > 0)
			identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
				num_rendered,
				binningState.point_list_keys,
				imgState.ranges);
		CHECK_CUDA(, debug);
	}

	// LPT tile load-balancing: sort tiles descending by Gaussian count (~15 us for 5k tiles).
	if (num_tiles > 0)
	{
		prepareLptTilesCUDA << <(num_tiles + 255) / 256, 256 >> > (
			num_tiles, imgState.ranges, imgState.tile_keys_unsorted, imgState.tile_ids_unsorted);
		CHECK_CUDA(, debug);
		CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
			imgState.tile_sort_space, imgState.tile_sort_size,
			imgState.tile_keys_unsorted, imgState.tile_keys_sorted,
			imgState.tile_ids_unsorted, imgState.sorted_tile_ids,
			num_tiles), debug);
	}

	// Let each tile blend its range of Gaussians independently in parallel
	const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	CHECK_CUDA(FORWARD::render(
		tile_grid, block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		geomState.means2D,
		geomState.means3D,
		feature_ptr,
		geomState.depths,
		normals_precomp,
		sh_objs,
		dirs,
		geomState.conic_opacity,
		geomState.ray_planes,
		use_analytic_normal ? geomState.ray_plane_normals : nullptr,
		focal_x, focal_y,
		imgState.accum_alpha,
		imgState.n_contrib,
		imgState.max_contrib,
		background,
		out_color,
		out_median_depth,
		out_median_valid,
		imgState.median_t,
		imgState.median_dTdt,
		inside,
		return_median_depth,
		use_analytic_normal,
		geo_only,
		num_tiles > 0 ? imgState.sorted_tile_ids : nullptr), debug);

	return num_rendered;
}

// Forward-only T(x) point query for Marching Tetrahedra extraction.
//
// The Gaussian side reuses the very same binning pipeline as `forward` (same
// GeometryState layout, same duplicateWithKeys / identifyTileRanges / radix
// sort), but preprocessing is done by the dedicated TRANSMITTANCE kernel so
// that no SH / color / xyz_view / coef pointer is ever null on this path.  The
// point side gets its own PointState + tile-batching state, then one CUDA block
// per (tile, point batch) evaluates the transmittance product.
int CudaRasterizer::Rasterizer::evaluateTransmittance(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> pointBuffer,
	std::function<char* (size_t)> pointBinningBuffer,
	std::function<char* (size_t)> tileBuffer,
	std::function<char* (size_t)> duplicatedTileBuffer,
	const int PN, const int P,
	const int width, int height,
	const float* points3D,
	const float* means3D,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* cam_pos,
	const float tan_fovx, float tan_fovy,
	const bool prefiltered,
	float* out_transmittance,
	bool* inside,
	bool debug)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	const dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	const int num_tiles = tile_grid.x * tile_grid.y;

	// ---- Gaussian side ---------------------------------------------------
	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	size_t tile_chunk_size = required<TransmittanceTileState>(num_tiles);
	char* tile_chunkptr = tileBuffer(tile_chunk_size);
	TransmittanceTileState tileState = TransmittanceTileState::fromChunk(tile_chunkptr, num_tiles);

	// INVARIANT #2: TRANSMITTANCE::preprocessGaussians has NO kernel_size
	// argument; it hardcodes 0.0f internally.
	CHECK_CUDA(TRANSMITTANCE::preprocessGaussians(
		P,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		cov3D_precomp,
		viewmatrix, projmatrix,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		geomState.internal_radii,
		geomState.means2D,
		geomState.depths,
		geomState.cov3D,
		geomState.conic_opacity,
		geomState.ray_planes,
		tile_grid,
		geomState.tiles_touched,
		prefiltered), debug)

	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	int num_rendered = 0;
	if (P > 0)
		CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	duplicateWithKeysSnug << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.conic_opacity,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		geomState.internal_radii,
		width, height,
		tile_grid);
	CHECK_CUDA(, debug)

	const int bit = getHigherMsb(num_tiles);
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(tileState.gaussian_ranges, 0, num_tiles * sizeof(uint2)), debug);
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			tileState.gaussian_ranges);
	CHECK_CUDA(, debug)

	// ---- Point side ------------------------------------------------------
	size_t point_chunk_size = required<PointState>(PN);
	char* point_chunkptr = pointBuffer(point_chunk_size);
	PointState pointState = PointState::fromChunk(point_chunkptr, PN);

	// INVARIANT #1: PointState::point_ts is filled with ||p_cam||.
	CHECK_CUDA(TRANSMITTANCE::preprocessPoints(
		PN,
		points3D,
		viewmatrix, projmatrix,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		pointState.points2D,
		pointState.point_ts,
		tile_grid,
		pointState.tiles_touched,
		prefiltered), debug)

	CHECK_CUDA(cub::DeviceScan::InclusiveSum(pointState.scanning_space, pointState.scan_size, pointState.tiles_touched, pointState.point_offsets, PN), debug)

	int num_evaluation = 0;
	if (PN > 0)
		CHECK_CUDA(cudaMemcpy(&num_evaluation, pointState.point_offsets + PN - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	// Hardening (missing in GGGS): nothing to evaluate -> out_transmittance /
	// inside are already zero-initialised by the Python binding.
	if (num_evaluation == 0)
		return num_rendered;

	size_t point_binning_chunk_size = required<BinningState>(num_evaluation);
	char* point_binning_chunkptr = pointBinningBuffer(point_binning_chunk_size);
	BinningState pointBinningState = BinningState::fromChunk(point_binning_chunkptr, num_evaluation);

	CHECK_CUDA(TRANSMITTANCE::createWithKeys(
		PN,
		pointState.points2D,
		pointState.point_offsets,
		pointState.tiles_touched,
		pointBinningState.point_list_keys_unsorted,
		pointBinningState.point_list_unsorted,
		tile_grid), debug)

	// Low 32 bits of point keys are identically zero (tile_id << 32); sort only [32, 32 + bit).
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		pointBinningState.list_sorting_space,
		pointBinningState.sorting_size,
		pointBinningState.point_list_keys_unsorted, pointBinningState.point_list_keys,
		pointBinningState.point_list_unsorted, pointBinningState.point_list,
		num_evaluation, 32, 32 + bit), debug)

	// Mandatory: tiles without any point must have a {0, 0} range, otherwise
	// countPointBatches / the query kernel read uninitialised memory.
	CHECK_CUDA(cudaMemset(tileState.point_ranges, 0, num_tiles * sizeof(uint2)), debug);
	if (num_evaluation > 0)
		identifyTileRanges << <(num_evaluation + 255) / 256, 256 >> > (
			num_evaluation,
			pointBinningState.point_list_keys,
			tileState.point_ranges);
	CHECK_CUDA(, debug)

	CHECK_CUDA(TRANSMITTANCE::countPointBatches(num_tiles, tileState.point_ranges, tileState.tile_rounds), debug)
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(tileState.scanning_space, tileState.scan_size, tileState.tile_rounds, tileState.tile_offsets, num_tiles), debug)

	int num_duplicated_tiles = 0;
	if (num_tiles > 0)
		CHECK_CUDA(cudaMemcpy(&num_duplicated_tiles, tileState.tile_offsets + num_tiles - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);
	if (num_duplicated_tiles == 0)
		return num_rendered;

	size_t dup_tile_chunk_size = required<DuplicatedTileState>(num_duplicated_tiles);
	char* dup_tile_chunkptr = duplicatedTileBuffer(dup_tile_chunk_size);
	DuplicatedTileState duplicatedTileState = DuplicatedTileState::fromChunk(dup_tile_chunkptr, num_duplicated_tiles);

	CHECK_CUDA(TRANSMITTANCE::setBlockId(num_tiles, tileState.tile_offsets, tileState.tile_rounds, duplicatedTileState.tile_id), debug)

	// INVARIANT #4: this kernel uses stochasticSolidFactor from ray_plane.h,
	// just like the continuous median-depth solve in forward.cu.
	CHECK_CUDA(TRANSMITTANCE::evaluate(
		num_duplicated_tiles,
		duplicatedTileState.tile_id,
		tileState.tile_offsets,
		tileState.gaussian_ranges,
		tileState.point_ranges,
		binningState.point_list,
		pointBinningState.point_list,
		width, height,
		pointState.points2D,
		pointState.point_ts,
		geomState.means2D,
		geomState.conic_opacity,
		geomState.ray_planes,
		out_transmittance,
		inside), debug)

	return num_rendered;
}

int CudaRasterizer::Rasterizer::prepareTransmittanceView(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> tileBuffer,
	const int P,
	const int width, int height,
	const float* means3D,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float tan_fovx, float tan_fovy,
	const bool prefiltered,
	bool debug)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	const dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	const int num_tiles = tile_grid.x * tile_grid.y;

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	size_t tile_chunk_size = required<TransmittanceTileState>(num_tiles);
	char* tile_chunkptr = tileBuffer(tile_chunk_size);
	TransmittanceTileState tileState = TransmittanceTileState::fromChunk(tile_chunkptr, num_tiles);

	CHECK_CUDA(TRANSMITTANCE::preprocessGaussians(
		P,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		cov3D_precomp,
		viewmatrix, projmatrix,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		geomState.internal_radii,
		geomState.means2D,
		geomState.depths,
		geomState.cov3D,
		geomState.conic_opacity,
		geomState.ray_planes,
		tile_grid,
		geomState.tiles_touched,
		prefiltered), debug)

	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	int num_rendered = 0;
	if (P > 0)
		CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	duplicateWithKeysSnug << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.conic_opacity,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		geomState.internal_radii,
		width, height,
		tile_grid);
	CHECK_CUDA(, debug)

	const int bit = getHigherMsb(num_tiles);
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(tileState.gaussian_ranges, 0, num_tiles * sizeof(uint2)), debug);
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			tileState.gaussian_ranges);
	CHECK_CUDA(, debug)

	return num_rendered;
}

void CudaRasterizer::Rasterizer::queryTransmittanceView(
	char* geom_buffer,
	char* binning_buffer,
	char* tile_buffer,
	std::function<char* (size_t)> pointBuffer,
	std::function<char* (size_t)> pointBinningBuffer,
	std::function<char* (size_t)> duplicatedTileBuffer,
	const int PN, const int P, const int num_rendered,
	const int width, int height,
	const float* points3D,
	const float* viewmatrix,
	const float* projmatrix,
	const float tan_fovx, float tan_fovy,
	const bool prefiltered,
	float* out_transmittance,
	bool* inside,
	const float early_exit_t,
	bool debug)
{
	if (PN <= 0 || P <= 0)
		return;
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	const dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	const int num_tiles = tile_grid.x * tile_grid.y;
	const int bit = getHigherMsb(num_tiles);

	GeometryState geomState = GeometryState::fromChunk(geom_buffer, P);
	BinningState binningState = BinningState::fromChunk(binning_buffer, num_rendered);
	TransmittanceTileState tileState = TransmittanceTileState::fromChunk(tile_buffer, num_tiles);

	size_t point_chunk_size = required<PointState>(PN);
	char* point_chunkptr = pointBuffer(point_chunk_size);
	PointState pointState = PointState::fromChunk(point_chunkptr, PN);

	CHECK_CUDA(TRANSMITTANCE::preprocessPoints(
		PN,
		points3D,
		viewmatrix, projmatrix,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		pointState.points2D,
		pointState.point_ts,
		tile_grid,
		pointState.tiles_touched,
		prefiltered), debug)

	CHECK_CUDA(cub::DeviceScan::InclusiveSum(pointState.scanning_space, pointState.scan_size, pointState.tiles_touched, pointState.point_offsets, PN), debug)

	int num_evaluation = 0;
	CHECK_CUDA(cudaMemcpy(&num_evaluation, pointState.point_offsets + PN - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);
	if (num_evaluation == 0)
		return;

	size_t point_binning_chunk_size = required<BinningState>(num_evaluation);
	char* point_binning_chunkptr = pointBinningBuffer(point_binning_chunk_size);
	BinningState pointBinningState = BinningState::fromChunk(point_binning_chunkptr, num_evaluation);

	CHECK_CUDA(TRANSMITTANCE::createWithKeys(
		PN,
		pointState.points2D,
		pointState.point_offsets,
		pointState.tiles_touched,
		pointBinningState.point_list_keys_unsorted,
		pointBinningState.point_list_unsorted,
		tile_grid), debug)

	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		pointBinningState.list_sorting_space,
		pointBinningState.sorting_size,
		pointBinningState.point_list_keys_unsorted, pointBinningState.point_list_keys,
		pointBinningState.point_list_unsorted, pointBinningState.point_list,
		num_evaluation, 32, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(tileState.point_ranges, 0, num_tiles * sizeof(uint2)), debug);
	identifyTileRanges << <(num_evaluation + 255) / 256, 256 >> > (
		num_evaluation,
		pointBinningState.point_list_keys,
		tileState.point_ranges);
	CHECK_CUDA(, debug)

	CHECK_CUDA(TRANSMITTANCE::countPointBatches(num_tiles, tileState.point_ranges, tileState.tile_rounds), debug)
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(tileState.scanning_space, tileState.scan_size, tileState.tile_rounds, tileState.tile_offsets, num_tiles), debug)

	int num_duplicated_tiles = 0;
	if (num_tiles > 0)
		CHECK_CUDA(cudaMemcpy(&num_duplicated_tiles, tileState.tile_offsets + num_tiles - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);
	if (num_duplicated_tiles == 0)
		return;

	size_t dup_tile_chunk_size = required<DuplicatedTileState>(num_duplicated_tiles);
	char* dup_tile_chunkptr = duplicatedTileBuffer(dup_tile_chunk_size);
	DuplicatedTileState duplicatedTileState = DuplicatedTileState::fromChunk(dup_tile_chunkptr, num_duplicated_tiles);

	CHECK_CUDA(TRANSMITTANCE::setBlockId(num_tiles, tileState.tile_offsets, tileState.tile_rounds, duplicatedTileState.tile_id), debug)

	CHECK_CUDA(TRANSMITTANCE::evaluate(
		num_duplicated_tiles,
		duplicatedTileState.tile_id,
		tileState.tile_offsets,
		tileState.gaussian_ranges,
		tileState.point_ranges,
		binningState.point_list,
		pointBinningState.point_list,
		width, height,
		pointState.points2D,
		pointState.point_ts,
		geomState.means2D,
		geomState.conic_opacity,
		geomState.ray_planes,
		out_transmittance,
		inside,
		early_exit_t), debug)
}

// Produce necessary gradients for optimization, corresponding
// to forward render pass
void CudaRasterizer::Rasterizer::backward(
	const int P, int D, int M, int R,
	const float* background,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* normals_precomp,
	const float* sh_objs,
	const float* alpha,
	const float* depth,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* dirs,
	const float* campos,
	const float tan_fovx, float tan_fovy,
	const float kernel_size,
	const int* radii,
	char* geom_buffer,
	char* binning_buffer,
	char* img_buffer,
	const float* dL_dpix,
	const float* median_valid,
	const float* dL_dmedian_depth,
	float* dL_dmean2D,
	float* dL_dmean2D_densify,
	float* dL_dconic,
	float* dL_dopacity,
	float* dL_dcolor,
	float* dL_ddepth,
	float* dL_dnormal,
	float* dL_dobjects,
	float* dL_dmean3D,
	float* dL_dxyz_view,
	float* dL_dcov3D,
	float* dL_dsh,
	float* dL_dscale,
	float* dL_drot,
	float* dL_dray_planes,
	float* dL_dray_plane_normals,
	const bool* inside,
	const bool return_median_depth,
	const bool median_depth_opacity_grad,
	const bool median_depth_densify_grad,
	const bool use_analytic_normal,
	bool debug,
	const float* sh_dc,
	const float* sh_rest,
	int M_rest,
	float* dL_dsh_dc,
	float* dL_dsh_rest)
{
	const dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	const dim3 block(BLOCK_X, BLOCK_Y, 1);

	GeometryState geomState = GeometryState::fromChunk(geom_buffer, P);
	BinningState binningState = BinningState::fromChunk(binning_buffer, R);
	ImageState imgState = ImageState::fromChunk(img_buffer, (size_t)width * (size_t)height, (size_t)tile_grid.x * (size_t)tile_grid.y);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	// Compute loss gradients w.r.t. 2D mean position, conic matrix,
	// opacity and RGB of Gaussians from per-pixel loss gradients.
	// If we were given precomputed colors and not SHs, use them.
	const float* color_ptr = (colors_precomp != nullptr) ? colors_precomp : geomState.rgb;
	const float* depth_ptr = geomState.depths;
	const float* normal_ptr = normals_precomp;
	const float* obj_ptr = sh_objs;
	CHECK_CUDA(BACKWARD::render(
		tile_grid,
		block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		background,
		geomState.means2D,
		geomState.means3D,
		geomState.conic_opacity,
		color_ptr,
		depth_ptr,
		normal_ptr,
		obj_ptr,
		dirs,
		alpha,
		depth,
		imgState.accum_alpha,
		imgState.n_contrib,
		dL_dpix,
		(float3*)dL_dmean2D,
		(float3*)dL_dmean2D_densify,
		(float3*)dL_dxyz_view,
		(float4*)dL_dconic,
		dL_dopacity,
		dL_dcolor,
		dL_ddepth,
		dL_dnormal,
		dL_dobjects,
		inside,
		geomState.ray_planes,
		geomState.coefs,
		focal_x, focal_y,
		imgState.max_contrib,
		imgState.median_t,
		imgState.median_dTdt,
		median_valid,
		dL_dmedian_depth,
		(float4*)dL_dray_planes,
		kernel_size,
		return_median_depth,
		median_depth_opacity_grad,
		median_depth_densify_grad,
		use_analytic_normal ? geomState.ray_plane_normals : nullptr,
		(float3*)dL_dray_plane_normals,
		use_analytic_normal,
		(tile_grid.x * tile_grid.y > 0) ? imgState.sorted_tile_ids : nullptr), debug)

	// Take care of the rest of preprocessing. Was the precomputed covariance
	// given to us or a scales/rot pair? If precomputed, pass that. If not,
	// use the one we computed ourselves.
	const float* cov3D_ptr = (cov3D_precomp != nullptr) ? cov3D_precomp : geomState.cov3D;
	CHECK_CUDA(BACKWARD::preprocess(P, D, M,
		(float3*)means3D,
		radii,
		shs,
		geomState.clamped,
		(glm::vec3*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		cov3D_ptr,
		viewmatrix,
		projmatrix,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		(glm::vec3*)campos,
		dirs,
		(float3*)dL_dmean2D,
		dL_dconic,
		(glm::vec3*)dL_dmean3D,
		(float3*)dL_dxyz_view,
		dL_dcolor,
		dL_ddepth,
		dL_dcov3D,
		dL_dsh,
		(glm::vec3*)dL_dscale,
		(glm::vec4*)dL_drot,
		geomState.conic_opacity,
		geomState.coefs,
		kernel_size,
		(const float4*)dL_dray_planes,
		return_median_depth,
		(const float3*)dL_dray_plane_normals,
		use_analytic_normal,
		sh_dc,
		sh_rest,
		M_rest,
		dL_dsh_dc,
		dL_dsh_rest), debug)
}


// Overload forward to calculate gaussian count and important score
// Forward rendering procedure for differentiable rasterization
// of Gaussians.
int CudaRasterizer::Rasterizer::forwardCount(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	const int P, int D, int M,
	const float* background,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* cam_pos,
	const float tan_fovx, float tan_fovy,
	const bool prefiltered,
	float* out_color,
	int* gaussians_count,
	float* important_score,
	int* radii,
	bool debug)

{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Dynamically resize image-based auxiliary buffers during training
	const size_t num_tiles_sz = (size_t)tile_grid.x * (size_t)tile_grid.y;
	size_t img_chunk_size = required<ImageState>((size_t)width * (size_t)height, num_tiles_sz);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, (size_t)width * (size_t)height, num_tiles_sz);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		0.0f,					// kernel_size: legacy behaviour for the f_count paths
		radii,
		geomState.means2D,
		geomState.means3D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		geomState.coefs,
		nullptr,				// ray_planes: median depth not used here
		nullptr,				// ray_plane_normals: analytic normal not used here
		tile_grid,
		geomState.tiles_touched,
		prefiltered
	), debug)

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	// Retrieve total number of Gaussian instances to launch and resize aux buffers
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	// For each instance to be rendered, produce adequate [ tile | depth ] key 
	// and corresponding duplicated Gaussian indices matching FORWARD::preprocess SnugBox count
	duplicateWithKeysSnug << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.conic_opacity,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		radii,
		width, height,
		tile_grid)
	CHECK_CUDA(, debug)

	int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	// Sort complete list of (duplicated) Gaussian indices by keys
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

	// Identify start and end of per-tile workloads in sorted list
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges);
	CHECK_CUDA(, debug)

	// Let each tile blend its range of Gaussians independently in parallel
	const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	CHECK_CUDA(FORWARD::count_gaussian(
		tile_grid, block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		geomState.means2D,
		feature_ptr,
		geomState.conic_opacity,
		imgState.accum_alpha,
		imgState.n_contrib,
		background,
		gaussians_count,
		important_score,
		out_color), debug)

	return num_rendered;
}


// Overload forward to calculate gaussian count and important score
// Forward rendering procedure for differentiable rasterization
// of Gaussians.
int CudaRasterizer::Rasterizer::forwardVisi(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	const int P, int D, int M,
	const float* background,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* cam_pos,
	const float tan_fovx, float tan_fovy,
	const bool prefiltered,
	float* out_color,
	int* gaussians_count,
	float* important_score,
	int* radii,
	bool debug)

{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Dynamically resize image-based auxiliary buffers during training
	const size_t num_tiles_sz = (size_t)tile_grid.x * (size_t)tile_grid.y;
	size_t img_chunk_size = required<ImageState>((size_t)width * (size_t)height, num_tiles_sz);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, (size_t)width * (size_t)height, num_tiles_sz);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		0.0f,					// kernel_size: legacy behaviour for the f_count paths
		radii,
		geomState.means2D,
		geomState.means3D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		geomState.coefs,
		nullptr,				// ray_planes: median depth not used here
		nullptr,				// ray_plane_normals: analytic normal not used here
		tile_grid,
		geomState.tiles_touched,
		prefiltered
	), debug)

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	// Retrieve total number of Gaussian instances to launch and resize aux buffers
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	// For each instance to be rendered, produce adequate [ tile | depth ] key 
	// and corresponding duplicated Gaussian indices matching FORWARD::preprocess SnugBox count
	duplicateWithKeysSnug << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.conic_opacity,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		radii,
		width, height,
		tile_grid)
	CHECK_CUDA(, debug)

	int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	// Sort complete list of (duplicated) Gaussian indices by keys
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

	// Identify start and end of per-tile workloads in sorted list
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges);
	CHECK_CUDA(, debug)

	// Let each tile blend its range of Gaussians independently in parallel
	const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	CHECK_CUDA(FORWARD::visi_gaussian(
		tile_grid, block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		geomState.means2D,
		feature_ptr,
		geomState.conic_opacity,
		imgState.accum_alpha,
		imgState.n_contrib,
		background,
		gaussians_count,
		important_score,
		out_color), debug)

	return num_rendered;
}


// Overload forward to calculate gaussian count and important score
// Forward rendering procedure for differentiable rasterization
// of Gaussians.
int CudaRasterizer::Rasterizer::forwardVisiAcc(
	std::function<char* (size_t)> geometryBuffer,
	std::function<char* (size_t)> binningBuffer,
	std::function<char* (size_t)> imageBuffer,
	const int P, int D, int M,
	const int width, int height,
	const float* means3D,
	const float* shs,
	const float* colors_precomp,
	const float* opacities,
	const float* scales,
	const float scale_modifier,
	const float* rotations,
	const float* cov3D_precomp,
	const float* viewmatrix,
	const float* projmatrix,
	const float* cam_pos,
	const float tan_fovx, float tan_fovy,
	const bool prefiltered,
	int* gaussians_count,
	int* radii,
	bool debug)

{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	size_t chunk_size = required<GeometryState>(P);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P);

	if (radii == nullptr)
	{
		radii = geomState.internal_radii;
	}

	dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
	dim3 block(BLOCK_X, BLOCK_Y, 1);

	// Dynamically resize image-based auxiliary buffers during training
	const size_t num_tiles_sz = (size_t)tile_grid.x * (size_t)tile_grid.y;
	size_t img_chunk_size = required<ImageState>((size_t)width * (size_t)height, num_tiles_sz);
	char* img_chunkptr = imageBuffer(img_chunk_size);
	ImageState imgState = ImageState::fromChunk(img_chunkptr, (size_t)width * (size_t)height, num_tiles_sz);

	if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
	{
		throw std::runtime_error("For non-RGB, provide precomputed Gaussian colors!");
	}

	// Run preprocessing per-Gaussian (transformation, bounding, conversion of SHs to RGB)
	CHECK_CUDA(FORWARD::preprocess(
		P, D, M,
		means3D,
		(glm::vec3*)scales,
		scale_modifier,
		(glm::vec4*)rotations,
		opacities,
		shs,
		geomState.clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix, projmatrix,
		(glm::vec3*)cam_pos,
		width, height,
		focal_x, focal_y,
		tan_fovx, tan_fovy,
		0.0f,					// kernel_size: legacy behaviour for the f_count paths
		radii,
		geomState.means2D,
		geomState.means3D,
		geomState.depths,
		geomState.cov3D,
		geomState.rgb,
		geomState.conic_opacity,
		geomState.coefs,
		nullptr,				// ray_planes: median depth not used here
		nullptr,				// ray_plane_normals: analytic normal not used here
		tile_grid,
		geomState.tiles_touched,
		prefiltered
	), debug)

	// Compute prefix sum over full list of touched tile counts by Gaussians
	// E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
	CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

	// Retrieve total number of Gaussian instances to launch and resize aux buffers
	int num_rendered;
	CHECK_CUDA(cudaMemcpy(&num_rendered, geomState.point_offsets + P - 1, sizeof(int), cudaMemcpyDeviceToHost), debug);

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	// For each instance to be rendered, produce adequate [ tile | depth ] key 
	// and corresponding duplicated Gaussian indices matching FORWARD::preprocess SnugBox count
	duplicateWithKeysSnug << <(P + 255) / 256, 256 >> > (
		P,
		geomState.means2D,
		geomState.conic_opacity,
		geomState.depths,
		geomState.point_offsets,
		binningState.point_list_keys_unsorted,
		binningState.point_list_unsorted,
		radii,
		width, height,
		tile_grid)
	CHECK_CUDA(, debug)

	int bit = getHigherMsb(tile_grid.x * tile_grid.y);

	// Sort complete list of (duplicated) Gaussian indices by keys
	CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit), debug)

	CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

	// Identify start and end of per-tile workloads in sorted list
	if (num_rendered > 0)
		identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
			num_rendered,
			binningState.point_list_keys,
			imgState.ranges);
	CHECK_CUDA(, debug)

	// Let each tile blend its range of Gaussians independently in parallel
	// const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;
	CHECK_CUDA(FORWARD::visi_gaussian_acc(
		tile_grid, block,
		imgState.ranges,
		binningState.point_list,
		width, height,
		geomState.means2D,
		geomState.conic_opacity,
		gaussians_count), debug)

	return num_rendered;
}
