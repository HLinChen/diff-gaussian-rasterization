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
#include <climits>
#include <stdexcept>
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

// Saturate at the first unsupported count. Checking only the final uint32
// sum would miss a wrap past 2^32 before allocating the duplicate list.
struct CheckedTileSum
{
	__host__ __device__ uint32_t operator()(uint32_t a, uint32_t b) const
	{
		const uint32_t sum = a + b;
		return sum < a || sum > INT_MAX ? 0x80000000u : sum;
	}
};

// CHECK_CUDA only synchronizes in debug mode. Never ignore an API error
// (in particular a rejected scan/sort) and consume uninitialized output.
static void checkTransmittance(cudaError_t status)
{
	if (status != cudaSuccess)
		throw std::runtime_error(std::string("Transmittance: ") + cudaGetErrorString(status));
}

CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(char*& chunk, size_t P, bool transmittance)
{
	GeometryState geom{};
	obtain(chunk, geom.depths, P, 128);
	obtain(chunk, geom.clamped, P * 3, 128);
	obtain(chunk, geom.internal_radii, P, 128);
	obtain(chunk, geom.means2D, P, 128);
	obtain(chunk, geom.means3D, P, 128);
	obtain(chunk, geom.cov3D, P * 6, 128);
	obtain(chunk, geom.conic_opacity, P, 128);
	obtain(chunk, geom.rgb, P * 3, 128);
	obtain(chunk, geom.tiles_touched, P, 128);
	if (transmittance)
		checkTransmittance(cub::DeviceScan::InclusiveScan(nullptr, geom.scan_size,
			geom.tiles_touched, geom.tiles_touched, CheckedTileSum{}, static_cast<int>(P)));
	else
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

// Cache the layout decision for the lifetime of saved autograd buffers.
static size_t bitmapTiles(size_t num_tiles)
{
	static const bool enabled = [] {
		const char* flag = std::getenv("VCR_GLOBAL_WARP_BMP");
		return !flag || flag[0] != '0';
	}();
	return enabled ? num_tiles : 0;
}

CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(char*& chunk, size_t P, size_t bitmap_tiles)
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
	if (bitmap_tiles)
	{
		// One padding slot per original tile covers any partial final word.
		const size_t total_bmp_words = (P >> 5) + bitmap_tiles + 2;
		obtain(chunk, binning.warp_hit_bmp, total_bmp_words * NUM_WARPS, 128);
		obtain(chunk, binning.warp_med_bwd_bmp, total_bmp_words * NUM_WARPS, 128);
	}
	return binning;
}

CudaRasterizer::PointState CudaRasterizer::PointState::fromChunk(char*& chunk, size_t P, size_t tiles)
{
	PointState points;
	obtain(chunk, points.point_ts, P, 128);
	obtain(chunk, points.points2D, P, 128);
	obtain(chunk, points.keys_in, P, 128);
	obtain(chunk, points.keys, P, 128);
	obtain(chunk, points.ids_in, P, 128);
	obtain(chunk, points.ids, P, 128);
	obtain(chunk, points.point_ranges, tiles, 128);
	obtain(chunk, points.tile_rounds, tiles, 128);
	obtain(chunk, points.tile_offsets, tiles, 128);
	return points;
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

	const size_t bitmap_tiles = bitmapTiles(num_tiles_sz);
	size_t binning_chunk_size = required<BinningState>(num_rendered, bitmap_tiles);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered, bitmap_tiles);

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
	uint32_t* tile_order = num_tiles > 0 ? imgState.sorted_tile_ids : nullptr;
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
		imgState.accum_alpha,
		imgState.n_contrib,
		imgState.max_contrib,
		background,
		out_color,
		imgState.median_t,
		inside,
		return_median_depth,
		use_analytic_normal,
		geo_only,
		tile_order,
		binningState.warp_hit_bmp), debug);

	// The first sort left an identity permutation in tile_ids_unsorted.
	// Reuse it and the same full-width radix scratch for the visible prefix.
	const char* resort = std::getenv("VCR_LPT_RESORT");
	const bool resort_tiles = resort && resort[0] != '0';
	if (tile_order != nullptr && num_tiles > 0 && resort_tiles && (return_median_depth || !geo_only))
	{
		CHECK_CUDA(cub::DeviceRadixSort::SortPairsDescending(
			imgState.tile_sort_space, imgState.tile_sort_size,
			imgState.max_contrib, imgState.tile_keys_sorted,
			imgState.tile_ids_unsorted, tile_order, num_tiles), debug);
	}

	if (return_median_depth)
	{
		CHECK_CUDA(FORWARD::medianDepth(
			tile_grid, block, imgState.ranges, binningState.point_list,
			width, height, geomState.means2D, dirs, geomState.conic_opacity,
			geomState.ray_planes, focal_x, focal_y, imgState.accum_alpha,
			imgState.n_contrib, imgState.max_contrib, out_median_depth,
			out_median_valid, imgState.median_t, imgState.median_dTdt,
			tile_order, geo_only, binningState.warp_hit_bmp,
			geo_only ? nullptr : binningState.warp_med_bwd_bmp), debug);
	}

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
	bool debug, cudaStream_t stream)
{
	char *geom = nullptr, *bins = nullptr, *tiles = nullptr;
	const int rendered = prepareTransmittanceView(
		[&](size_t n) { return geom = geometryBuffer(n); },
		[&](size_t n) { return bins = binningBuffer(n); },
		[&](size_t n) { return tiles = tileBuffer(n); },
		P, width, height, means3D, opacities, scales, scale_modifier, rotations,
		cov3D_precomp, viewmatrix, projmatrix, tan_fovx, tan_fovy, prefiltered, debug, stream);
	queryTransmittanceView(geom, bins, tiles, pointBuffer, pointBinningBuffer, duplicatedTileBuffer,
		PN, P, rendered, width, height, points3D, viewmatrix, projmatrix, tan_fovx, tan_fovy,
		prefiltered, out_transmittance, inside, 0.f, debug, stream);
	return rendered;
}

// Both launches must evaluate the same binary predicate on the same stored
// FP32 inputs. Inlining tileHitsGaussian in two different kernels can change
// FMA contraction at the ellipse boundary and leave holes in the sorted list.
__global__ void binTransmittanceGaussians(
	int P, CudaRasterizer::GeometryState geom, int W, int H, dim3 grid,
	uint64_t* keys = nullptr, uint32_t* ids = nullptr)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= P || geom.internal_radii[i] <= 0) return;

	const bool emit = keys != nullptr;
	const float2 p = geom.means2D[i];
	const float4 conic = geom.conic_opacity[i];
	int radius = geom.internal_radii[i];
	uint2 lo, hi;
	float tau;
	computeAnisoTileRect(p, conic, radius, grid, lo, hi, tau);

	// Count in the original box. Only shrink the second walk if every
	// accepted tile fits, including the margin in tileHitsGaussian.
	uint2 tight_lo = lo, tight_hi = hi;
	uint32_t off = 0, end = 0;
	uint32_t depth = 0;
	if (emit)
	{
		off = i ? geom.point_offsets[i - 1] : 0;
		end = geom.point_offsets[i];
		depth = __float_as_uint(geom.depths[i]);
	}
	else
	{
		radius = geom.tiles_touched[i];
		getRect(p, radius, tight_lo, tight_hi, grid);
	}

	for (uint32_t y = lo.y; y < hi.y; ++y)
	{
		for (uint32_t x = lo.x; x < hi.x; ++x)
		{
			if (!tileHitsGaussian(p, conic, x, y, W, H, tau)) continue;
			if (emit)
			{
				if (off >= end) __trap();
				keys[off] = (uint64_t(y * grid.x + x) << 32) | depth;
				ids[off] = i;
			}
			else if (x < tight_lo.x || x >= tight_hi.x || y < tight_lo.y || y >= tight_hi.y)
				radius = geom.internal_radii[i];
			++off;
		}
	}
	if (!emit)
	{
		geom.tiles_touched[i] = off;
		geom.internal_radii[i] = off ? radius : 0;
	}
	else if (off != end) __trap(); // Never sort an uninitialized key.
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
	bool debug, cudaStream_t stream)
{
	const float focal_y = height / (2.0f * tan_fovy);
	const float focal_x = width / (2.0f * tan_fovx);

	const dim3 tile_grid(1 + (width - 1) / BLOCK_X, 1 + (height - 1) / BLOCK_Y, 1);
	const int num_tiles = tile_grid.x * tile_grid.y;

	size_t chunk_size = required<GeometryState>(P, true);
	char* chunkptr = geometryBuffer(chunk_size);
	GeometryState geomState = GeometryState::fromChunk(chunkptr, P, true);

	auto ranges = reinterpret_cast<uint2*>(tileBuffer(num_tiles * sizeof(uint2)));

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
		prefiltered, stream), debug)

	const int blocks = 1 + (P - 1) / 256;
	binTransmittanceGaussians<<<blocks, 256, 0, stream>>>(P, geomState, width, height, tile_grid);
	CHECK_CUDA(, debug)
	CHECK_CUDA(checkTransmittance(cub::DeviceScan::InclusiveScan(geomState.scanning_space, geomState.scan_size,
		geomState.tiles_touched, geomState.point_offsets, CheckedTileSum{}, P, stream)), debug)

	uint32_t total = 0;
	CHECK_CUDA(checkTransmittance(cudaMemcpyAsync(&total, geomState.point_offsets + P - 1, sizeof(total),
		cudaMemcpyDeviceToHost, stream)), debug);
	CHECK_CUDA(checkTransmittance(cudaStreamSynchronize(stream)), debug);
	if (total > INT_MAX)
		throw std::overflow_error("Transmittance Gaussian/tile count exceeds INT_MAX");
	const int num_rendered = static_cast<int>(total);
	CHECK_CUDA(checkTransmittance(cudaMemsetAsync(ranges, 0, num_tiles * sizeof(uint2), stream)), debug);
	// Empty ranges still give T=1 for in-frustum points.
	if (!num_rendered) return 0;

	size_t binning_chunk_size = required<BinningState>(num_rendered);
	char* binning_chunkptr = binningBuffer(binning_chunk_size);
	BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

	binTransmittanceGaussians<<<blocks, 256, 0, stream>>>(P, geomState, width, height, tile_grid,
		binningState.point_list_keys_unsorted, binningState.point_list_unsorted);
	CHECK_CUDA(, debug)

	const int bit = getHigherMsb(num_tiles);
	CHECK_CUDA(checkTransmittance(cub::DeviceRadixSort::SortPairs(
		binningState.list_sorting_space,
		binningState.sorting_size,
		binningState.point_list_keys_unsorted, binningState.point_list_keys,
		binningState.point_list_unsorted, binningState.point_list,
		num_rendered, 0, 32 + bit, stream)), debug)

	identifyTileRanges<<<1 + (num_rendered - 1) / 256, 256, 0, stream>>>(
		num_rendered, binningState.point_list_keys, ranges);
	CHECK_CUDA(, debug)

	return num_rendered;
}

// Reuse dead preprocessing storage for the original -> compact ID map.
// The sorted list and tile ranges keep their original order, including depth ties.
__global__ void markVisibleRadii(int P, const int* radii, uint32_t* flags)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < P) flags[i] = radii[i] > 0;
}

__global__ void packVisible(int P, const uint32_t* flags, const uint32_t* map,
	const float2* xy, const float4* conic, const float4* planes, CudaRasterizer::CompactGeometry dst)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= P || !flags[i]) return;
	const int j = map[i] - 1;
	dst.xy[j] = xy[i];
	dst.conic[j] = conic[i];
	dst.planes[j] = planes[i];
}

__global__ void remapGaussianList(int count, const uint32_t* src, const uint32_t* map, uint32_t* dst)
{
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i < count) dst[i] = map[src[i]] - 1;
}

int CudaRasterizer::Rasterizer::compactTransmittanceView(
	char* geometry, char* binning, int P, int num_rendered,
	std::function<char* (size_t)> compactGeometry,
	std::function<char* (size_t)> compactList,
	bool debug, cudaStream_t stream)
{
	if (!P || !num_rendered) return 0;
	auto geom = GeometryState::fromChunk(geometry, P, true);
	auto flags = geom.tiles_touched;
	auto map = geom.point_offsets;
	const int blocks = 1 + (P - 1) / 256;
	markVisibleRadii<<<blocks, 256, 0, stream>>>(P, geom.internal_radii, flags);
	CHECK_CUDA(checkTransmittance(cub::DeviceScan::InclusiveScan(geom.scanning_space, geom.scan_size, flags, map, CheckedTileSum{}, P, stream)), debug);
	int visible = 0;
	CHECK_CUDA(checkTransmittance(cudaMemcpyAsync(&visible, map + P - 1, sizeof(int), cudaMemcpyDeviceToHost, stream)), debug);
	CHECK_CUDA(checkTransmittance(cudaStreamSynchronize(stream)), debug);
	auto packed = CompactGeometry::fromBuffer(
		compactGeometry(visible * (sizeof(float2) + 2 * sizeof(float4))), visible);
	auto list = reinterpret_cast<uint32_t*>(compactList(num_rendered * sizeof(uint32_t)));
	packVisible<<<blocks, 256, 0, stream>>>(P, flags, map, geom.means2D, geom.conic_opacity, geom.ray_planes, packed);
	remapGaussianList<<<1 + (num_rendered - 1) / 256, 256, 0, stream>>>(
		num_rendered, reinterpret_cast<const uint32_t*>(binning), map, list);
	CHECK_CUDA(, debug);
	return visible;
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
	bool debug, cudaStream_t stream, int compact_count, TRANSMITTANCE::SignUpdate signs)
{
	if (PN <= 0 || P <= 0 || width <= 0 || height <= 0) return;
	const dim3 grid(1 + (width - 1) / BLOCK_X, 1 + (height - 1) / BLOCK_Y);
	const int num_tiles = grid.x * grid.y;
	// Include the sentinel even when num_tiles is a power of two.
	const int bits = getHigherMsb(num_tiles);

	CompactGeometry gaussians;
	if (compact_count >= 0)
		gaussians = CompactGeometry::fromBuffer(geom_buffer, compact_count);
	else
	{
		const auto geom = GeometryState::fromChunk(geom_buffer, P, true);
		gaussians = {geom.conic_opacity, geom.ray_planes, geom.means2D};
	}
	// point_list is the first field of BinningState and the entire compact list.
	const auto list = reinterpret_cast<const uint32_t*>(binning_buffer);
	const auto ranges = reinterpret_cast<const uint2*>(tile_buffer);

	char* chunk = pointBuffer(required<PointState>(PN, num_tiles));
	auto pts = PointState::fromChunk(chunk, PN, num_tiles);
	CHECK_CUDA(TRANSMITTANCE::preprocessPoints(PN, points3D, viewmatrix, projmatrix,
		width, height, pts.points2D, pts.point_ts, grid, pts.keys_in, pts.ids_in, prefiltered, stream), debug);

	// Sort and scan are sequential on the same stream, so share their scratch.
	size_t sort_bytes = 0, scan_bytes = 0;
	CHECK_CUDA(checkTransmittance(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, pts.keys_in, pts.keys,
		pts.ids_in, pts.ids, PN, 0, bits, stream)), debug);
	CHECK_CUDA(checkTransmittance(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, pts.tile_rounds,
		pts.tile_offsets, num_tiles, stream)), debug);
	char* scratch = pointBinningBuffer(std::max(sort_bytes, scan_bytes));
	CHECK_CUDA(checkTransmittance(cub::DeviceRadixSort::SortPairs(scratch, sort_bytes, pts.keys_in, pts.keys,
		pts.ids_in, pts.ids, PN, 0, bits, stream)), debug);
	CHECK_CUDA(checkTransmittance(cudaMemsetAsync(pts.point_ranges, 0, num_tiles * sizeof(uint2), stream)), debug);
	CHECK_CUDA(TRANSMITTANCE::pointRanges(PN, num_tiles, pts.keys, pts.point_ranges, stream), debug);
	CHECK_CUDA(TRANSMITTANCE::countPointBatches(num_tiles, pts.point_ranges, pts.tile_rounds, stream), debug);
	CHECK_CUDA(checkTransmittance(cub::DeviceScan::InclusiveSum(scratch, scan_bytes, pts.tile_rounds,
		pts.tile_offsets, num_tiles, stream)), debug);

	// At most one partial batch per tile in addition to ceil(PN / 1024).
	constexpr int batch = BLOCK_SIZE * TRANSMITTANCE_SAMPLE_BATCH_SIZE;
	const int batches = 1 + (PN - 1) / batch;
	if (num_tiles > INT_MAX - batches)
		throw std::overflow_error("Transmittance block capacity exceeds INT_MAX");
	const int capacity = batches + num_tiles;
	auto tile_ids = reinterpret_cast<uint32_t*>(duplicatedTileBuffer(capacity * sizeof(uint32_t)));
	CHECK_CUDA(TRANSMITTANCE::setBlockId(num_tiles, pts.tile_offsets, pts.tile_rounds, tile_ids, stream), debug);
	CHECK_CUDA(TRANSMITTANCE::evaluate(capacity, pts.tile_offsets + num_tiles - 1,
		tile_ids, pts.tile_offsets, ranges, pts.point_ranges, list, pts.ids, width, height,
		pts.points2D, pts.point_ts, gaussians.xy, gaussians.conic, gaussians.planes,
		out_transmittance, inside, early_exit_t, signs, stream), debug);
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
	BinningState binningState = BinningState::fromChunk(binning_buffer, R,
		bitmapTiles((size_t)tile_grid.x * tile_grid.y));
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
		(tile_grid.x * tile_grid.y > 0) ? imgState.sorted_tile_ids : nullptr,
		binningState.warp_hit_bmp,
		return_median_depth && FORWARD::useFastMedianSolver() ? binningState.warp_med_bwd_bmp : nullptr), debug)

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
