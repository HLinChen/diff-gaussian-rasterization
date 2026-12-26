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

#ifndef CUDA_RASTERIZER_AUXILIARY_H_INCLUDED
#define CUDA_RASTERIZER_AUXILIARY_H_INCLUDED

#include "config.h"
#include "stdio.h"

#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define NUM_WARPS (BLOCK_SIZE/32)

#define DEPTH_OFFSET 3
#define NORMAL_OFFSET 4
#define ALPHA_OFFSET 7
#define OBJECT_OFFSET 8
#define DISTORTION_OFFSET 10
#define DEPTH2_OFFSET 10
#define OUTPUT_CHANNELS 3 + 1 + 3 + 1 + NUM_OBJECTS + NUM_DIST + NUM_DEPTH2 // RGB + depth + normal + alpha+ object ids + distortion 

// distortion helper macros (FP32 literals avoid innermost-loop F2D + DSETP)
#define NEAR_PLANE 0.2f
#define FAR_PLANE 100.0f
#define DETACH_WEIGHT 1

// Spherical harmonics coefficients
__device__ const float SH_C0 = 0.28209479177387814f;
__device__ const float SH_C1 = 0.4886025119029199f;
__device__ const float SH_C2[] = {
	1.0925484305920792f,
	-1.0925484305920792f,
	0.31539156525252005f,
	-1.0925484305920792f,
	0.5462742152960396f
};
__device__ const float SH_C3[] = {
	-0.5900435899266435f,
	2.890611442640554f,
	-0.4570457994644658f,
	0.3731763325901154f,
	-0.4570457994644658f,
	1.445305721320277f,
	-0.5900435899266435f
};

__forceinline__ __device__ float ndc2Pix(float v, int S)
{
	return ((v + 1.0) * S - 1.0) * 0.5;
}

__forceinline__ __device__ void getRect(const float2 p, int max_radius, uint2& rect_min, uint2& rect_max, dim3 grid)
{
	rect_min = {
		min(grid.x, max((int)0, (int)((p.x - max_radius) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y - max_radius) / BLOCK_Y)))
	};
	rect_max = {
		min(grid.x, max((int)0, (int)((p.x + max_radius + BLOCK_X - 1) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y + max_radius + BLOCK_Y - 1) / BLOCK_Y)))
	};
}

// Exact conservative tile rectangle + tau_safe for SnugBox ellipse-tile culling.
// Uses legacy getRect(p, max_radius) as the outer candidate box (avoiding A*C - B*B
// catastrophic cancellation on high-aspect-ratio thin surfels) and relies on
// tileHitsGaussian(Q_min <= tau_safe) to prune empty tiles bit-identically.
__forceinline__ __device__ void computeAnisoTileRect(
	const float2 p, const float4 con_o, const int max_radius, const dim3 grid,
	uint2& rect_min, uint2& rect_max, float& tau_safe)
{
	const float op_eff = con_o.w;
	const float tau = fmaxf(0.0f, logf(255.0f * op_eff));
	// +1e-3f safety margin prevents FP32 rounding from ever falsely culling a boundary pixel.
	tau_safe = tau + 1e-3f;
	getRect(p, max_radius, rect_min, rect_max, grid);
}

// Exact closed-form test of whether the 2D Gaussian level-set Q(dx, dy) <= tau_safe
// intersects the integer pixel box of tile (tx, ty) in [0, W-1] x [0, H-1].
// Strictly conservative (+1e-3f margin): any tile returning false has alpha < 1/255
// on every pixel of the tile, so skipping it is bitwise identical in forward & backward.
__forceinline__ __device__ bool tileHitsGaussian(
	const float2 p, const float4 con_o,
	int tx, int ty, int W, int H, float tau_safe)
{
	const int x0 = tx * BLOCK_X;
	const int y0 = ty * BLOCK_Y;
	const int x1 = min(x0 + BLOCK_X - 1, W - 1);
	const int y1 = min(y0 + BLOCK_Y - 1, H - 1);
	if (x0 > x1 || y0 > y1)
		return false;

	// d = p - pix; dx in [p.x - x1, p.x - x0], dy in [p.y - y1, p.y - y0]
	const float dx0 = p.x - (float)x1;
	const float dx1 = p.x - (float)x0;
	const float dy0 = p.y - (float)y1;
	const float dy1 = p.y - (float)y0;

	// Center inside tile pixel box => Q(0, 0) = 0 <= tau_safe.
	if (dx0 <= 0.0f && 0.0f <= dx1 && dy0 <= 0.0f && 0.0f <= dy1)
		return true;

	const float A = con_o.x;
	const float B = con_o.y;
	const float C = con_o.z;
	if (!(A > 0.0f && C > 0.0f))
		return true;
	const float invA = 1.0f / A;
	const float invC = 1.0f / C;

	auto evalQ = [A, B, C](float dx, float dy) -> float {
		return 0.5f * (A * dx * dx + C * dy * dy) + B * dx * dy;
	};

	const float x_opt0 = fminf(fmaxf(-B * dy0 * invA, dx0), dx1);
	const float x_opt1 = fminf(fmaxf(-B * dy1 * invA, dx0), dx1);
	const float y_opt0 = fminf(fmaxf(-B * dx0 * invC, dy0), dy1);
	const float y_opt1 = fminf(fmaxf(-B * dx1 * invC, dy0), dy1);

	const float q_min = fminf(
		fminf(evalQ(x_opt0, dy0), evalQ(x_opt1, dy1)),
		fminf(evalQ(dx0, y_opt0), evalQ(dx1, y_opt1)));
	return q_min <= tau_safe;
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
	};
	return transformed;
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* matrix)
{
	float4 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
		matrix[3] * p.x + matrix[7] * p.y + matrix[11] * p.z + matrix[15]
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z,
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z,
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
		matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z,
		matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float dnormvdz(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);
	float dnormvdz = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdz;
}

__forceinline__ __device__ float3 dnormvdv(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

	float3 dnormvdv;
	dnormvdv.x = ((+sum2 - v.x * v.x) * dv.x - v.y * v.x * dv.y - v.z * v.x * dv.z) * invsum32;
	dnormvdv.y = (-v.x * v.y * dv.x + (sum2 - v.y * v.y) * dv.y - v.z * v.y * dv.z) * invsum32;
	dnormvdv.z = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float4 dnormvdv(float4 v, float4 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

	float4 vdv = { v.x * dv.x, v.y * dv.y, v.z * dv.z, v.w * dv.w };
	float vdv_sum = vdv.x + vdv.y + vdv.z + vdv.w;
	float4 dnormvdv;
	dnormvdv.x = ((sum2 - v.x * v.x) * dv.x - v.x * (vdv_sum - vdv.x)) * invsum32;
	dnormvdv.y = ((sum2 - v.y * v.y) * dv.y - v.y * (vdv_sum - vdv.y)) * invsum32;
	dnormvdv.z = ((sum2 - v.z * v.z) * dv.z - v.z * (vdv_sum - vdv.z)) * invsum32;
	dnormvdv.w = ((sum2 - v.w * v.w) * dv.w - v.w * (vdv_sum - vdv.w)) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float sigmoid(float x)
{
	return 1.0f / (1.0f + expf(-x));
}

__forceinline__ __device__ bool in_frustum(int idx,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool prefiltered,
	float3& p_view)
{
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };

	// Bring points to screen space
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
	p_view = transformPoint4x3(p_orig, viewmatrix);
	
	if (p_view.z <= 0.2f)
	{
		if (prefiltered)
		{
			printf("Point is filtered although prefiltered is set. This shouldn't happen!");
			__trap();
		}
		return false;
	}
	return true;
}



#define CHECK_CUDA(A, debug) \
A; if(debug) { \
auto ret = cudaDeviceSynchronize(); \
if (ret != cudaSuccess) { \
std::cerr << "\n[CUDA ERROR] in " << __FILE__ << "\nLine " << __LINE__ << ": " << cudaGetErrorString(ret); \
throw std::runtime_error(cudaGetErrorString(ret)); \
} \
}


// ------------------------ FLOAT3/4 UTILS ------------------------
__forceinline__ __device__ float index(const float3 &v, int idx) {
    // 通过switch语句来根据索引访问对应的成员
    switch(idx) {
        case 0: return v.x;
        case 1: return v.y;
        case 2: return v.z;
        default: return 0; // 如果索引无效，返回0或其他错误码
    }
}

__forceinline__ __device__ float dot(float* a, float3 b) {
    return a[0] * b.x + a[1] * b.y + a[2] * b.z;
}

__forceinline__ __device__ float dot(float3 a, float* b) {
    return a.x * b[0] + a.y * b[1] + a.z * b[2];
}

__forceinline__ __device__ float dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__forceinline__ __device__ float3 operator+(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__forceinline__ __device__ float3 operator-(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__forceinline__ __device__ float4 operator+(const float4& a, const float4& b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// scaler * vector
__forceinline__ __device__ float3 operator*(const float a, const float3& b) {
    return make_float3(a * b.x, a * b.y, a * b.z);
}

__forceinline__ __device__ float3 operator*(const float3& a, const float b) {
    return make_float3(a.x * b, a.y * b, a.z * b);
}

__forceinline__ __device__ float4 operator*(const float a, const float4& b) {
    return make_float4(a * b.x, a * b.y, a * b.z, a * b.w);
}

__forceinline__ __device__ float4 operator*(const float4& a, const float b) {

    return make_float4(a.x * b, a.y * b, a.z * b, a.w * b);
}

__forceinline__ __device__ float3 operator*(const float3& a, const float3& b) {
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__forceinline__ __device__ float3 operator/(const float a, const float3 b) {
    return make_float3(a / b.x, a / b.y, a / b.z);
}

__forceinline__ __device__ float3 operator/(const float3& a, const float b) {
    return make_float3(a.x / b, a.y / b, a.z / b);
}

__forceinline__ __device__ float3 min(const float3& a, const float limit) {
    return make_float3(min(a.x, limit), min(a.y, limit), min(a.z, limit));
}

__forceinline__ __device__ float intersect(
	const float3& x,
	const float3& n,
	const float3& d)
{
	const float t = dot(n, x) / dot(n, d);
	float p_z = t * d.z;

	return p_z;
}

// NOTE: the include guard used to close right after CHECK_CUDA, leaving the
// helpers above unguarded.  It now wraps the whole file so that auxiliary.h can
// safely be included more than once per translation unit (ray_plane.h does).
#endif
