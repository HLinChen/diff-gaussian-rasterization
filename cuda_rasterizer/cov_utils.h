/*
 * Forward 3D -> 2D covariance helpers.
 *
 * These two functions used to live directly inside `forward.cu`.  They were
 * moved here VERBATIM (bodies unchanged, only `__device__` -> `__forceinline__
 * __device__` so the header can be included by more than one translation unit)
 * so that the forward-only transmittance query in `transmittance.cu` can reuse
 * the *exact same* 2D conic as the render path instead of carrying a private
 * copy that could silently drift.
 *
 * NOTE: `backward.cu` intentionally does NOT include this header - it carries
 * its own, differently-signed `computeCov3D` (the gradient version).
 *
 * CUDA has no cross-translation-unit device linking in this build (no -rdc),
 * which is precisely why these have to be header-inline rather than extern.
 */

#ifndef CUDA_RASTERIZER_COV_UTILS_H_INCLUDED
#define CUDA_RASTERIZER_COV_UTILS_H_INCLUDED

#include "auxiliary.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

// Forward version of the 2D screen-space covariance.
// `kernel_size == 0` keeps the legacy 3DGS "+0.3 px low-pass" behaviour and
// sets `coef = 1`, so the trained render path is bit-for-bit preserved.
// `kernel_size > 0` switches to the Mip-Splatting / GGGS 2D dilation: the
// diagonal is inflated by `kernel_size` and the opacity is rescaled by
// coef = sqrt(det(Sigma) / det(Sigma + kernel_size * I)) so that the total
// integrated opacity of the splat is preserved.
__forceinline__ __device__ float3 computeCov2D(const float3& mean, float focal_x, float focal_y, float tan_fovx, float tan_fovy, const float kernel_size, const float* cov3D, const float* viewmatrix, float& coef)
{
	// The following models the steps outlined by equations 29
	// and 31 in "EWA Splatting" (Zwicker et al., 2002).
	// Additionally considers aspect / scaling of viewport.
	// Transposes used to account for row-/column-major conventions.
	float3 t = transformPoint4x3(mean, viewmatrix);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;

	glm::mat3 J = glm::mat3(
		focal_x / t.z, 0.0f, -(focal_x * t.x) / (t.z * t.z),
		0.0f, focal_y / t.z, -(focal_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	glm::mat3 T = W * J;

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 cov = glm::transpose(T) * glm::transpose(Vrk) * T;

	if (kernel_size > 0.0f)
	{
		// Mip-Splatting style dilation with opacity compensation (as in GGGS).
		const float det_0 = fmaxf(1e-6f, cov[0][0] * cov[1][1] - cov[0][1] * cov[0][1]);
		const float det_1 = fmaxf(1e-6f, (cov[0][0] + kernel_size) * (cov[1][1] + kernel_size) - cov[0][1] * cov[0][1]);
		coef = sqrtf(det_0 / det_1);
		cov[0][0] += kernel_size;
		cov[1][1] += kernel_size;
	}
	else
	{
		// Apply low-pass filter: every Gaussian should be at least
		// one pixel wide/high. Discard 3rd row and column.
		coef = 1.0f;
		cov[0][0] += 0.3f;
		cov[1][1] += 0.3f;
	}
	return { float(cov[0][0]), float(cov[0][1]), float(cov[1][1]) };
}

// Forward method for converting scale and rotation properties of each
// Gaussian to a 3D covariance matrix in world space. Also takes care
// of quaternion normalization.
__forceinline__ __device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
{
	// Create scaling matrix
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	// Normalize quaternion to get valid rotation
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	// Compute rotation matrix from quaternion
	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 M = S * R;

	// Compute 3D world covariance matrix Sigma
	glm::mat3 Sigma = glm::transpose(M) * M;

	// Covariance is symmetric, only store upper right
	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

#endif
