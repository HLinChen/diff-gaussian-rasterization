/*
 * GGGS (Stochastic Solids) 3D Gaussian <-> ray parameterisation.
 *
 * Ported from
 *   GGGS/submodules/diff-gaussian-rasterization/cuda_rasterizer/render_forward.cu
 *   GGGS/submodules/diff-gaussian-rasterization/cuda_rasterizer/auxiliary.h
 *
 * This header is only included by forward.cu / backward.cu.  It deliberately
 * does NOT live in auxiliary.h because auxiliary.h is also included by
 * rasterize_points.cu, which does not pull in glm.
 *
 * Conventions (identical to GGGS):
 *   ray_plane = { px, py, tc, rsigma }
 *     t_peak(d) = px * d.x + py * d.y + tc      with d = (mean_pix - pix)
 *     tc        = || mean_cam ||                (EUCLIDEAN distance, not z!)
 *     rsigma    = 1 / sigma_ray                 (0 == degenerate / "no ball")
 *
 *   The "stochastic solid" transmittance of a single Gaussian along the ray is
 *
 *                 / sqrt(1 - a * g(t))                 t <= t_peak
 *       f(t)   = <
 *                 \ (1 - a) / sqrt(1 - a * g(t))       t >  t_peak
 *
 *   with g(t) = exp(-0.5 * ((t - t_peak) * rsigma)^2).  f(-inf) = 1,
 *   f(t_peak) = sqrt(1 - a) (continuous) and f(+inf) = 1 - a, i.e. it smoothly
 *   interpolates the discrete alpha-compositing transmittance.
 *   T(t) = prod_i f_i(t) is ORDER INDEPENDENT.
 */

#ifndef CUDA_RASTERIZER_RAY_PLANE_H_INCLUDED
#define CUDA_RASTERIZER_RAY_PLANE_H_INCLUDED

#include "config.h"
#include "auxiliary.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

// ---------------------------------------------------------------------------
// Symmetric real eigen-decomposition (needed for the cov3D_precomp path).
// Verbatim from GGGS' auxiliary.h (itself a hardened copy of glm/gtx/pca.inl).
// ---------------------------------------------------------------------------
namespace glm_modification
{
	template <typename genType>
	__forceinline__ __device__ bool equal(genType const& x, genType const& y, genType const& epsilon)
	{
		return abs(x - y) <= epsilon;
	}

	template <typename T>
	__forceinline__ __device__ static T transferSign(T const& v, T const& s)
	{
		return ((s) >= 0 ? glm::abs(v) : -glm::abs(v));
	}

	template <typename T>
	__forceinline__ __device__ static T pythag(T const& a, T const& b)
	{
		static const T epsilon = static_cast<T>(0.0000001);
		T absa = glm::abs(a);
		T absb = glm::abs(b);
		if (absa > absb) {
			absb /= absa;
			absb *= absb;
			return absa * glm::sqrt(static_cast<T>(1) + absb);
		}
		if (glm_modification::equal<T>(absb, 0, epsilon))
			return static_cast<T>(0);
		absa /= absb;
		absa *= absa;
		return absb * glm::sqrt(static_cast<T>(1) + absa);
	}

	template <glm::length_t D, typename T, glm::qualifier Q>
	__forceinline__ __device__ unsigned int findEigenvaluesSymReal(
		glm::mat<D, D, T, Q> const& covarMat,
		glm::vec<D, T, Q>& outEigenvalues,
		glm::mat<D, D, T, Q>& outEigenvectors)
	{
		T a[D * D]; // matrix -- input and workspace for algorithm (will be changed inplace)
		T d[D];     // diagonal elements
		T e[D];     // off-diagonal elements

		for (glm::length_t r = 0; r < D; r++)
			for (glm::length_t c = 0; c < D; c++)
				a[(r)*D + (c)] = covarMat[c][r];

		// 1. Householder reduction.
		glm::length_t l, k, j, i;
		T scale, hh, h, g, f;
		static const T epsilon = static_cast<T>(0.0000001);

		for (i = D; i >= 2; i--) {
			l = i - 1;
			h = scale = 0;
			if (l > 1) {
				for (k = 1; k <= l; k++) {
					scale += glm::abs(a[(i - 1) * D + (k - 1)]);
				}
				if (glm_modification::equal<T>(scale, 0, epsilon)) {
					e[i - 1] = a[(i - 1) * D + (l - 1)];
				} else {
					for (k = 1; k <= l; k++) {
						a[(i - 1) * D + (k - 1)] /= scale;
						h += a[(i - 1) * D + (k - 1)] * a[(i - 1) * D + (k - 1)];
					}
					f = a[(i - 1) * D + (l - 1)];
					g = ((f >= 0) ? -glm::sqrt(h) : glm::sqrt(h));
					e[i - 1] = scale * g;
					h -= f * g;
					a[(i - 1) * D + (l - 1)] = f - g;
					f = 0;
					for (j = 1; j <= l; j++) {
						a[(j - 1) * D + (i - 1)] = a[(i - 1) * D + (j - 1)] / h;
						g = 0;
						for (k = 1; k <= j; k++) {
							g += a[(j - 1) * D + (k - 1)] * a[(i - 1) * D + (k - 1)];
						}
						for (k = j + 1; k <= l; k++) {
							g += a[(k - 1) * D + (j - 1)] * a[(i - 1) * D + (k - 1)];
						}
						e[j - 1] = g / h;
						f += e[j - 1] * a[(i - 1) * D + (j - 1)];
					}
					hh = f / (h + h);
					for (j = 1; j <= l; j++) {
						f = a[(i - 1) * D + (j - 1)];
						e[j - 1] = g = e[j - 1] - hh * f;
						for (k = 1; k <= j; k++) {
							a[(j - 1) * D + (k - 1)] -= (f * e[k - 1] + g * a[(i - 1) * D + (k - 1)]);
						}
					}
				}
			} else {
				e[i - 1] = a[(i - 1) * D + (l - 1)];
			}
			d[i - 1] = h;
		}
		d[0] = 0;
		e[0] = 0;
		for (i = 1; i <= D; i++) {
			l = i - 1;
			if (!glm_modification::equal<T>(d[i - 1], 0, epsilon)) {
				for (j = 1; j <= l; j++) {
					g = 0;
					for (k = 1; k <= l; k++) {
						g += a[(i - 1) * D + (k - 1)] * a[(k - 1) * D + (j - 1)];
					}
					for (k = 1; k <= l; k++) {
						a[(k - 1) * D + (j - 1)] -= g * a[(k - 1) * D + (i - 1)];
					}
				}
			}
			d[i - 1] = a[(i - 1) * D + (i - 1)];
			a[(i - 1) * D + (i - 1)] = 1;
			for (j = 1; j <= l; j++) {
				a[(j - 1) * D + (i - 1)] = a[(i - 1) * D + (j - 1)] = 0;
			}
		}

		// 2. Calculation of eigenvalues and eigenvectors (QL algorithm)
		glm::length_t m, iter;
		T s, r, p, dd, c, b;
		const glm::length_t MAX_ITER = 30;

		for (i = 2; i <= D; i++) {
			e[i - 2] = e[i - 1];
		}
		e[D - 1] = 0;

		for (l = 1; l <= D; l++) {
			iter = 0;
			do {
				for (m = l; m <= D - 1; m++) {
					dd = glm::abs(d[m - 1]) + glm::abs(d[m - 1 + 1]);
					if (glm_modification::equal<T>(glm::abs(e[m - 1]), 0, epsilon))
						break;
				}
				if (m != l) {
					if (iter++ == MAX_ITER) {
						return 0; // Too many iterations in FindEigenvalues
					}
					g = (d[l - 1 + 1] - d[l - 1]) / (2 * e[l - 1]);
					r = pythag<T>(g, 1);
					g = d[m - 1] - d[l - 1] + e[l - 1] / (g + transferSign(r, g));
					s = c = 1;
					p = 0;
					for (i = m - 1; i >= l; i--) {
						f = s * e[i - 1];
						b = c * e[i - 1];
						e[i - 1 + 1] = r = pythag(f, g);
						if (glm_modification::equal<T>(r, 0, epsilon)) {
							d[i - 1 + 1] -= p;
							e[m - 1] = 0;
							break;
						}
						s = f / r;
						c = g / r;
						g = d[i - 1 + 1] - p;
						r = (d[i - 1] - g) * s + 2 * c * b;
						d[i - 1 + 1] = g + (p = s * r);
						g = c * r - b;
						for (k = 1; k <= D; k++) {
							f = a[(k - 1) * D + (i - 1 + 1)];
							a[(k - 1) * D + (i - 1 + 1)] = s * a[(k - 1) * D + (i - 1)] + c * f;
							a[(k - 1) * D + (i - 1)] = c * a[(k - 1) * D + (i - 1)] - s * f;
						}
					}
					if (glm_modification::equal<T>(r, 0, epsilon) && (i >= l))
						continue;
					d[l - 1] -= p;
					e[l - 1] = g;
					e[m - 1] = 0;
				}
			} while (m != l);
		}

		// 3. output
		for (i = 0; i < D; i++)
			outEigenvalues[i] = d[i];
		for (i = 0; i < D; i++)
			for (j = 0; j < D; j++)
				outEigenvectors[i][j] = a[(j)*D + (i)];

		return D;
	}
} // namespace glm_modification

__forceinline__ __device__ unsigned int findMinFromTriple(const glm::vec3& v)
{
	unsigned int idx = 0;
	float min_val = v[0];
	if (v[1] < min_val) { min_val = v[1]; idx = 1; }
	if (v[2] < min_val) { idx = 2; }
	return idx;
}

// Rotation matrix from a (normalised) quaternion, identical layout to
// forward.cu::computeCov3D / backward.cu::computeCov3D.
__forceinline__ __device__ glm::mat3 quatToMat3(const glm::vec4& q)
{
	const float r = q.x;
	const float x = q.y;
	const float y = q.z;
	const float z = q.w;
	return glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y));
}

// Camera-space inverse covariance of a Gaussian.
//  - If `scale`/`rotation` are given it is built analytically from S^-1 * R * W
//    (always well conditioned thanks to the MEDIAN_MIN_SCALE clamp).
//  - Otherwise it is built from the precomputed 3D covariance via an
//    eigen-decomposition; a rank-deficient covariance falls back to the
//    outer product of the smallest eigenvector ("not well conditioned").
__forceinline__ __device__ bool rayCovCamInv(
	const float* cov3D,
	const float* viewmatrix,
	const glm::vec3* scale,
	const glm::vec4* rotation,
	const float mod,
	glm::mat3& cov_cam_inv)
{
	const glm::mat3 W = glm::mat3(
		viewmatrix[0], viewmatrix[4], viewmatrix[8],
		viewmatrix[1], viewmatrix[5], viewmatrix[9],
		viewmatrix[2], viewmatrix[6], viewmatrix[10]);

	if (scale != nullptr)
	{
		// Clamp the scales BEFORE inverting them: a (near) zero scale would
		// otherwise produce inf in S_inv and NaN downstream.
		glm::mat3 S_inv = glm::mat3(1.0f);
		S_inv[0][0] = 1.0f / fmaxf(fabsf(mod * scale->x), MEDIAN_MIN_SCALE);
		S_inv[1][1] = 1.0f / fmaxf(fabsf(mod * scale->y), MEDIAN_MIN_SCALE);
		S_inv[2][2] = 1.0f / fmaxf(fabsf(mod * scale->z), MEDIAN_MIN_SCALE);

		const glm::mat3 R = quatToMat3(*rotation);
		const glm::mat3 M_inv = S_inv * R * W;
		cov_cam_inv = glm::transpose(M_inv) * M_inv;
		return true;
	}

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 Vrk_eigen_vector;
	glm::vec3 Vrk_eigen_value;
	glm_modification::findEigenvaluesSymReal(Vrk, Vrk_eigen_value, Vrk_eigen_vector);

	const unsigned int min_id = findMinFromTriple(Vrk_eigen_value);
	const bool well_conditioned = Vrk_eigen_value[min_id] > 1E-8f;

	glm::mat3 Vrk_inv;
	if (well_conditioned)
	{
		const glm::mat3 diag = glm::mat3(
			1.f / Vrk_eigen_value[0], 0, 0,
			0, 1.f / Vrk_eigen_value[1], 0,
			0, 0, 1.f / Vrk_eigen_value[2]);
		Vrk_inv = Vrk_eigen_vector * diag * glm::transpose(Vrk_eigen_vector);
	}
	else
	{
		const glm::vec3 eigenvector_min = Vrk_eigen_vector[min_id];
		Vrk_inv = glm::outerProduct(eigenvector_min, eigenvector_min);
	}
	cov_cam_inv = glm::transpose(W) * Vrk_inv * W;
	return well_conditioned;
}

// Forward: compute ray_plane = { px, py, tc, rsigma } for one Gaussian, and -
// when `normal != nullptr` - the GGGS ANALYTIC RAY-PLANE NORMAL derived from
// the very same ray parameterisation (GGGS render_forward.cu:232-240).
//
// FRAME / SIGN CONVENTION of `*normal` (see also forward.cu):
//   * CAMERA space (the same frame as `points_xyz_view` and `dirs`, i.e. the
//     frame in which auxiliary.h::intersect() is evaluated and in which
//     outmap[NORMAL_OFFSET ..] is accumulated).
//   * unit length.
//   * CAMERA FACING: for a Gaussian whose ray plane is flat (plane ~ 0) the
//     result degenerates to -t / ||t||, i.e. it points from the Gaussian back
//     towards the camera origin (n . view_dir < 0, n.z < 0 in front of the
//     camera).  This is exactly GGGS' own out_normal convention.
//
// Returns `well_conditioned` (false => rsigma == 0 => the Gaussian behaves as a
// hard step along the ray instead of a smooth "ball").
__forceinline__ __device__ bool computeRayPlane(
	const float3& mean,
	const float focal_x, const float focal_y,
	const float tan_fovx, const float tan_fovy,
	const float* cov3D,
	const float* viewmatrix,
	const glm::vec3* scale,
	const glm::vec4* rotation,
	const float mod,
	float4& ray_plane,
	float3* normal = nullptr)
{
	float3 t = transformPoint4x3(mean, viewmatrix);
	// NOTE: tc is evaluated on the UNCLAMPED camera position (matches GGGS).
	const float tc = norm3df(t.x, t.y, t.z);

	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	float u = t.x / t.z;
	float v = t.y / t.z;
	t.x = fminf(limx, fmaxf(-limx, u)) * t.z;
	t.y = fminf(limy, fmaxf(-limy, v)) * t.z;
	u = t.x / t.z;
	v = t.y / t.z;

	glm::mat3 cov_cam_inv;
	const bool well_conditioned = rayCovCamInv(cov3D, viewmatrix, scale, rotation, mod, cov_cam_inv);

	const float u2 = u * u;
	const float v2 = v * v;
	const float uv = u * v;
	// l is evaluated on the CLAMPED camera position (matches GGGS).
	const float l = norm3df(t.x, t.y, t.z);

	const glm::mat3 nJ_inv = glm::mat3(
		v2 + 1, -uv, 0,
		-uv, u2 + 1, 0,
		-u, -v, 0);

	const glm::vec3 uvh = { u, v, 1.f };
	const glm::vec3 uvh_m = cov_cam_inv * uvh;
	const float vb = glm::dot(uvh_m, uvh);
	// cov_cam_inv is PSD, so vb >= 0; clamp guards the rank deficient case.
	const float clamp_vb = fmaxf(vb, MEDIAN_MIN_VB);
	const float ray_len2 = u2 + v2 + 1.f;
	const float factor_normal = l / ray_len2;

	const glm::vec3 plane = nJ_inv * (uvh_m / clamp_vb);

	// Keep 1/sigma_ray finite so that `(t - t_peak) * rsigma` can never be
	// 0 * inf == NaN for an (almost) perfectly flat Gaussian.  The comparisons
	// are written so that a NaN falls through to 0 (== "no ball", hard step).
	float rsigma = 0.f;
	if (well_conditioned)
	{
		rsigma = sqrtf(fmaxf(vb, 0.f) / ray_len2);
		if (!(rsigma >= 0.f))
			rsigma = 0.f;                                 // NaN
		else if (!(rsigma <= (float)MEDIAN_MAX_RSIGMA))
			rsigma = (float)MEDIAN_MAX_RSIGMA;            // inf / too large
	}

	ray_plane = {
		plane[0] * factor_normal / focal_x,
		plane[1] * factor_normal / focal_y,
		tc,
		rsigma };

	// --- GGGS analytic ray-plane normal (render_forward.cu:232-240) --------
	// `nJ` is written exactly as in GGGS.  Note that glm's mat3 constructor is
	// COLUMN major, so the three rows written below are the COLUMNS of nJ:
	// nJ == transpose(d(u, v, l) / d(t.x, t.y, t.z)), i.e. the covector
	// (normal) pull-back from ray space to camera space.
	if (normal != nullptr)
	{
		const glm::vec3 ray_normal_vector = {
			-plane[0] * factor_normal,
			-plane[1] * factor_normal,
			-1.f };
		const glm::mat3 nJ = glm::mat3(
			1.f / t.z, 0.0f, -t.x / (t.z * t.z),
			0.0f, 1.f / t.z, -t.y / (t.z * t.z),
			t.x / l, t.y / l, t.z / l);
		const glm::vec3 cam_normal_vector = nJ * ray_normal_vector;

		// glm::normalize would produce NaN for a (numerically) zero vector; the
		// fallback is the view direction, which is the plane -> 0 limit of the
		// expression above and keeps the output a unit vector no matter what.
		// NOTE: the backward (computeRayPlaneBackwardCUDA) uses the very same
		// test and drops the gradient when it fires.
		const float rlen = rnorm3df(cam_normal_vector.x, cam_normal_vector.y, cam_normal_vector.z);
		// NaN fails both comparisons, +inf fails the second one.
		if (rlen > 0.f && rlen < 3.0e38f)
			*normal = { cam_normal_vector.x * rlen, cam_normal_vector.y * rlen, cam_normal_vector.z * rlen };
		else
		{
			const float rl = 1.f / fmaxf(l, 1e-12f);
			*normal = { -t.x * rl, -t.y * rl, -t.z * rl };
		}
	}

	return well_conditioned;
}

// One "stochastic solid" transmittance factor f_i(ts), see the header comment.
// `alpha` is the already-evaluated 2D splat alpha of the Gaussian at this pixel.
__forceinline__ __device__ float stochasticSolidFactor(
	const float ts, const float t_peak, const float rsigma, const float alpha)
{
	const float delta = (ts - t_peak) * rsigma;
	const float g = (rsigma > 0.f) ? expf(-0.5f * delta * delta) : 0.f;
	const float one_minus_gaussian = 1.f - alpha * g; // >= 1 - 0.99 = 0.01
	return (ts > t_peak ? (1.f - alpha) : one_minus_gaussian) * rsqrtf(one_minus_gaussian);
}

#endif
