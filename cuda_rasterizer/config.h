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

#ifndef CUDA_RASTERIZER_CONFIG_H_INCLUDED
#define CUDA_RASTERIZER_CONFIG_H_INCLUDED

#define NUM_CHANNELS 3 // Default 3, RGB
#define NUM_OBJECTS 2 // Default 4, identity encoding
#define NUM_DIST 0 // Default 1, identity encoding
#define NUM_DEPTH2 0 // Default 2, identity encoding
#define BLOCK_X 16
#define BLOCK_Y 16

// ---------------------------------------------------------------------------
// GGGS (Stochastic Solids) continuous median depth configuration.
// These only affect the optional `return_median_depth` code path; the legacy
// outmap / f_count paths are untouched.
// ---------------------------------------------------------------------------

// Number of sub-intervals the current depth bracket is split into per
// refinement iteration, and how many refinement iterations are run.
// Final bracket width == 2 * MEDIAN_SAMPLE_RANGE / MEDIAN_SPLIT^MEDIAN_SPLIT_ITERATIONS
#define MEDIAN_SPLIT 8
#define MEDIAN_SPLIT_ITERATIONS 5

// Half width (in world units, along the ray) of the initial search bracket
// centred on the discrete median depth found during the main blending loop.
#define MEDIAN_SAMPLE_RANGE 0.4f

// Exact IEEE-754 FP32 support cutoff for stochasticSolidFactor:
// for |delta| >= 5.886 and alpha <= 0.99, alpha * exp(-0.5 * delta^2) <= 2^-25,
// so (1.0f - alpha * g) rounds bitwise to 1.0f and rsqrtf(1.0f) == 1.0f.
// 6.0f keeps safety margin while eliminating ~80-85% of expf/rsqrtf calls.
#define MEDIAN_GAUSS_CUTOFF 6.0f

// A pixel can only own a continuous median if the ray ends up at least this
// opaque (final transmittance of the main blending loop must be <= this).
#define MEDIAN_MIN_TRANSMITTANCE 0.45f

// A median is only considered valid when the transmittance slope at t_med is
// steeper than this (|dT/dt| > MEDIAN_MIN_SLOPE); guards the 1/(dT/dt) factor
// of the implicit-differentiation backward pass.
#define MEDIAN_MIN_SLOPE 1e-6f

// Numerical guards for the 3D Gaussian -> ray parameterisation.
// MEDIAN_MIN_SCALE   : scales are clamped from below before being inverted, so
//                      an (almost) flat Gaussian cannot produce inf/NaN.
// MEDIAN_MAX_RSIGMA  : 1 / sigma_ray is clamped from above, so `delta` stays
//                      finite (0 * inf == NaN would otherwise be possible when
//                      a sample lands exactly on t_peak).
// MEDIAN_MIN_VB      : quadratic form uvh^T * cov_cam_inv * uvh clamp.
#define MEDIAN_MIN_SCALE 1e-7f
#define MEDIAN_MAX_RSIGMA 1e4f
#define MEDIAN_MIN_VB 1e-7f

// ---------------------------------------------------------------------------
// Forward-only Marching-Tetrahedra transmittance query (transmittance.cu).
// Number of query points handled by each thread of one duplicated-tile block:
// one block covers BLOCK_SIZE * TRANSMITTANCE_SAMPLE_BATCH_SIZE points.
// `countPointBatches` and the evaluate kernel MUST use the same value.
// ---------------------------------------------------------------------------
#define TRANSMITTANCE_SAMPLE_BATCH_SIZE 1

#endif
