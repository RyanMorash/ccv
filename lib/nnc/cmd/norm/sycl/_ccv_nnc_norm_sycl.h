/**********************************************************
 * C-based/Cached/Core Computer Vision Library
 * Liu Liu, 2010-02-01
 **********************************************************/

/**********************************************************
 * CCV - Neural Network Collection
 **********************************************************/

#ifndef GUARD_ccv_nnc_norm_sycl_internal_h
#define GUARD_ccv_nnc_norm_sycl_internal_h

#include <nnc/sycl/ccv_nnc_chain_sycl.hpp>

enum {
	CCV_NNC_SYCL_NORM_VARIANCE, // b = ((a - mean) * inv_std * scale + bias) * output_scale
	CCV_NNC_SYCL_NORM_RMS, // b = a * inv_std * scale * output_scale, there is no mean and no bias.
	CCV_NNC_SYCL_NORM_RMS_SWISH, // The same, * gate * sigmoid(gate). The gate is in place of the bias, and has the shape of a.
	CCV_NNC_SYCL_NORM_RMS_SIGMOID, // The same, * sigmoid(gate).
};

typedef struct {
	int op;
	int reduce_count;
	const int* reduce_axis;
	int group_axis; // Ignored if groups is 0.
	int groups; // How many parts group_axis is split into, each has its own statistics. 0 if there is nothing to split.
	int clip; // inv_std stops at 1 / output_scale.
	float epsilon;
	float output_scale;
} ccv_nnc_sycl_norm_param_t;

// GROUP_NORM, LAYER_NORM, RMSNORM and RMSNORM_GATED are all this. scale, bias, saved_mean and saved_inv_std can be 0. If there is an
// infinite value, saved_mean is NaN and not infinite as on CPU (the output is NaN either way). It is in ccv_nnc_group_norm_sycl.cpp.
CCV_WARN_UNUSED(int) ccv_nnc_sycl_norm(const ccv_nnc_sycl_norm_param_t& params, const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const scale, const ccv_nnc_tensor_t* const bias, ccv_nnc_tensor_t* const b, ccv_nnc_tensor_t* const saved_mean, ccv_nnc_tensor_t* const saved_inv_std, ccv_nnc_stream_context_t* const stream_context);
// The same, and then the chain. a doesn't need to have the data type of the normalization, it is converted. Returns CCV_NNC_EXEC_INVALID if there is no kernel
// for that, nothing is submitted then.
CCV_WARN_UNUSED(int) ccv_nnc_sycl_norm_chain(const ccv_nnc_sycl_norm_param_t& params, const ccv_nnc_sycl_chain_t& chain, const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const scale, const ccv_nnc_tensor_t* const bias, ccv_nnc_tensor_t* const b, ccv_nnc_stream_context_t* const stream_context);

#endif
