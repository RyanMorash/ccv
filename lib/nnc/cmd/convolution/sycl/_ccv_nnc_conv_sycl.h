#ifndef GUARD_ccv_nnc_conv_sycl_internal_h
#define GUARD_ccv_nnc_conv_sycl_internal_h

#include <nnc/sycl/ccv_nnc_sycl.hpp>

// The convolution and its transpose only differ in how the weights are laid out and in which primitive runs.
struct ccv_nnc_sycl_conv_param_t {
	int transpose; // The weights are [output channels, input channels / groups, ...], or [input channels, output channels / groups, ...] for the transpose.
	int groups;
	int size_nd; // 2 or 3.
	int64_t stride[CCV_NNC_MAX_DIM + 1];
	int64_t begin[CCV_NNC_MAX_DIM + 1]; // The padding at the end follows from the shape of the output.
	int64_t dilation[CCV_NNC_MAX_DIM + 1];
};

// Returns CCV_NNC_EXEC_INVALID if it is not supported. bias can be 0.
CCV_WARN_UNUSED(int) ccv_nnc_sycl_conv(const ccv_nnc_sycl_conv_param_t& params, const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const w, const ccv_nnc_tensor_view_t* const bias, ccv_nnc_tensor_view_t* const b, ccv_nnc_stream_context_t* const stream_context);

#endif
