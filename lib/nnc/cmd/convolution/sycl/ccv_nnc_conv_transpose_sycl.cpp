#include "_ccv_nnc_conv_sycl.h"

static int _ccv_nnc_conv_transpose_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size >= 2);
	assert(output_size == 1);
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	const int size_nd = ccv_nnc_tensor_nd(cmd.info.size.dim) - 1;
	if (size_nd != 2 && size_nd != 3)
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_conv_param_t params = {};
	params.transpose = 1;
	params.groups = cmd.info.convolution_transpose.groups;
	params.size_nd = size_nd;
	for (int i = 0; i < size_nd; i++)
	{
		params.stride[i] = ccv_max(hint.stride.dim[i], 1);
		params.begin[i] = hint.border.begin[i];
		params.dilation[i] = ccv_max(cmd.info.convolution_transpose.dilation[i], 1);
	}
	return ccv_nnc_sycl_conv(params, (const ccv_nnc_tensor_view_t*)inputs[0], (const ccv_nnc_tensor_view_t*)inputs[1], input_size > 2 ? (const ccv_nnc_tensor_view_t*)inputs[2] : 0, (ccv_nnc_tensor_view_t*)outputs[0], stream_context);
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_CONVOLUTION_TRANSPOSE_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_QX;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_conv_transpose_forw;
}
