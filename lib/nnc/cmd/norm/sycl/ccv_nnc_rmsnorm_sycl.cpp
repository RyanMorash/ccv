#include "_ccv_nnc_norm_sycl.h"

static inline ccv_nnc_sycl_norm_param_t _ccv_nnc_rmsnorm_params(const ccv_nnc_cmd_t& cmd)
{
	return {
		.op = CCV_NNC_SYCL_NORM_RMS,
		.reduce_count = cmd.info.rmsnorm.count,
		.reduce_axis = cmd.info.rmsnorm.axis,
		.group_axis = 0,
		.groups = 0,
		.clip = cmd.info.rmsnorm.clip,
		.epsilon = cmd.info.rmsnorm.epsilon,
		.output_scale = cmd.info.rmsnorm.scale,
	};
}

int ccv_nnc_sycl_rmsnorm_chain(const ccv_nnc_cmd_t& cmd, const ccv_nnc_sycl_chain_t& chain, const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const scale, ccv_nnc_tensor_t* const b, ccv_nnc_stream_context_t* const stream_context)
{
	return ccv_nnc_sycl_norm_chain(_ccv_nnc_rmsnorm_params(cmd), chain, a, scale, 0, b, stream_context);
}

static int _ccv_nnc_rmsnorm_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	const int elementwise_affine = cmd.info.rmsnorm.elementwise_affine;
	assert(input_size == 2 || input_size == 1);
	assert(output_size >= 1);
	if (elementwise_affine && (input_size < 2 || !inputs[1]))
		return CCV_NNC_EXEC_INVALID;
	return ccv_nnc_sycl_norm(_ccv_nnc_rmsnorm_params(cmd), inputs[0], elementwise_affine ? inputs[1] : 0, 0, outputs[0], 0, output_size > 1 ? outputs[1] : 0, stream_context);
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_RMSNORM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_rmsnorm_forw;
}
