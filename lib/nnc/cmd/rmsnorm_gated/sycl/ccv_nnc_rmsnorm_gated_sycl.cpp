#include "../../norm/sycl/_ccv_nnc_norm_sycl.h"

static int _ccv_nnc_rmsnorm_gated_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	const int elementwise_affine = cmd.info.rmsnorm_gated.elementwise_affine;
	assert(input_size == (elementwise_affine ? 3 : 2));
	assert(output_size == 1);
	const ccv_nnc_tensor_t* const a = inputs[0];
	const ccv_nnc_tensor_t* const gate = inputs[1];
	// The gate doesn't broadcast.
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	if (ccv_nnc_tensor_nd(gate->info.dim) != nd || memcmp(gate->info.dim, a->info.dim, sizeof(int) * nd) != 0)
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_sycl_norm_param_t params = {
		.op = cmd.info.rmsnorm_gated.sigmoid_gate ? CCV_NNC_SYCL_NORM_RMS_SIGMOID : CCV_NNC_SYCL_NORM_RMS_SWISH,
		.reduce_count = cmd.info.rmsnorm_gated.count,
		.reduce_axis = cmd.info.rmsnorm_gated.axis,
		.group_axis = 0,
		.groups = 0,
		.clip = 0,
		.epsilon = cmd.info.rmsnorm_gated.epsilon,
		.output_scale = 1,
	};
	return ccv_nnc_sycl_norm(params, a, elementwise_affine ? inputs[2] : 0, gate, outputs[0], 0, 0, stream_context);
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_RMSNORM_GATED_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_rmsnorm_gated_forw;
}
