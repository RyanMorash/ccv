#include "_ccv_nnc_rand_sycl.h"

static int _ccv_nnc_random_uniform(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	const float l = cmd.info.blas.a[0];
	const float u = cmd.info.blas.a[1];
	const float min = ccv_min(l, u);
	const float max = ccv_max(l, u);
	return _ccv_nnc_random(cmd, inputs, input_size, outputs, output_size, stream_context, [=](const uint32_t r[4], float x[4]) {
		for (int i = 0; i < 4; i++)
		{
			const float y = (float)((r[i] >> 8) + 1) * 0x1p-24f; // From 0 to 1 open close, both this and 1 - y are exact.
			x[i] = sycl::fmin(sycl::fmax(y * u + (1 - y) * l, min), max); // Rounding can step out of the range.
		}
	});
}

REGISTER_COMMAND_BACKEND(CCV_NNC_RANDOM_UNIFORM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_random_uniform;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_RANDOM_UNIFORM_BACKWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_random_uniform;
}
