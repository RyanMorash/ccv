#include "_ccv_nnc_rand_sycl.h"

static int _ccv_nnc_random_normal(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	const float std = cmd.info.blas.a[0];
	const float mean = cmd.info.blas.a[1];
	return _ccv_nnc_random(cmd, inputs, input_size, outputs, output_size, stream_context, [=](const uint32_t r[4], float x[4]) {
		// Box-Muller, each two numbers make two normal ones.
		for (int i = 0; i < 4; i += 2)
		{
			const float u = (float)r[i] * 0x1p-32f + 0x1p-33f; // From 0 to 1 open close, the largest magnitude is 6.76.
			const float angle = (float)(r[i + 1] >> 8) * 0x1p-23f; // From 0 to 2 close open, in units of pi.
			const float magnitude = sycl::sqrt(-2 * sycl::log(u));
			x[i] = magnitude * sycl::cospi(angle) * std + mean;
			x[i + 1] = magnitude * sycl::sinpi(angle) * std + mean;
		}
	});
}

REGISTER_COMMAND_BACKEND(CCV_NNC_RANDOM_NORMAL_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_random_normal;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_RANDOM_NORMAL_BACKWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_random_normal;
}
