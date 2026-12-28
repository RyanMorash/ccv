#include <nnc/cmd/reduce/sycl/_ccv_nnc_reduce_sycl.h>

struct ccv_nnc_reduce_isnan_t {
	using type = int32_t;
	using group = sycl::bit_or<int32_t>;
	static constexpr type identity = 0;
	static type load(const float x, const uint32_t) { return ccv_nnc_reduce_isnan(x); }
	static type combine(const type x, const type y) { return x | y; }
	static int32_t store(const type x, const float) { return x; }
	static int32_t single(const float x) { return ccv_nnc_reduce_isnan(x); }
};

static int _ccv_nnc_reduce_isnan_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 1);
	assert(output_size == 1);
	return ccv_nnc_reduce_forw<ccv_nnc_reduce_isnan_t, int32_t>((const ccv_nnc_tensor_view_t*)inputs[0], (ccv_nnc_tensor_view_t*)outputs[0], stream_context);
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_REDUCE_ISNAN_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_reduce_isnan_forw;
}
