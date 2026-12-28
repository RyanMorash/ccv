#include <nnc/sycl/ccv_nnc_sycl.hpp>

static int _ccv_nnc_gelu_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views<2>({ a, b }, &views) || ccv_nnc_sycl_views_is_broadcast(views, 0) || ccv_nnc_sycl_views_is_broadcast(views, 1))
		return CCV_NNC_EXEC_INVALID;
	const int tanh = cmd.info.gelu.tanh;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	// 0.5 * (1 + tanh(y)) is sigmoid(2 * y). That is half the time in 16-bit, and exact where 1 + tanh(y) cancels out.
	// For the same reason, 1 + erf(y) is erfc(-y).
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto a_type) {
		using A = typename decltype(a_type)::type;
		return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(b->info.datatype, [&](const auto b_type) {
			using B = typename decltype(b_type)::type;
			if (tanh)
				ccv_nnc_sycl_walk_unary(queue, views, (const A*)a->data.u8, (B*)b->data.u8, [](const float x) { return x / (1.f + sycl::exp(-2.f * 0.797884560802865355f * (x + 0.044715f * x * x * x))); });
			else
				ccv_nnc_sycl_walk_unary(queue, views, (const A*)a->data.u8, (B*)b->data.u8, [](const float x) { return x * 0.5f * sycl::erfc(x * -0.70710678118654752440f); });
		});
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GELU_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gelu_forw;
}
