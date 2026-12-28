#include <nnc/sycl/ccv_nnc_sycl.hpp>

// Rounds to the nearest even value for narrower floating points. double to half, double to bfloat16 and int to bfloat16 go through
// float, as on CPU. That rounds twice, therefore, a value that is close to a tie can be off by one unit in the last place.
static int _ccv_nnc_datatype_conversion(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (output_size > input_size)
		return CCV_NNC_EXEC_INVALID;
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	int i;
	for (i = 0; i < output_size; i++)
	{
		const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[i];
		const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)outputs[i];
		if (a == b || !a || !b || !ccv_nnc_tensor_count(b->info)) // Nothing to write, whatever a is.
			continue;
		if (a->info.format != b->info.format)
			return CCV_NNC_EXEC_INVALID;
		ccv_nnc_sycl_views_t<2> views;
		if (CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(b))
		{
			// The CPU and CUDA implementations only look at how many elements there are, not at the shape.
			const int64_t count = ccv_nnc_tensor_count(b->info);
			const int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC] = { { 1 }, { 1 } };
			if ((int64_t)ccv_nnc_tensor_count(a->info) != count || !ccv_nnc_sycl_views_from_stride(1, &count, stride, &views))
				return CCV_NNC_EXEC_INVALID;
		} else if (!ccv_nnc_sycl_views({a, b}, &views) || ccv_nnc_sycl_views_is_broadcast(views, 0) || ccv_nnc_sycl_views_is_broadcast(views, 1))
			return CCV_NNC_EXEC_INVALID;
		if (a->info.datatype == b->info.datatype && CCV_GET_DATA_TYPE(a->info.datatype) != CCV_QX)
		{
			if (a->data.u8 != b->data.u8)
				ccv_nnc_sycl_move(queue, views, a->data.u8, b->data.u8, CCV_GET_DATA_TYPE_SIZE(a->info.datatype));
			continue;
		}
		const int status = ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_REAL_TYPES, int32_t>(a->info.datatype, [&](auto t) {
			using A = typename decltype(t)::type;
			return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_REAL_TYPES, int32_t>(b->info.datatype, [&](auto t) {
				using B = typename decltype(t)::type;
				if constexpr (!std::is_same_v<A, B>)
					ccv_nnc_sycl_walk_unary(queue, views, (const A*)a->data.u8, (B*)b->data.u8, [](const ccv_nnc_sycl_compute_t<A> x) {
						return x;
					});
			});
		});
		if (status != CCV_NNC_EXEC_SUCCESS)
			return status;
	}
	return CCV_NNC_EXEC_SUCCESS;
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_DATATYPE_CONVERSION_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_datatype_conversion;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_DATATYPE_CONVERSION_BACKWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_datatype_conversion;
}
