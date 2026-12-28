#include <nnc/sycl/ccv_nnc_sycl.hpp>

// c = p * a.
static int _ccv_nnc_mul_scale(const float p, const ccv_nnc_tensor_view_t* const a, ccv_nnc_tensor_view_t* const c, const ccv_nnc_sycl_views_t<2>& views, sycl::queue& queue)
{
	const uint8_t* const ap = a->data.u8;
	uint8_t* const cp = c->data.u8;
	const int a_datatype = a->info.datatype;
	const int c_datatype = c->info.datatype;
	if (!ccv_nnc_sycl_is_float(a_datatype) || !ccv_nnc_sycl_is_float(c_datatype))
		return CCV_NNC_EXEC_INVALID;
	if (a_datatype != c_datatype)
	{
		ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
			ccv_nnc_sycl_store(cp, c_datatype, offset[1], p * ccv_nnc_sycl_load(ap, a_datatype, offset[0]));
		});
		return CCV_NNC_EXEC_SUCCESS;
	}
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(c_datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		ccv_nnc_sycl_walk_unary(queue, views, (const T*)ap, (T*)cp, [=](const float a) { return p * a; });
	});
}

// MARK - MUL

// c = p * a * b. Either side can broadcast, and both can at the same time. Without b, it is p * a.
static int _ccv_nnc_mul_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 2);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const b = input_size > 1 ? (const ccv_nnc_tensor_view_t*)inputs[1] : 0;
	ccv_nnc_tensor_view_t* const c = (ccv_nnc_tensor_view_t*)outputs[0];
	if (c->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const float p = cmd.info.blas.a[0];
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	if (!b)
	{
		ccv_nnc_sycl_views_t<2> views;
		if (!ccv_nnc_sycl_views<2>({ a, c }, &views) || ccv_nnc_sycl_views_is_broadcast(views, 1))
			return CCV_NNC_EXEC_INVALID;
		return _ccv_nnc_mul_scale(p, a, c, views, queue);
	}
	const uint8_t* const ap = a->data.u8;
	const uint8_t* const bp = b->data.u8;
	uint8_t* const cp = c->data.u8;
	const int a_datatype = a->info.datatype;
	const int b_datatype = b->info.datatype;
	const int c_datatype = c->info.datatype;
	if (!ccv_nnc_sycl_is_float(a_datatype) || !ccv_nnc_sycl_is_float(b_datatype) || !ccv_nnc_sycl_is_float(c_datatype))
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_views_t<3> views;
	if (!ccv_nnc_sycl_views<3>({ a, b, c }, &views) || ccv_nnc_sycl_views_is_broadcast(views, 2))
		return CCV_NNC_EXEC_INVALID;
	if (a_datatype != c_datatype || b_datatype != c_datatype)
	{
		ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
			ccv_nnc_sycl_store(cp, c_datatype, offset[2], p * ccv_nnc_sycl_load(ap, a_datatype, offset[0]) * ccv_nnc_sycl_load(bp, b_datatype, offset[1]));
		});
		return CCV_NNC_EXEC_SUCCESS;
	}
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(c_datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		ccv_nnc_sycl_walk_binary(queue, views, (const T*)ap, (const T*)bp, (T*)cp, [=](const float a, const float b) { return p * a * b; });
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_MUL_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_mul_forw;
}

// MARK - SCALAR_MUL

static int _ccv_nnc_scalar_mul_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size >= 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const c = (ccv_nnc_tensor_view_t*)outputs[0];
	if (c->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const float p = cmd.info.blas.a[0];
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views<2>({ a, c }, &views) || ccv_nnc_sycl_views_is_broadcast(views, 0) || ccv_nnc_sycl_views_is_broadcast(views, 1))
		return CCV_NNC_EXEC_INVALID;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	if (a->info.datatype == CCV_32S && c->info.datatype == CCV_32S)
	{
		// Goes through float and rounds towards zero, as CUDA does.
		ccv_nnc_sycl_walk_unary(queue, views, (const int32_t*)a->data.u8, (int32_t*)c->data.u8, [=](const int32_t a) { return (int32_t)(p * (float)a); });
		return CCV_NNC_EXEC_SUCCESS;
	}
	return _ccv_nnc_mul_scale(p, a, c, views, queue);
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SCALAR_MUL_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_scalar_mul_forw;
}
