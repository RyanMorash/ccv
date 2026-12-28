#include <nnc/sycl/ccv_nnc_sycl.hpp>

// MARK - SET

template<typename T>
static void _ccv_nnc_set(sycl::queue& queue, const ccv_nnc_sycl_views_t<1>& views, T* const a, const T value)
{
	if (views.contiguous())
		queue.fill(a, value, views.count);
	else
		ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
			a[offset[0]] = value;
		});
}

static int _ccv_nnc_set_tensors(const ccv_nnc_cmd_t cmd, const float value, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	int i;
	for (i = 0; i < output_size; i++)
	{
		if (!outputs[i])
			continue;
		const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)outputs[i];
		ccv_nnc_sycl_views_t<1> views;
		if (!ccv_nnc_sycl_views({a}, &views))
			return CCV_NNC_EXEC_INVALID;
		if (!views.count)
			continue;
		const int status = ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_ALL_TYPES>(a->info.datatype, [&](auto t) {
			using T = typename decltype(t)::type;
			_ccv_nnc_set(queue, views, (T*)a->data.u8, (T)value);
		});
		if (status != CCV_NNC_EXEC_SUCCESS)
			return status;
	}
	return CCV_NNC_EXEC_SUCCESS;
	CCV_NNC_SYCL_END(cmd)
}

static int _ccv_nnc_set_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	return _ccv_nnc_set_tensors(cmd, cmd.info.blas.a[0], inputs, input_size, outputs, output_size, stream_context);
}

static int _ccv_nnc_set_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	return _ccv_nnc_set_tensors(cmd, 0, inputs, input_size, outputs, output_size, stream_context);
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SET_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_16BF | CCV_64S | CCV_32S | CCV_8U;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_set_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_SET_BACKWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_16BF | CCV_64S | CCV_32S | CCV_8U;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_set_back;
}

// MARK - MASKED_FILL

// The CPU and CUDA implementations round this way for integers.
template<typename T>
static T _ccv_nnc_masked_fill_value(const float x)
{
	if constexpr (std::is_integral_v<T>)
		return (T)(x + 0.5);
	else
		return (T)x;
}

// c = b == p ? q : a. Values of a move as they are, thus, NaNs keep their bits.
static int _ccv_nnc_masked_fill(const ccv_nnc_cmd_t cmd, const float p, const float q, const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const b, const ccv_nnc_tensor_view_t* const c, ccv_nnc_stream_context_t* const stream_context)
{
	if (a->info.datatype != c->info.datatype)
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_views_t<3> views;
	if (!ccv_nnc_sycl_views({a, b, c}, &views) || ccv_nnc_sycl_views_is_broadcast(views, 0) || ccv_nnc_sycl_views_is_broadcast(views, 2))
	{
		// The CUDA implementation doesn't look at shapes, it repeats b for as many times as needed.
		const size_t a_count = ccv_nnc_tensor_count(a->info);
		const size_t b_count = ccv_nnc_tensor_count(b->info);
		if (!CCV_IS_TENSOR_CONTIGUOUS(a) || !CCV_IS_TENSOR_CONTIGUOUS(b) || !CCV_IS_TENSOR_CONTIGUOUS(c) || ccv_nnc_tensor_count(c->info) != a_count || !b_count || a_count % b_count != 0)
			return CCV_NNC_EXEC_INVALID;
		const int64_t dim[] = { (int64_t)(a_count / b_count), (int64_t)b_count };
		const int64_t stride[3][CCV_NNC_MAX_DIM_ALLOC] = { { (int64_t)b_count, 1 }, { 0, 1 }, { (int64_t)b_count, 1 } };
		if (!ccv_nnc_sycl_views_from_stride(2, dim, stride, &views))
			return CCV_NNC_EXEC_INVALID;
	}
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES, int32_t>(a->info.datatype, [&](auto t) {
		using A = typename decltype(t)::type;
		using bits = typename ccv_nnc_sycl_bits_t<sizeof(A)>::type;
		const bits fill = sycl::bit_cast<bits>(_ccv_nnc_masked_fill_value<A>(q));
		return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES, int32_t>(b->info.datatype, [&](auto t) {
			using B = typename decltype(t)::type;
			const ccv_nnc_sycl_compute_t<B> equal = (ccv_nnc_sycl_compute_t<B>)_ccv_nnc_masked_fill_value<B>(p);
			const bits* const ap = (const bits*)a->data.u8;
			const B* const bp = (const B*)b->data.u8;
			bits* const cp = (bits*)c->data.u8;
			ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
				cp[offset[2]] = (ccv_nnc_sycl_compute_t<B>)bp[offset[1]] == equal ? fill : ap[offset[0]];
			});
		});
	});
}

static int _ccv_nnc_masked_fill_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size < 2 || output_size < 1 || !inputs[0] || !inputs[1] || !outputs[0])
		return CCV_NNC_EXEC_INVALID;
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	return _ccv_nnc_masked_fill(cmd, cmd.info.blas.a[0], cmd.info.blas.a[1], (const ccv_nnc_tensor_view_t*)inputs[0], (const ccv_nnc_tensor_view_t*)inputs[1], (const ccv_nnc_tensor_view_t*)outputs[0], stream_context);
	CCV_NNC_SYCL_END(cmd)
}

// No gradient for the mask.
static int _ccv_nnc_masked_fill_back(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (input_size < 3 || output_size < 1 || !inputs[0] || !inputs[2] || !outputs[0])
		return CCV_NNC_EXEC_INVALID;
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	return _ccv_nnc_masked_fill(cmd, cmd.info.blas.a[0], 0, (const ccv_nnc_tensor_view_t*)inputs[0], (const ccv_nnc_tensor_view_t*)inputs[2], (const ccv_nnc_tensor_view_t*)outputs[0], stream_context);
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_MASKED_FILL_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_32S | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_masked_fill_forw;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_MASKED_FILL_BACKWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_32S | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_masked_fill_back;
}
