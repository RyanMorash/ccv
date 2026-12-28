#include <nnc/sycl/ccv_nnc_sycl.hpp>

// Swaps the two halves of the last dimension. views are over the first half, and the second one starts at a_half and b_half. Both
// halves are read before either is written, thus, a and b can be the same memory.
template<typename T>
static void _ccv_nnc_rotate_half(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const T* const a, T* const b, const int64_t a_half, const int64_t b_half)
{
	using vector_t = ccv_nnc_sycl_vector_t<T>;
	using bits = typename vector_t::bits; // As they are, a NaN stays the same NaN.
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	ccv_nnc_sycl_views_t<2> vectors;
	if (vector_t::is_aligned(a) && vector_t::is_aligned(b) && a_half % V == 0 && b_half % V == 0 && ccv_nnc_sycl_views_vectorize(views, &vectors))
	{
		const int64_t a_half_vector = a_half / V;
		const int64_t b_half_vector = b_half / V;
		ccv_nnc_sycl_for_each(queue, vectors, [=](const int64_t* const offset) {
			const typename vector_t::type x = vector_t::load(a, offset[0]);
			const typename vector_t::type y = vector_t::load(a, offset[0] + a_half_vector);
			vector_t::store(b, offset[1], y);
			vector_t::store(b, offset[1] + b_half_vector, x);
		});
		return;
	}
	const bits* const ap = (const bits*)a;
	bits* const bp = (bits*)b;
	ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
		const bits x = ap[offset[0]];
		const bits y = ap[offset[0] + a_half];
		bp[offset[1]] = y;
		bp[offset[1] + b_half] = x;
	});
}

static int _ccv_nnc_rotate_half_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 1);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	ccv_nnc_tensor_view_t* const b = (ccv_nnc_tensor_view_t*)outputs[0];
	if (b->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const int nd = ccv_nnc_tensor_nd(b->info.dim);
	if (a->info.datatype != b->info.datatype || memcmp(a->info.dim, b->info.dim, sizeof(a->info.dim)) != 0 || b->info.dim[nd - 1] % 2 != 0)
		return CCV_NNC_EXEC_INVALID;
	const int64_t half = b->info.dim[nd - 1] / 2;
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
	int i;
	for (i = 0; i < nd; i++)
		dim[i] = i == nd - 1 ? half : b->info.dim[i];
	ccv_nnc_sycl_tensor_get_stride(a, stride[0]);
	ccv_nnc_sycl_tensor_get_stride(b, stride[1]);
	if (a->data.u8 == b->data.u8)
		for (i = 0; i < nd; i++)
			if (dim[i] > 1 && stride[0][i] != stride[1][i])
				return CCV_NNC_EXEC_INVALID;
	const int64_t a_half = half * stride[0][nd - 1];
	const int64_t b_half = half * stride[1][nd - 1];
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views_from_stride(nd, dim, stride, &views))
		return CCV_NNC_EXEC_INVALID;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(b->info.datatype, [&](const auto type) {
		// The two 16-bit types share a kernel.
		using T = std::conditional_t<sizeof(typename decltype(type)::type) == 2, sycl::half, float>;
		_ccv_nnc_rotate_half(queue, views, (const T*)a->data.u8, (T*)b->data.u8, a_half, b_half);
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_ROTATE_HALF_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_rotate_half_forw;
}
