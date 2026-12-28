#include <nnc/sycl/ccv_nnc_sycl.hpp>

// The same for whole vectors, i counts in vectors.
using _ccv_nnc_cmul_vector_t = sycl::vec<float, CCV_NNC_SYCL_VECTOR_SIZE>;

template<typename T>
static inline _ccv_nnc_cmul_vector_t _ccv_nnc_cmul_load_vector(const void* const a, const int64_t i)
{
	const typename ccv_nnc_sycl_vector_t<T>::type v = ccv_nnc_sycl_vector_t<T>::load((const T*)a, i);
	_ccv_nnc_cmul_vector_t x;
	for (int j = 0; j < CCV_NNC_SYCL_VECTOR_SIZE; j++)
		x[j] = ccv_nnc_sycl_vector_t<T>::get(v, j);
	return x;
}

template<typename T>
static inline void _ccv_nnc_cmul_store_vector(void* const a, const int64_t i, const _ccv_nnc_cmul_vector_t& x)
{
	typename ccv_nnc_sycl_vector_t<T>::type v;
	for (int j = 0; j < CCV_NNC_SYCL_VECTOR_SIZE; j++)
		ccv_nnc_sycl_vector_t<T>::set(v, j, (float)x[j]);
	ccv_nnc_sycl_vector_t<T>::store((T*)a, i, v);
}

static inline _ccv_nnc_cmul_vector_t _ccv_nnc_cmul_load_vector(const void* const a, const int datatype, const int64_t i)
{
	if (datatype == CCV_32F)
		return _ccv_nnc_cmul_load_vector<float>(a, i);
	return datatype == CCV_16F ? _ccv_nnc_cmul_load_vector<sycl::half>(a, i) : _ccv_nnc_cmul_load_vector<ccv_nnc_sycl_bfloat16>(a, i);
}

static inline void _ccv_nnc_cmul_store_vector(void* const a, const int datatype, const int64_t i, const _ccv_nnc_cmul_vector_t& x)
{
	if (datatype == CCV_32F)
		_ccv_nnc_cmul_store_vector<float>(a, i, x);
	else if (datatype == CCV_16F)
		_ccv_nnc_cmul_store_vector<sycl::half>(a, i, x);
	else
		_ccv_nnc_cmul_store_vector<ccv_nnc_sycl_bfloat16>(a, i, x);
}

static inline bool _ccv_nnc_cmul_is_aligned(const void* const a, const int datatype)
{
	return (uintptr_t)a % (CCV_NNC_SYCL_VECTOR_SIZE * CCV_GET_DATA_TYPE_SIZE(datatype)) == 0;
}

// a * b, or a * conj(b) if sign is -1.
static inline _ccv_nnc_cmul_vector_t _ccv_nnc_cmul(const _ccv_nnc_cmul_vector_t& a, const _ccv_nnc_cmul_vector_t& b, const float sign)
{
	static_assert(CCV_NNC_SYCL_VECTOR_SIZE % 2 == 0, "a vector has to consist of whole complex numbers");
	_ccv_nnc_cmul_vector_t c;
	for (int i = 0; i < CCV_NNC_SYCL_VECTOR_SIZE; i += 2)
	{
		const float b1 = sign * b[i + 1];
		c[i] = a[i] * b[i] - a[i + 1] * b1;
		c[i + 1] = a[i] * b1 + a[i + 1] * b[i];
	}
	return c;
}

// The last dimension is the real and the imaginary part of each complex number, one after the other. All other dimensions can
// broadcast, on either side.
static int _ccv_nnc_cmul_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size == 2);
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)inputs[1];
	ccv_nnc_tensor_view_t* const c = (ccv_nnc_tensor_view_t*)outputs[0];
	if (c->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const int a_datatype = a->info.datatype;
	const int b_datatype = b->info.datatype;
	const int c_datatype = c->info.datatype;
	if (!ccv_nnc_sycl_is_float(a_datatype) || !ccv_nnc_sycl_is_float(b_datatype) || !ccv_nnc_sycl_is_float(c_datatype))
		return CCV_NNC_EXEC_INVALID;
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	const int c_nd = ccv_nnc_tensor_nd(c->info.dim);
	if (a_nd == 0 || b_nd == 0)
		return CCV_NNC_EXEC_INVALID;
	const int dim = c->info.dim[c_nd - 1];
	if (dim % 2 != 0 || a->info.dim[a_nd - 1] != dim || b->info.dim[b_nd - 1] != dim)
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_views_t<3> views;
	if (!ccv_nnc_sycl_views<3>({ a, b, c }, &views) || ccv_nnc_sycl_views_is_broadcast(views, 2))
		return CCV_NNC_EXEC_INVALID;
	const float sign = cmd.info.cmul.conjugate ? -1 : 1; // Of the imaginary part of b.
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	const uint8_t* const ap = a->data.u8;
	const uint8_t* const bp = b->data.u8;
	uint8_t* const cp = c->data.u8;
	ccv_nnc_sycl_views_t<3> vectors;
	if (_ccv_nnc_cmul_is_aligned(ap, a_datatype) && _ccv_nnc_cmul_is_aligned(bp, b_datatype) && _ccv_nnc_cmul_is_aligned(cp, c_datatype) &&
		ccv_nnc_sycl_views_vectorize(views, &vectors) && vectors.stride[0][0] == 1 && vectors.stride[1][0] == 1 && vectors.stride[2][0] == 1)
	{
		const bool back = ccv_nnc_sycl_walk_back({ cp, ccv_nnc_sycl_views_is_broadcast(views, 0) ? 0 : ap, ccv_nnc_sycl_views_is_broadcast(views, 1) ? 0 : bp }, views.count * 3 * CCV_GET_DATA_TYPE_SIZE(c_datatype));
		if (a_datatype == c_datatype && b_datatype == c_datatype)
			return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(c_datatype, [&](const auto type) {
				using T = typename decltype(type)::type;
				ccv_nnc_sycl_walk_each(queue, vectors, back, [=](const int64_t* const offset) {
					_ccv_nnc_cmul_store_vector<T>(cp, offset[2], _ccv_nnc_cmul(_ccv_nnc_cmul_load_vector<T>(ap, offset[0]), _ccv_nnc_cmul_load_vector<T>(bp, offset[1]), sign));
				});
			});
		ccv_nnc_sycl_walk_each(queue, vectors, back, [=](const int64_t* const offset) {
			_ccv_nnc_cmul_store_vector(cp, c_datatype, offset[2], _ccv_nnc_cmul(_ccv_nnc_cmul_load_vector(ap, a_datatype, offset[0]), _ccv_nnc_cmul_load_vector(bp, b_datatype, offset[1]), sign));
		});
		return CCV_NNC_EXEC_SUCCESS;
	}
	// One complex number for each work-item. The innermost dimension of the views is the last one of the tensors, maybe with others
	// merged into it, thus, it consists of whole complex numbers.
	const int64_t a_step = views.stride[0][0];
	const int64_t b_step = views.stride[1][0];
	const int64_t c_step = views.stride[2][0];
	views.count /= 2;
	views.dim[0] /= 2;
	for (int i = 0; i < 3; i++)
		views.stride[i][0] *= 2;
	ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
		const float a0 = ccv_nnc_sycl_load(ap, a_datatype, offset[0]);
		const float a1 = ccv_nnc_sycl_load(ap, a_datatype, offset[0] + a_step);
		const float b0 = ccv_nnc_sycl_load(bp, b_datatype, offset[1]);
		const float b1 = sign * ccv_nnc_sycl_load(bp, b_datatype, offset[1] + b_step);
		ccv_nnc_sycl_store(cp, c_datatype, offset[2], a0 * b0 - a1 * b1);
		ccv_nnc_sycl_store(cp, c_datatype, offset[2] + c_step, a0 * b1 + a1 * b0);
	});
	return CCV_NNC_EXEC_SUCCESS;
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_CMUL_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_cmul_forw;
}
