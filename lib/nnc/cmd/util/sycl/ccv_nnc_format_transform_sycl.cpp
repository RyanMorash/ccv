#include <nnc/sycl/ccv_nnc_sycl.hpp>

// MARK - FORMAT_TRANSFORM

// A tensor in the order that every format agrees on: N, C, then up to CCV_NNC_MAX_DIM_ALLOC - 2 spatial dimensions, aligned at the
// last one. What a tensor doesn't have is 1.
typedef struct {
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
	int order[CCV_NNC_MAX_DIM_ALLOC]; // Where each dimension of the tensor went.
} ccv_nnc_canonical_t;

static ccv_nnc_canonical_t _ccv_nnc_canonical(const ccv_nnc_tensor_view_t* const tensor)
{
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	int n = -1; // Not every tensor has N.
	int c = 0;
	int i;
	switch (tensor->info.format)
	{
		case CCV_TENSOR_FORMAT_NCHW:
			if (nd == 2 || nd >= 4)
				n = 0, c = 1;
			break;
		case CCV_TENSOR_FORMAT_NHWC:
			c = nd - 1;
			if (nd == 2 || nd >= 4)
				n = 0;
			break;
		case CCV_TENSOR_FORMAT_CHWN:
			if (nd == 2 || nd >= 4)
				n = nd - 1;
			break;
		default:
			throw std::invalid_argument("unknown tensor format");
	}
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(tensor, stride);
	ccv_nnc_canonical_t canonical;
	for (i = 0; i < CCV_NNC_MAX_DIM_ALLOC; i++)
		canonical.dim[i] = 1, canonical.stride[i] = 0, canonical.order[i] = -1;
	int spatial = CCV_NNC_MAX_DIM_ALLOC;
	for (i = nd - 1; i >= 0; i--)
	{
		const int j = i == n ? 0 : (i == c ? 1 : --spatial);
		canonical.dim[j] = tensor->info.dim[i];
		canonical.stride[j] = stride[i];
		canonical.order[i] = j;
	}
	return canonical;
}

CCV_WARN_UNUSED(static int) _ccv_nnc_format_transform_views(const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const b, ccv_nnc_sycl_views_t<2>* const views)
{
	if (a->info.format == b->info.format)
		return ccv_nnc_sycl_views({a, b}, views) && !ccv_nnc_sycl_views_is_broadcast(*views, 0) && !ccv_nnc_sycl_views_is_broadcast(*views, 1);
	const int nd = ccv_nnc_tensor_nd(b->info.dim);
	if (nd > CCV_NNC_MAX_DIM_ALLOC - 2 || ccv_nnc_tensor_nd(a->info.dim) > CCV_NNC_MAX_DIM_ALLOC - 2)
		return 0;
	const ccv_nnc_canonical_t from = _ccv_nnc_canonical(a);
	const ccv_nnc_canonical_t to = _ccv_nnc_canonical(b);
	if (memcmp(from.dim, to.dim, sizeof(from.dim)) != 0)
		return 0;
	// Walk in the order of b, so what goes out is contiguous.
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
	int i;
	for (i = 0; i < nd; i++)
	{
		dim[i] = to.dim[to.order[i]];
		stride[0][i] = from.stride[to.order[i]];
		stride[1][i] = to.stride[to.order[i]];
	}
	return ccv_nnc_sycl_views_from_stride(nd, dim, stride, views);
}

static int _ccv_nnc_format_transform(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (output_size > input_size)
		return CCV_NNC_EXEC_INVALID;
	// Not CCV_NNC_SYCL_BEGIN, a plain copy can be between two devices.
	try {
		const ccv_nnc_sycl_scope_t scope(stream_context);
		ccv_nnc_sycl_check_tensors(inputs, input_size);
		ccv_nnc_sycl_check_tensors(outputs, output_size);
		const ccv_nnc_sycl_managed_scope_t managed(stream_context, 0, 0, outputs, output_size);
		int i;
		for (i = 0; i < output_size; i++)
		{
			const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[i];
			const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)outputs[i];
			if (a == b || !a || !b)
				continue;
			const size_t count = ccv_nnc_tensor_count(a->info);
			const size_t b_count = ccv_nnc_tensor_count(b->info);
			if (!count || !b_count) // Either one, as on CPU and CUDA. An optional tensor is disabled by making it empty.
				continue;
			if (count != b_count)
				return CCV_NNC_EXEC_INVALID;
			const size_t datatype_size = CCV_GET_DATA_TYPE_SIZE(a->info.datatype);
			if (a->info.format == b->info.format && CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(b) && datatype_size == (size_t)CCV_GET_DATA_TYPE_SIZE(b->info.datatype))
			{
				if (a->data.u8 != b->data.u8)
					ccv_nnc_sycl_copy(stream_context, b->data.u8, b->info.type, a->data.u8, a->info.type, count * datatype_size);
				continue;
			}
			ccv_nnc_sycl_views_t<2> views;
			if (a->info.datatype != b->info.datatype || !_ccv_nnc_format_transform_views(a, b, &views))
				return CCV_NNC_EXEC_INVALID;
			ccv_nnc_sycl_check_devices(stream_context, inputs + i, 1);
			ccv_nnc_sycl_check_devices(stream_context, outputs + i, 1);
			ccv_nnc_sycl_move(ccv_nnc_stream_context_get_queue(stream_context), views, a->data.u8, b->data.u8, datatype_size);
		}
	CCV_NNC_SYCL_END(cmd)
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_FORMAT_TRANSFORM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_16BF | CCV_64S | CCV_32S | CCV_8U;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_format_transform;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_FORMAT_TRANSFORM_BACKWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_16BF | CCV_64S | CCV_32S | CCV_8U;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_format_transform;
}

// MARK - TRANSPOSE

static int _ccv_nnc_transpose(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	if (output_size > input_size)
		return CCV_NNC_EXEC_INVALID;
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	const int axis[] = { cmd.info.transpose.axis[0], cmd.info.transpose.axis[1] };
	int i, j;
	for (i = 0; i < output_size; i++)
	{
		const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[i];
		const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)outputs[i];
		if (!a || !b || !ccv_nnc_tensor_count(b->info)) // Nothing to write, whatever a is.
			continue;
		const int nd = ccv_nnc_tensor_nd(a->info.dim);
		if (a->info.datatype != b->info.datatype || nd != ccv_nnc_tensor_nd(b->info.dim))
			return CCV_NNC_EXEC_INVALID;
		if (axis[0] < 0 || axis[0] >= nd || axis[1] < 0 || axis[1] >= nd)
			return CCV_NNC_EXEC_INVALID;
		int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
		int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_sycl_tensor_get_stride(a, stride[0]);
		ccv_nnc_sycl_tensor_get_stride(b, stride[1]);
		std::swap(stride[0][axis[0]], stride[0][axis[1]]);
		for (j = 0; j < nd; j++)
		{
			dim[j] = a->info.dim[j == axis[0] ? axis[1] : (j == axis[1] ? axis[0] : j)];
			if (dim[j] != b->info.dim[j])
				return CCV_NNC_EXEC_INVALID;
		}
		ccv_nnc_sycl_views_t<2> views;
		if (!ccv_nnc_sycl_views_from_stride(nd, dim, stride, &views))
			return CCV_NNC_EXEC_INVALID;
		if (a->data.u8 == b->data.u8 && views.contiguous())
			continue;
		ccv_nnc_sycl_move(queue, views, a->data.u8, b->data.u8, CCV_GET_DATA_TYPE_SIZE(a->info.datatype));
	}
	return CCV_NNC_EXEC_SUCCESS;
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_TRANSPOSE_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_16BF | CCV_64S | CCV_32S | CCV_8U;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_transpose;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_TRANSPOSE_BACKWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_16BF | CCV_64S | CCV_32S | CCV_8U;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_transpose;
}
