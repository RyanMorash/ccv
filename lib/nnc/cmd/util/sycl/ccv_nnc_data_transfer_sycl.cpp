#include <nnc/sycl/ccv_nnc_sycl.hpp>
#include <memory>

// Same as ccv_nnc_sycl_move, for memory on CPU.
static void _ccv_nnc_host_move(const ccv_nnc_sycl_views_t<2>& views, const uint8_t* const a, uint8_t* const b, const size_t datatype_size)
{
	if (!views.count)
		return;
	const bool is_contiguous = views.stride[0][0] == 1 && views.stride[1][0] == 1;
	const size_t count = views.count / views.dim[0];
	int64_t index[CCV_NNC_SYCL_MAX_DIM] = {};
	size_t i;
	int64_t j;
	int k;
	for (i = 0; i < count; i++)
	{
		int64_t offset[2] = {};
		for (k = 1; k < views.nd; k++)
			offset[0] += index[k] * views.stride[0][k], offset[1] += index[k] * views.stride[1][k];
		const uint8_t* const ap = a + offset[0] * datatype_size;
		uint8_t* const bp = b + offset[1] * datatype_size;
		if (is_contiguous)
			memcpy(bp, ap, views.dim[0] * datatype_size);
		else
			for (j = 0; j < views.dim[0]; j++)
				memcpy(bp + j * views.stride[1][0] * datatype_size, ap + j * views.stride[0][0] * datatype_size, datatype_size);
		for (k = 1; k < views.nd && ++index[k] == views.dim[k]; k++)
			index[k] = 0;
	}
}

static bool _ccv_nnc_is_gpu(const ccv_nnc_tensor_t* const tensor)
{
	return CCV_TENSOR_GET_MEMORY(tensor->info.type) == CCV_TENSOR_GPU_MEMORY;
}

// Runs f(stream) on a stream that can access this tensor. If that is not the given one, f runs on the NULL stream of the device
// that owns the tensor, between what is already on the given stream and what comes next.
template<typename F>
static void _ccv_nnc_on_device_of(const ccv_nnc_tensor_t* const tensor, ccv_nnc_stream_context_t* const stream_context, const F f)
{
	if (stream_context && ccv_nnc_sycl_is_accessible(stream_context, tensor->data.u8))
	{
		const ccv_nnc_sycl_scope_t scope(stream_context);
		f(stream_context);
		return;
	}
	if (stream_context)
		ccv_nnc_synchronize_stream_context(stream_context);
	ccv_nnc_sycl_use_device_of(tensor->data.u8);
	{
		const ccv_nnc_sycl_scope_t scope(0);
		if (!ccv_nnc_sycl_is_accessible(0, tensor->data.u8))
			throw std::runtime_error("a tensor on GPU has memory from somewhere else");
		f((ccv_nnc_stream_context_t*)0);
	}
	ccv_nnc_stream_compat_drain(0);
}

// The views from a tensor to the same shape without gaps.
static ccv_nnc_sycl_views_t<2> _ccv_nnc_pack_views(const ccv_nnc_tensor_view_t* const tensor)
{
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
	int64_t cstride = 1;
	int i;
	ccv_nnc_sycl_tensor_get_stride(tensor, stride[0]);
	for (i = nd - 1; i >= 0; i--)
	{
		dim[i] = tensor->info.dim[i];
		stride[1][i] = cstride;
		cstride *= dim[i];
	}
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views_from_stride(nd, dim, stride, &views))
		throw std::invalid_argument("the view has too many dimensions");
	return views;
}

static ccv_nnc_sycl_views_t<2> _ccv_nnc_unpack_views(const ccv_nnc_tensor_view_t* const tensor)
{
	ccv_nnc_sycl_views_t<2> views = _ccv_nnc_pack_views(tensor);
	int i;
	for (i = 0; i < CCV_NNC_SYCL_MAX_DIM; i++)
		std::swap(views.stride[0][i], views.stride[1][i]);
	return views;
}

// From a tensor on GPU to memory without gaps on CPU.
static void _ccv_nnc_download(const ccv_nnc_tensor_view_t* const a, uint8_t* const host, const size_t datatype_size, ccv_nnc_stream_context_t* const stream_context)
{
	const ccv_nnc_sycl_views_t<2> views = _ccv_nnc_pack_views(a);
	const size_t size = views.count * datatype_size;
	const uint8_t* data = a->data.u8;
	if (!views.contiguous())
	{
		ccv_nnc_sycl_workspace_t workspace;
		const size_t dense = workspace.reserve(size);
		workspace.commit(stream_context);
		ccv_nnc_sycl_move(ccv_nnc_stream_context_get_queue(stream_context), views, data, workspace.at<uint8_t>(dense), datatype_size);
		data = workspace.at<uint8_t>(dense);
	}
	ccv_nnc_sycl_copy(stream_context, host, CCV_TENSOR_CPU_MEMORY, data, a->info.type, size);
}

// From memory without gaps on CPU to a tensor on GPU.
static void _ccv_nnc_upload(const uint8_t* const host, const ccv_nnc_tensor_view_t* const b, const size_t datatype_size, ccv_nnc_stream_context_t* const stream_context)
{
	const ccv_nnc_sycl_views_t<2> views = _ccv_nnc_unpack_views(b);
	const size_t size = views.count * datatype_size;
	if (views.contiguous())
	{
		ccv_nnc_sycl_copy(stream_context, b->data.u8, b->info.type, host, CCV_TENSOR_CPU_MEMORY, size);
		return;
	}
	ccv_nnc_sycl_workspace_t workspace;
	const size_t dense = workspace.reserve(size);
	workspace.commit(stream_context);
	ccv_nnc_sycl_copy(stream_context, workspace.at<uint8_t>(dense), b->info.type, host, CCV_TENSOR_CPU_MEMORY, size);
	ccv_nnc_sycl_move(ccv_nnc_stream_context_get_queue(stream_context), views, workspace.at<uint8_t>(dense), b->data.u8, datatype_size);
}

// At least one of these two is on GPU.
static void _ccv_nnc_strided_transfer(const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const b, const ccv_nnc_sycl_views_t<2>& views, ccv_nnc_stream_context_t* const stream_context)
{
	const size_t datatype_size = CCV_GET_DATA_TYPE_SIZE(a->info.datatype);
	const size_t size = views.count * datatype_size;
	const bool a_is_gpu = _ccv_nnc_is_gpu((const ccv_nnc_tensor_t*)a);
	const bool b_is_gpu = _ccv_nnc_is_gpu((const ccv_nnc_tensor_t*)b);
	bool is_moved = false;
	if (a_is_gpu && b_is_gpu)
		_ccv_nnc_on_device_of((const ccv_nnc_tensor_t*)a, stream_context, [&](ccv_nnc_stream_context_t* const stream_context) {
			is_moved = ccv_nnc_sycl_is_accessible(stream_context, b->data.u8);
			if (is_moved)
				ccv_nnc_sycl_move(ccv_nnc_stream_context_get_queue(stream_context), views, a->data.u8, b->data.u8, datatype_size);
		});
	if (is_moved)
		return;
	const ccv_nnc_sycl_views_t<2> a_views = _ccv_nnc_pack_views(a);
	const ccv_nnc_sycl_views_t<2> b_views = _ccv_nnc_unpack_views(b);
	// The copies below return after they finished if this is on one side, thus, it can go away after them.
	std::unique_ptr<uint8_t[]> packed;
	if ((a_is_gpu || !a_views.contiguous()) && (b_is_gpu || !b_views.contiguous()))
		packed.reset(new uint8_t[size]);
	uint8_t* const host = packed ? packed.get() : (a_is_gpu ? b->data.u8 : a->data.u8);
	if (a_is_gpu)
		_ccv_nnc_on_device_of((const ccv_nnc_tensor_t*)a, stream_context, [&](ccv_nnc_stream_context_t* const stream_context) {
			_ccv_nnc_download(a, host, datatype_size, stream_context);
		});
	else if (host != a->data.u8) {
		// Something that is still on the stream can write to a.
		ccv_nnc_synchronize_stream_context(stream_context);
		_ccv_nnc_host_move(a_views, a->data.u8, host, datatype_size);
	}
	if (b_is_gpu)
		_ccv_nnc_on_device_of((const ccv_nnc_tensor_t*)b, stream_context, [&](ccv_nnc_stream_context_t* const stream_context) {
			_ccv_nnc_upload(host, b, datatype_size, stream_context);
		});
	else if (host != b->data.u8)
		_ccv_nnc_host_move(b_views, host, b->data.u8, datatype_size);
}

// Whether the bytes of a mean the same for b. The size of a quantized tensor and the layout of its data also depend on the reserved
// field (the block size of a palette, or the format of packed int8), and with row-wise scales on the last dimension.
static bool _ccv_nnc_is_same_qx(const ccv_nnc_tensor_param_t a, const ccv_nnc_tensor_param_t b)
{
	if (a.datatype != b.datatype)
		return false;
	const int subtype = a.datatype & 0xf00;
	if (((subtype >= 0x400 && subtype <= 0x800) || subtype == CCV_NNC_QX_8I_ROWWISE_X) && a.reserved != b.reserved)
		return false;
	return ccv_nnc_tensor_data_size_without_padding(a) == ccv_nnc_tensor_data_size_without_padding(b);
}

static int _ccv_nnc_data_transfer(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	const int size = ccv_min(input_size, output_size);
	int i, has_contiguous = 0, has_strided = 0;
	int has_gpu = stream_context && CCV_STREAM_GET_CONTEXT(stream_context->type) == CCV_STREAM_CONTEXT_GPU;
	ccv_nnc_sycl_views_t<2> views;
	for (i = 0; i < size; i++)
	{
		const ccv_nnc_tensor_t* const a = inputs[i];
		const ccv_nnc_tensor_t* const b = outputs[i];
		if (a == b || !a || !b)
			continue;
		if (ccv_nnc_tensor_count(a->info) != ccv_nnc_tensor_count(b->info))
			return CCV_NNC_EXEC_INVALID;
		const int is_contiguous = CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(b);
		if (CCV_GET_DATA_TYPE(a->info.datatype) == CCV_QX || CCV_GET_DATA_TYPE(b->info.datatype) == CCV_QX)
		{
			if (!is_contiguous || !_ccv_nnc_is_same_qx(a->info, b->info))
				return CCV_NNC_EXEC_INVALID;
		} else if (CCV_GET_DATA_TYPE_SIZE(a->info.datatype) != CCV_GET_DATA_TYPE_SIZE(b->info.datatype))
			return CCV_NNC_EXEC_INVALID;
		if (is_contiguous)
			has_contiguous = 1;
		else {
			has_strided = 1;
			if (!ccv_nnc_sycl_views({(const ccv_nnc_tensor_view_t*)a, (const ccv_nnc_tensor_view_t*)b}, &views) || ccv_nnc_sycl_views_is_broadcast(views, 0) || ccv_nnc_sycl_views_is_broadcast(views, 1))
				return CCV_NNC_EXEC_INVALID;
		}
		if (_ccv_nnc_is_gpu(a) || _ccv_nnc_is_gpu(b))
			has_gpu = 1;
	}
	if (!has_gpu) // This may run without any GPU.
	{
		for (i = 0; i < size; i++)
		{
			const ccv_nnc_tensor_t* const a = inputs[i];
			ccv_nnc_tensor_t* const b = outputs[i];
			if (a == b || !a || !b || a->data.u8 == b->data.u8)
				continue;
			if (CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(b))
				memcpy(b->data.u8, a->data.u8, ccv_nnc_tensor_data_size_without_padding(a->info));
			else {
				(void)ccv_nnc_sycl_views({(const ccv_nnc_tensor_view_t*)a, (const ccv_nnc_tensor_view_t*)b}, &views);
				_ccv_nnc_host_move(views, a->data.u8, b->data.u8, CCV_GET_DATA_TYPE_SIZE(a->info.datatype));
			}
		}
		return CCV_NNC_EXEC_SUCCESS;
	}
	// Not CCV_NNC_SYCL_BEGIN, the tensors can be on different devices.
	try {
		ccv_nnc_sycl_check_tensors(inputs, size);
		ccv_nnc_sycl_check_tensors(outputs, size);
		const ccv_nnc_sycl_managed_scope_t managed(stream_context, 0, 0, outputs, size);
		if (has_contiguous)
		{
			const ccv_nnc_sycl_scope_t scope(stream_context);
			for (i = 0; i < size; i++)
			{
				const ccv_nnc_tensor_t* const a = inputs[i];
				const ccv_nnc_tensor_t* const b = outputs[i];
				if (a && b && a->data.u8 != b->data.u8 && CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(b))
					ccv_nnc_sycl_copy(stream_context, b->data.u8, b->info.type, a->data.u8, a->info.type, ccv_nnc_tensor_data_size_without_padding(a->info));
			}
		}
		for (i = 0; has_strided && i < size; i++)
		{
			const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[i];
			const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)outputs[i];
			if (a == b || !a || !b || (CCV_IS_TENSOR_CONTIGUOUS(a) && CCV_IS_TENSOR_CONTIGUOUS(b)))
				continue;
			(void)ccv_nnc_sycl_views({a, b}, &views);
			if (!views.count || (a->data.u8 == b->data.u8 && memcmp(views.stride[0], views.stride[1], sizeof(views.stride[0])) == 0))
				continue;
			if (_ccv_nnc_is_gpu((const ccv_nnc_tensor_t*)a) || _ccv_nnc_is_gpu((const ccv_nnc_tensor_t*)b))
				_ccv_nnc_strided_transfer(a, b, views, stream_context);
			else {
				ccv_nnc_synchronize_stream_context(stream_context);
				_ccv_nnc_host_move(views, a->data.u8, b->data.u8, CCV_GET_DATA_TYPE_SIZE(a->info.datatype));
			}
		}
	CCV_NNC_SYCL_END(cmd)
	return CCV_NNC_EXEC_SUCCESS;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_DATA_TRANSFER_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_64S | CCV_32S | CCV_8U | CCV_QX | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY | CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_data_transfer;
}

REGISTER_COMMAND_BACKEND(CCV_NNC_DATA_TRANSFER_BACKWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_64F | CCV_32F | CCV_16F | CCV_64S | CCV_32S | CCV_8U | CCV_QX | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_CPU_MEMORY | CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_data_transfer;
}
