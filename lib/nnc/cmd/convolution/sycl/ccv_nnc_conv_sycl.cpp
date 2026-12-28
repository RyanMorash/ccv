#include "_ccv_nnc_conv_sycl.h"

#ifdef HAVE_ONEDNN
#include <vector>

enum {
	CCV_NNC_SYCL_CONV_ALIGNMENT = 64 // oneDNN requires this. If 16-bit data is not aligned to 4 bytes, it computes wrong values without an error.
};

static constexpr double CCV_NNC_SYCL_CONV_MAX_FLOP = 4e12; // Around 100 ms.
static constexpr double CCV_NNC_SYCL_CONV_MAX_FLOP_32F = 8e11;

// The primitive reads and writes in place if it can, everything else goes through the workspace. The dimensions are always batch,
// channel, and then what the kernel slides over, the strides tell the format.
struct _ccv_nnc_sycl_conv_operand_t {
	int datatype;
	uint8_t* data;
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
};

static bool _ccv_nnc_sycl_conv_is_aligned(const void* const data)
{
	return (uintptr_t)data % CCV_NNC_SYCL_CONV_ALIGNMENT == 0;
}

static int _ccv_nnc_sycl_conv_activation(const ccv_nnc_tensor_view_t* const tensor, const int size_nd, _ccv_nnc_sycl_conv_operand_t* const operand)
{
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	if (nd != size_nd + 1 && nd != size_nd + 2)
		return 0;
	if (tensor->info.format != CCV_TENSOR_FORMAT_NCHW && tensor->info.format != CCV_TENSOR_FORMAT_NHWC)
		return 0;
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(tensor, stride);
	const int has_batch = nd == size_nd + 2;
	const int c = tensor->info.format == CCV_TENSOR_FORMAT_NCHW ? has_batch : nd - 1;
	const int hw = tensor->info.format == CCV_TENSOR_FORMAT_NCHW ? has_batch + 1 : has_batch;
	operand->datatype = tensor->info.datatype;
	operand->data = tensor->data.u8;
	operand->dim[0] = has_batch ? tensor->info.dim[0] : 1;
	operand->stride[0] = has_batch ? stride[0] : stride[0] * tensor->info.dim[0];
	operand->dim[1] = tensor->info.dim[c];
	operand->stride[1] = stride[c];
	for (int i = 0; i < size_nd; i++)
	{
		operand->dim[i + 2] = tensor->info.dim[i + hw];
		operand->stride[i + 2] = stride[i + hw];
	}
	return 1;
}

// Returns the size in bytes.
static size_t _ccv_nnc_sycl_conv_set_dense(const int nd, const bool is_channel_first, _ccv_nnc_sycl_conv_operand_t* const operand)
{
	int64_t stride = 1;
	if (!is_channel_first)
	{
		operand->stride[1] = stride;
		stride *= operand->dim[1];
	}
	for (int i = nd - 1; i > 1; i--)
	{
		operand->stride[i] = stride;
		stride *= operand->dim[i];
	}
	if (is_channel_first)
	{
		operand->stride[1] = stride;
		stride *= operand->dim[1];
	}
	operand->stride[0] = stride;
	return (size_t)stride * operand->dim[0] * CCV_GET_DATA_TYPE_SIZE(operand->datatype);
}

static bool _ccv_nnc_sycl_conv_is_dense(const int nd, const bool is_channel_first, const _ccv_nnc_sycl_conv_operand_t& operand)
{
	_ccv_nnc_sycl_conv_operand_t dense = operand;
	_ccv_nnc_sycl_conv_set_dense(nd, is_channel_first, &dense);
	for (int i = 0; i < nd; i++)
		if (operand.dim[i] > 1 && operand.stride[i] != dense.stride[i])
			return false;
	return true;
}

static dnnl::memory::desc _ccv_nnc_sycl_conv_desc(const int nd, const _ccv_nnc_sycl_conv_operand_t& operand)
{
	const dnnl::memory::dims dim(operand.dim, operand.dim + nd);
	const dnnl::memory::dims stride(operand.stride, operand.stride + nd);
	return dnnl::memory::desc(dim, ccv_nnc_sycl_dnnl_datatype(operand.datatype), stride);
}

static void _ccv_nnc_sycl_conv_cast(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const int a_datatype, const uint8_t* const a, const int b_datatype, uint8_t* const b)
{
	if (a_datatype == b_datatype)
	{
		ccv_nnc_sycl_move(queue, views, a, b, CCV_GET_DATA_TYPE_SIZE(a_datatype));
		return;
	}
	const int status = ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a_datatype, [&](auto a_type) {
		using A = typename decltype(a_type)::type;
		return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(b_datatype, [&](auto b_type) {
			using B = typename decltype(b_type)::type;
			ccv_nnc_sycl_unary(queue, views, (const A*)a, (B*)b, [](const float x) { return x; });
		});
	});
	if (status != CCV_NNC_EXEC_SUCCESS)
		throw std::invalid_argument("cannot convert this data type");
}

// Copy between two operands of the same shape, except that b can have more channels. Then each channel of a is there several times.
static void _ccv_nnc_sycl_conv_copy(sycl::queue& queue, const int nd, const _ccv_nnc_sycl_conv_operand_t& a, const _ccv_nnc_sycl_conv_operand_t& b)
{
	int64_t a_stride[CCV_NNC_MAX_DIM_ALLOC];
	int64_t b_stride[CCV_NNC_MAX_DIM_ALLOC];
	int64_t dims[CCV_NNC_MAX_DIM_ALLOC];
	int i, j;
	const int64_t repeat = b.dim[1] / a.dim[1];
	for (i = 0; i < nd; i++)
	{
		dims[i] = a.dim[i];
		a_stride[i] = a.stride[i];
		b_stride[i] = i == 1 ? b.stride[i] * repeat : b.stride[i];
	}
	dims[nd] = repeat;
	a_stride[nd] = 0;
	b_stride[nd] = b.stride[1];
	// The order of the dimensions is the one of the memory of b.
	int order[CCV_NNC_MAX_DIM_ALLOC];
	for (i = 0; i < nd + 1; i++)
	{
		for (j = i; j > 0 && b_stride[order[j - 1]] < b_stride[i]; j--)
			order[j] = order[j - 1];
		order[j] = i;
	}
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
	for (i = 0; i < nd + 1; i++)
	{
		dim[i] = dims[order[i]];
		stride[0][i] = a_stride[order[i]];
		stride[1][i] = b_stride[order[i]];
	}
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views_from_stride(nd + 1, dim, stride, &views))
		throw std::invalid_argument("too many dimensions");
	_ccv_nnc_sycl_conv_cast(queue, views, a.datatype, a.data, b.datatype, b.data);
}

static void _ccv_nnc_sycl_conv_zero(sycl::queue& queue, const int nd, const _ccv_nnc_sycl_conv_operand_t& b)
{
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[1][CCV_NNC_MAX_DIM_ALLOC];
	for (int i = 0; i < nd; i++)
	{
		dim[i] = b.dim[i];
		stride[0][i] = b.stride[i];
	}
	ccv_nnc_sycl_views_t<1> views;
	if (!ccv_nnc_sycl_views_from_stride(nd, dim, stride, &views))
		throw std::invalid_argument("too many dimensions");
	if (CCV_GET_DATA_TYPE_SIZE(b.datatype) == sizeof(uint32_t))
	{
		uint32_t* const bp = (uint32_t*)b.data;
		ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
			bp[offset[0]] = 0;
		});
	} else {
		uint16_t* const bp = (uint16_t*)b.data;
		ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
			bp[offset[0]] = 0;
		});
	}
}

// Weights and bias. The primitive takes them dense and aligned, in the data type it asks for.
struct _ccv_nnc_sycl_conv_weight_t {
	const ccv_nnc_tensor_view_t* tensor;
	int datatype;
	bool is_copy;
	size_t dense;
	size_t copy;
	ccv_nnc_sycl_views_t<2> views;
	// For weights in the layout that the primitive prefers.
	dnnl::reorder::primitive_desc reorder;
	dnnl::memory::desc from, to;
	size_t prepared, scratchpad;
	ccv_nnc_sycl_weight_t weight;
	uint8_t* cached;
	int init(const ccv_nnc_tensor_view_t* const w, const int type)
	{
		tensor = w;
		datatype = type;
		const bool is_quantized = CCV_GET_DATA_TYPE(w->info.datatype) == CCV_QX;
		if (is_quantized && (!CCV_IS_TENSOR_CONTIGUOUS(w) || (CCV_IS_TENSOR_VIEW(w) && w->off != 0))) // Where the codes are depends on the shape.
			return 0;
		const int dense_datatype = ccv_nnc_sycl_dense_datatype(w->info);
		if (!(dense_datatype & (CCV_32F | CCV_16F | CCV_16BF)))
			return 0;
		const int nd = ccv_nnc_tensor_nd(w->info.dim);
		int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
		int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_sycl_tensor_get_stride(w, stride[0]);
		int64_t cstride = 1;
		for (int i = nd - 1; i >= 0; i--)
		{
			dim[i] = w->info.dim[i];
			stride[1][i] = cstride;
			cstride *= dim[i];
		}
		if (!ccv_nnc_sycl_views_from_stride(nd, dim, stride, &views))
			return 0;
		is_copy = dense_datatype != type || !views.contiguous() || (!is_quantized && !_ccv_nnc_sycl_conv_is_aligned(w->data.u8));
		return 1;
	}
	void reserve(ccv_nnc_sycl_workspace_t* const workspace)
	{
		dense = workspace->reserve(ccv_nnc_sycl_dense_workspace_size(tensor->info));
		copy = workspace->reserve(is_copy ? views.count * CCV_GET_DATA_TYPE_SIZE(datatype) : 0);
	}
	// from is what data gives, to is what the primitive wants. Returns 0 if there is no way to get there.
	int prepare(const dnnl::memory::desc& from, const dnnl::memory::desc& to, ccv_nnc_sycl_workspace_t* const workspace, ccv_nnc_stream_context_t* const stream_context)
	{
		this->from = from;
		this->to = to;
		const bool is_reorder = from != to;
		if ((is_reorder || is_copy || CCV_GET_DATA_TYPE(tensor->info.datatype) == CCV_QX) && CCV_IS_TENSOR_CONTIGUOUS(tensor))
		{
			std::vector<uint8_t> layout = this->to.get_blob();
			const std::vector<uint8_t> dense_layout = this->from.get_blob(); // The format of the tensor alone doesn't tell what is transposed or grouped.
			layout.insert(layout.end(), dense_layout.begin(), dense_layout.end());
			cached = weight.find(stream_context, tensor->data.u8, ccv_nnc_sycl_weight_key("layout", tensor->info, layout.data(), layout.size()), to.get_size());
			if (cached && !weight.is_empty())
				return 1;
		}
		if (is_reorder)
		{
			const dnnl::engine& engine = ccv_nnc_stream_context_get_dnnl_engine(stream_context);
			reorder = dnnl::reorder::primitive_desc(engine, from, engine, to, ccv_nnc_sycl_dnnl_attr(), true);
			if (!reorder || strstr(reorder.impl_info_str(), "ref"))
			{
				weight = ccv_nnc_sycl_weight_t();
				cached = 0;
				return 0;
			}
			prepared = workspace->reserve(cached ? 0 : to.get_size());
			scratchpad = workspace->reserve(reorder.scratchpad_desc().get_size());
		}
		reserve(workspace);
		return 1;
	}
	const uint8_t* prepared_data(sycl::queue& queue, const ccv_nnc_sycl_workspace_t& workspace, ccv_nnc_stream_context_t* const stream_context)
	{
		if (cached && !weight.is_empty())
			return cached;
		const uint8_t* const w = data(queue, workspace, stream_context);
		if (from == to && !cached)
			return w;
		uint8_t* const b = cached ? cached : workspace.at<uint8_t>(prepared);
		if (from == to)
			queue.memcpy(b, w, to.get_size());
		else
			ccv_nnc_sycl_dnnl_execute<dnnl::reorder>(reorder, { { DNNL_ARG_FROM, ccv_nnc_sycl_dnnl_memory(from, w, stream_context) }, { DNNL_ARG_TO, ccv_nnc_sycl_dnnl_memory(to, b, stream_context) } }, workspace.at<uint8_t>(scratchpad), stream_context);
		weight.set_ready(stream_context);
		return b;
	}
	const uint8_t* data(sycl::queue& queue, const ccv_nnc_sycl_workspace_t& workspace, ccv_nnc_stream_context_t* const stream_context) const
	{
		const uint8_t* const w = ccv_nnc_sycl_dense_data((const ccv_nnc_tensor_t*)tensor, workspace.at<uint8_t>(dense), stream_context);
		if (!is_copy)
			return w;
		uint8_t* const b = workspace.at<uint8_t>(copy);
		_ccv_nnc_sycl_conv_cast(queue, views, ccv_nnc_sycl_dense_datatype(tensor->info), w, datatype, b);
		return b;
	}
};

// The primitive slides over the rows of b in [i * step, i * step + rows), except that the last part ends with the last row. With
// that, all of them have the same shape, and there is only one kernel to compile.
struct _ccv_nnc_sycl_conv_part_t {
	int64_t count;
	int64_t step;
	int64_t rows;
};

static _ccv_nnc_sycl_conv_part_t _ccv_nnc_sycl_conv_split(const int64_t rows, const int64_t max_rows, const size_t row_size)
{
	_ccv_nnc_sycl_conv_part_t part = { 1, rows, rows };
	if (rows <= max_rows)
		return part;
	// Every part has to begin at an aligned address.
	int64_t align = 1;
	while (align * row_size % CCV_NNC_SYCL_CONV_ALIGNMENT != 0)
		align *= 2;
	const int64_t count = (rows + max_rows - 1) / max_rows;
	const int64_t step = ((rows + count - 1) / count + align - 1) / align * align;
	if (step + rows % align >= rows)
		return part;
	part.step = step;
	part.rows = step + rows % align;
	part.count = (rows - part.rows + step - 1) / step + 1;
	return part;
}

template<typename P, dnnl::algorithm ALGORITHM>
static int _ccv_nnc_sycl_conv(const ccv_nnc_sycl_conv_param_t& params, const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const w, const ccv_nnc_tensor_view_t* const bias, ccv_nnc_tensor_view_t* const b, ccv_nnc_stream_context_t* const stream_context)
{
	const int size_nd = params.size_nd;
	const int nd = size_nd + 2;
	int groups = params.groups;
	int i;
	_ccv_nnc_sycl_conv_operand_t source, dest;
	if (!_ccv_nnc_sycl_conv_activation(a, size_nd, &source) || !_ccv_nnc_sycl_conv_activation(b, size_nd, &dest))
		return CCV_NNC_EXEC_INVALID;
	const int datatypes = CCV_32F | CCV_16F | CCV_16BF;
	if (!(source.datatype & datatypes) || !(dest.datatype & datatypes))
		return CCV_NNC_EXEC_INVALID;
	if (ccv_nnc_tensor_nd(w->info.dim) != nd || (w->info.format != CCV_TENSOR_FORMAT_NCHW && w->info.format != CCV_TENSOR_FORMAT_NHWC))
		return CCV_NNC_EXEC_INVALID;
	const int is_oihw = w->info.format == CCV_TENSOR_FORMAT_NCHW;
	const int* const size = w->info.dim + (is_oihw ? 2 : 1);
	const int64_t outer = w->info.dim[0];
	const int64_t inner = is_oihw ? w->info.dim[1] : w->info.dim[nd - 1];
	if (groups < 1 || outer % groups != 0)
		return CCV_NNC_EXEC_INVALID;
	if (source.dim[0] != dest.dim[0] || source.dim[1] != (params.transpose ? outer : inner * groups) || dest.dim[1] != (params.transpose ? inner * groups : outer))
		return CCV_NNC_EXEC_INVALID;
	if (bias && ccv_nnc_tensor_count(bias->info) != dest.dim[1])
		return CCV_NNC_EXEC_INVALID;
	const int repeat = !params.transpose && groups > 1 && inner == 1 ? outer / groups : 1; // See below.
	groups *= repeat;
	// The weights are always dense: outer, inner, size or outer, size, inner.
	dnnl::memory::dims weight_dim, weight_stride;
	int64_t size_count = 1;
	for (i = 0; i < size_nd; i++)
		size_count *= size[i];
	if (groups > 1)
	{
		weight_dim.push_back(groups);
		weight_stride.push_back(outer / groups * inner * size_count);
	}
	const int64_t inner_stride = is_oihw ? size_count : 1;
	const int64_t outer_stride = inner * size_count;
	weight_dim.push_back(params.transpose ? inner : outer / groups);
	weight_stride.push_back(params.transpose ? inner_stride : outer_stride);
	weight_dim.push_back(params.transpose ? outer / groups : inner);
	weight_stride.push_back(params.transpose ? outer_stride : inner_stride);
	int64_t size_stride = is_oihw ? size_count : size_count * inner;
	dnnl::memory::dims stride, dilation, begin, end;
	bool is_padding_uneven = false;
	for (i = 0; i < size_nd; i++)
	{
		size_stride /= size[i];
		weight_dim.push_back(size[i]);
		weight_stride.push_back(size_stride);
		const int64_t extent = (size[i] - 1) * params.dilation[i] + 1;
		if (params.begin[i] < 0)
			return CCV_NNC_EXEC_INVALID;
		stride.push_back(params.stride[i]);
		dilation.push_back(params.dilation[i] - 1);
		begin.push_back(params.begin[i]);
		is_padding_uneven = is_padding_uneven || (params.begin[i] > params.stride[i] && params.begin[i] % params.stride[i] != 0 && (params.stride[i] & (params.stride[i] - 1)) != 0);
		if (params.transpose)
			end.push_back((source.dim[i + 2] - 1) * params.stride[i] + extent - params.begin[i] - dest.dim[i + 2]);
		else {
			const int64_t used = (dest.dim[i + 2] - 1) * params.stride[i] + extent - params.begin[i];
			if (used < 1)
				return CCV_NNC_EXEC_INVALID;
			end.push_back(ccv_max(used - source.dim[i + 2], 0));
			// The primitive only takes it if one more step doesn't fit into the source.
			if (source.dim[i + 2] - used >= params.stride[i])
				source.dim[i + 2] = used;
		}
	}
	// oneDNN 3.16 computes wrong values, without an error, for some rare cases:
	// 1. Convolutions with 1 input channel and 2 or 3 output channels in each group, for some sizes. The same weights make a depthwise
	//    convolution, if each input channel is there 2 or 3 times.
	// 2. Convolutions with channel last and a stride of 3, 6 or 7, if the padding at the beginning is larger than the stride, but not a
	//    multiple of it. A source with channel first is right.
	// 3. FP32 transposes from channel last to channel last, if the output is a few columns wide. An output with channel first is right.
	// 4. Views. For some of them it is wrong, for others it fails or even divides by 0. Thus, it only gets dense tensors.
	const size_t source_datatype_size = CCV_GET_DATA_TYPE_SIZE(source.datatype);
	const size_t dest_datatype_size = CCV_GET_DATA_TYPE_SIZE(dest.datatype);
	// The convolution reads a source with channel first by first making a copy that is as large as the source, unless the kernel is 1x1.
	// It is as fast to make the copy here, and that can be done in parts. The transpose is up to 20% faster if it gets the source as it is.
	const bool is_channel_first = source.dim[1] > 1 && source.stride[1] != 1;
	const bool is_source_channel_first = !params.transpose && is_padding_uneven;
	// Whoever else uses the device has to wait for as long as a kernel runs, thus, a large one is split, and that needs the copy.
	double flop = 2. * inner * size_count * dest.dim[0] * dest.dim[1];
	for (i = 0; i < size_nd; i++)
		flop *= dest.dim[i + 2];
	const double max_flop = source.datatype == CCV_32F ? CCV_NNC_SYCL_CONV_MAX_FLOP_32F : CCV_NNC_SYCL_CONV_MAX_FLOP;
	const bool is_source_copy = (!params.transpose && flop > max_flop) || repeat > 1 || !_ccv_nnc_sycl_conv_is_aligned(source.data) || !_ccv_nnc_sycl_conv_is_dense(nd, is_channel_first, source) || (is_channel_first ? !(params.transpose || size_count == 1 || is_source_channel_first) : is_source_channel_first);
	const bool is_dest_channel_first = params.transpose && source.datatype == CCV_32F && (is_source_copy || !is_channel_first);
	// There is no implementation for a transpose to BF16 from anything else.
	const bool is_dest_cast = params.transpose && dest.datatype == CCV_16BF && source.datatype != CCV_16BF;
	const bool is_dest_copy = is_dest_cast || !_ccv_nnc_sycl_conv_is_aligned(dest.data) || !_ccv_nnc_sycl_conv_is_dense(nd, dest.dim[1] > 1 && dest.stride[1] != 1, dest) || (is_dest_channel_first && dest.dim[1] > 1 && dest.stride[1] == 1);
	const int h = nd - 2;
	_ccv_nnc_sycl_conv_part_t part = { 1, dest.dim[h], dest.dim[h] };
	if (!params.transpose && is_source_copy)
	{
		// Large enough that what the parts share doesn't matter. For a volume, a row is as large as all of its slices together.
		const size_t max_size = (size_t)64 << 20;
		const int64_t min_rows = size_nd == 3 ? 16 : 64;
		int64_t source_count = 1;
		for (i = 0; i < nd; i++)
			if (i != h)
				source_count *= source.dim[i];
		int64_t max_rows = ccv_max((int64_t)(max_size / (source_count * repeat * source_datatype_size * stride[size_nd - 2])), min_rows);
		if (flop > max_flop)
			max_rows = ccv_min(max_rows, ccv_max((int64_t)(dest.dim[h] / (flop / max_flop)), (int64_t)16));
		part = _ccv_nnc_sycl_conv_split(dest.dim[h], max_rows, dest.stride[h] * dest_datatype_size);
	}
	const int64_t extent = (size[size_nd - 2] - 1) * params.dilation[size_nd - 2] + 1;
	const int64_t top = params.begin[size_nd - 2];
	_ccv_nnc_sycl_conv_operand_t source_part = source, dest_part = dest;
	source_part.dim[1] *= repeat;
	if (is_dest_cast)
		dest_part.datatype = CCV_32F;
	if (part.count > 1)
	{
		// The rows before the first and after the last one are a part of the copy.
		source_part.dim[h] = (part.rows - 1) * stride[size_nd - 2] + extent;
		dest_part.dim[h] = part.rows;
		begin[size_nd - 2] = end[size_nd - 2] = 0;
	}
	ccv_nnc_sycl_workspace_t workspace;
	const size_t source_part_size = _ccv_nnc_sycl_conv_set_dense(nd, is_source_copy ? is_source_channel_first : is_channel_first, &source_part);
	const size_t source_offset = workspace.reserve(is_source_copy ? source_part_size : 0);
	size_t dest_part_size = 0;
	if (is_dest_copy)
		dest_part_size = _ccv_nnc_sycl_conv_set_dense(nd, is_dest_channel_first, &dest_part);
	else if (part.count == 1)
		_ccv_nnc_sycl_conv_set_dense(nd, dest.dim[1] > 1 && dest.stride[1] != 1, &dest_part);
	// Otherwise, the parts are rows of a dense tensor, and only the distance between the images or channels is larger. That works.
	const size_t dest_offset = workspace.reserve(dest_part_size);
	_ccv_nnc_sycl_conv_weight_t weight = {}, bias_weight = {};
	if (!weight.init(w, source.datatype))
		return CCV_NNC_EXEC_INVALID;
	if (bias && !bias_weight.init(bias, ccv_nnc_sycl_dense_datatype(bias->info)))
		return CCV_NNC_EXEC_INVALID;
	const dnnl::memory::desc source_desc = _ccv_nnc_sycl_conv_desc(nd, source_part);
	const dnnl::memory::desc dest_desc = _ccv_nnc_sycl_conv_desc(nd, dest_part);
	const dnnl::memory::desc weight_desc(weight_dim, ccv_nnc_sycl_dnnl_datatype(source.datatype), weight_stride);
	const dnnl::memory::desc bias_desc = bias ? dnnl::memory::desc({ dest.dim[1] }, ccv_nnc_sycl_dnnl_datatype(bias_weight.datatype), dnnl::memory::format_tag::a) : dnnl::memory::desc();
	// With the weights as they are, the primitive brings them into the layout it prefers for each call, that can take longer than the
	// convolution. Here they are kept. Everything other than the plain convolutions is as before, this is about the ones that take the time.
	const bool is_any_layout = !params.transpose && groups == 1 && source.datatype != CCV_32F;
	typename P::primitive_desc pd;
	for (int is_any = is_any_layout; is_any >= 0; is_any--)
	{
		const dnnl::memory::desc desc = is_any ? dnnl::memory::desc(weight_dim, weight_desc.get_data_type(), dnnl::memory::format_tag::any) : weight_desc;
		pd = typename P::primitive_desc(ccv_nnc_stream_context_get_dnnl_engine(stream_context), dnnl::prop_kind::forward_inference, ALGORITHM, source_desc, desc, bias_desc, dest_desc, stride, dilation, begin, end, ccv_nnc_sycl_dnnl_attr(), true);
		if (ccv_nnc_sycl_dnnl_select(pd) && weight.prepare(weight_desc, pd.weights_desc(), &workspace, stream_context))
			break;
		if (!is_any)
			return CCV_NNC_EXEC_INVALID;
	}
	if (bias)
		bias_weight.reserve(&workspace);
	const size_t scratchpad = workspace.reserve(pd.scratchpad_desc().get_size());
	workspace.commit(stream_context);
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	std::unordered_map<int, dnnl::memory> args;
	args.insert({ DNNL_ARG_WEIGHTS, ccv_nnc_sycl_dnnl_memory(pd.weights_desc(), weight.prepared_data(queue, workspace, stream_context), stream_context) });
	if (bias)
		args.insert({ DNNL_ARG_BIAS, ccv_nnc_sycl_dnnl_memory(bias_desc, bias_weight.data(queue, workspace, stream_context), stream_context) });
	if (is_source_copy)
		source_part.data = workspace.at<uint8_t>(source_offset);
	for (int64_t j = 0; j < part.count; j++)
	{
		const int64_t row = j < part.count - 1 ? j * part.step : dest.dim[h] - part.rows;
		if (is_source_copy)
		{
			_ccv_nnc_sycl_conv_operand_t from = source, to = source_part;
			if (part.count > 1)
			{
				const int64_t source_row = row * stride[size_nd - 2] - top;
				const int64_t first = ccv_max(source_row, 0);
				const int64_t last = ccv_min(source_row + source_part.dim[h], source.dim[h]);
				_ccv_nnc_sycl_conv_operand_t zero = source_part;
				zero.dim[h] = ccv_min(first - source_row, source_part.dim[h]);
				if (zero.dim[h] > 0)
					_ccv_nnc_sycl_conv_zero(queue, nd, zero);
				zero.dim[h] = ccv_min(source_row + source_part.dim[h] - last, source_part.dim[h]);
				zero.data += (source_part.dim[h] - zero.dim[h]) * source_part.stride[h] * source_datatype_size;
				if (zero.dim[h] > 0)
					_ccv_nnc_sycl_conv_zero(queue, nd, zero);
				from.dim[h] = last - first;
				from.data += first * from.stride[h] * source_datatype_size;
				to.data += (first - source_row) * to.stride[h] * source_datatype_size;
			}
			if (from.dim[h] > 0)
				_ccv_nnc_sycl_conv_copy(queue, nd, from, to);
		}
		_ccv_nnc_sycl_conv_operand_t to = dest;
		to.dim[h] = part.rows;
		to.data += row * to.stride[h] * dest_datatype_size;
		dest_part.data = is_dest_copy ? workspace.at<uint8_t>(dest_offset) : to.data;
		args[DNNL_ARG_SRC] = ccv_nnc_sycl_dnnl_memory(source_desc, source_part.data, stream_context);
		args[DNNL_ARG_DST] = ccv_nnc_sycl_dnnl_memory(dest_desc, dest_part.data, stream_context);
		ccv_nnc_sycl_dnnl_execute<P>(pd, args, workspace.at<uint8_t>(scratchpad), stream_context);
		if (is_dest_copy)
			_ccv_nnc_sycl_conv_copy(queue, nd, dest_part, to);
	}
	return CCV_NNC_EXEC_SUCCESS;
}

int ccv_nnc_sycl_conv(const ccv_nnc_sycl_conv_param_t& params, const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const w, const ccv_nnc_tensor_view_t* const bias, ccv_nnc_tensor_view_t* const b, ccv_nnc_stream_context_t* const stream_context)
{
	if (params.transpose)
		return _ccv_nnc_sycl_conv<dnnl::deconvolution_forward, dnnl::algorithm::deconvolution_direct>(params, a, w, bias, b, stream_context);
	return _ccv_nnc_sycl_conv<dnnl::convolution_forward, dnnl::algorithm::convolution_direct>(params, a, w, bias, b, stream_context);
}
#else
int ccv_nnc_sycl_conv(const ccv_nnc_sycl_conv_param_t& params, const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const w, const ccv_nnc_tensor_view_t* const bias, ccv_nnc_tensor_view_t* const b, ccv_nnc_stream_context_t* const stream_context)
{
	return CCV_NNC_EXEC_INVALID;
}
#endif

static int _ccv_nnc_conv_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size >= 2);
	assert(output_size == 1);
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	const int size_nd = ccv_nnc_tensor_nd(cmd.info.size.dim) - 1;
	if (size_nd != 2 && size_nd != 3)
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_conv_param_t params = {};
	params.groups = cmd.info.convolution.groups;
	params.size_nd = size_nd;
	for (int i = 0; i < size_nd; i++)
	{
		params.stride[i] = ccv_max(hint.stride.dim[i], 1);
		params.begin[i] = hint.border.begin[i];
		params.dilation[i] = ccv_max(cmd.info.convolution.dilation[i], 1);
	}
	return ccv_nnc_sycl_conv(params, (const ccv_nnc_tensor_view_t*)inputs[0], (const ccv_nnc_tensor_view_t*)inputs[1], input_size > 2 ? (const ccv_nnc_tensor_view_t*)inputs[2] : 0, (ccv_nnc_tensor_view_t*)outputs[0], stream_context);
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_CONVOLUTION_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_QX;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_conv_forw;
}
