#include "_ccv_nnc_gemm_sycl.h"

#ifdef HAVE_ONEDNN
#include <mutex>

// MARK - Primitives

enum {
	CCV_NNC_SYCL_GEMM_MAX_BATCH_DIM = 4, // More are refused by oneDNN.
	CCV_NNC_SYCL_GEMM_MAX_PRIMITIVE_DIM = CCV_NNC_SYCL_GEMM_MAX_BATCH_DIM + 3,
	CCV_NNC_SYCL_GEMM_PRIMITIVE_CACHE_SIZE = 1024,
	CCV_NNC_SYCL_GEMM_QUANTIZE_SIZE = 128 * 1024 * 1024, // How much memory the int8 activations can take at a time,
	CCV_NNC_SYCL_GEMM_QUANTIZE_MIN_ROWS = 4096 // unless that is less than this many rows, which would be slower.
};

struct ccv_nnc_sycl_gemm_primitive_t {
	dnnl::matmul primitive;
	dnnl::memory::desc a, w, scale, a_scale, bias, b, scratchpad;
	size_t scratchpad_size;
};

struct _ccv_nnc_sycl_gemm_key_t {
	int64_t values[8 + CCV_NNC_SYCL_GEMM_MAX_PRIMITIVE_DIM * 5];
	bool operator==(const _ccv_nnc_sycl_gemm_key_t& other) const { return memcmp(values, other.values, sizeof(values)) == 0; }
};

struct _ccv_nnc_sycl_gemm_key_hash_t {
	size_t operator()(const _ccv_nnc_sycl_gemm_key_t& key) const
	{
		uint64_t hash = 0;
		for (const int64_t value : key.values)
			hash = (hash ^ (uint64_t)value) * 0x9e3779b97f4a7c15ull, hash ^= hash >> 32;
		return hash;
	}
};

// oneDNN has a cache too, but creating a primitive descriptor to look it up takes longer than the submission.
struct _ccv_nnc_sycl_gemm_cache_t {
	std::mutex mutex;
	std::unordered_map<_ccv_nnc_sycl_gemm_key_t, std::shared_ptr<const ccv_nnc_sycl_gemm_primitive_t>, _ccv_nnc_sycl_gemm_key_hash_t> primitives;
};

static _ccv_nnc_sycl_gemm_cache_t& _ccv_nnc_sycl_gemm_cache(void)
{
	static _ccv_nnc_sycl_gemm_cache_t* const cache = new _ccv_nnc_sycl_gemm_cache_t(); // Never freed, oneDNN may be gone at exit.
	return *cache;
}

static dnnl::memory::data_type _ccv_nnc_sycl_gemm_dnnl_datatype(const int datatype)
{
	return datatype == CCV_NNC_SYCL_GEMM_8I ? dnnl::memory::data_type::s8 : ccv_nnc_sycl_dnnl_datatype(datatype);
}

// The last two dimensions are row and col, everything before are batches.
static dnnl::memory::desc _ccv_nnc_sycl_gemm_desc(const ccv_nnc_sycl_gemm_param_t& params, const ccv_nnc_sycl_gemm_operand_t& operand, const int row, const int col)
{
	const int nd = params.nd - 1;
	dnnl::memory::dims dim(nd), stride(nd);
	int64_t bound = 1;
	for (int i = nd - 1; i >= 0; i--)
	{
		const int j = i == nd - 1 ? col : (i == nd - 2 ? row : i);
		dim[i] = operand.stride[j] ? params.dim[j] : 1;
		stride[i] = operand.stride[j] ? operand.stride[j] : bound;
		if (i == nd - 2 && !operand.stride[j] && stride[nd - 1] > 1) // A vector with a stride is a matrix with one contiguous column.
			stride[i] = 1;
		bound = ccv_max(bound, dim[i] * stride[i]);
	}
	return dnnl::memory::desc(dim, _ccv_nnc_sycl_gemm_dnnl_datatype(operand.datatype), stride);
}

// Returns 0 if oneDNN only has a reference implementation for it.
static std::shared_ptr<const ccv_nnc_sycl_gemm_primitive_t> _ccv_nnc_sycl_gemm_primitive(const ccv_nnc_sycl_gemm_param_t& params, const ccv_nnc_stream_context_t* const stream_context)
{
	const int nd = params.nd;
	const int m = nd - 3, k = nd - 2, n = nd - 1;
	assert(nd <= CCV_NNC_SYCL_GEMM_MAX_PRIMITIVE_DIM);
	_ccv_nnc_sycl_gemm_key_t key = {};
	int64_t* values = key.values;
	const dnnl::engine& engine = ccv_nnc_stream_context_get_dnnl_engine(stream_context);
	*values++ = (int64_t)(uintptr_t)&engine; // There is one for each GPU. A device id is not enough, ccv_nnc_set_device_permutation changes these.
	*values++ = nd;
	for (const ccv_nnc_sycl_gemm_operand_t* const operand : { &params.a, &params.w, &params.scale, &params.a_scale, &params.bias, &params.b })
		*values++ = operand->datatype;
	for (int i = 0; i < nd; i++)
	{
		*values++ = params.dim[i];
		*values++ = params.a.stride[i];
		*values++ = params.w.stride[i];
		*values++ = params.bias.datatype ? params.bias.stride[i] : 0;
		*values++ = params.b.stride[i];
	}
	_ccv_nnc_sycl_gemm_cache_t& cache = _ccv_nnc_sycl_gemm_cache();
	{
		std::lock_guard<std::mutex> lock(cache.mutex);
		const auto found = cache.primitives.find(key);
		if (found != cache.primitives.end())
			return found->second;
	}
	// It takes up to 100ms to generate a new kernel, other streams shouldn't wait for that.
	std::shared_ptr<ccv_nnc_sycl_gemm_primitive_t> primitive(new ccv_nnc_sycl_gemm_primitive_t());
	dnnl::primitive_attr attr = ccv_nnc_sycl_dnnl_matmul_attr();
	primitive->a = _ccv_nnc_sycl_gemm_desc(params, params.a, m, k);
	primitive->w = _ccv_nnc_sycl_gemm_desc(params, params.w, k, n);
	primitive->b = _ccv_nnc_sycl_gemm_desc(params, params.b, m, n);
	if (params.scale.datatype)
	{
		const dnnl::memory::data_type datatype = ccv_nnc_sycl_dnnl_datatype(params.scale.datatype);
		if (!params.a_scale.datatype) // The codes are multiplied as the data type of a, and scaled afterwards.
			attr.set_fpmath_mode(params.a.datatype == CCV_16F ? dnnl::fpmath_mode::f16 : (params.a.datatype == CCV_16BF ? dnnl::fpmath_mode::bf16 : dnnl::fpmath_mode::strict), true);
		attr.set_scales(DNNL_ARG_WEIGHTS, 1 << (nd - 2), {}, datatype);
		primitive->scale = dnnl::memory::desc({ params.dim[n] }, datatype, dnnl::memory::format_tag::a);
	}
	if (params.a_scale.datatype)
	{
		attr.set_scales(DNNL_ARG_SRC, (1 << 0) | (1 << 1), { 1, params.dim[k] }, dnnl::memory::data_type::f32);
		primitive->a_scale = dnnl::memory::desc({ params.dim[m], 1 }, dnnl::memory::data_type::f32, dnnl::memory::format_tag::ab);
	}
	dnnl::matmul::primitive_desc pd;
	if (params.bias.datatype)
	{
		primitive->bias = _ccv_nnc_sycl_gemm_desc(params, params.bias, m, n);
		pd = dnnl::matmul::primitive_desc(engine, primitive->a, primitive->w, primitive->bias, primitive->b, attr, true);
	} else
		pd = dnnl::matmul::primitive_desc(engine, primitive->a, primitive->w, primitive->b, attr, true);
	if (ccv_nnc_sycl_dnnl_select(pd))
	{
		primitive->primitive = dnnl::matmul(pd);
		primitive->scratchpad = pd.scratchpad_desc();
		primitive->scratchpad_size = primitive->scratchpad.get_size();
	} else
		primitive.reset();
	std::lock_guard<std::mutex> lock(cache.mutex);
	if (cache.primitives.size() >= CCV_NNC_SYCL_GEMM_PRIMITIVE_CACHE_SIZE)
		cache.primitives.clear();
	cache.primitives[key] = primitive;
	return primitive;
}

// MARK - Shapes

int ccv_nnc_sycl_gemm_stride(const ccv_nnc_tensor_view_t* const tensor, const int transpose[2], const ccv_nnc_sycl_gemm_param_t& params, const int row, const int col, ccv_nnc_sycl_gemm_operand_t* const operand)
{
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(tensor, stride);
	memset(operand->stride, 0, sizeof(operand->stride));
	const bool is_transpose = nd > 1 && transpose[0] != transpose[1];
	if (is_transpose && (ccv_min(transpose[0], transpose[1]) != nd - 2 || ccv_max(transpose[0], transpose[1]) != nd - 1)) // Only the last two.
		return 0;
	for (int i = nd - 1; i >= 0; i--)
	{
		int j = params.nd - 1 - (nd - i); // One less dimension than params, which has m, k and n.
		if (i == nd - 1)
			j = is_transpose ? row : col;
		else if (i == nd - 2)
			j = is_transpose ? col : row;
		if (tensor->info.dim[i] == 1)
			continue;
		if (j < 0 || params.dim[j] != tensor->info.dim[i])
			return 0;
		operand->stride[j] = stride[i];
	}
	return 1;
}

// Drops the dimensions of size 1, merges the ones that all operands walk contiguously, and makes the largest one that w repeats m.
// Hence, batches with the same weights turn into a single multiplication. The ones that both a and w repeat go first, oneDNN
// wouldn't take them.
static ccv_nnc_sycl_gemm_param_t _ccv_nnc_sycl_gemm_normalize(const ccv_nnc_sycl_gemm_param_t& params)
{
	ccv_nnc_sycl_gemm_param_t normalized = params;
	ccv_nnc_sycl_gemm_operand_t* const operands[] = { &normalized.a, &normalized.w, &normalized.bias, &normalized.b };
	const int k = params.nd - 2;
	int nd = 0;
	int m = -1;
	for (int i = 0; i < k; i++)
	{
		const int64_t dim = normalized.dim[i];
		if (dim == 1)
			continue;
		bool merge = nd > 0;
		for (const auto operand : operands)
			merge = merge && operand->stride[nd - 1] == operand->stride[i] * dim;
		if (!merge)
			++nd;
		normalized.dim[nd - 1] = merge ? normalized.dim[nd - 1] * dim : dim;
		for (const auto operand : operands)
			operand->stride[nd - 1] = operand->stride[i];
	}
	for (int i = 0, repeat = 0; i < nd; i++)
		if (normalized.a.stride[i] == 0 && normalized.w.stride[i] == 0)
		{
			for (int j = i; j > repeat; j--)
			{
				std::swap(normalized.dim[j], normalized.dim[j - 1]);
				for (const auto operand : operands)
					std::swap(operand->stride[j], operand->stride[j - 1]);
			}
			++repeat;
		}
	for (int i = 0; i < nd; i++)
		if (normalized.a.stride[i] != 0 && normalized.w.stride[i] == 0 && (m < 0 || normalized.dim[i] >= normalized.dim[m]))
			m = i;
	// Move m to the end, there is always space for it, because it was there before.
	const int64_t m_dim = m < 0 ? 1 : normalized.dim[m];
	int64_t m_stride[4];
	for (int j = 0; j < 4; j++)
		m_stride[j] = m < 0 ? 0 : operands[j]->stride[m];
	if (m >= 0)
	{
		for (int i = m; i < nd - 1; i++)
		{
			normalized.dim[i] = normalized.dim[i + 1];
			for (const auto operand : operands)
				operand->stride[i] = operand->stride[i + 1];
		}
		--nd;
	}
	normalized.dim[nd] = m_dim;
	for (int j = 0; j < 4; j++)
		operands[j]->stride[nd] = m_stride[j];
	++nd;
	for (int i = k; i < k + 2; i++, nd++)
	{
		normalized.dim[nd] = params.dim[i];
		for (int j = 0; j < 4; j++)
			operands[j]->stride[nd] = params.dim[i] == 1 ? 0 : operands[j]->stride[i];
	}
	normalized.nd = nd;
	return normalized;
}

// oneDNN takes a matrix if either the rows or the columns are contiguous.
static bool _ccv_nnc_sycl_gemm_is_matrix(const ccv_nnc_sycl_gemm_operand_t& operand, const int row, const int col)
{
	return operand.stride[row] <= 1 || operand.stride[col] <= 1;
}

// oneDNN 3.16 derives the alignment of a and w from their strides, never looks at the pointer, and loads whole words. If the pointer
// is less aligned than that, the result is wrong (it is the matrix that starts one element earlier), hence, check that here.
static bool _ccv_nnc_sycl_gemm_is_aligned(const ccv_nnc_sycl_gemm_operand_t& operand)
{
	return (((uintptr_t)operand.data + operand.offset) & 3) == 0;
}

// MARK - Multiplications

void ccv_nnc_sycl_gemm_t::decode(const ccv_nnc_tensor_view_t* const tensor, const bool is_8i, const size_t size, ccv_nnc_sycl_gemm_operand_t* const operand)
{
	ccv_nnc_sycl_weight_t weight;
	uint8_t* const data = weight.find(stream_context, tensor->data.u8, ccv_nnc_sycl_weight_key(is_8i ? "8i" : "dense", tensor->info), size);
	operand->data = data;
	operand->offset = data ? 0 : workspace.reserve(size);
	decodes.push_back({ tensor, data, operand->offset, is_8i, std::move(weight) });
}

int ccv_nnc_sycl_gemm_t::tensor(const ccv_nnc_tensor_view_t* const tensor, ccv_nnc_sycl_gemm_operand_t* const operand, ccv_nnc_sycl_gemm_operand_t* const scale)
{
	operand->offset = 0;
	operand->data = tensor->data.u8;
	operand->datatype = tensor->info.datatype;
	operand->is_rotated = false;
	if (CCV_GET_DATA_TYPE(tensor->info.datatype) != CCV_QX)
		return tensor->info.datatype == CCV_32F || tensor->info.datatype == CCV_16F || tensor->info.datatype == CCV_16BF;
	if (!CCV_IS_TENSOR_CONTIGUOUS(tensor) || (CCV_IS_TENSOR_VIEW(tensor) && tensor->off != 0)) // Where the codes are depends on the shape.
		return 0;
	const int datatype = ccv_nnc_sycl_dense_datatype(tensor->info);
	if (datatype != CCV_32F && datatype != CCV_16F && datatype != CCV_16BF)
		return 0;
	const int subtype = tensor->info.datatype & 0xf00;
	const size_t count = ccv_nnc_tensor_count(tensor->info);
	const size_t row_length = tensor->info.dim[ccv_nnc_tensor_nd(tensor->info.dim) - 1];
	const size_t row_count = count / row_length;
	if (scale && subtype == CCV_NNC_QX_8I_ROWWISE)
	{
		operand->datatype = CCV_NNC_SYCL_GEMM_8I;
		scale->data = tensor->data.u8;
		scale->offset = (count + 127) & ~(size_t)127;
		scale->datatype = datatype;
		return 1;
	}
	const int format = tensor->info.reserved & ~CCV_NNC_QX_8I_ROWWISE_HADAMARD_256;
	if (scale && subtype == CCV_NNC_QX_8I_ROWWISE_X && (format == CCV_NNC_QX_8I_ROWWISE_Q2_K || format == CCV_NNC_QX_8I_ROWWISE_Q3_K || format == CCV_NNC_QX_8I_ROWWISE_Q4_K || format == CCV_NNC_QX_8I_ROWWISE_Q5_K || format == CCV_NNC_QX_8I_ROWWISE_Q6_K))
	{
		operand->datatype = CCV_NNC_SYCL_GEMM_8I;
		operand->is_rotated = !!(tensor->info.reserved & CCV_NNC_QX_8I_ROWWISE_HADAMARD_256);
		decode(tensor, true, ((count + 127) & ~(size_t)127) + row_count * CCV_GET_DATA_TYPE_SIZE(datatype), operand);
		scale->data = operand->data;
		scale->offset = operand->offset + ((count + 127) & ~(size_t)127);
		scale->datatype = datatype;
		return 1;
	}
	operand->datatype = datatype;
	decode(tensor, false, ccv_nnc_sycl_dense_workspace_size(tensor->info), operand);
	return 1;
}

// Replaces the operand by a dense copy in the workspace. For the output, it is copied back at the end. is_rotated is for a: the copy is a R.
int ccv_nnc_sycl_gemm_t::dense(const ccv_nnc_sycl_gemm_param_t& params, const int datatype, const bool is_output, ccv_nnc_sycl_gemm_operand_t* const operand, const bool is_rotated)
{
	copy_t copy = {};
	copy.from = *operand;
	copy.to = *operand;
	copy.to.data = 0;
	copy.to.datatype = datatype;
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
	int order[CCV_NNC_SYCL_GEMM_MAX_DIM];
	int i, nd = 0;
	for (i = 0; i < params.nd; i++)
		order[i] = i;
	CCV_SWAP(order[params.nd - 2], order[params.nd - 1], i); // k is contiguous for w, too.
	int64_t count = 1;
	for (i = params.nd - 1; i >= 0; i--)
		if (operand->stride[order[i]])
		{
			copy.to.stride[order[i]] = count;
			count *= params.dim[order[i]];
		}
	for (i = 0; i < params.nd; i++)
		if (operand->stride[order[i]])
		{
			dim[nd] = params.dim[order[i]];
			stride[0][nd] = copy.from.stride[order[i]];
			stride[1][nd++] = copy.to.stride[order[i]];
		}
	if (!nd) // A single element.
		dim[nd] = 1, stride[0][nd] = stride[1][nd] = 1, ++nd;
	copy.to.offset = workspace.reserve(count * CCV_GET_DATA_TYPE_SIZE(datatype));
	if (is_output)
	{
		std::swap(copy.from, copy.to);
		for (i = 0; i < nd; i++)
			std::swap(stride[0][i], stride[1][i]);
	}
	if (is_rotated)
	{
		// k is the last one.
		copy.rotate_stride = stride[0][nd - 1];
		dim[nd - 1] /= CCV_NNC_SYCL_HADAMARD_SIZE;
		stride[0][nd - 1] *= CCV_NNC_SYCL_HADAMARD_SIZE;
		stride[1][nd - 1] *= CCV_NNC_SYCL_HADAMARD_SIZE;
	}
	if (!ccv_nnc_sycl_views_from_stride<2>(nd, dim, stride, &copy.views))
		return 0;
	*operand = is_output ? copy.from : copy.to;
	(is_output ? output_copies : copies).push_back(copy);
	return 1;
}

// Dimension i and after make a primitive, the ones before have been split. Nothing on the GPU can preempt a kernel, thus, limit it to
// about 100ms. The rest of the system uses the GPU too.
int ccv_nnc_sycl_gemm_t::split(const ccv_nnc_sycl_gemm_param_t& params, const int i)
{
	const int m = params.nd - 3;
	const int64_t limit = params.a.datatype == CCV_32F ? 1000000000000ll : 6000000000000ll; // In floating point operations.
	int64_t count = 2; // For a single one of dimension i.
	for (int j = i + 1; j < params.nd; j++)
		count *= params.dim[j];
	const int64_t dim = params.dim[i];
	int64_t length = ccv_max(limit / count, 1);
	if (i == m)
	{
		if (params.a_scale.datatype)
		{
			length = ccv_min(length, ccv_max(CCV_NNC_SYCL_GEMM_QUANTIZE_SIZE / params.dim[m + 1], CCV_NNC_SYCL_GEMM_QUANTIZE_MIN_ROWS));
			const int64_t part_count = (dim + length - 1) / length;
			length = ccv_min(length, (dim + part_count - 1) / part_count + 127); // About the same for each, without a small rest.
		}
		length = length >= 128 ? length / 128 * 128 : ccv_min(dim, 128);
	} else if (m - i > (params.scale.datatype ? 1 : CCV_NNC_SYCL_GEMM_MAX_BATCH_DIM) || (params.a.stride[i] == 0 && params.w.stride[i] == 0))
		length = 1; // For the scales along n, oneDNN takes one batch dimension only.
	if (i < m && length == 1)
	{
		for (int64_t j = 0; j < dim; j++)
		{
			ccv_nnc_sycl_gemm_param_t next = params;
			for (ccv_nnc_sycl_gemm_operand_t* const operand : { &next.a, &next.w, &next.bias, &next.b })
				operand->offset += j * operand->stride[i] * CCV_GET_DATA_TYPE_SIZE(operand->datatype);
			if (!split(next, i + 1))
				return 0;
		}
		return 1;
	}
	for (int64_t j = 0; j < dim; j += length)
	{
		ccv_nnc_sycl_gemm_param_t next = params;
		next.nd = params.nd - i;
		for (int x = 0; x < next.nd; x++)
			next.dim[x] = params.dim[x + i];
		next.dim[0] = ccv_min(length, dim - j);
		for (ccv_nnc_sycl_gemm_operand_t* const operand : { params.a_scale.datatype ? &next.a_dense : &next.a, &next.w, &next.bias, &next.b })
		{
			operand->offset += j * operand->stride[i] * CCV_GET_DATA_TYPE_SIZE(operand->datatype);
			for (int x = 0; x < next.nd; x++)
				operand->stride[x] = next.dim[x] == 1 ? 0 : operand->stride[x + i];
		}
		// Only if the strides are odd, the operands were aligned before the split.
		if (!_ccv_nnc_sycl_gemm_is_aligned(next.a) && !dense(next, next.a.datatype, false, &next.a))
			return 0;
		if (!_ccv_nnc_sycl_gemm_is_aligned(next.w) && !dense(next, next.w.datatype, false, &next.w))
			return 0;
		const std::shared_ptr<const ccv_nnc_sycl_gemm_primitive_t> primitive = _ccv_nnc_sycl_gemm_primitive(next, stream_context);
		if (!primitive)
			return 0;
		multiplications.push_back({ primitive, next.a, next.w, next.scale, next.a_scale, next.a_dense, next.bias, next.b, next.dim[next.nd - 3], next.dim[next.nd - 2] });
	}
	return 1;
}

// Quantizing the activations to int8 as well (the CUDA backend does that for more than 4 rows) is 1.4 to 1.7 times faster for the
// large matrices of diffusion transformers, but the error is what 8 bits for each row give. Not worth it for anything smaller, and
// neither for the projections to fewer channels: 14 images of FLUX.2 klein 4B with 4 steps are 29.4 dB from the ones of the 16-bit
// model with all of them, 31.4 dB without these, and 33.6 dB with none. The steps take 1.74 s, 1.84 s and 2.18 s.
// With the rotation of CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, a few large channels don't take the bits of all others (the error is a sixth
// for such activations), and there is no reason to leave these projections out: 10 images of Krea 2 Turbo with 4 bits are 29.6 dB from the
// ones with 16-bit activations with them, 29.4 dB without, while the model with 8 bits is 20 dB away. The steps take 1.15 s and 1.30 s.
static bool _ccv_nnc_sycl_gemm_is_8i_faster(const ccv_nnc_sycl_gemm_param_t& params)
{
	static const int setting = [] {
		const char* const value = getenv("CCV_SYCL_GEMM_INT8_ACTIVATIONS"); // 0 for none of them, 1 for all that are large enough.
		return value ? (atoi(value) != 0 ? 1 : 0) : -1;
	}();
	if (setting == 0)
		return false;
	const int m = params.nd - 3, k = params.nd - 2, n = params.nd - 1;
	if (setting < 0 && params.dim[n] < params.dim[k] && !params.w.is_rotated)
		return false;
	if (params.nd != 3 || params.w.datatype != CCV_NNC_SYCL_GEMM_8I || (params.a.datatype != CCV_16F && params.a.datatype != CCV_16BF))
		return false;
	if (params.dim[m] < 1024 || params.dim[k] < 1536 || params.dim[n] < 1536 || params.dim[k] > 65536) // More could overflow int32.
		return false;
	return params.dim[k] % 16 == 0;
}

// The kernels that quantize a load 8 values at a time. The workspace is aligned, no need to know where it is.
static bool _ccv_nnc_sycl_gemm_can_quantize(const ccv_nnc_sycl_gemm_param_t& params)
{
	const int m = params.nd - 3, k = params.nd - 2;
	return params.a.stride[k] == 1 && params.a.stride[m] % 8 == 0 && (((uintptr_t)params.a.data + params.a.offset) & 15) == 0;
}

int ccv_nnc_sycl_gemm_t::add(const ccv_nnc_sycl_gemm_param_t& params)
{
	ccv_nnc_sycl_gemm_param_t normalized = _ccv_nnc_sycl_gemm_normalize(params);
	const int m = normalized.nd - 3, k = normalized.nd - 2, n = normalized.nd - 1;
	ccv_nnc_sycl_gemm_operand_t& a = normalized.a;
	ccv_nnc_sycl_gemm_operand_t& w = normalized.w;
	ccv_nnc_sycl_gemm_operand_t& bias = normalized.bias;
	ccv_nnc_sycl_gemm_operand_t& b = normalized.b;
	// a and w have to have the same data type, FP32 is the only one that holds the values of the other two.
	const bool is_8i = w.datatype == CCV_NNC_SYCL_GEMM_8I;
	const int datatype = is_8i || a.datatype == w.datatype ? a.datatype : CCV_32F;
	if (w.is_rotated)
	{
		if (!is_8i || normalized.dim[k] % CCV_NNC_SYCL_HADAMARD_SIZE != 0)
			return 0;
		// Quantizing the activations rotates them on the way, in FP32. If they are not quantized, the copy is rotated instead. It has the
		// data type of a, thus, in FP16 a block of 256 values with a norm above 65504 can overflow.
		const bool is_8i_faster = _ccv_nnc_sycl_gemm_is_8i_faster(normalized);
		if ((!is_8i_faster || !_ccv_nnc_sycl_gemm_can_quantize(normalized)) && !dense(normalized, datatype, false, &a, !is_8i_faster))
			return 0;
		w.is_rotated = is_8i_faster;
	} else if ((a.datatype != datatype || !_ccv_nnc_sycl_gemm_is_matrix(a, m, k) || !_ccv_nnc_sycl_gemm_is_aligned(a) || (is_8i && a.stride[k] > 1)) && !dense(normalized, datatype, false, &a))
		return 0; // With int8 weights, there is only a kernel if the rows of a are contiguous.
	const int w_datatype = is_8i ? w.datatype : datatype;
	if ((w.datatype != w_datatype || !_ccv_nnc_sycl_gemm_is_matrix(w, k, n) || !_ccv_nnc_sycl_gemm_is_aligned(w)) && !dense(normalized, w_datatype, false, &w))
		return 0;
	// oneDNN 3.16 reads the wrong elements if n is 1, the rows have a stride, and a batch dimension is contiguous instead.
	if (bias.datatype && (bias.stride[n] > 1 || (bias.stride[n] == 0 && bias.stride[m] > 1)) && !dense(normalized, bias.datatype, false, &bias))
		return 0;
	if (b.stride[n] > 1 && !dense(normalized, b.datatype, true, &b))
		return 0;
	if (_ccv_nnc_sycl_gemm_is_8i_faster(normalized) && _ccv_nnc_sycl_gemm_can_quantize(normalized))
	{
		normalized.a_dense = a;
		a.data = 0;
		a.offset = 0;
		a.datatype = CCV_NNC_SYCL_GEMM_8I;
		a.stride[m] = normalized.dim[k];
		normalized.a_scale.datatype = CCV_32F;
	}
	return split(normalized, 0);
}

template<typename T>
class _ccv_nnc_sycl_gemm_quantize_kernel;

// One work-group for each row: first the largest magnitude, then the codes. If there is any NaN or Inf in a row, its scale is NaN,
// and so is the row of the output.
template<typename T>
static void _ccv_nnc_sycl_gemm_quantize(sycl::queue& queue, const int64_t m, const int64_t k, const int64_t stride, const T* const a, int8_t* const codes, float* const scale)
{
	constexpr int VECTOR_SIZE = 8;
	constexpr int LOCAL_SIZE = 128;
	queue.parallel_for<_ccv_nnc_sycl_gemm_quantize_kernel<T>>(sycl::nd_range<2>(sycl::range<2>(m, LOCAL_SIZE), sycl::range<2>(1, LOCAL_SIZE)), [=](const sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
		const int64_t i = item.get_global_id(0);
		const int id = item.get_local_id(1);
		const int count = (int)(k / VECTOR_SIZE);
		const sycl::vec<uint16_t, VECTOR_SIZE>* const row = (const sycl::vec<uint16_t, VECTOR_SIZE>*)(a + i * stride);
		sycl::vec<int8_t, VECTOR_SIZE>* const code = (sycl::vec<int8_t, VECTOR_SIZE>*)(codes + i * k);
		const auto load = [&](const int j) -> sycl::vec<float, VECTOR_SIZE> {
			if constexpr (std::is_same<T, sycl::half>::value)
				return row[j].template as<sycl::vec<sycl::half, VECTOR_SIZE>>().template convert<float>();
			else
				return (row[j].template convert<uint32_t>() << 16u).template as<sycl::vec<float, VECTOR_SIZE>>();
		};
		sycl::vec<float, VECTOR_SIZE> max_values(0.f), nonfinite(0.f);
		for (int j = id; j < count; j += LOCAL_SIZE)
		{
			const sycl::vec<float, VECTOR_SIZE> value = load(j);
			max_values = sycl::fmax(max_values, sycl::fabs(value));
			nonfinite += value * 0.f;
		}
		float max_value = 0, nan = 0;
		for (int j = 0; j < VECTOR_SIZE; j++)
			max_value = sycl::fmax(max_value, (float)max_values[j]), nan += nonfinite[j];
		max_value = sycl::reduce_over_group(item.get_group(), max_value, sycl::maximum<float>());
		nan = sycl::reduce_over_group(item.get_group(), nan, sycl::plus<float>());
		if (id == 0)
			scale[i] = (max_value > 0 ? max_value / 127.f : 1.f / 127.f) + nan;
		const float inv_scale = max_value > 0 ? 127.f / max_value : 127.f;
		for (int j = id; j < count; j += LOCAL_SIZE)
			code[j] = sycl::clamp(sycl::rint(load(j) * inv_scale), -127.f, 127.f).template convert<int8_t, sycl::rounding_mode::rtz>();
	});
}

template<typename T>
class _ccv_nnc_sycl_gemm_quantize_rotated_kernel;

// The same for a R, see ccv_nnc_sycl_hadamard_256. To rotate each block twice takes less time than to keep it in memory in between.
template<typename T>
static void _ccv_nnc_sycl_gemm_quantize_rotated(sycl::queue& queue, const int64_t m, const int64_t k, const int64_t stride, const T* const a, int8_t* const codes, float* const scale)
{
	constexpr int SUB_GROUP_SIZE = CCV_NNC_SYCL_HADAMARD_SUB_GROUP_SIZE;
	constexpr int LOCAL_SIZE = 128;
	const int block_count = (int)(k / CCV_NNC_SYCL_HADAMARD_SIZE);
	queue.parallel_for<_ccv_nnc_sycl_gemm_quantize_rotated_kernel<T>>(sycl::nd_range<2>(sycl::range<2>(m, LOCAL_SIZE), sycl::range<2>(1, LOCAL_SIZE)), [=](const sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SUB_GROUP_SIZE)]] {
		const int64_t i = item.get_global_id(0);
		const sycl::sub_group sub_group = item.get_sub_group();
		const int first = (int)sub_group.get_group_linear_id();
		const int step = (int)sub_group.get_group_linear_range();
		const int id = (int)sub_group.get_local_linear_id();
		const sycl::vec<uint16_t, 8>* const row = (const sycl::vec<uint16_t, 8>*)(a + i * stride);
		sycl::vec<int8_t, 16>* const code = (sycl::vec<int8_t, 16>*)(codes + i * k);
		float v[16];
		const auto load = [&](const int block) {
			for (int x = 0; x < 2; x++)
			{
				const sycl::vec<uint16_t, 8> bits = row[(block * SUB_GROUP_SIZE + id) * 2 + x];
				sycl::vec<float, 8> values;
				if constexpr (std::is_same<T, sycl::half>::value)
					values = bits.template as<sycl::vec<sycl::half, 8>>().template convert<float>();
				else
					values = (bits.template convert<uint32_t>() << 16u).template as<sycl::vec<float, 8>>();
				for (int y = 0; y < 8; y++)
					v[x * 8 + y] = values[y];
			}
			ccv_nnc_sycl_hadamard_256(sub_group, v);
		};
		float max_value = 0, nan = 0;
		for (int j = first; j < block_count; j += step)
		{
			load(j);
			for (int x = 0; x < 16; x++)
				max_value = sycl::fmax(max_value, sycl::fabs(v[x])), nan += v[x] * 0.f;
		}
		max_value = sycl::reduce_over_group(item.get_group(), max_value, sycl::maximum<float>());
		nan = sycl::reduce_over_group(item.get_group(), nan, sycl::plus<float>());
		if (item.get_local_linear_id() == 0)
			scale[i] = (max_value > 0 ? max_value * 0.0625f / 127.f : 1.f / 127.f) + nan;
		const float inv_scale = max_value > 0 ? 127.f / max_value : 127.f;
		for (int j = first; j < block_count; j += step)
		{
			if (block_count > step) // Otherwise, it is still there.
				load(j);
			sycl::vec<int8_t, 16> values;
			for (int x = 0; x < 16; x++)
				values[x] = (int8_t)sycl::clamp(sycl::rint(v[x] * inv_scale), -127.f, 127.f);
			code[j * SUB_GROUP_SIZE + id] = values;
		}
	});
}

void ccv_nnc_sycl_gemm_t::quantize(sycl::queue& queue, const multiplication_t& multiplication) const
{
	const ccv_nnc_sycl_gemm_operand_t& a = multiplication.a_dense;
	int8_t* const codes = (int8_t*)at(multiplication.a);
	float* const scale = (float*)at(multiplication.a_scale);
	if (multiplication.w.is_rotated)
	{
		if (a.datatype == CCV_16F)
			_ccv_nnc_sycl_gemm_quantize_rotated(queue, multiplication.m, multiplication.k, a.stride[0], (const sycl::half*)at(a), codes, scale);
		else
			_ccv_nnc_sycl_gemm_quantize_rotated(queue, multiplication.m, multiplication.k, a.stride[0], (const ccv_nnc_sycl_bfloat16*)at(a), codes, scale);
	} else if (a.datatype == CCV_16F)
		_ccv_nnc_sycl_gemm_quantize(queue, multiplication.m, multiplication.k, a.stride[0], (const sycl::half*)at(a), codes, scale);
	else
		_ccv_nnc_sycl_gemm_quantize(queue, multiplication.m, multiplication.k, a.stride[0], (const ccv_nnc_sycl_bfloat16*)at(a), codes, scale);
}

template<typename A, typename B>
static void _ccv_nnc_sycl_gemm_convert(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const uint8_t* const a, uint8_t* const b)
{
	ccv_nnc_sycl_unary(queue, views, (const A*)a, (B*)b, [](const float x) { return x; });
}

void ccv_nnc_sycl_gemm_t::copy(sycl::queue& queue, const copy_t& copy) const
{
	const uint8_t* const from = at(copy.from);
	uint8_t* const to = at(copy.to);
	if (copy.rotate_stride)
		ccv_nnc_sycl_hadamard_256_launch(queue, copy.views, copy.to.datatype, from, copy.rotate_stride, to);
	else if (copy.from.datatype == copy.to.datatype)
		ccv_nnc_sycl_move(queue, copy.views, from, to, CCV_GET_DATA_TYPE_SIZE(copy.to.datatype));
	else if (copy.from.datatype == CCV_16F)
		_ccv_nnc_sycl_gemm_convert<sycl::half, float>(queue, copy.views, from, to);
	else
		_ccv_nnc_sycl_gemm_convert<ccv_nnc_sycl_bfloat16, float>(queue, copy.views, from, to);
}

void ccv_nnc_sycl_gemm_t::run(void)
{
	// They run one after the other, thus, all of them use the same memory for the scratchpad and for the quantized activations.
	size_t scratchpad_size = 0, codes_size = 0, a_scale_size = 0;
	for (const auto& multiplication : multiplications)
	{
		scratchpad_size = ccv_max(scratchpad_size, multiplication.primitive->scratchpad_size);
		if (!multiplication.a_scale.datatype)
			continue;
		codes_size = ccv_max(codes_size, (size_t)(multiplication.m * multiplication.k));
		a_scale_size = ccv_max(a_scale_size, multiplication.m * sizeof(float));
	}
	const size_t scratchpad = workspace.reserve(scratchpad_size);
	const size_t codes = workspace.reserve(codes_size);
	const size_t a_scale = workspace.reserve(a_scale_size);
	workspace.commit(stream_context);
	for (auto& decode : decodes)
	{
		if (decode.data && !decode.weight.is_empty())
			continue;
		const ccv_nnc_tensor_param_t params = decode.tensor->info;
		uint8_t* const data = decode.data ? decode.data : workspace.at<uint8_t>(decode.offset);
		if (decode.is_8i)
			ccv_nnc_sycl_unpack_8i_rowwise_x(decode.tensor->data.u8, params, data, stream_context);
		else
			ccv_nnc_sycl_decode_qx(decode.tensor->data.u8, params, data, stream_context);
		decode.weight.set_ready(stream_context);
	}
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	for (const auto& copy : copies)
		this->copy(queue, copy);
	const dnnl::stream& stream = ccv_nnc_stream_context_get_dnnl_stream(stream_context);
	for (auto& multiplication : multiplications)
	{
		const ccv_nnc_sycl_gemm_primitive_t& primitive = *multiplication.primitive;
		if (multiplication.a_scale.datatype)
		{
			multiplication.a.offset = codes;
			multiplication.a_scale.offset = a_scale;
			quantize(queue, multiplication);
		}
		std::unordered_map<int, dnnl::memory> args = {
			{ DNNL_ARG_SRC, ccv_nnc_sycl_dnnl_memory(primitive.a, at(multiplication.a), stream_context) },
			{ DNNL_ARG_WEIGHTS, ccv_nnc_sycl_dnnl_memory(primitive.w, at(multiplication.w), stream_context) },
			{ DNNL_ARG_DST, ccv_nnc_sycl_dnnl_memory(primitive.b, at(multiplication.b), stream_context) },
		};
		if (multiplication.scale.datatype)
			args.insert({ DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, ccv_nnc_sycl_dnnl_memory(primitive.scale, at(multiplication.scale), stream_context) });
		if (multiplication.a_scale.datatype)
			args.insert({ DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, ccv_nnc_sycl_dnnl_memory(primitive.a_scale, at(multiplication.a_scale), stream_context) });
		if (multiplication.bias.datatype)
			args.insert({ DNNL_ARG_BIAS, ccv_nnc_sycl_dnnl_memory(primitive.bias, at(multiplication.bias), stream_context) });
		if (primitive.scratchpad_size > 0)
			args.insert({ DNNL_ARG_SCRATCHPAD, ccv_nnc_sycl_dnnl_memory(primitive.scratchpad, workspace.at<uint8_t>(scratchpad), stream_context) });
		(void)dnnl::sycl_interop::execute(primitive.primitive, stream, args);
	}
	for (const auto& copy : output_copies)
		this->copy(queue, copy);
}

// MARK - Command

static int _ccv_nnc_gemm_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(input_size >= 2);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	const ccv_nnc_tensor_view_t* const w = (const ccv_nnc_tensor_view_t*)inputs[1];
	const ccv_nnc_tensor_view_t* const bias = input_size > 2 ? (const ccv_nnc_tensor_view_t*)inputs[2] : 0;
	assert(output_size == 1);
	const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)outputs[0];
	if (a->info.dim[0] == 0 || w->info.dim[0] == 0 || b->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	ccv_nnc_sycl_gemm_param_t params = {};
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	const int nd = params.nd = ccv_max(b_nd, 2) + 1;
	const int m = nd - 3, k = nd - 2, n = nd - 1;
	const int no_transpose[2] = {};
	for (int i = 0; i < m; i++)
		params.dim[i] = b->info.dim[i];
	params.dim[m] = b_nd > 1 ? b->info.dim[b_nd - 2] : 1;
	params.dim[k] = a_nd > 1 && cmd.info.blas.transpose_a[0] != cmd.info.blas.transpose_a[1] ? a->info.dim[a_nd - 2] : a->info.dim[a_nd - 1];
	params.dim[n] = b->info.dim[b_nd - 1];
	if (CCV_GET_DATA_TYPE(b->info.datatype) == CCV_QX)
		return CCV_NNC_EXEC_INVALID;
	if (!ccv_nnc_sycl_gemm_stride(a, cmd.info.blas.transpose_a, params, m, k, &params.a) ||
		!ccv_nnc_sycl_gemm_stride(w, cmd.info.blas.transpose_b, params, k, n, &params.w) ||
		(bias && !ccv_nnc_sycl_gemm_stride(bias, no_transpose, params, m, n, &params.bias)) ||
		!ccv_nnc_sycl_gemm_stride(b, no_transpose, params, m, n, &params.b))
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_gemm_t gemm(stream_context);
	// The scales of row-wise int8 weights are along n, if this is a single matrix that is transposed.
	const int w_nd = ccv_nnc_tensor_nd(w->info.dim);
	const bool is_rowwise = w->info.dim[w_nd - 1] == params.dim[k] && w_nd > 1 && cmd.info.blas.transpose_b[0] != cmd.info.blas.transpose_b[1] && ccv_nnc_tensor_count(w->info) == (size_t)params.dim[k] * params.dim[n];
	if (!gemm.tensor(a, &params.a, 0) || !gemm.tensor(w, &params.w, is_rowwise ? &params.scale : 0) || (bias && !gemm.tensor(bias, &params.bias, 0)) || !gemm.tensor(b, &params.b, 0))
		return CCV_NNC_EXEC_INVALID;
	if (!gemm.add(params))
		return CCV_NNC_EXEC_INVALID;
	gemm.run();
	return CCV_NNC_EXEC_SUCCESS;
	CCV_NNC_SYCL_END(cmd)
}
#endif

REGISTER_COMMAND_BACKEND(CCV_NNC_GEMM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
#ifdef HAVE_ONEDNN
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_QX;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gemm_forw;
#endif
}
