#include <nnc/sycl/ccv_nnc_sycl.hpp>

#ifdef HAVE_ONEDNN
#include <oneapi/dnnl/dnnl_graph.hpp>
#include <oneapi/dnnl/dnnl_graph_sycl.hpp>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

// O = softmax(scale * Q * K^T + mask) * V.
//
// There are two ways to compute it. The fused kernel of oneDNN keeps running maxima and sums, thus, never stores the scores. We
// get it from the public Graph API. What that doesn't take (a head dimension above 512, a mask on top of a causal one) goes through
// two matrix multiplications with a softmax in between, for as many queries at a time as the workspace can hold.

enum {
	CCV_NNC_SYCL_SDPA_ALIGNMENT = 64, // oneDNN derives the alignment from the strides, and takes the pointer itself as aligned.
	CCV_NNC_SYCL_SDPA_HEAD_ALIGNMENT = 4, // For where a head starts.
	CCV_NNC_SYCL_SDPA_MAX_HEAD_DIM = 512, // The fused kernel runs out of local memory with most of the larger ones.
	CCV_NNC_SYCL_SDPA_QUERY_BLOCK = 128, // The number of queries that a work-group of oneDNN takes.
	CCV_NNC_SYCL_SDPA_MAX_PARTITIONS = 4096,
};

// A kernel that runs for too long delays everybody else who uses the device.
static constexpr double CCV_NNC_SYCL_SDPA_MAX_FLOP = 4e12; // 70 to 100 ms in FP16.
static constexpr double CCV_NNC_SYCL_SDPA_MAX_FLOP_32F = 8e11;
static constexpr double CCV_NNC_SYCL_SDPA_REPORT_SCORES = 6.4e7; // Less than that is fast either way.
static constexpr size_t CCV_NNC_SYCL_SDPA_MAX_SCORES = (size_t)256 * 1024 * 1024; // In bytes, for the scores that we have to store.

// MARK - Tensors

// [batch, sequence, heads, head dimension]. If the data is from the workspace, it is the offset until the workspace is there.
typedef struct {
	int64_t dim[4];
	int64_t stride[4]; // In elements.
	uint8_t* data;
	int datatype;
} ccv_nnc_sycl_sdpa_tensor_t;

// What the stride is for a dimension of size 1 doesn't matter. Make it the same for all of them, it is a part of the key.
static void _ccv_nnc_sdpa_canonical_stride(ccv_nnc_sycl_sdpa_tensor_t* const a)
{
	int i;
	for (i = 3; i >= 0; i--)
		if (a->dim[i] == 1)
			a->stride[i] = i == 3 ? 1 : a->dim[i + 1] * a->stride[i + 1];
}

static int _ccv_nnc_sdpa_tensor(const ccv_nnc_tensor_view_t* const tensor, ccv_nnc_sycl_sdpa_tensor_t* const a)
{
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	if (nd != 3 && nd != 4)
		return 0;
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(tensor, stride);
	const int* const dim = tensor->info.dim;
	*a = {
		{ dim[0], dim[1], nd == 4 ? dim[2] : 1, dim[nd - 1] },
		{ stride[0], stride[1], stride[2], stride[nd - 1] },
		tensor->data.u8,
		tensor->info.datatype
	};
	_ccv_nnc_sdpa_canonical_stride(a);
	return 1;
}

// Of one that _ccv_nnc_sdpa_dense or _ccv_nnc_sdpa_aligned made.
static size_t _ccv_nnc_sdpa_size(const ccv_nnc_sycl_sdpa_tensor_t& a)
{
	return (size_t)a.dim[0] * a.stride[0] * CCV_GET_DATA_TYPE_SIZE(a.datatype);
}

static ccv_nnc_sycl_sdpa_tensor_t _ccv_nnc_sdpa_dense(const ccv_nnc_sycl_sdpa_tensor_t& a, uint8_t* const data)
{
	ccv_nnc_sycl_sdpa_tensor_t b = a;
	b.stride[3] = 1;
	b.stride[2] = a.dim[3];
	b.stride[1] = a.dim[3] * a.dim[2];
	b.stride[0] = a.dim[3] * a.dim[2] * a.dim[1];
	b.data = data;
	return b;
}

// The layout for a copy that oneDNN can work on, see below. If every size is even, it is the dense one.
static ccv_nnc_sycl_sdpa_tensor_t _ccv_nnc_sdpa_aligned(const ccv_nnc_sycl_sdpa_tensor_t& a, uint8_t* const data)
{
	const int64_t head = CCV_NNC_SYCL_SDPA_HEAD_ALIGNMENT / CCV_GET_DATA_TYPE_SIZE(a.datatype);
	const int64_t batch = CCV_NNC_SYCL_SDPA_ALIGNMENT / CCV_GET_DATA_TYPE_SIZE(a.datatype);
	ccv_nnc_sycl_sdpa_tensor_t b = a;
	b.stride[3] = 1;
	b.stride[2] = (a.dim[3] + head - 1) / head * head;
	b.stride[1] = b.stride[2] * a.dim[2];
	b.stride[0] = (b.stride[1] * a.dim[1] + batch - 1) / batch * batch;
	b.data = data;
	return b;
}

static ccv_nnc_sycl_sdpa_tensor_t _ccv_nnc_sdpa_slice(const ccv_nnc_sycl_sdpa_tensor_t& a, const int64_t batch, const int64_t batch_size, const int64_t begin, const int64_t length)
{
	ccv_nnc_sycl_sdpa_tensor_t b = a;
	b.data = a.data + (batch * a.stride[0] + begin * a.stride[1]) * (int64_t)CCV_GET_DATA_TYPE_SIZE(a.datatype);
	b.dim[0] = batch_size;
	b.dim[1] = length;
	_ccv_nnc_sdpa_canonical_stride(&b);
	return b;
}

// Whether oneDNN can work on this memory. Otherwise it has to be copied. It looks at the stride of the rows for what the alignment is,
// but not at these of the heads and batches: with an odd number of 16-bit elements there, it reads and writes the wrong ones.
static int _ccv_nnc_sdpa_is_direct(const ccv_nnc_sycl_sdpa_tensor_t& a)
{
	const int64_t datatype_size = CCV_GET_DATA_TYPE_SIZE(a.datatype);
	if (a.stride[3] != 1 || (uintptr_t)a.data % CCV_NNC_SYCL_SDPA_ALIGNMENT != 0)
		return 0;
	if ((a.dim[0] > 1 && a.stride[0] * datatype_size % CCV_NNC_SYCL_SDPA_ALIGNMENT != 0) || (a.dim[2] > 1 && a.stride[2] * datatype_size % CCV_NNC_SYCL_SDPA_HEAD_ALIGNMENT != 0))
		return 0;
	// With one element for each head, oneDNN takes the stride of the heads for the one of the rows, and writes outside of the tensor.
	return !(a.dim[2] > 1 && a.dim[1] > 1 && a.stride[1] == 1);
}

static int _ccv_nnc_sdpa_is_dense(const ccv_nnc_sycl_sdpa_tensor_t& a)
{
	const ccv_nnc_sycl_sdpa_tensor_t b = _ccv_nnc_sdpa_dense(a, 0);
	return memcmp(a.stride, b.stride, sizeof(a.stride)) == 0;
}

static int _ccv_nnc_sdpa_overlaps(const ccv_nnc_sycl_sdpa_tensor_t& a, const ccv_nnc_sycl_sdpa_tensor_t& b)
{
	size_t a_size = 1, b_size = 1;
	int i;
	for (i = 0; i < 4; i++)
		a_size += (a.dim[i] - 1) * a.stride[i], b_size += (b.dim[i] - 1) * b.stride[i];
	return a.data < b.data + b_size * CCV_GET_DATA_TYPE_SIZE(b.datatype) && b.data < a.data + a_size * CCV_GET_DATA_TYPE_SIZE(a.datatype);
}

static void _ccv_nnc_sdpa_move(sycl::queue& queue, const ccv_nnc_sycl_sdpa_tensor_t& a, const ccv_nnc_sycl_sdpa_tensor_t& b)
{
	int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
	int i;
	for (i = 0; i < 4; i++)
		stride[0][i] = a.stride[i], stride[1][i] = b.stride[i];
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views_from_stride<2>(4, a.dim, stride, &views))
		throw std::invalid_argument("too many dimensions");
	ccv_nnc_sycl_move(queue, views, a.data, b.data, CCV_GET_DATA_TYPE_SIZE(a.datatype));
}

// MARK - oneDNN Graph

enum {
	CCV_NNC_SYCL_SDPA_NO_MASK,
	CCV_NNC_SYCL_SDPA_CAUSAL,
	CCV_NNC_SYCL_SDPA_MASK,
};

typedef struct {
	int is_supported;
	int mask;
	std::vector<dnnl::graph::logical_tensor> inputs; // Q, K, scale, [mask | number of keys, number of queries, -inf], V.
	dnnl::graph::logical_tensor output;
	dnnl::graph::logical_tensor scratchpad;
	size_t scratchpad_size;
	dnnl::graph::compiled_partition partition;
} ccv_nnc_sycl_sdpa_partition_t;

// Device, data type, kind of mask, then the shapes and strides of Q, K, V, O and the mask.
typedef std::array<int64_t, 3 + 5 * 8> ccv_nnc_sycl_sdpa_key_t;

static void _ccv_nnc_sdpa_compile(const dnnl::engine& engine, const ccv_nnc_sycl_sdpa_tensor_t& q, const ccv_nnc_sycl_sdpa_tensor_t& k, const ccv_nnc_sycl_sdpa_tensor_t& v, const ccv_nnc_sycl_sdpa_tensor_t& o, const ccv_nnc_sycl_sdpa_tensor_t* const mask, const int is_causal, ccv_nnc_sycl_sdpa_partition_t* const partition)
{
	using dnnl::graph::logical_tensor;
	using dnnl::graph::op;
	using dims = logical_tensor::dims;
	using data_type = logical_tensor::data_type;
	using layout_type = logical_tensor::layout_type;
	using property_type = logical_tensor::property_type;
	const int64_t B = q.dim[0], R = q.dim[1], C = k.dim[1], D = q.dim[3];
	const int64_t Hq = q.dim[2], Hk = k.dim[2];
	const int64_t G = Hq / Hk;
	const data_type type = (data_type)ccv_nnc_sycl_dnnl_datatype(q.datatype);
	// Grouped queries have one more dimension: [batch, heads of K, queries for each, sequence, head dimension].
	const auto q_dim = [&](const int64_t row, const int64_t col) {
		return G > 1 ? dims({ B, Hk, G, row, col }) : dims({ B, Hq, row, col });
	};
	const auto k_dim = [&](const int64_t row, const int64_t col) {
		return G > 1 ? dims({ B, Hk, 1, row, col }) : dims({ B, Hk, row, col });
	};
	const auto q_stride = [&](const ccv_nnc_sycl_sdpa_tensor_t& a) {
		return G > 1 ? dims({ a.stride[0], G * a.stride[2], a.stride[2], a.stride[1], 1 }) : dims({ a.stride[0], a.stride[2], a.stride[1], 1 });
	};
	const auto k_stride = [&](const ccv_nnc_sycl_sdpa_tensor_t& a) {
		return G > 1 ? dims({ a.stride[0], a.stride[2], a.stride[2], a.stride[1], 1 }) : dims({ a.stride[0], a.stride[2], a.stride[1], 1 });
	};
	const dims scores = q_dim(R, C);
	size_t id = 0;
	const auto strided = [&](const data_type type, const dims& dim) {
		return logical_tensor(id++, type, dim, layout_type::strided);
	};
	const auto scalar = [&](const data_type type) {
		return logical_tensor(id++, type, 0, layout_type::strided, property_type::host_scalar);
	};
	std::vector<op> ops;
	const auto add = [&](const op::kind kind, const std::vector<logical_tensor>& inputs, const logical_tensor& output) -> op& {
		ops.emplace_back(id++, kind, inputs, std::vector<logical_tensor>{ output }, "sdpa");
		return ops.back();
	};
	const logical_tensor lq(id++, type, q_dim(R, D), q_stride(q));
	const logical_tensor lk(id++, type, k_dim(C, D), k_stride(k));
	const logical_tensor lv(id++, type, k_dim(C, v.dim[3]), k_stride(v));
	const logical_tensor lo(id++, type, q_dim(R, v.dim[3]), q_stride(o));
	const logical_tensor scale = scalar(data_type::f32);
	// The scores are in FP32 for all data types.
	const logical_tensor qk = strided(data_type::f32, scores);
	const logical_tensor scaled = strided(data_type::f32, scores);
	const logical_tensor probability = strided(type, scores);
	add(op::kind::MatMul, { lq, lk }, qk).set_attr<bool>(op::attr::transpose_b, true);
	add(op::kind::Multiply, { qk, scale }, scaled);
	partition->inputs = { lq, lk, scale };
	logical_tensor masked = scaled;
	partition->mask = CCV_NNC_SYCL_SDPA_NO_MASK;
	if (is_causal)
	{
		// This is the pattern for a causal mask that is aligned at the last query and the last key:
		// row + keys - queries >= column ? score : -inf.
		partition->mask = CCV_NNC_SYCL_SDPA_CAUSAL;
		const logical_tensor keys = scalar(data_type::s32);
		const logical_tensor queries = scalar(data_type::s32);
		const logical_tensor inf = scalar(data_type::f32);
		const logical_tensor row = strided(data_type::s32, scores);
		const logical_tensor row_keys = strided(data_type::s32, scores);
		const logical_tensor last = strided(data_type::s32, scores);
		const logical_tensor column = strided(data_type::s32, scores);
		const logical_tensor visible = strided(data_type::boolean, scores);
		masked = strided(data_type::f32, scores);
		add(op::kind::GenIndex, { scaled }, row).set_attr<int64_t>(op::attr::axis, -2);
		add(op::kind::Add, { row, keys }, row_keys);
		add(op::kind::Subtract, { row_keys, queries }, last);
		add(op::kind::GenIndex, { scaled }, column).set_attr<int64_t>(op::attr::axis, -1);
		add(op::kind::GreaterEqual, { last, column }, visible);
		add(op::kind::Select, { visible, scaled, inf }, masked);
		partition->inputs.insert(partition->inputs.end(), { keys, queries, inf });
	} else if (mask) {
		partition->mask = CCV_NNC_SYCL_SDPA_MASK;
		// The mask is [batch, heads, queries, keys] already.
		const int64_t* const dim = mask->dim;
		const int64_t* const stride = mask->stride;
		const dims mask_dim = G > 1 ? (dim[1] > 1 ? dims({ dim[0], Hk, G, dim[2], dim[3] }) : dims({ dim[0], 1, 1, dim[2], dim[3] })) : dims({ dim[0], dim[1], dim[2], dim[3] });
		const dims mask_stride = G > 1 ? (dim[1] > 1 ? dims({ stride[0], G * stride[1], stride[1], stride[2], 1 }) : dims({ stride[0], stride[1], stride[1], stride[2], 1 })) : dims({ stride[0], stride[1], stride[2], 1 });
		const logical_tensor lm(id++, (data_type)ccv_nnc_sycl_dnnl_datatype(mask->datatype), mask_dim, mask_stride);
		masked = strided(data_type::f32, scores);
		add(op::kind::Add, { scaled, lm }, masked);
		partition->inputs.push_back(lm);
	}
	// The default gives NaN if all scores of a query are -inf, as the CPU implementation does. But with a mask, the kernel also gives
	// NaN if only the first few hundred keys are masked out. inf_as_zero gives 0 if there is no key left. Don't set accumulation_mode,
	// oneDNN sums up in FP32 without it, and FP16 loses keys in long sequences.
	add(op::kind::SoftMax, { masked }, probability).set_attr<int64_t>(op::attr::axis, -1).set_attr<std::string>(op::attr::mode, mask ? "inf_as_zero" : "none");
	add(op::kind::MatMul, { probability, lv }, lo);
	partition->inputs.push_back(lv);
	partition->output = lo;
	dnnl::graph::graph graph(dnnl::engine::kind::gpu);
	for (const op& i : ops)
		graph.add_op(i);
	graph.finalize();
	const std::vector<dnnl::graph::partition> partitions = graph.get_partitions();
	if (partitions.size() != 1 || !partitions[0].is_supported())
		return;
	partition->partition = partitions[0].compile(partition->inputs, { lo }, engine);
	partition->scratchpad = partition->partition.get_scratchpad_logical_tensor();
	partition->scratchpad_size = partition->scratchpad.get_mem_size();
	// If the fused kernel doesn't take it, oneDNN still compiles the partition out of other primitives, and then it stores all scores.
	// Our own way needs less memory.
	partition->is_supported = partition->scratchpad_size < (size_t)B * Hq * R * C;
}

// Compiled partitions, and what cannot be compiled. Never freed: at exit, the runtime underneath can be gone before.
static std::shared_ptr<ccv_nnc_sycl_sdpa_partition_t> _ccv_nnc_sdpa_partition(const ccv_nnc_sycl_sdpa_tensor_t& q, const ccv_nnc_sycl_sdpa_tensor_t& k, const ccv_nnc_sycl_sdpa_tensor_t& v, const ccv_nnc_sycl_sdpa_tensor_t& o, const ccv_nnc_sycl_sdpa_tensor_t* const mask, const int is_causal, ccv_nnc_stream_context_t* const stream_context)
{
	static std::mutex& mutex = *new std::mutex();
	static std::map<ccv_nnc_sycl_sdpa_key_t, std::shared_ptr<ccv_nnc_sycl_sdpa_partition_t>>& partitions = *new std::map<ccv_nnc_sycl_sdpa_key_t, std::shared_ptr<ccv_nnc_sycl_sdpa_partition_t>>();
	ccv_nnc_sycl_sdpa_key_t key = {};
	key[0] = (int64_t)(uintptr_t)&ccv_nnc_stream_context_get_dnnl_engine(stream_context); // One for each GPU, the id of a device can change.
	key[1] = q.datatype;
	key[2] = is_causal ? -1 : (mask ? mask->datatype : 0);
	const ccv_nnc_sycl_sdpa_tensor_t* const tensors[] = { &q, &k, &v, &o, mask };
	int i;
	for (i = 0; i < 5; i++)
		if (tensors[i])
		{
			std::copy(tensors[i]->dim, tensors[i]->dim + 4, key.begin() + 3 + i * 8);
			std::copy(tensors[i]->stride, tensors[i]->stride + 4, key.begin() + 3 + i * 8 + 4);
		}
	{
		const std::lock_guard<std::mutex> lock(mutex);
		const auto iter = partitions.find(key);
		if (iter != partitions.end())
			return iter->second;
	}
	// The first of a kind takes up to a second. Another thread can go on with what it has compiled already, and if two threads
	// compile the same, nothing is wrong with that.
	std::shared_ptr<ccv_nnc_sycl_sdpa_partition_t> partition = std::make_shared<ccv_nnc_sycl_sdpa_partition_t>();
	try {
		_ccv_nnc_sdpa_compile(ccv_nnc_stream_context_get_dnnl_engine(stream_context), q, k, v, o, mask, is_causal, partition.get());
	} catch (const dnnl::error& e) {
		partition->is_supported = 0;
		static std::once_flag once;
		std::call_once(once, [&] {
			fprintf(stderr, "[ccv_nnc] oneDNN cannot compile an attention of %dx%dx%dx%d (%s), this takes a slower way.\n", (int)q.dim[0], (int)q.dim[1], (int)q.dim[2], (int)q.dim[3], e.what());
		});
	}
	const std::lock_guard<std::mutex> lock(mutex);
	if (partitions.size() >= CCV_NNC_SYCL_SDPA_MAX_PARTITIONS) // Whoever uses one has a reference.
		partitions.clear();
	partitions[key] = partition;
	return partition;
}

static void _ccv_nnc_sdpa_execute(const ccv_nnc_sycl_sdpa_partition_t& partition, const ccv_nnc_sycl_sdpa_tensor_t& q, const ccv_nnc_sycl_sdpa_tensor_t& k, const ccv_nnc_sycl_sdpa_tensor_t& v, const ccv_nnc_sycl_sdpa_tensor_t& o, const ccv_nnc_sycl_sdpa_tensor_t* const mask, const float scale, void* const scratchpad, ccv_nnc_stream_context_t* const stream_context)
{
	using dnnl::graph::tensor;
	const dnnl::engine& engine = ccv_nnc_stream_context_get_dnnl_engine(stream_context);
	// These are read before this returns.
	float scale_value = scale;
	int32_t keys = (int32_t)k.dim[1], queries = (int32_t)q.dim[1];
	float inf = -std::numeric_limits<float>::infinity();
	const std::vector<dnnl::graph::logical_tensor>& desc = partition.inputs;
	std::vector<tensor> inputs = { tensor(desc[0], engine, q.data), tensor(desc[1], engine, k.data), tensor::make_scalar_tensor(desc[2], &scale_value) };
	if (partition.mask == CCV_NNC_SYCL_SDPA_CAUSAL)
	{
		inputs.push_back(tensor::make_scalar_tensor(desc[3], &keys));
		inputs.push_back(tensor::make_scalar_tensor(desc[4], &queries));
		inputs.push_back(tensor::make_scalar_tensor(desc[5], &inf));
	} else if (partition.mask == CCV_NNC_SYCL_SDPA_MASK)
		inputs.push_back(tensor(desc[3], engine, mask->data));
	inputs.push_back(tensor(desc.back(), engine, v.data));
	std::vector<tensor> outputs = { tensor(partition.output, engine, o.data) };
	dnnl::graph::compiled_partition compiled = partition.partition;
	dnnl::stream stream = ccv_nnc_stream_context_get_dnnl_stream(stream_context);
	if (partition.scratchpad_size > 0)
		(void)dnnl::graph::sycl_interop::execute(compiled, stream, inputs, outputs, tensor(partition.scratchpad, engine, scratchpad), std::vector<sycl::event>());
	else
		(void)dnnl::graph::sycl_interop::execute(compiled, stream, inputs, outputs, std::vector<sycl::event>());
}

// MARK - Matrix Multiplication and Softmax

static dnnl::matmul::primitive_desc _ccv_nnc_sdpa_matmul(const dnnl::memory::desc& a, const dnnl::memory::desc& w, const dnnl::memory::desc& b, ccv_nnc_stream_context_t* const stream_context)
{
	dnnl::matmul::primitive_desc pd(ccv_nnc_stream_context_get_dnnl_engine(stream_context), a, w, b, ccv_nnc_sycl_dnnl_matmul_attr(), true);
	if (!ccv_nnc_sycl_dnnl_select(pd))
		throw std::runtime_error("oneDNN has no matrix multiplication for this attention");
	return pd;
}

typedef struct {
	dnnl::matmul::primitive_desc qk;
	dnnl::matmul::primitive_desc pv;
	size_t scratchpad_size;
} ccv_nnc_sycl_sdpa_matmuls_t;

// For R queries of one batch. The scores, probabilities and the output of these are dense.
static ccv_nnc_sycl_sdpa_matmuls_t _ccv_nnc_sdpa_matmuls(const ccv_nnc_sycl_sdpa_tensor_t& q, const ccv_nnc_sycl_sdpa_tensor_t& k, const ccv_nnc_sycl_sdpa_tensor_t& v, const int64_t R, ccv_nnc_stream_context_t* const stream_context)
{
	using dnnl::memory;
	const int64_t C = k.dim[1], D = q.dim[3], Dv = v.dim[3];
	const int64_t Hk = k.dim[2], G = q.dim[2] / k.dim[2];
	const memory::data_type type = ccv_nnc_sycl_dnnl_datatype(q.datatype);
	const memory::desc q_desc({ Hk, G, R, D }, type, memory::dims({ G * q.stride[2], q.stride[2], q.stride[1], 1 }));
	const memory::desc k_desc({ Hk, 1, D, C }, type, memory::dims({ k.stride[2], k.stride[2], 1, k.stride[1] }));
	const memory::desc v_desc({ Hk, 1, C, Dv }, type, memory::dims({ v.stride[2], v.stride[2], v.stride[1], 1 }));
	const memory::desc score_desc({ Hk, G, R, C }, memory::data_type::f32, memory::format_tag::abcd);
	const memory::desc probability_desc({ Hk, G, R, C }, type, memory::format_tag::abcd);
	const memory::desc o_desc({ Hk, G, R, Dv }, memory::data_type::f32, memory::format_tag::abcd);
	ccv_nnc_sycl_sdpa_matmuls_t matmuls = {
		_ccv_nnc_sdpa_matmul(q_desc, k_desc, score_desc, stream_context),
		_ccv_nnc_sdpa_matmul(probability_desc, v_desc, o_desc, stream_context),
		0
	};
	matmuls.scratchpad_size = ccv_max(matmuls.qk.scratchpad_desc().get_size(), matmuls.pv.scratchpad_desc().get_size());
	return matmuls;
}

// How many queries to take at once.
static int64_t _ccv_nnc_sdpa_matmul_rows(const ccv_nnc_sycl_sdpa_tensor_t& q, const ccv_nnc_sycl_sdpa_tensor_t& k, const ccv_nnc_sycl_sdpa_tensor_t& v)
{
	const double scores = (double)q.dim[2] * k.dim[1]; // For one query.
	const double max_flop = q.datatype == CCV_32F ? CCV_NNC_SYCL_SDPA_MAX_FLOP_32F : CCV_NNC_SYCL_SDPA_MAX_FLOP;
	const double rows = ccv_min(max_flop / 2 / (2 * scores * ccv_max(q.dim[3], v.dim[3])), CCV_NNC_SYCL_SDPA_MAX_SCORES / sizeof(float) / scores);
	if (rows >= q.dim[1])
		return q.dim[1];
	return ccv_max((int64_t)1, rows >= 32 ? (int64_t)rows / 32 * 32 : (int64_t)rows); // 32 rows are always a multiple of the alignment.
}

typedef struct {
	size_t score;
	size_t probability;
	size_t sum;
	size_t o;
	size_t scratchpad;
} ccv_nnc_sycl_sdpa_matmul_workspace_t;

template<typename T>
static void _ccv_nnc_sdpa_softmax(sycl::queue& queue, const float* const score, const int64_t H, const int64_t R, const int64_t C, const float scale, const T* const mask, const int64_t mask_head_stride, const int64_t mask_stride, const int64_t mask_key_stride, const int is_causal, const int64_t causal_offset, T* const probability, float* const sum)
{
	const size_t local_size = CCV_NNC_SYCL_LOCAL_SIZE;
	queue.parallel_for(sycl::nd_range<1>((size_t)(H * R) * local_size, local_size), [=](sycl::nd_item<1> item) {
		const int64_t i = item.get_group(0);
		const int64_t h = i / R;
		const int64_t x = i - h * R;
		const int64_t local_id = item.get_local_id(0);
		const float* const row = score + i * C;
		T* const p = probability + i * C;
		const T* const m = mask ? mask + h * mask_head_stride + x * mask_stride : 0;
		const int64_t end = is_causal ? sycl::min(x + causal_offset + 1, C) : C; // At least 1.
		// fmax ignores NaN, but the score itself stays NaN, and so does the sum.
		float max = -std::numeric_limits<float>::infinity();
		for (int64_t j = local_id; j < end; j += (int64_t)local_size)
			max = sycl::fmax(max, m ? scale * row[j] + (float)m[j * mask_key_stride] : scale * row[j]);
		max = sycl::reduce_over_group(item.get_group(), max, sycl::maximum<float>());
		if (m && max == -std::numeric_limits<float>::infinity()) // All keys are masked out, that gives 0 as the fused kernel does.
			max = 0;
		// Relative to the largest one. A probability itself would be too small for FP16 when there are many keys. The sum is over the
		// rounded values, so that the weights add up to 1.
		float total = 0;
		for (int64_t j = local_id; j < end; j += (int64_t)local_size)
		{
			p[j] = (T)sycl::exp((m ? scale * row[j] + (float)m[j * mask_key_stride] : scale * row[j]) - max);
			total += (float)p[j];
		}
		for (int64_t j = end + (local_id - end % (int64_t)local_size + (int64_t)local_size) % (int64_t)local_size; j < C; j += (int64_t)local_size)
			p[j] = (T)0.f;
		total = sycl::reduce_over_group(item.get_group(), total, sycl::plus<float>());
		if (local_id == 0)
			sum[i] = m && total == 0 ? 1 : total;
	});
}

template<typename T>
static void _ccv_nnc_sdpa_normalize(sycl::queue& queue, const float* const a, const float* const sum, const int64_t H, const int64_t R, const int64_t D, const int64_t head_stride, const int64_t row_stride, const int64_t element_stride, T* const b)
{
	const size_t count = (size_t)H * R * D;
	queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= count)
			return;
		const int64_t j = i / D;
		const int64_t h = j / R;
		b[h * head_stride + (j - h * R) * row_stride + ((int64_t)i - j * D) * element_stride] = (T)(a[i] / sum[j]);
	});
}

// O can be the same memory as Q, every query is read before it is written.
template<typename T>
static void _ccv_nnc_sdpa_matmul_softmax(const ccv_nnc_sycl_sdpa_tensor_t& q, const ccv_nnc_sycl_sdpa_tensor_t& k, const ccv_nnc_sycl_sdpa_tensor_t& v, const ccv_nnc_sycl_sdpa_tensor_t& o, const ccv_nnc_sycl_sdpa_tensor_t* const mask, const int is_causal, const float scale, const ccv_nnc_sycl_workspace_t& workspace, const ccv_nnc_sycl_sdpa_matmul_workspace_t& offsets, ccv_nnc_stream_context_t* const stream_context)
{
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	const int64_t H = q.dim[2], C = k.dim[1], Dv = v.dim[3];
	const int64_t max_rows = _ccv_nnc_sdpa_matmul_rows(q, k, v);
	float* const score = workspace.at<float>(offsets.score);
	T* const probability = workspace.at<T>(offsets.probability);
	float* const sum = workspace.at<float>(offsets.sum);
	float* const dense = workspace.at<float>(offsets.o);
	uint8_t* const scratchpad = workspace.at<uint8_t>(offsets.scratchpad);
	for (int64_t i = 0; i < q.dim[0]; i++)
		for (int64_t j = 0; j < q.dim[1]; j += max_rows)
		{
			const int64_t R = ccv_min(max_rows, q.dim[1] - j);
			const ccv_nnc_sycl_sdpa_matmuls_t matmuls = _ccv_nnc_sdpa_matmuls(q, k, v, R, stream_context);
			ccv_nnc_sycl_dnnl_execute<dnnl::matmul>(matmuls.qk, {
				{ DNNL_ARG_SRC, ccv_nnc_sycl_dnnl_memory(matmuls.qk.src_desc(), (const T*)q.data + i * q.stride[0] + j * q.stride[1], stream_context) },
				{ DNNL_ARG_WEIGHTS, ccv_nnc_sycl_dnnl_memory(matmuls.qk.weights_desc(), (const T*)k.data + i * k.stride[0], stream_context) },
				{ DNNL_ARG_DST, ccv_nnc_sycl_dnnl_memory(matmuls.qk.dst_desc(), score, stream_context) },
			}, scratchpad, stream_context);
			const T* const m = mask ? (const T*)mask->data + (mask->dim[0] > 1 ? i * mask->stride[0] : 0) + j * mask->stride[2] : 0;
			_ccv_nnc_sdpa_softmax<T>(queue, score, H, R, C, scale, m, mask && mask->dim[1] > 1 ? mask->stride[1] : 0, mask ? mask->stride[2] : 0, mask ? mask->stride[3] : 0, is_causal, j - q.dim[1] + C, probability, sum);
			ccv_nnc_sycl_dnnl_execute<dnnl::matmul>(matmuls.pv, {
				{ DNNL_ARG_SRC, ccv_nnc_sycl_dnnl_memory(matmuls.pv.src_desc(), probability, stream_context) },
				{ DNNL_ARG_WEIGHTS, ccv_nnc_sycl_dnnl_memory(matmuls.pv.weights_desc(), (const T*)v.data + i * v.stride[0], stream_context) },
				{ DNNL_ARG_DST, ccv_nnc_sycl_dnnl_memory(matmuls.pv.dst_desc(), dense, stream_context) },
			}, scratchpad, stream_context);
			_ccv_nnc_sdpa_normalize<T>(queue, dense, sum, H, R, Dv, o.stride[2], o.stride[1], o.stride[3], (T*)o.data + i * o.stride[0] + j * o.stride[1]);
		}
}

// MARK - Output Projection

typedef struct {
	const ccv_nnc_tensor_view_t* w;
	const ccv_nnc_tensor_view_t* bias;
	int64_t rows;
	int64_t cols;
	int64_t max_rows;
	dnnl::matmul::primitive_desc pd[2]; // For max_rows, and for what is left after these.
	size_t scratchpad_size;
} ccv_nnc_sycl_sdpa_projection_t;

static dnnl::matmul::primitive_desc _ccv_nnc_sdpa_projection_matmul(const int64_t rows, const int64_t cols, const int datatype, const int has_bias, ccv_nnc_stream_context_t* const stream_context)
{
	using dnnl::memory;
	const memory::data_type type = ccv_nnc_sycl_dnnl_datatype(datatype);
	const memory::desc a_desc({ rows, cols }, type, memory::format_tag::ab);
	const memory::desc w_desc({ cols, cols }, type, memory::format_tag::ba); // [output, input] for ccv.
	if (!has_bias)
		return _ccv_nnc_sdpa_matmul(a_desc, w_desc, a_desc, stream_context);
	dnnl::matmul::primitive_desc pd(ccv_nnc_stream_context_get_dnnl_engine(stream_context), a_desc, w_desc, memory::desc({ 1, cols }, type, memory::format_tag::ab), a_desc, ccv_nnc_sycl_dnnl_matmul_attr(), true);
	if (!ccv_nnc_sycl_dnnl_select(pd))
		throw std::runtime_error("oneDNN has no matrix multiplication for this output projection");
	return pd;
}

static const uint8_t* _ccv_nnc_sdpa_dense_parameter(sycl::queue& queue, const ccv_nnc_tensor_view_t* const tensor, uint8_t* const data)
{
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(tensor, stride[0]);
	int64_t dense = 1;
	int i;
	for (i = nd - 1; i >= 0; i--)
		dim[i] = tensor->info.dim[i], stride[1][i] = dense, dense *= dim[i];
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views_from_stride<2>(nd, dim, stride, &views))
		throw std::invalid_argument("too many dimensions");
	ccv_nnc_sycl_move(queue, views, tensor->data.u8, data, CCV_GET_DATA_TYPE_SIZE(tensor->info.datatype));
	return data;
}

// MARK - Command

// A part of the attention that goes to the device at once.
typedef struct {
	ccv_nnc_sycl_sdpa_tensor_t q, k, v, o, mask;
	std::shared_ptr<ccv_nnc_sycl_sdpa_partition_t> partition; // 0 for the matrix multiplications.
} ccv_nnc_sycl_sdpa_job_t;

// The size of a part, for at least this many parts, in multiples of block.
static int64_t _ccv_nnc_sdpa_split(const int64_t size, const double parts, const int64_t block)
{
	const int64_t length = (int64_t)(size / ccv_max(1., std::ceil(parts)));
	return ccv_min(size, ccv_max(block, (length + block - 1) / block * block));
}

static int _ccv_nnc_scaled_dot_product_attention_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	assert(input_size >= 3);
	assert(output_size >= 1);
	if (outputs[0]->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	if (cmd.info.scaled_dot_product_attention.attention_sinks)
		return CCV_NNC_EXEC_INVALID;
	if (cmd.info.scaled_dot_product_attention.sliding_window != 0)
		return CCV_NNC_EXEC_INVALID;
	if (cmd.info.scaled_dot_product_attention.relative_bias)
		return CCV_NNC_EXEC_INVALID;
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	const ccv_nnc_tensor_view_t* const attn_mask = input_size > 3 ? (const ccv_nnc_tensor_view_t*)inputs[3] : 0;
	const ccv_nnc_tensor_view_t* const weights = input_size > 4 ? (const ccv_nnc_tensor_view_t*)inputs[4] : 0;
	const ccv_nnc_tensor_view_t* const bias = input_size > 5 ? (const ccv_nnc_tensor_view_t*)inputs[5] : 0;
	const int is_varlen = cmd.info.scaled_dot_product_attention.is_varlen;
	const int is_causal = cmd.info.scaled_dot_product_attention.is_causal;
	const float scale = cmd.info.scaled_dot_product_attention.scale;
	const ccv_nnc_tensor_view_t* const q_seq_offsets = is_varlen && input_size > 6 ? (const ccv_nnc_tensor_view_t*)inputs[6] : 0;
	const ccv_nnc_tensor_view_t* const kv_seq_offsets = is_varlen && input_size > 7 ? (const ccv_nnc_tensor_view_t*)inputs[7] : 0;
	if (bias && !weights) // bias always requires a weight matrix.
		return CCV_NNC_EXEC_INVALID;
	if (is_varlen && (attn_mask || weights || bias || !q_seq_offsets || !kv_seq_offsets))
		return CCV_NNC_EXEC_INVALID;
	// With the output projection, outputs[2] is the attention, and outputs[0] is the projected one. outputs[1] is the logarithm of the
	// sums, only the backward pass reads that and there is none. As on CPU, it is left alone.
	ccv_nnc_tensor_view_t* const attention = weights ? (output_size > 2 ? (ccv_nnc_tensor_view_t*)outputs[2] : 0) : (ccv_nnc_tensor_view_t*)outputs[0];
	ccv_nnc_sycl_sdpa_tensor_t q, k, v, o;
	if (!_ccv_nnc_sdpa_tensor((const ccv_nnc_tensor_view_t*)inputs[0], &q) || !_ccv_nnc_sdpa_tensor((const ccv_nnc_tensor_view_t*)inputs[1], &k) || !_ccv_nnc_sdpa_tensor((const ccv_nnc_tensor_view_t*)inputs[2], &v))
		return CCV_NNC_EXEC_INVALID;
	const int datatype = q.datatype;
	if ((datatype != CCV_32F && datatype != CCV_16F && datatype != CCV_16BF) || k.datatype != datatype || v.datatype != datatype)
		return CCV_NNC_EXEC_INVALID;
	const size_t datatype_size = CCV_GET_DATA_TYPE_SIZE(datatype);
	const int64_t B = q.dim[0], R = q.dim[1], C = k.dim[1], H = q.dim[2];
	const int q_nd = ccv_nnc_tensor_nd(inputs[0]->info.dim);
	if (ccv_nnc_tensor_nd(inputs[1]->info.dim) != q_nd || ccv_nnc_tensor_nd(inputs[2]->info.dim) != q_nd)
		return CCV_NNC_EXEC_INVALID;
	if (k.dim[0] != B || v.dim[0] != B || v.dim[1] != C || v.dim[2] != k.dim[2] || k.dim[3] != q.dim[3] || H % k.dim[2] != 0)
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_sycl_sdpa_tensor_t o_shape = {
		{ B, R, H, v.dim[3] }, {}, 0, datatype
	};
	ccv_nnc_sycl_sdpa_tensor_t saved_o;
	if (attention)
	{
		if (ccv_nnc_tensor_nd(attention->info.dim) != q_nd || !_ccv_nnc_sdpa_tensor(attention, &saved_o))
			return CCV_NNC_EXEC_INVALID;
		if (saved_o.datatype != datatype || memcmp(saved_o.dim, o_shape.dim, sizeof(o_shape.dim)) != 0)
			return CCV_NNC_EXEC_INVALID;
	}
	ccv_nnc_sycl_sdpa_tensor_t mask = {}; // [batch, heads, queries, keys].
	if (attn_mask)
	{
		const int mask_nd = ccv_nnc_tensor_nd(attn_mask->info.dim);
		// One with 3 dimensions is [batch, queries, keys].
		if ((mask_nd != 3 && mask_nd != 4) || attn_mask->info.datatype != datatype)
			return CCV_NNC_EXEC_INVALID;
		int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_sycl_tensor_get_stride(attn_mask, stride);
		const int* const dim = attn_mask->info.dim;
		mask = {
			{ dim[0], mask_nd == 4 ? dim[1] : 1, dim[mask_nd - 2], dim[mask_nd - 1] },
			{ stride[0], mask_nd == 4 ? stride[1] : 0, stride[mask_nd - 2], stride[mask_nd - 1] },
			attn_mask->data.u8,
			datatype
		};
		_ccv_nnc_sdpa_canonical_stride(&mask);
		if ((mask.dim[0] != B && mask.dim[0] != 1) || (mask.dim[1] != H && mask.dim[1] != 1) || mask.dim[2] != R || mask.dim[3] != C)
			return CCV_NNC_EXEC_INVALID;
	}
	// The output projection.
	ccv_nnc_sycl_sdpa_projection_t projection = {};
	const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)outputs[0];
	const int64_t cols = H * v.dim[3];
	if (weights)
	{
		if (ccv_nnc_sycl_dense_datatype(weights->info) != datatype || b->info.datatype != datatype || (bias && bias->info.datatype != datatype))
			return CCV_NNC_EXEC_INVALID;
		if (ccv_nnc_tensor_nd(weights->info.dim) != 2 || weights->info.dim[0] != cols || weights->info.dim[1] != cols)
			return CCV_NNC_EXEC_INVALID;
		if (CCV_GET_DATA_TYPE(weights->info.datatype) == CCV_QX && !CCV_IS_TENSOR_CONTIGUOUS(weights))
			return CCV_NNC_EXEC_INVALID;
		if (bias && (ccv_nnc_tensor_nd(bias->info.dim) != 1 || bias->info.dim[0] != cols))
			return CCV_NNC_EXEC_INVALID;
		if (ccv_nnc_tensor_nd(b->info.dim) != 3 || ccv_nnc_tensor_count(b->info) != B * R * cols || b->info.dim[2] != cols)
			return CCV_NNC_EXEC_INVALID;
		const double max_flop = datatype == CCV_32F ? CCV_NNC_SYCL_SDPA_MAX_FLOP_32F : CCV_NNC_SYCL_SDPA_MAX_FLOP;
		projection.rows = B * R;
		projection.max_rows = _ccv_nnc_sdpa_split(projection.rows, 2. * projection.rows * cols * cols / max_flop, CCV_NNC_SYCL_SDPA_QUERY_BLOCK);
		projection.pd[0] = _ccv_nnc_sdpa_projection_matmul(projection.max_rows, cols, datatype, !!bias, stream_context);
		projection.scratchpad_size = projection.pd[0].scratchpad_desc().get_size();
		if (projection.rows % projection.max_rows)
		{
			projection.pd[1] = _ccv_nnc_sdpa_projection_matmul(projection.rows % projection.max_rows, cols, datatype, !!bias, stream_context);
			projection.scratchpad_size = ccv_max(projection.scratchpad_size, projection.pd[1].scratchpad_desc().get_size());
		}
	}
	// The output projection needs a dense attention. Also, it can't go where K, V or the mask are still read (or Q, if the elements are
	// not at the same place).
	int is_direct_o = 0;
	if (attention)
	{
		is_direct_o = !_ccv_nnc_sdpa_overlaps(saved_o, k) && !_ccv_nnc_sdpa_overlaps(saved_o, v) && !(attn_mask && _ccv_nnc_sdpa_overlaps(saved_o, mask));
		if (is_direct_o && _ccv_nnc_sdpa_overlaps(saved_o, q))
			is_direct_o = saved_o.data == q.data && memcmp(saved_o.dim, q.dim, sizeof(q.dim)) == 0 && memcmp(saved_o.stride, q.stride, sizeof(q.stride)) == 0;
		if (weights)
			is_direct_o = is_direct_o && _ccv_nnc_sdpa_is_dense(saved_o) && _ccv_nnc_sdpa_is_direct(saved_o);
	}
	ccv_nnc_sycl_workspace_t workspace;
	o = is_direct_o ? saved_o : (weights ? _ccv_nnc_sdpa_dense(o_shape, 0) : _ccv_nnc_sdpa_aligned(o_shape, 0));
	const size_t o_offset = is_direct_o ? 0 : workspace.reserve(_ccv_nnc_sdpa_size(o));
	if (!is_direct_o)
		o.data = (uint8_t*)0 + o_offset;
	// The parts with different lengths, {first query, number of queries, first key, number of keys, number of these after each other}.
	std::vector<std::array<int64_t, 5>> segments;
	if (is_varlen)
	{
		const size_t count = ccv_nnc_tensor_count(q_seq_offsets->info);
		if (q_nd != 4 || B != 1 || count < 2 || ccv_nnc_tensor_count(kv_seq_offsets->info) != count)
			return CCV_NNC_EXEC_INVALID;
		if (q_seq_offsets->info.datatype != CCV_32S || kv_seq_offsets->info.datatype != CCV_32S || !CCV_IS_TENSOR_CONTIGUOUS(q_seq_offsets) || !CCV_IS_TENSOR_CONTIGUOUS(kv_seq_offsets))
			return CCV_NNC_EXEC_INVALID;
		// This waits for the stream, there is no other way to know what to submit.
		std::vector<int> offsets(count * 2);
		ccv_nnc_sycl_copy(stream_context, offsets.data(), CCV_TENSOR_CPU_MEMORY, q_seq_offsets->data.u8, q_seq_offsets->info.type, sizeof(int) * count);
		ccv_nnc_sycl_copy(stream_context, offsets.data() + count, CCV_TENSOR_CPU_MEMORY, kv_seq_offsets->data.u8, kv_seq_offsets->info.type, sizeof(int) * count);
		const int* const q_offset = offsets.data();
		const int* const kv_offset = offsets.data() + count;
		if (q_offset[0] != 0 || kv_offset[0] != 0 || q_offset[count - 1] != R || kv_offset[count - 1] != C)
			return CCV_NNC_EXEC_INVALID;
		for (size_t i = 0; i < count - 1; i++)
		{
			const int64_t rows = (int64_t)q_offset[i + 1] - q_offset[i];
			const int64_t keys = (int64_t)kv_offset[i + 1] - kv_offset[i];
			if (rows <= 0 || keys <= 0)
				return CCV_NNC_EXEC_INVALID;
			if (!segments.empty() && segments.back()[1] == rows && segments.back()[3] == keys)
				++segments.back()[4]; // Same as one more in a batch.
			else
				segments.push_back({ q_offset[i], rows, kv_offset[i], keys, 1 });
		}
	} else
		segments.push_back({ 0, R, 0, C, 1 });
	// Split it up.
	std::vector<ccv_nnc_sycl_sdpa_job_t> jobs;
	std::vector<ccv_nnc_sycl_sdpa_tensor_t> zeros;
	for (const std::array<int64_t, 5>& segment : segments)
	{
		const int64_t rows = segment[1], keys = segment[3];
		const int64_t batch_size = is_varlen ? segment[4] : B;
		ccv_nnc_sycl_sdpa_tensor_t part[] = { q, k, v, o };
		if (is_varlen)
			for (int i = 0; i < 4; i++)
			{
				const int64_t length = (i == 0 || i == 3) ? rows : keys;
				const int64_t stride = part[i].stride[1] * length; // Of the whole sequence, the slice of one element changes its own.
				part[i] = _ccv_nnc_sdpa_slice(part[i], 0, 1, (i == 0 || i == 3) ? segment[0] : segment[2], length);
				part[i].dim[0] = batch_size;
				part[i].stride[0] = stride;
			}
		// The first queries see no key if there are more queries than keys.
		const int64_t blind = is_causal ? ccv_min(rows, ccv_max((int64_t)0, rows - keys)) : 0;
		if (blind > 0)
			zeros.push_back(_ccv_nnc_sdpa_slice(part[3], 0, batch_size, 0, blind));
		double flop = 4. * H * rows * keys * ccv_max(ccv_max(q.dim[3], v.dim[3]), 64); // Smaller head dimensions aren't faster.
		if (attn_mask)
			flop *= 2;
		const double max_flop = datatype == CCV_32F ? CCV_NNC_SYCL_SDPA_MAX_FLOP_32F : CCV_NNC_SYCL_SDPA_MAX_FLOP;
		// All parts but the last have the same size. Queries are only split if one of a batch is too much already.
		const int64_t max_batch = _ccv_nnc_sdpa_split(batch_size, flop * batch_size / max_flop, 1);
		const int64_t max_rows = _ccv_nnc_sdpa_split(rows, flop / max_flop, CCV_NNC_SYCL_SDPA_QUERY_BLOCK);
		for (int64_t i = 0; i < batch_size; i += max_batch)
			for (int64_t j = blind; j < rows; j += max_rows)
			{
				const int64_t job_batch = ccv_min(max_batch, batch_size - i);
				const int64_t job_rows = ccv_min(max_rows, rows - j);
				// The mask is aligned at the last query and the last key. The keys after that are for the queries of the next part.
				const int64_t job_keys = is_causal ? keys - rows + j + job_rows : keys;
				ccv_nnc_sycl_sdpa_job_t job = {};
				job.q = _ccv_nnc_sdpa_slice(part[0], i, job_batch, j, job_rows);
				job.k = _ccv_nnc_sdpa_slice(part[1], i, job_batch, 0, job_keys);
				job.v = _ccv_nnc_sdpa_slice(part[2], i, job_batch, 0, job_keys);
				job.o = _ccv_nnc_sdpa_slice(part[3], i, job_batch, j, job_rows);
				if (attn_mask)
				{
					job.mask = mask;
					job.mask.data += ((mask.dim[0] > 1 ? i * mask.stride[0] : 0) + j * mask.stride[2]) * (int64_t)datatype_size;
					job.mask.dim[0] = mask.dim[0] > 1 ? job_batch : 1;
					job.mask.dim[2] = job_rows;
					job.mask.dim[3] = job_keys;
					_ccv_nnc_sdpa_canonical_stride(&job.mask);
				}
				jobs.push_back(job);
			}
	}
	// Find out what each part needs. They run one after the other, therefore, can share the memory.
	size_t copy_size[5] = {};
	size_t score_size = 0, sum_size = 0, dense_size = 0, scratchpad_size = projection.scratchpad_size;
	for (ccv_nnc_sycl_sdpa_job_t& job : jobs)
	{
		ccv_nnc_sycl_sdpa_tensor_t* const tensors[] = { &job.q, &job.k, &job.v, &job.o, attn_mask ? &job.mask : 0 };
		ccv_nnc_sycl_sdpa_tensor_t bound[5];
		for (int i = 0; i < 5; i++)
			if (tensors[i])
			{
				const int is_direct = _ccv_nnc_sdpa_is_direct(*tensors[i]);
				bound[i] = is_direct ? *tensors[i] : _ccv_nnc_sdpa_aligned(*tensors[i], 0);
				if (!is_direct)
					copy_size[i] = ccv_max(copy_size[i], _ccv_nnc_sdpa_size(bound[i]));
			}
		// Algorithm 1 is the matrix multiplications for everything, only tests ask for that.
		if (cmd.algorithm != 1 && !(is_causal && attn_mask) && ccv_max(q.dim[3], v.dim[3]) <= CCV_NNC_SYCL_SDPA_MAX_HEAD_DIM)
			job.partition = _ccv_nnc_sdpa_partition(bound[0], bound[1], bound[2], bound[3], attn_mask ? &bound[4] : 0, is_causal, stream_context);
		if (job.partition && job.partition->is_supported)
			scratchpad_size = ccv_max(scratchpad_size, job.partition->scratchpad_size);
		else {
			job.partition.reset();
			if (cmd.algorithm != 1 && (double)job.q.dim[0] * H * job.q.dim[1] * job.k.dim[1] >= CCV_NNC_SYCL_SDPA_REPORT_SCORES)
			{
				static std::once_flag once;
				std::call_once(once, [&] {
					fprintf(stderr, "[ccv_nnc] the fused attention of oneDNN doesn't take %dx%dx%dx%d%s, matrix multiplications are slower.\n", (int)B, (int)R, (int)H, (int)q.dim[3], is_causal && attn_mask ? " with a mask and a causal one" : "");
				});
			}
			const int64_t rows = _ccv_nnc_sdpa_matmul_rows(bound[0], bound[1], bound[2]);
			const size_t scores = (size_t)H * rows * bound[1].dim[1];
			score_size = ccv_max(score_size, scores);
			sum_size = ccv_max(sum_size, (size_t)H * rows);
			dense_size = ccv_max(dense_size, (size_t)H * rows * v.dim[3]);
			scratchpad_size = ccv_max(scratchpad_size, _ccv_nnc_sdpa_matmuls(bound[0], bound[1], bound[2], rows, stream_context).scratchpad_size);
			const int64_t rest = bound[0].dim[1] % rows;
			if (rest)
				scratchpad_size = ccv_max(scratchpad_size, _ccv_nnc_sdpa_matmuls(bound[0], bound[1], bound[2], rest, stream_context).scratchpad_size);
		}
	}
	size_t copy_offsets[5];
	for (int i = 0; i < 5; i++)
		copy_offsets[i] = workspace.reserve(copy_size[i]);
	ccv_nnc_sycl_sdpa_matmul_workspace_t matmul_offsets;
	matmul_offsets.score = workspace.reserve(score_size * sizeof(float));
	matmul_offsets.probability = workspace.reserve(score_size * datatype_size);
	matmul_offsets.sum = workspace.reserve(sum_size * sizeof(float));
	matmul_offsets.o = workspace.reserve(dense_size * sizeof(float));
	matmul_offsets.scratchpad = workspace.reserve(scratchpad_size);
	const int is_direct_b = weights && CCV_IS_TENSOR_CONTIGUOUS(b) && ((uintptr_t)b->data.u8 & (CCV_NNC_SYCL_SDPA_ALIGNMENT - 1)) == 0;
	const int is_quantized = weights && CCV_GET_DATA_TYPE(weights->info.datatype) == CCV_QX;
	const int is_direct_w = weights && CCV_IS_TENSOR_CONTIGUOUS(weights) && ((uintptr_t)weights->data.u8 & (CCV_NNC_SYCL_SDPA_ALIGNMENT - 1)) == 0;
	const int is_direct_bias = !bias || CCV_IS_TENSOR_CONTIGUOUS(bias);
	const size_t b_offset = workspace.reserve(weights && !is_direct_b ? projection.rows * cols * datatype_size : 0);
	const size_t w_offset = workspace.reserve(is_quantized ? ccv_nnc_sycl_dense_workspace_size(weights->info) : (weights && !is_direct_w ? cols * cols * datatype_size : 0));
	const size_t bias_offset = workspace.reserve(is_direct_bias ? 0 : cols * datatype_size);
	workspace.commit(stream_context);
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	if (!is_direct_o)
	{
		o.data = workspace.at<uint8_t>(o_offset);
		for (ccv_nnc_sycl_sdpa_job_t& job : jobs)
			job.o.data = workspace.data + (job.o.data - (uint8_t*)0);
		for (ccv_nnc_sycl_sdpa_tensor_t& zero : zeros)
			zero.data = workspace.data + (zero.data - (uint8_t*)0);
	}
	for (const ccv_nnc_sycl_sdpa_job_t& job : jobs)
	{
		const ccv_nnc_sycl_sdpa_tensor_t* const tensors[] = { &job.q, &job.k, &job.v, &job.o, attn_mask ? &job.mask : 0 };
		ccv_nnc_sycl_sdpa_tensor_t bound[5];
		int is_direct[5];
		for (int i = 0; i < 5; i++)
			if (tensors[i])
			{
				is_direct[i] = _ccv_nnc_sdpa_is_direct(*tensors[i]);
				bound[i] = is_direct[i] ? *tensors[i] : _ccv_nnc_sdpa_aligned(*tensors[i], workspace.at<uint8_t>(copy_offsets[i]));
				if (!is_direct[i] && i != 3)
					_ccv_nnc_sdpa_move(queue, *tensors[i], bound[i]);
			}
		if (job.partition)
			_ccv_nnc_sdpa_execute(*job.partition, bound[0], bound[1], bound[2], bound[3], attn_mask ? &bound[4] : 0, scale, workspace.at<uint8_t>(matmul_offsets.scratchpad), stream_context);
		else {
			const int status = ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(datatype, [&](const auto type) {
				using T = typename decltype(type)::type;
				_ccv_nnc_sdpa_matmul_softmax<T>(bound[0], bound[1], bound[2], bound[3], attn_mask ? &bound[4] : 0, is_causal, scale, workspace, matmul_offsets, stream_context);
			});
			if (status != CCV_NNC_EXEC_SUCCESS)
				return status;
		}
		if (!is_direct[3])
			_ccv_nnc_sdpa_move(queue, bound[3], job.o);
	}
	// After the others: Q can be the same memory.
	for (const ccv_nnc_sycl_sdpa_tensor_t& zero : zeros)
	{
		int64_t stride[1][CCV_NNC_MAX_DIM_ALLOC];
		std::copy(zero.stride, zero.stride + 4, stride[0]);
		ccv_nnc_sycl_views_t<1> views;
		if (!ccv_nnc_sycl_views_from_stride<1>(4, zero.dim, stride, &views))
			return CCV_NNC_EXEC_INVALID;
		const int status = ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(datatype, [&](const auto type) {
			using T = typename decltype(type)::type;
			T* const data = (T*)zero.data;
			ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
				data[offset[0]] = (T)0.f;
			});
		});
		if (status != CCV_NNC_EXEC_SUCCESS)
			return status;
	}
	if (attention && !is_direct_o)
		_ccv_nnc_sdpa_move(queue, o, saved_o);
	if (!weights)
		return CCV_NNC_EXEC_SUCCESS;
	const uint8_t* w_data = weights->data.u8;
	if (is_quantized)
		w_data = ccv_nnc_sycl_dense_data((const ccv_nnc_tensor_t*)weights, workspace.at<uint8_t>(w_offset), stream_context);
	else if (!is_direct_w)
		w_data = _ccv_nnc_sdpa_dense_parameter(queue, weights, workspace.at<uint8_t>(w_offset));
	const uint8_t* const bias_data = !bias || is_direct_bias ? (bias ? bias->data.u8 : 0) : _ccv_nnc_sdpa_dense_parameter(queue, bias, workspace.at<uint8_t>(bias_offset));
	uint8_t* const b_data = is_direct_b ? b->data.u8 : workspace.at<uint8_t>(b_offset);
	for (int64_t i = 0; i < projection.rows; i += projection.max_rows)
	{
		const dnnl::matmul::primitive_desc& pd = i + projection.max_rows <= projection.rows ? projection.pd[0] : projection.pd[1];
		std::unordered_map<int, dnnl::memory> args = {
			{ DNNL_ARG_SRC, ccv_nnc_sycl_dnnl_memory(pd.src_desc(), o.data + i * cols * datatype_size, stream_context) },
			{ DNNL_ARG_WEIGHTS, ccv_nnc_sycl_dnnl_memory(pd.weights_desc(), w_data, stream_context) },
			{ DNNL_ARG_DST, ccv_nnc_sycl_dnnl_memory(pd.dst_desc(), b_data + i * cols * datatype_size, stream_context) },
		};
		if (bias)
			args.insert({ DNNL_ARG_BIAS, ccv_nnc_sycl_dnnl_memory(pd.bias_desc(), bias_data, stream_context) });
		ccv_nnc_sycl_dnnl_execute<dnnl::matmul>(pd, args, workspace.at<uint8_t>(matmul_offsets.scratchpad), stream_context);
	}
	if (!is_direct_b)
	{
		int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_sycl_tensor_get_stride(b, stride[1]);
		const int64_t dim[] = { b->info.dim[0], b->info.dim[1], b->info.dim[2] };
		stride[0][2] = 1, stride[0][1] = dim[2], stride[0][0] = dim[1] * dim[2];
		ccv_nnc_sycl_views_t<2> views;
		if (!ccv_nnc_sycl_views_from_stride<2>(3, dim, stride, &views))
			return CCV_NNC_EXEC_INVALID;
		ccv_nnc_sycl_move(queue, views, b_data, b->data.u8, datatype_size);
	}
	return CCV_NNC_EXEC_SUCCESS;
	CCV_NNC_SYCL_END(cmd)
}
#endif

REGISTER_COMMAND_BACKEND(CCV_NNC_SCALED_DOT_PRODUCT_ATTENTION_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
#ifdef HAVE_ONEDNN
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_QX | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_scaled_dot_product_attention_forw;
#endif
}
