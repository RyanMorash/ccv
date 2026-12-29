#include "ccv_nnc_chain_sycl.hpp"

// Which commands of a graph share a kernel, and the ones that work on each element alone. ccv_nnc_graph_run.c asks before every command, and
// the last word is with the kernels: if there is none for the shapes, the commands run on their own.

// MARK - Elementwise

template<typename A, typename B, typename... Ops>
static bool _ccv_nnc_chain_elementwise(sycl::queue& queue, const ccv_nnc_sycl_chain_t& ops, const ccv_nnc_tensor_view_t* const a, ccv_nnc_tensor_view_t* const b)
{
	using Chain = ccv_nnc_sycl_chain_kernel_t<Ops...>;
	constexpr int N = Chain::OPERAND_SIZE + 2;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	if (a->info.datatype != ccv_nnc_sycl_traits_t<A>::datatype || b->info.datatype != ccv_nnc_sycl_traits_t<B>::datatype || !Chain::is_same(ops, 0))
		return false;
	const ccv_nnc_tensor_view_t* tensors[N] = { a };
	int i, k = 1;
	for (i = 0; i < ops.size; i++)
		if (ops.ops[i].b)
			tensors[k++] = ops.ops[i].b;
	tensors[N - 1] = b;
	ccv_nnc_sycl_views_t<N> views, vectors;
	if (!ccv_nnc_sycl_views<N>(tensors, &views) || ccv_nnc_sycl_views_is_broadcast(views, 0) || ccv_nnc_sycl_views_is_broadcast(views, N - 1) || !ccv_nnc_sycl_views_vectorize(views, &vectors))
		return false;
	size_t bytes = 0;
	const void* large[4] = {};
	for (i = 0, k = 0; i < N; i++)
	{
		if (vectors.stride[i][0] != 1 || (uintptr_t)tensors[i]->data.u8 % (V * CCV_GET_DATA_TYPE_SIZE(tensors[i]->info.datatype)) != 0)
			return false;
		if (ccv_nnc_sycl_views_is_broadcast(views, i))
			continue;
		if (k < 4)
			large[k++] = tensors[i]->data.u8;
		bytes += views.count * CCV_GET_DATA_TYPE_SIZE(tensors[i]->info.datatype);
	}
	const bool back = ccv_nnc_sycl_walk_back({ large[0], large[1], large[2], large[3] }, bytes);
	Chain chain;
	chain.init(ops, 0);
	const A* const ap = (const A*)a->data.u8;
	B* const bp = (B*)b->data.u8;
	ccv_nnc_sycl_walk_each(queue, vectors, back, [=](const int64_t* const offset) {
		int64_t chain_offset[N];
		for (int j = 1; j < N - 1; j++)
			chain_offset[j - 1] = offset[j] * V;
		const typename ccv_nnc_sycl_vector_t<A>::type va = ccv_nnc_sycl_vector_t<A>::load(ap, offset[0]);
		typename Chain::values_t values;
		chain.load(chain_offset, 0, values);
		float x[V];
		for (int j = 0; j < V; j++)
			x[j] = ccv_nnc_sycl_vector_t<A>::get(va, j);
		chain.apply(values, x);
		typename ccv_nnc_sycl_vector_t<B>::type vb;
		for (int j = 0; j < V; j++)
			ccv_nnc_sycl_vector_t<B>::set(vb, j, x[j]);
		ccv_nnc_sycl_vector_t<B>::store(bp, offset[N - 1], vb);
	});
	return true;
}

static int _ccv_nnc_chain_elementwise(const ccv_nnc_sycl_chain_t& chain, const ccv_nnc_tensor_view_t* const a, ccv_nnc_tensor_view_t* const b, ccv_nnc_stream_context_t* const stream_context)
{
	using half = sycl::half;
	using add_half_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_ADD, half>;
	using add_float_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_ADD, float>;
	using mul_half_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_MUL, half>;
	using to_float_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_CONVERT, float>;
	using swish_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_SWISH, half>;
	using gelu_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_GELU, half>;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	const bool is_done =
		_ccv_nnc_chain_elementwise<half, float, add_half_t, mul_half_t, to_float_t, add_float_t>(queue, chain, a, b) ||
		_ccv_nnc_chain_elementwise<half, float, mul_half_t, to_float_t, add_float_t>(queue, chain, a, b) ||
		_ccv_nnc_chain_elementwise<half, half, gelu_t, mul_half_t>(queue, chain, a, b) ||
		_ccv_nnc_chain_elementwise<half, half, swish_t, mul_half_t>(queue, chain, a, b);
	return is_done ? CCV_NNC_EXEC_SUCCESS : CCV_NNC_EXEC_INVALID;
}

// MARK - Commands

namespace {

struct chain_plan_t {
	int size; // How many commands.
	int norm; // The index of the normalization, -1 if there is none.
	const ccv_nnc_tensor_t* a;
	int scale; // The index of the scale of the normalization in inputs, 0 if there is none.
	ccv_nnc_tensor_t* b;
	ccv_nnc_sycl_chain_t chain;
	int input_size;
	ccv_nnc_tensor_t* inputs[2 + CCV_NNC_SYCL_CHAIN_MAX_SIZE]; // a, the scale, and then the operands of the chain.
};

}

// The sequences that models have, and that there are kernels for. Longer ones first.
static const uint32_t chain_sequences[][CCV_NNC_GRAPH_EXEC_CHAIN_MAX_SIZE] = {
	// Between the 16-bit layers of a transformer and what adds up in FP32: Z-Image, Krea 2, FLUX.2.
	{ CCV_NNC_DATATYPE_CONVERSION_FORWARD, CCV_NNC_RMSNORM_FORWARD, CCV_NNC_MUL_FORWARD, CCV_NNC_ADD_FORWARD },
	{ CCV_NNC_RMSNORM_FORWARD, CCV_NNC_MUL_FORWARD, CCV_NNC_DATATYPE_CONVERSION_FORWARD },
	{ CCV_NNC_RMSNORM_FORWARD, CCV_NNC_DATATYPE_CONVERSION_FORWARD, CCV_NNC_MUL_FORWARD, CCV_NNC_ADD_FORWARD },
	{ CCV_NNC_LAYER_NORM_FORWARD, CCV_NNC_DATATYPE_CONVERSION_FORWARD, CCV_NNC_MUL_FORWARD, CCV_NNC_ADD_FORWARD },
	{ CCV_NNC_ADD_FORWARD, CCV_NNC_MUL_FORWARD, CCV_NNC_DATATYPE_CONVERSION_FORWARD, CCV_NNC_ADD_FORWARD },
	{ CCV_NNC_MUL_FORWARD, CCV_NNC_DATATYPE_CONVERSION_FORWARD, CCV_NNC_ADD_FORWARD },
	// Queries and keys with rotary embeddings.
	{ CCV_NNC_RMSNORM_FORWARD, CCV_NNC_CMUL_FORWARD, CCV_NNC_SCALAR_MUL_FORWARD },
	{ CCV_NNC_RMSNORM_FORWARD, CCV_NNC_CMUL_FORWARD },
	// Gated feed forward layers.
	{ CCV_NNC_GELU_FORWARD, CCV_NNC_MUL_FORWARD },
	{ CCV_NNC_SWISH_FORWARD, CCV_NNC_MUL_FORWARD },
};

static bool _ccv_nnc_chain_is_enabled(void)
{
	static const bool is_enabled = [] {
		const char* const value = getenv("CCV_SYCL_CHAIN"); // 0 to run every command on its own.
		return !value || atoi(value) != 0;
	}();
	return is_enabled;
}

static bool _ccv_nnc_chain_is_same_dim(const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const b)
{
	const int nd = ccv_nnc_tensor_nd(a->info.dim); // Behind the 0 at the end of dim is the size of the memory, if there is any.
	return nd == ccv_nnc_tensor_nd(b->info.dim) && memcmp(a->info.dim, b->info.dim, sizeof(a->info.dim[0]) * nd) == 0;
}

// Whether the elements of both are at the same places.
static bool _ccv_nnc_chain_is_same_layout(const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const b)
{
	if (a->data.u8 != b->data.u8 || a->info.datatype != b->info.datatype)
		return false;
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	int64_t a_stride[CCV_NNC_MAX_DIM_ALLOC], b_stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride((const ccv_nnc_tensor_view_t*)a, a_stride);
	ccv_nnc_sycl_tensor_get_stride((const ccv_nnc_tensor_view_t*)b, b_stride);
	for (int i = 1; i <= ccv_max(a_nd, b_nd); i++) // They align at the last dimension.
	{
		const int a_dim = i <= a_nd ? a->info.dim[a_nd - i] : 1;
		const int b_dim = i <= b_nd ? b->info.dim[b_nd - i] : 1;
		if (a_dim != b_dim || (a_dim > 1 && a_stride[a_nd - i] != b_stride[b_nd - i]))
			return false;
	}
	return true;
}

static bool _ccv_nnc_chain_is_overlapping(const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const b)
{
	const auto end = [](const ccv_nnc_tensor_t* const tensor) {
		int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_sycl_tensor_get_stride((const ccv_nnc_tensor_view_t*)tensor, stride);
		int64_t last = 0;
		for (int i = 0; i < ccv_nnc_tensor_nd(tensor->info.dim); i++)
			last += (int64_t)(tensor->info.dim[i] - 1) * stride[i];
		return tensor->data.u8 + (last + 1) * CCV_GET_DATA_TYPE_SIZE(tensor->info.datatype);
	};
	return a->data.u8 < end(b) && b->data.u8 < end(a);
}

// Fills in one operation. x is what the command before wrote. Returns false if the operation isn't one that is the same in a chain.
static bool _ccv_nnc_chain_push(const ccv_nnc_graph_exec_chain_t& exec, const ccv_nnc_tensor_t* const x, chain_plan_t* const plan)
{
	auto& op = plan->chain.ops[plan->chain.size];
	const ccv_nnc_cmd_t& cmd = *exec.cmd;
	const ccv_nnc_tensor_t* const c = exec.outputs[0];
	const ccv_nnc_tensor_t* b = 0;
	op.p = 1;
	switch (cmd.cmd)
	{
		case CCV_NNC_DATATYPE_CONVERSION_FORWARD:
			if (exec.input_size != 1 || x->info.datatype == c->info.datatype || x->info.format != c->info.format)
				return false;
			op.op = CCV_NNC_SYCL_CHAIN_CONVERT;
			break;
		case CCV_NNC_SCALAR_MUL_FORWARD:
			if (exec.input_size != 1)
				return false;
			op.op = CCV_NNC_SYCL_CHAIN_SCALE;
			op.p = cmd.info.blas.a[0];
			break;
		case CCV_NNC_SWISH_FORWARD:
			if (exec.input_size != 1)
				return false;
			op.op = CCV_NNC_SYCL_CHAIN_SWISH;
			op.p = cmd.info.swish.beta;
			break;
		case CCV_NNC_GELU_FORWARD:
			if (exec.input_size != 1 || cmd.info.gelu.tanh)
				return false;
			op.op = CCV_NNC_SYCL_CHAIN_GELU;
			break;
		case CCV_NNC_MUL_FORWARD:
		case CCV_NNC_ADD_FORWARD:
		case CCV_NNC_CMUL_FORWARD:
			if (exec.input_size != 2)
				return false;
			b = exec.inputs[exec.inputs[0] == x ? 1 : 0];
			if (cmd.cmd == CCV_NNC_MUL_FORWARD)
			{
				op.op = CCV_NNC_SYCL_CHAIN_MUL;
				op.p = cmd.info.blas.a[0];
				if (op.p != 1 && exec.inputs[0] != x) // p * b * x rounds differently.
					return false;
			} else if (cmd.cmd == CCV_NNC_ADD_FORWARD) {
				// Otherwise, it depends on the compiler which of the two products is rounded.
				if (cmd.info.blas.a[0] != 1 || cmd.info.blas.a[1] != 1)
					return false;
				op.op = CCV_NNC_SYCL_CHAIN_ADD;
			} else {
				if (exec.inputs[0] != x)
					return false;
				op.op = CCV_NNC_SYCL_CHAIN_CMUL;
				op.p = cmd.info.cmul.conjugate ? -1 : 1;
			}
			if (!b || b == x || b->info.datatype != c->info.datatype)
				return false;
			break;
		default:
			return false;
	}
	if (op.op != CCV_NNC_SYCL_CHAIN_CONVERT && x->info.datatype != c->info.datatype)
		return false;
	op.datatype = c->info.datatype;
	op.b = (const ccv_nnc_tensor_view_t*)b;
	if (b)
		plan->inputs[plan->input_size++] = (ccv_nnc_tensor_t*)b;
	++plan->chain.size;
	return true;
}

static bool _ccv_nnc_chain_plan(const uint32_t (&sequence)[CCV_NNC_GRAPH_EXEC_CHAIN_MAX_SIZE], const ccv_nnc_graph_exec_chain_t* const execs, const int size, chain_plan_t* const plan)
{
	int i, j;
	*plan = chain_plan_t();
	plan->norm = -1;
	for (i = 0; i < CCV_NNC_GRAPH_EXEC_CHAIN_MAX_SIZE && sequence[i]; i++)
	{
		if (i >= size || execs[i].cmd->cmd != sequence[i] || execs[i].cmd->backend != CCV_NNC_BACKEND_GPU_SYCL || execs[i].output_size < 1 || !execs[i].outputs[0] || !execs[i].inputs[0])
			return false;
		if (sequence[i] == CCV_NNC_RMSNORM_FORWARD || sequence[i] == CCV_NNC_LAYER_NORM_FORWARD)
			plan->norm = i;
		for (j = 1; j < execs[i].output_size; j++) // What a normalization saves for the backward pass.
			if (execs[i].outputs[j] && (j >= 32 || !(execs[i].output_unread & (1u << j))))
				return false;
	}
	plan->size = i;
	plan->b = execs[plan->size - 1].outputs[0];
	plan->a = execs[0].inputs[0];
	if (plan->norm < 0 && execs[0].input_size == 2 && execs[0].inputs[1] && !_ccv_nnc_chain_is_same_dim(plan->a, plan->b))
		plan->a = execs[0].inputs[1]; // The other one repeats.
	plan->inputs[plan->input_size++] = (ccv_nnc_tensor_t*)plan->a;
	if (ccv_nnc_tensor_count(plan->b->info) == 0)
		return false;
	for (i = 0; i < plan->size - 1; i++)
	{
		// What is in between is read by the next command and by nobody else, and has the shape of what is written at the end.
		const ccv_nnc_tensor_t* const x = execs[i].outputs[0];
		int count = 0;
		for (j = 0; j < execs[i + 1].input_size; j++)
			count += execs[i + 1].inputs[j] == x;
		if (count != 1 || !(execs[i].output_read_once & 1) || !_ccv_nnc_chain_is_same_dim(x, plan->b))
			return false;
	}
	for (i = 0; i < plan->size; i++)
	{
		if (i > plan->norm)
		{
			if (!_ccv_nnc_chain_push(execs[i], i > 0 ? execs[i - 1].outputs[0] : plan->a, plan))
				return false;
			continue;
		}
		if (i < plan->norm) // Converts the input.
		{
			if (execs[i].input_size != 1 || plan->a->info.format != execs[i].outputs[0]->info.format || !_ccv_nnc_chain_is_same_dim(plan->a, plan->b))
				return false;
			continue;
		}
		const ccv_nnc_tensor_t* const x = execs[i].inputs[0];
		if ((i > 0 && x != execs[i - 1].outputs[0]) || x->info.datatype != execs[i].outputs[0]->info.datatype)
			return false;
		if (execs[i].cmd->cmd == CCV_NNC_LAYER_NORM_FORWARD)
		{
			if (execs[i].cmd->info.lnorm.elementwise_affine || x->info.datatype != plan->a->info.datatype)
				return false;
			continue;
		}
		if (!execs[i].cmd->info.rmsnorm.elementwise_affine || execs[i].input_size < 2 || !execs[i].inputs[1] || execs[i].inputs[1]->info.datatype != x->info.datatype)
			return false;
		plan->scale = plan->input_size;
		plan->inputs[plan->input_size++] = execs[i].inputs[1];
	}
	// A work-item reads everything for its elements before it writes them, but another one can still need what is there.
	for (i = 0; i < plan->input_size; i++)
	{
		if (!plan->inputs[i]->data.u8 || CCV_TENSOR_GET_MEMORY(plan->inputs[i]->info.type) != CCV_TENSOR_GPU_MEMORY)
			return false;
		if (_ccv_nnc_chain_is_overlapping(plan->inputs[i], plan->b) && !_ccv_nnc_chain_is_same_layout(plan->inputs[i], plan->b))
			return false;
	}
	return CCV_TENSOR_GET_MEMORY(plan->b->info.type) == CCV_TENSOR_GPU_MEMORY;
}

static bool _ccv_nnc_chain_find(const ccv_nnc_graph_exec_chain_t* const execs, const int size, chain_plan_t* const plan)
{
	if (!_ccv_nnc_chain_is_enabled())
		return false;
	for (const auto& sequence : chain_sequences)
		if (execs[0].cmd->cmd == sequence[0] && _ccv_nnc_chain_plan(sequence, execs, size, plan))
			return true;
	return false;
}

int ccv_nnc_graph_exec_chain_size(const ccv_nnc_graph_exec_chain_t* const execs, const int size)
{
	chain_plan_t plan;
	return _ccv_nnc_chain_find(execs, size, &plan) ? plan.size : 0;
}

static int _ccv_nnc_chain_exec(const ccv_nnc_graph_exec_chain_t* const execs, const chain_plan_t& plan, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs, ccv_nnc_stream_context_t* const stream_context)
{
	const ccv_nnc_cmd_t& cmd = *execs[0].cmd;
	CCV_NNC_SYCL_BEGIN(inputs, plan.input_size, outputs, 1, stream_context)
	// Weights that are offloaded have a copy on the device in here.
	ccv_nnc_sycl_chain_t chain = plan.chain;
	int i, k = plan.scale + 1;
	for (i = 0; i < chain.size; i++)
		if (chain.ops[i].b)
			chain.ops[i].b = (const ccv_nnc_tensor_view_t*)inputs[k++];
	if (plan.norm < 0)
		return _ccv_nnc_chain_elementwise(chain, (const ccv_nnc_tensor_view_t*)inputs[0], (ccv_nnc_tensor_view_t*)outputs[0], stream_context);
	const ccv_nnc_cmd_t& norm = *execs[plan.norm].cmd;
	if (norm.cmd == CCV_NNC_LAYER_NORM_FORWARD)
		return ccv_nnc_sycl_layer_norm_chain(norm, chain, inputs[0], outputs[0], stream_context);
	return ccv_nnc_sycl_rmsnorm_chain(norm, chain, inputs[0], inputs[plan.scale], outputs[0], stream_context);
	CCV_NNC_SYCL_END(cmd)
}

int ccv_nnc_graph_exec_chain(const ccv_nnc_graph_exec_chain_t* const execs, const int size, ccv_nnc_stream_context_t* const stream_context)
{
	chain_plan_t plan;
	if (!_ccv_nnc_chain_find(execs, size, &plan))
		return 0;
	// There is only one kernel. If anything fails, it is before that is submitted, and the commands can still run on their own.
	return _ccv_nnc_chain_exec(execs, plan, plan.inputs, &plan.b, stream_context) == CCV_NNC_EXEC_SUCCESS ? plan.size : 0;
}
