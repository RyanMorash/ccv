#include <nnc/sycl/ccv_nnc_sycl.hpp>

enum {
	CCV_NNC_EWSUM_MAX_INPUT = 8 // How many inputs one kernel adds up.
};

// The operands of a kernel: the inputs, the partial sum of the inputs before these (if there is one), and the output.
enum {
	CCV_NNC_EWSUM_PARTIAL = CCV_NNC_EWSUM_MAX_INPUT,
	CCV_NNC_EWSUM_OUTPUT,
	CCV_NNC_EWSUM_OPERANDS
};

using ccv_nnc_ewsum_views_t = ccv_nnc_sycl_views_t<CCV_NNC_EWSUM_OPERANDS>;

template<typename T>
struct ccv_nnc_ewsum_inputs_t {
	const T* data[CCV_NNC_EWSUM_MAX_INPUT];
};

// c = partial + the sum of inputs. All of them are read before c is written, thus, c can be the same memory as any of the inputs.
template<typename T, typename C>
static void _ccv_nnc_ewsum_launch(sycl::queue& queue, const ccv_nnc_ewsum_views_t& views, const ccv_nnc_ewsum_inputs_t<T>& inputs, const int input_size, const ccv_nnc_sycl_compute_t<T>* const partial, C* const c)
{
	using compute = ccv_nnc_sycl_compute_t<T>;
	using vector_a = ccv_nnc_sycl_vector_t<T>;
	using vector_partial = ccv_nnc_sycl_vector_t<compute>;
	using vector_c = ccv_nnc_sycl_vector_t<C>;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	const ccv_nnc_ewsum_inputs_t<T> a = inputs;
	bool is_aligned = vector_partial::is_aligned(partial) && vector_c::is_aligned(c);
	for (int i = 0; i < input_size; i++)
		is_aligned = is_aligned && vector_a::is_aligned(a.data[i]);
	ccv_nnc_ewsum_views_t vectors;
	if (is_aligned && ccv_nnc_sycl_views_vectorize(views, &vectors) && vectors.stride[CCV_NNC_EWSUM_OUTPUT][0] == 1)
	{
		uint32_t repeat = 0; // One bit for each input.
		for (int i = 0; i < input_size; i++)
			repeat |= (uint32_t)(vectors.stride[i][0] == 0) << i;
		ccv_nnc_sycl_for_each(queue, vectors, [=](const int64_t* const offset) {
			compute x[V] = {};
			if (partial)
			{
				const typename vector_partial::type vp = vector_partial::load(partial, offset[CCV_NNC_EWSUM_PARTIAL], false);
				for (int j = 0; j < V; j++)
					x[j] = vector_partial::get(vp, j);
			}
			for (int i = 0; i < CCV_NNC_EWSUM_MAX_INPUT; i++) // The bound is a constant, so that the compiler can unroll it.
				if (i < input_size)
				{
					const typename vector_a::type va = vector_a::load(a.data[i], offset[i], (repeat >> i) & 1);
					for (int j = 0; j < V; j++)
						x[j] += vector_a::get(va, j);
				}
			typename vector_c::type vc;
			for (int j = 0; j < V; j++)
				vector_c::set(vc, j, x[j]);
			vector_c::store(c, offset[CCV_NNC_EWSUM_OUTPUT], vc);
		});
		return;
	}
	ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
		compute x = partial ? partial[offset[CCV_NNC_EWSUM_PARTIAL]] : (compute)0;
		for (int i = 0; i < CCV_NNC_EWSUM_MAX_INPUT; i++)
			if (i < input_size)
				x += (compute)a.data[i][offset[i]];
		c[offset[CCV_NNC_EWSUM_OUTPUT]] = (C)x;
	});
}

static int _ccv_nnc_ewsum_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(output_size >= 1);
	ccv_nnc_tensor_view_t* const c = (ccv_nnc_tensor_view_t*)outputs[0];
	if (c->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	if (input_size < 1)
		return CCV_NNC_EXEC_INVALID;
	int i, j;
	for (i = 0; i < input_size; i++)
		if (!inputs[i] || inputs[i]->info.datatype != c->info.datatype)
			return CCV_NNC_EXEC_INVALID;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	const ccv_nnc_tensor_view_t* const a = (const ccv_nnc_tensor_view_t*)inputs[0];
	if (input_size == 1)
	{
		ccv_nnc_sycl_views_t<2> views;
		if (!ccv_nnc_sycl_views<2>({ a, c }, &views) || ccv_nnc_sycl_views_is_broadcast(views, 1))
			return CCV_NNC_EXEC_INVALID;
		if (a->data.u8 != c->data.u8)
			ccv_nnc_sycl_move(queue, views, a->data.u8, c->data.u8, CCV_GET_DATA_TYPE_SIZE(c->info.datatype));
		return CCV_NNC_EXEC_SUCCESS;
	}
	if (input_size == 2)
	{
		const ccv_nnc_tensor_view_t* const b = (const ccv_nnc_tensor_view_t*)inputs[1];
		ccv_nnc_sycl_views_t<3> views;
		if (!ccv_nnc_sycl_views<3>({ a, b, c }, &views) || ccv_nnc_sycl_views_is_broadcast(views, 2))
			return CCV_NNC_EXEC_INVALID;
		return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES, int32_t>(c->info.datatype, [&](const auto type) {
			using T = typename decltype(type)::type;
			using compute = ccv_nnc_sycl_compute_t<T>;
			ccv_nnc_sycl_walk_binary(queue, views, (const T*)a->data.u8, (const T*)b->data.u8, (T*)c->data.u8, [](const compute a, const compute b) { return a + b; });
		});
	}
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES, int32_t>(c->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		using compute = ccv_nnc_sycl_compute_t<T>;
		// With more inputs than one kernel takes, the sum so far is kept in the workspace, and not in c: that would round it to 16-bit
		// each time, and c can be one of the inputs that are still to come.
		const bool is_partial = input_size > CCV_NNC_EWSUM_MAX_INPUT;
		ccv_nnc_sycl_workspace_t workspace;
		const size_t partial_offset = workspace.reserve(is_partial ? sizeof(compute) * (size_t)ccv_nnc_tensor_count(c->info) : 0);
		workspace.commit(stream_context);
		compute* const partial = workspace.at<compute>(partial_offset);
		ccv_nnc_tensor_param_t partial_params = c->info;
		partial_params.datatype = ccv_nnc_sycl_traits_t<compute>::datatype;
		const ccv_nnc_tensor_t partial_tensor = ccv_nnc_tensor(partial, partial_params, 0);
		const ccv_nnc_tensor_view_t* const dense = is_partial ? (const ccv_nnc_tensor_view_t*)&partial_tensor : c;
		for (i = 0; i < input_size; i += CCV_NNC_EWSUM_MAX_INPUT)
		{
			const int size = ccv_min(input_size - i, (int)CCV_NNC_EWSUM_MAX_INPUT);
			const bool is_last = i + size == input_size;
			const ccv_nnc_tensor_view_t* operands[CCV_NNC_EWSUM_OPERANDS];
			ccv_nnc_ewsum_inputs_t<T> data = {};
			for (j = 0; j < CCV_NNC_EWSUM_MAX_INPUT; j++)
			{
				operands[j] = j < size ? (const ccv_nnc_tensor_view_t*)inputs[i + j] : c; // The ones that are not there don't get in the way.
				data.data[j] = j < size ? (const T*)inputs[i + j]->data.u8 : 0;
			}
			operands[CCV_NNC_EWSUM_PARTIAL] = dense;
			operands[CCV_NNC_EWSUM_OUTPUT] = is_last ? c : dense;
			ccv_nnc_ewsum_views_t views;
			if (!ccv_nnc_sycl_views<CCV_NNC_EWSUM_OPERANDS>(operands, &views) || ccv_nnc_sycl_views_is_broadcast(views, CCV_NNC_EWSUM_OUTPUT))
				return (int)CCV_NNC_EXEC_INVALID;
			if (is_last)
				_ccv_nnc_ewsum_launch(queue, views, data, size, i > 0 ? partial : (const compute*)0, (T*)c->data.u8);
			else
				_ccv_nnc_ewsum_launch(queue, views, data, size, i > 0 ? partial : (const compute*)0, partial);
		}
		return (int)CCV_NNC_EXEC_SUCCESS;
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_EWSUM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF | CCV_32S;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_ewsum_forw;
}
