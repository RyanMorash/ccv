/**********************************************************
 * C-based/Cached/Core Computer Vision Library
 * Liu Liu, 2010-02-01
 **********************************************************/

/**********************************************************
 * CCV - Neural Network Collection
 **********************************************************/

#ifndef GUARD_ccv_nnc_reduce_sycl_internal_h
#define GUARD_ccv_nnc_reduce_sycl_internal_h

#include <nnc/sycl/ccv_nnc_sycl.hpp>

// This is C++, and .h only because that is what the build files pick up below nnc/cmd.
//
// A reduction runs as a sequence of launches, each shrinks one dimension of the iteration space:
//  - rows, when the elements to reduce are next to each other: a work-item takes one if it is short, otherwise a sub-group takes up
//    to CCV_NNC_REDUCE_ROW_COUNT elements. Work-groups would work too, but starting many small ones takes longer than reading.
//  - columns, for everything else: a work-item takes up to CCV_NNC_REDUCE_COLUMN_COUNT of them, for
//    CCV_NNC_SYCL_VECTOR_SIZE neighboring outputs if possible. Thus, the work-items next to each other read whole cache lines.
// What is left after a launch goes to the workspace in the type of the accumulator, until one element per output remains.
//
// Op describes the reduction:
//
// struct ccv_nnc_reduce_mean_t {
//     using type = float; // The accumulator.
//     using group = sycl::plus<float>; // The same as combine, for sycl::reduce_over_group.
//     static constexpr type identity = 0;
//     static type load(const float x, const uint32_t i) { return x; } // i is where x is on the axis (for argmax and argmin).
//     static type combine(const type x, const type y) { return x + y; }
//     static float store(const type x, const float count) { return x / count; } // count is how many elements were reduced.
//     static float single(const float x) { return x; } // The result when there is only one element, thus, nothing to reduce.
// };
enum {
	CCV_NNC_REDUCE_COLUMN_COUNT = 64,
	CCV_NNC_REDUCE_ROW_COUNT = 4096,
	CCV_NNC_REDUCE_SHORT_ROW_COUNT = 192,
	CCV_NNC_REDUCE_SUB_GROUP_SIZE = 32
};

typedef struct {
	int is_row;
	int is_last; // Writes the output, otherwise partial results.
	int64_t count; // The size of the dimension to reduce.
	int64_t stride; // The stride of it in the input.
	int64_t chunk; // How many of these elements each result covers.
	ccv_nnc_sycl_views_t<3> views; // Over the results. The operands are the input, the output, and which chunk it is.
	size_t offset; // Where the partial results are in the workspace.
} ccv_nnc_reduce_launch_t;

typedef struct {
	int launch_size;
	int64_t count; // How many elements each output reduces.
	ccv_nnc_reduce_launch_t launches[CCV_NNC_SYCL_MAX_DIM * 8];
	ccv_nnc_sycl_workspace_t workspace;
} ccv_nnc_reduce_plan_t;

// views are over {a, b}, the dimensions that b repeats are the ones to reduce. No launch if there is nothing to reduce.
static inline void ccv_nnc_reduce_plan(const ccv_nnc_sycl_views_t<2>& views, const size_t type_size, ccv_nnc_reduce_plan_t* const plan)
{
	int i;
	*plan = ccv_nnc_reduce_plan_t();
	plan->count = 1;
	ccv_nnc_sycl_views_t<2> rest = views;
	int reduce_nd = 0;
	for (i = 0; i < rest.nd; i++)
		if (rest.dim[i] > 1 && rest.stride[1][i] == 0)
			++reduce_nd, plan->count *= rest.dim[i];
	while (reduce_nd > 0)
	{
		// Begin with rows unless they are tiny, otherwise with the largest dimension, such that the partial results are few.
		int axis = -1;
		for (i = 0; i < rest.nd; i++)
			if (rest.dim[i] > 1 && rest.stride[1][i] == 0 && (axis < 0 || rest.dim[i] > rest.dim[axis]))
				axis = i;
		if (rest.stride[1][0] == 0 && rest.stride[0][0] == 1 && rest.dim[0] >= 16)
			axis = 0;
		ccv_nnc_reduce_launch_t* const launch = plan->launches + plan->launch_size++;
		assert(plan->launch_size <= (int)(sizeof(plan->launches) / sizeof(plan->launches[0])));
		launch->count = rest.dim[axis];
		launch->stride = rest.stride[0][axis];
		launch->is_row = launch->stride == 1;
		launch->chunk = launch->is_row ? CCV_NNC_REDUCE_ROW_COUNT : CCV_NNC_REDUCE_COLUMN_COUNT;
		const int64_t chunk_count = (launch->count + launch->chunk - 1) / launch->chunk;
		launch->is_last = reduce_nd == 1 && chunk_count == 1;
		ccv_nnc_sycl_views_t<2> next = {};
		ccv_nnc_sycl_views_t<3>* const results = &launch->views;
		next.count = 1;
		for (i = 0; i < rest.nd; i++)
		{
			const int64_t dim = i == axis ? chunk_count : rest.dim[i];
			if (dim == 1)
				continue;
			results->dim[next.nd] = next.dim[next.nd] = dim;
			next.stride[0][next.nd] = next.count; // The partial results are dense.
			next.stride[1][next.nd] = rest.stride[1][i];
			results->stride[0][next.nd] = i == axis ? rest.stride[0][i] * launch->chunk : rest.stride[0][i];
			results->stride[1][next.nd] = launch->is_last ? next.stride[1][next.nd] : next.stride[0][next.nd];
			results->stride[2][next.nd] = i == axis ? 1 : 0;
			next.count *= dim;
			++next.nd;
		}
		results->nd = next.nd;
		results->count = next.count;
		if (next.nd == 0)
			results->nd = results->dim[0] = 1;
		if (!launch->is_last)
			launch->offset = plan->workspace.reserve(next.count * type_size);
		if (chunk_count == 1)
			--reduce_nd;
		rest = next;
	}
}

// The first launch reads the tensor, the ones after read partial results.
template<typename Op, bool PARTIAL, typename X>
static inline typename Op::type ccv_nnc_reduce_load(const X x, const uint32_t i)
{
	if constexpr (PARTIAL)
		return x;
	else
		return Op::load(x, i);
}

// Every step-th vector of a row, beginning with first. index is where the row begins on the axis.
template<typename Op, bool PARTIAL, typename A>
static inline typename Op::type ccv_nnc_reduce_row(const A* const a, const uint32_t row_width, const uint32_t index, const uint32_t first, const uint32_t step)
{
	using vector_a = ccv_nnc_sycl_vector_t<A>;
	using vec = typename vector_a::type;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	// A row can start anywhere. Go over the aligned vectors that cover it, and skip the elements that are not in the row.
	const uint32_t shift = (uint32_t)((uintptr_t)a / sizeof(A)) % V;
	const vec* const va = (const vec*)(a - shift);
	const uint32_t vectors = (shift + row_width + V - 1) / V;
	typename Op::type x = Op::identity;
	for (uint32_t i = first; i < vectors; i += step)
	{
		const vec y = va[i];
		for (uint32_t j = 0; j < V; j++)
		{
			const uint32_t k = i * V + j - shift;
			if (k < row_width) // Unsigned, this checks both ends.
				x = Op::combine(x, ccv_nnc_reduce_load<Op, PARTIAL>(vector_a::get(y, j), index + k));
		}
	}
	return x;
}

template<typename Op, bool PARTIAL, typename A, typename B>
static void ccv_nnc_reduce_rows(sycl::queue& queue, const ccv_nnc_reduce_launch_t& launch, const float total_count, const A* const a, B* const b, typename Op::type* const partial)
{
	using type = typename Op::type;
	const bool is_last = launch.is_last;
	const int64_t count = launch.count;
	const int64_t chunk = launch.chunk;
	if (count <= CCV_NNC_REDUCE_SHORT_ROW_COUNT)
	{
		ccv_nnc_sycl_for_each(queue, launch.views, [=](const int64_t* const offset) {
			const type x = ccv_nnc_reduce_row<Op, PARTIAL>(a + offset[0], (uint32_t)count, 0, 0, 1);
			if (is_last)
				b[offset[1]] = (B)(ccv_nnc_sycl_compute_t<B>)Op::store(x, total_count);
			else
				partial[offset[1]] = x;
		});
		return;
	}
	const ccv_nnc_sycl_views_t<3> v = launch.views;
	const bool is_32_bit = v.count <= UINT32_MAX;
	const size_t row_count = CCV_NNC_SYCL_LOCAL_SIZE / CCV_NNC_REDUCE_SUB_GROUP_SIZE; // In a work-group.
	const size_t group_count = (v.count + row_count - 1) / row_count;
	queue.parallel_for(sycl::nd_range<1>(group_count * CCV_NNC_SYCL_LOCAL_SIZE, CCV_NNC_SYCL_LOCAL_SIZE), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(CCV_NNC_REDUCE_SUB_GROUP_SIZE)]] {
		const sycl::sub_group sub_group = item.get_sub_group();
		const size_t i = item.get_group(0) * row_count + sub_group.get_group_id()[0];
		if (i >= v.count)
			return;
		int64_t offset[3];
		ccv_nnc_sycl_unravel<3>(v.nd, v.dim, v.stride, i, is_32_bit, offset);
		const int64_t index = offset[2] * chunk;
		const uint32_t row_width = (uint32_t)sycl::min(chunk, count - index);
		const type y = ccv_nnc_reduce_row<Op, PARTIAL>(a + offset[0], row_width, (uint32_t)index, sub_group.get_local_id()[0], CCV_NNC_REDUCE_SUB_GROUP_SIZE);
		const type x = sycl::reduce_over_group(sub_group, y, typename Op::group());
		if (sub_group.get_local_id()[0] != 0)
			return;
		if (is_last)
			b[offset[1]] = (B)(ccv_nnc_sycl_compute_t<B>)Op::store(x, total_count);
		else
			partial[offset[1]] = x;
	});
}

template<typename Op, bool PARTIAL, typename A, typename B>
static void ccv_nnc_reduce_columns(sycl::queue& queue, const ccv_nnc_reduce_launch_t& launch, const float total_count, const A* const a, B* const b, typename Op::type* const partial)
{
	using type = typename Op::type;
	using vector_a = ccv_nnc_sycl_vector_t<A>;
	using vector_b = ccv_nnc_sycl_vector_t<B>;
	using vector_partial = ccv_nnc_sycl_vector_t<type>;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	const bool is_last = launch.is_last;
	const int64_t count = launch.count;
	const int64_t chunk = launch.chunk;
	const int64_t stride = launch.stride;
	ccv_nnc_sycl_views_t<3> vectors;
	if (vector_a::is_aligned(a) && (!is_last || vector_b::is_aligned(b)) && stride % V == 0 && ccv_nnc_sycl_views_vectorize(launch.views, &vectors) && vectors.stride[0][0] == 1 && vectors.stride[1][0] == 1)
	{
		const int64_t vector_stride = stride / V;
		ccv_nnc_sycl_for_each(queue, vectors, [=](const int64_t* const offset) {
			const int64_t begin = offset[2] * chunk;
			const int size = (int)sycl::min(chunk, count - begin);
			type x[V];
			for (int j = 0; j < V; j++)
				x[j] = Op::identity;
			for (int i = 0; i < size; i++)
			{
				const typename vector_a::type y = vector_a::load(a, offset[0] + i * vector_stride, false);
				for (int j = 0; j < V; j++)
					x[j] = Op::combine(x[j], ccv_nnc_reduce_load<Op, PARTIAL>(vector_a::get(y, j), (uint32_t)begin + i));
			}
			if (is_last)
			{
				typename vector_b::type y;
				for (int j = 0; j < V; j++)
					vector_b::set(y, j, Op::store(x[j], total_count));
				vector_b::store(b, offset[1], y);
			} else {
				typename vector_partial::type y;
				for (int j = 0; j < V; j++)
					vector_partial::set(y, j, x[j]);
				vector_partial::store(partial, offset[1], y);
			}
		});
		return;
	}
	ccv_nnc_sycl_for_each(queue, launch.views, [=](const int64_t* const offset) {
		const int64_t begin = offset[2] * chunk;
		const int size = (int)sycl::min(chunk, count - begin);
		type x = Op::identity;
		for (int i = 0; i < size; i++)
			x = Op::combine(x, ccv_nnc_reduce_load<Op, PARTIAL>((ccv_nnc_sycl_compute_t<A>)a[offset[0] + i * stride], (uint32_t)begin + i));
		if (is_last)
			b[offset[1]] = (B)(ccv_nnc_sycl_compute_t<B>)Op::store(x, total_count);
		else
			partial[offset[1]] = x;
	});
}

// b = reduce(a). views are over {a, b}, the dimensions that b repeats are the ones to reduce.
template<typename Op, typename A, typename B>
static void ccv_nnc_reduce(const ccv_nnc_sycl_views_t<2>& views, const A* const a, B* const b, ccv_nnc_stream_context_t* const stream_context)
{
	using type = typename Op::type;
	ccv_nnc_reduce_plan_t plan;
	ccv_nnc_reduce_plan(views, sizeof(type), &plan);
	plan.workspace.commit(stream_context);
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	if (!plan.launch_size)
	{
		ccv_nnc_sycl_unary(queue, views, a, b, [](const ccv_nnc_sycl_compute_t<A> x) { return Op::single(x); });
		return;
	}
	for (int i = 0; i < plan.launch_size; i++)
	{
		const ccv_nnc_reduce_launch_t& launch = plan.launches[i];
		type* const partial = plan.workspace.at<type>(launch.offset);
		if (i == 0)
		{
			if (launch.is_row)
				ccv_nnc_reduce_rows<Op, false>(queue, launch, plan.count, a, b, partial);
			else
				ccv_nnc_reduce_columns<Op, false>(queue, launch, plan.count, a, b, partial);
		} else {
			const type* const last = plan.workspace.at<type>(plan.launches[i - 1].offset);
			if (launch.is_row)
				ccv_nnc_reduce_rows<Op, true>(queue, launch, plan.count, last, b, partial);
			else
				ccv_nnc_reduce_columns<Op, true>(queue, launch, plan.count, last, b, partial);
		}
	}
}

// The commands with one floating-point input and one output. B is the type of the output, void if it is the same as the input. As
// for the other backends, the shape of the output decides what to reduce.
template<typename Op, typename B = void>
static int ccv_nnc_reduce_forw(const ccv_nnc_tensor_view_t* const a, ccv_nnc_tensor_view_t* const b, ccv_nnc_stream_context_t* const stream_context)
{
	if (a->info.dim[0] == 0 || b->info.dim[0] == 0)
		return CCV_NNC_EXEC_SUCCESS;
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views<2>({ a, b }, &views) || ccv_nnc_sycl_views_is_broadcast(views, 0))
		return CCV_NNC_EXEC_INVALID;
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto type) -> int {
		using A = typename decltype(type)::type;
		using output_t = std::conditional_t<std::is_void_v<B>, A, B>;
		if (b->info.datatype != ccv_nnc_sycl_traits_t<output_t>::datatype)
			return CCV_NNC_EXEC_INVALID;
		ccv_nnc_reduce<Op>(views, (const A*)a->data.u8, (output_t*)b->data.u8, stream_context);
		return CCV_NNC_EXEC_SUCCESS;
	});
}

// Integers in the same order as the floating points, such that comparing them propagates NaN: it is above everything here, use the
// negative (~) to put it below. 0 and -0 are the same.
static inline int32_t ccv_nnc_reduce_float_to_order(const float x)
{
	const int32_t bits = sycl::bit_cast<int32_t>(x);
	if ((bits & 0x7fffffff) > 0x7f800000)
		return INT32_MAX;
	return bits < 0 ? -(bits & 0x7fffffff) : bits;
}

static inline float ccv_nnc_reduce_order_to_float(const int32_t x)
{
	if (x == INT32_MAX)
		return sycl::bit_cast<float>(0x7fc00000);
	return sycl::bit_cast<float>(x < 0 ? (int32_t)(0x80000000u | (uint32_t)-x) : x);
}

static inline bool ccv_nnc_reduce_isnan(const float x)
{
	return (sycl::bit_cast<uint32_t>(x) & 0x7fffffff) > 0x7f800000;
}

// ARGMAX, and ARGMIN on the negated input. The accumulator has the value in the high 32 bits and the inverted index in the low 32
// bits, hence, the maximum is the first one of the largest values. As for the other backends, NaN is ignored unless it is the first
// element, that one wins.
struct ccv_nnc_reduce_arg_t {
	using type = int64_t;
	using group = sycl::maximum<int64_t>;
	static constexpr type identity = INT64_MIN;
	static type load(const float x, const uint32_t i)
	{
		int32_t order = ccv_nnc_reduce_float_to_order(x);
		if (order == INT32_MAX && i > 0)
			order = INT32_MIN;
		return (int64_t)(((uint64_t)(uint32_t)order << 32) | (uint32_t)~i);
	}
	static type combine(const type x, const type y) { return sycl::max(x, y); }
	static int32_t store(const type x, const float) { return (int32_t)~(uint32_t)x; }
	static int32_t single(const float) { return 0; }
};

template<typename Op>
static int ccv_nnc_reduce_arg_forw(const ccv_nnc_cmd_param_t& info, const ccv_nnc_tensor_view_t* const a, ccv_nnc_tensor_view_t* const b, ccv_nnc_stream_context_t* const stream_context)
{
	const int a_nd = ccv_nnc_tensor_nd(a->info.dim);
	const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
	const int axis = info.reduce.axis[0];
	if (a_nd == 0 || b_nd == 0)
		return CCV_NNC_EXEC_SUCCESS;
	if (info.reduce.count != 1 || axis < 0 || axis >= a_nd)
		return CCV_NNC_EXEC_INVALID;
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[2][CCV_NNC_MAX_DIM_ALLOC];
	int64_t b_stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride(a, stride[0]);
	ccv_nnc_sycl_tensor_get_stride(b, b_stride);
	int i;
	// The output has size 1 on the axis, its shape aligns at the last dimension. Otherwise it only has to have as many elements.
	bool is_same_shape = true;
	for (i = 0; i < ccv_max(a_nd, b_nd); i++)
	{
		const int a_dim = i < a_nd && a_nd - 1 - i != axis ? a->info.dim[a_nd - 1 - i] : 1;
		const int b_dim = i < b_nd ? b->info.dim[b_nd - 1 - i] : 1;
		is_same_shape = is_same_shape && a_dim == b_dim;
	}
	int64_t count = 1;
	for (i = a_nd - 1; i >= 0; i--)
	{
		dim[i] = a->info.dim[i];
		if (i == axis)
			stride[1][i] = 0;
		else {
			stride[1][i] = !is_same_shape ? count : (i + b_nd - a_nd >= 0 ? b_stride[i + b_nd - a_nd] : 0);
			count *= dim[i];
		}
	}
	if (!is_same_shape && (!CCV_IS_TENSOR_CONTIGUOUS(b) || count != (int64_t)ccv_nnc_tensor_count(b->info)))
		return CCV_NNC_EXEC_INVALID;
	ccv_nnc_sycl_views_t<2> views;
	if (!ccv_nnc_sycl_views_from_stride<2>(a_nd, dim, stride, &views))
		return CCV_NNC_EXEC_INVALID;
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto a_type) {
		using A = typename decltype(a_type)::type;
		return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES, int32_t>(b->info.datatype, [&](const auto b_type) {
			using B = typename decltype(b_type)::type;
			ccv_nnc_reduce<Op>(views, (const A*)a->data.u8, (B*)b->data.u8, stream_context);
		});
	});
}

#endif
