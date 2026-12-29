#include "_ccv_nnc_norm_sycl.h"

// Every normalization here is over some dimensions of a, the others are kept. An axis with groups is two dimensions: the groups
// are kept, and the channels of a group are reduced. What is left after dimensions merge is one of these:
//
// - Rows: what is reduced is consecutive in memory. LAYER_NORM and RMSNORM over the last axes, GROUP_NORM in NCHW.
// - Columns: the innermost dimension is consecutive, but the reduction steps over it. GROUP_NORM in NHWC, RMSNORM over axis 0.
// - Anything else (views with a margin inside, sizes that are not a multiple of 4), one element at a time.
//
// A row that a work-group can read twice, or a column that a work-item can walk twice, takes one kernel. Otherwise, it takes
// three: the statistics of each tile, merging these, and normalizing.
//
// The statistics are the mean and the sum of squared differences to that mean, never sum(x^2) - sum(x)^2 / n, which has no digit
// left if the mean is large compared to the deviation.

enum {
	NORM_A,
	NORM_B,
	NORM_SCALE,
	NORM_BIAS,
	NORM_SAVED_MEAN,
	NORM_SAVED_INV_STD,
	NORM_OPERAND_SIZE
};

enum {
	NORM_SUB_GROUP_SIZE = 32,
	NORM_VECTOR_SIZE = CCV_NNC_SYCL_VECTOR_SIZE,
	NORM_MESSAGE_COUNT = NORM_SUB_GROUP_SIZE * NORM_VECTOR_SIZE, // How many elements a sub-group moves at once.
	NORM_GROUP_SUB_GROUPS = CCV_NNC_SYCL_LOCAL_SIZE / NORM_SUB_GROUP_SIZE,
	NORM_ROW_TILE_COUNT = 1024, // The elements a sub-group takes from a long row.
	NORM_ROW_SUB_GROUPS = 1280, // How many sub-groups should have work before any takes more than one row, a B60 has as many threads.
	NORM_ROW_SMALL_COUNT = 16384, // The longest row one work-group normalizes on its own.
	NORM_COLUMN_MIN_TILE_COUNT = 8, // The steps a work-item takes in a long column.
	NORM_COLUMN_MAX_TILE_COUNT = 128,
	NORM_COLUMN_SUB_GROUPS = 640, // How many sub-groups a long column should have work for, if that is possible.
	NORM_COLUMN_SMALL_COUNT = 1024, // The longest column one work-item normalizes on its own.
};

using norm_views_t = ccv_nnc_sycl_views_t<NORM_OPERAND_SIZE>;
using norm_reduce_views_t = ccv_nnc_sycl_views_t<4>; // Without the saved ones, these don't have the reduced dimensions.

// What every kernel needs. The operands other than a and b have their own data type.
struct norm_context_t {
	int op;
	float epsilon;
	float limit; // Of inv_std.
	float output_scale;
	int datatype[NORM_OPERAND_SIZE];
	void* data[NORM_OPERAND_SIZE]; // 0 if it is not there.
};

// The mean and the sum of squared differences to it.
struct norm_partial_t {
	float mean;
	float m2;
};

// MARK - Kernel Helpers

template<typename T>
static inline void _ccv_nnc_norm_load_vector(const T* const data, float (&x)[NORM_VECTOR_SIZE])
{
	const typename ccv_nnc_sycl_vector_t<T>::type v = ccv_nnc_sycl_vector_t<T>::load(data, (size_t)0);
	for (int i = 0; i < NORM_VECTOR_SIZE; i++)
		x[i] = ccv_nnc_sycl_vector_t<T>::get(v, i);
}

template<typename T>
static inline void _ccv_nnc_norm_store_vector(T* const data, const float (&x)[NORM_VECTOR_SIZE])
{
	typename ccv_nnc_sycl_vector_t<T>::type v;
	for (int i = 0; i < NORM_VECTOR_SIZE; i++)
		ccv_nnc_sycl_vector_t<T>::set(v, i, x[i]);
	ccv_nnc_sycl_vector_t<T>::store(data, (size_t)0, v);
}

// An operand that either has one value for the whole vector or consecutive ones.
static inline void _ccv_nnc_norm_load_vector(const void* const data, const int datatype, const int64_t offset, const bool repeat, float (&x)[NORM_VECTOR_SIZE])
{
	if (repeat)
	{
		const float v = ccv_nnc_sycl_load(data, datatype, offset);
		for (int i = 0; i < NORM_VECTOR_SIZE; i++)
			x[i] = v;
		return;
	}
	switch (datatype)
	{
		case CCV_16F:
			_ccv_nnc_norm_load_vector((const sycl::half*)data + offset, x);
			return;
		case CCV_16BF:
			_ccv_nnc_norm_load_vector((const ccv_nnc_sycl_bfloat16*)data + offset, x);
			return;
	}
	_ccv_nnc_norm_load_vector((const float*)data + offset, x);
}

// From sum(x - shift) and sum((x - shift)^2). The shift is a mean of some of the x, thus, close enough to the mean. This keeps NaN,
// sycl::fmax(NaN, 0) is 0.
static inline norm_partial_t _ccv_nnc_norm_partial(const float shift, const float sum, const float sum2, const float count)
{
	const float mean = sum / count;
	const float m2 = sum2 - sum * mean;
	return { shift + mean, m2 < 0 ? 0 : m2 };
}

static inline float _ccv_nnc_norm_inv_std(const norm_context_t& context, const float variance)
{
	const float inv_std = 1.f / sycl::sqrt(variance + context.epsilon);
	return inv_std > context.limit ? context.limit : inv_std;
}

static inline float _ccv_nnc_norm_gate(const int op, const float z)
{
	const float ez = sycl::exp(-sycl::fabs(z));
	const float sigmoid = (z >= 0 ? 1.f : ez) / (1.f + ez);
	return op == CCV_NNC_SYCL_NORM_RMS_SIGMOID ? sigmoid : z * sigmoid;
}

static inline void _ccv_nnc_norm_save(const norm_context_t& context, const int64_t mean_offset, const int64_t inv_std_offset, const float mean, const float inv_std)
{
	if (context.data[NORM_SAVED_MEAN])
		ccv_nnc_sycl_store(context.data[NORM_SAVED_MEAN], context.datatype[NORM_SAVED_MEAN], mean_offset, mean);
	if (context.data[NORM_SAVED_INV_STD])
		ccv_nnc_sycl_store(context.data[NORM_SAVED_INV_STD], context.datatype[NORM_SAVED_INV_STD], inv_std_offset, inv_std);
}

// MARK - Rows

template<typename Chain>
using norm_chain_views_t = ccv_nnc_sycl_views_t<std::max(Chain::OPERAND_SIZE, 1)>;

struct norm_row_t {
	size_t count; // The elements in a row.
	// A row is made of blocks that share one scale and one bias, the strides are from block to block. If a block is one element,
	// the strides are 0 or 1.
	size_t block_count;
	int64_t scale_stride;
	int64_t bias_stride;
};

// sub_groups for each row, all of these are one work-group. If that is 1, every sub-group takes several rows, one after the other. The
// scale and the bias are either for each element, or for the row.
// AFFINE is for layer norm with a scale and a bias, or RMS norm with a scale, if these are for each element and have the data type of the tensors, as
// in all models: then the loads don't depend on any condition and are under way at the same time. Without it, both can be anything.
// A and B are the data types of a and b, T is the one of the command. If they are different, or there is a chain, this does the commands around it too.
template<typename T, bool VARIANCE, bool AFFINE, typename A = T, typename B = T, typename Chain = ccv_nnc_sycl_chain_kernel_t<>>
static void _ccv_nnc_norm_row(sycl::queue& queue, const norm_context_t& norm_context, const norm_views_t& keep_views, const norm_row_t& norm_row, const int sub_groups, const bool back, const Chain& norm_chain = Chain(), const norm_chain_views_t<Chain>& norm_chain_views = norm_chain_views_t<Chain>())
{
	constexpr int V = NORM_VECTOR_SIZE;
	const norm_context_t context = norm_context;
	const norm_views_t keep = keep_views;
	const bool is_32_bit = keep.count <= UINT32_MAX;
	const uint32_t count = (uint32_t)norm_row.count;
	const bool repeat_scale = norm_row.scale_stride == 0;
	const bool repeat_bias = norm_row.bias_stride == 0;
	const size_t local_size = sub_groups == 1 ? (size_t)CCV_NNC_SYCL_LOCAL_SIZE : (size_t)sub_groups * NORM_SUB_GROUP_SIZE;
	const size_t rows = sub_groups > 1 ? 1 : ccv_min(ccv_max(keep.count / NORM_ROW_SUB_GROUPS, (size_t)1), ccv_max((size_t)NORM_ROW_TILE_COUNT / norm_row.count, (size_t)1));
	const size_t group_rows = sub_groups > 1 ? 1 : rows * NORM_GROUP_SUB_GROUPS;
	const size_t groups = (keep.count + group_rows - 1) / group_rows;
	const uint32_t step = sub_groups * NORM_MESSAGE_COUNT; // From one message of this sub-group to the next.
	const uint32_t steps = (count + step - 1) / step;
	const A* const a = (const A*)context.data[NORM_A];
	B* const b = (B*)context.data[NORM_B];
	const Chain chain = norm_chain;
	const norm_chain_views_t<Chain> chain_views = norm_chain_views;
	queue.parallel_for(sycl::nd_range<1>(groups * local_size, local_size), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(NORM_SUB_GROUP_SIZE)]] {
		const sycl::sub_group sub_group = item.get_sub_group();
		const uint32_t sub_group_id = sub_group.get_group_linear_id();
		const uint32_t lane = sub_group.get_local_linear_id();
		const size_t row_begin = (back ? groups - 1 - item.get_group(0) : item.get_group(0)) * group_rows + (sub_groups > 1 ? 0 : sub_group_id * rows);
		const size_t row_end = sycl::min(row_begin + rows, keep.count);
		const uint32_t begin = sub_groups > 1 ? sub_group_id * NORM_MESSAGE_COUNT : 0;
		const uint32_t first = begin + lane * V;
		for (size_t row = row_begin; row < row_end; row++)
		{
			int64_t offset[NORM_OPERAND_SIZE];
			ccv_nnc_sycl_unravel<NORM_OPERAND_SIZE>(keep.nd, keep.dim, keep.stride, row, is_32_bit, offset);
			const A* const ap = a + offset[NORM_A];
			B* const bp = b + offset[NORM_B];
			int64_t chain_offset[std::max(Chain::OPERAND_SIZE, 1)];
			if constexpr (Chain::OPERAND_SIZE > 0)
				ccv_nnc_sycl_unravel<Chain::OPERAND_SIZE>(chain_views.nd, chain_views.dim, chain_views.stride, row, is_32_bit, chain_offset);
			// The first message stays in registers, most rows of attention heads are not longer than that.
			float x0[V] = {};
			if (first < count)
				_ccv_nnc_norm_load_vector(ap + first, x0);
			float mean = 0, variance;
			if constexpr (VARIANCE)
			{
				const uint32_t rest = count % step;
				const uint32_t sub_group_count = count / step * NORM_MESSAGE_COUNT + (rest > begin ? sycl::min(rest - begin, (uint32_t)NORM_MESSAGE_COUNT) : 0);
				const uint32_t first_count = count > begin ? sycl::min(count - begin, (uint32_t)NORM_MESSAGE_COUNT) : 1;
				float sum = 0, sum2 = 0;
				for (int i = 0; i < V; i++)
					sum += x0[i];
				const float shift = sycl::reduce_over_group(sub_group, sum, sycl::plus<float>()) / (float)first_count;
				sum = 0;
				if (first < count)
					for (int i = 0; i < V; i++)
					{
						const float d = x0[i] - shift;
						sum += d;
						sum2 += d * d;
					}
				for (uint32_t i = 1; i < steps; i++)
				{
					const uint32_t j = first + i * step;
					if (j >= count)
						continue;
					float x[V];
					_ccv_nnc_norm_load_vector(ap + j, x);
					for (int k = 0; k < V; k++)
					{
						const float d = x[k] - shift;
						sum += d;
						sum2 += d * d;
					}
				}
				sum = sycl::reduce_over_group(sub_group, sum, sycl::plus<float>());
				sum2 = sycl::reduce_over_group(sub_group, sum2, sycl::plus<float>());
				norm_partial_t partial = {};
				if (sub_group_count > 0)
					partial = _ccv_nnc_norm_partial(shift, sum, sum2, (float)sub_group_count);
				if (sub_groups > 1)
				{
					const float weight = lane == 0 ? (float)sub_group_count : 0.f;
					const float group_shift = sycl::group_broadcast(item.get_group(), shift);
					mean = group_shift + sycl::reduce_over_group(item.get_group(), lane == 0 ? weight * (partial.mean - group_shift) : 0.f, sycl::plus<float>()) / (float)count;
					const float d = partial.mean - mean;
					variance = sycl::reduce_over_group(item.get_group(), lane == 0 ? partial.m2 + weight * d * d : 0.f, sycl::plus<float>()) / (float)count;
				} else {
					mean = partial.mean;
					variance = partial.m2 / (float)count;
				}
			} else {
				float sum2 = 0;
				for (int i = 0; i < V; i++)
					sum2 += x0[i] * x0[i];
				for (uint32_t i = 1; i < steps; i++)
				{
					const uint32_t j = first + i * step;
					if (j >= count)
						continue;
					float x[V];
					_ccv_nnc_norm_load_vector(ap + j, x);
					for (int k = 0; k < V; k++)
						sum2 += x[k] * x[k];
				}
				if (sub_groups > 1)
					sum2 = sycl::reduce_over_group(item.get_group(), sum2, sycl::plus<float>());
				else
					sum2 = sycl::reduce_over_group(sub_group, sum2, sycl::plus<float>());
				variance = sum2 / (float)count;
			}
			const float inv_std = _ccv_nnc_norm_inv_std(context, variance);
			if (lane == 0 && begin == 0)
				_ccv_nnc_norm_save(context, offset[NORM_SAVED_MEAN], offset[NORM_SAVED_INV_STD], mean, inv_std);
			const float multiplier = inv_std * context.output_scale;
			for (uint32_t i = 0; i < steps; i++)
			{
				const uint32_t j = first + i * step;
				if (j >= count)
					continue;
				typename ccv_nnc_sycl_vector_t<T>::type scales, biases;
				typename Chain::values_t values;
				if constexpr (AFFINE)
				{
					scales = ccv_nnc_sycl_vector_t<T>::load((const T*)context.data[NORM_SCALE] + offset[NORM_SCALE] + j, (size_t)0);
					if constexpr (VARIANCE)
						biases = ccv_nnc_sycl_vector_t<T>::load((const T*)context.data[NORM_BIAS] + offset[NORM_BIAS] + j, (size_t)0);
				}
				chain.load(chain_offset, j, values);
				const auto store = [&](float (&x)[V]) {
					if constexpr (Chain::SIZE > 0)
					{
						for (int k = 0; k < V; k++)
							x[k] = ccv_nnc_sycl_chain_round<T>(x[k], chain.op.zero);
						chain.apply(values, x);
					}
					_ccv_nnc_norm_store_vector(bp + j, x);
				};
				float x[V];
				if (i == 0)
					for (int k = 0; k < V; k++)
						x[k] = x0[k];
				else
					_ccv_nnc_norm_load_vector(ap + j, x);
				for (int k = 0; k < V; k++)
					x[k] = (x[k] - mean) * multiplier;
				if constexpr (AFFINE)
				{
					for (int k = 0; k < V; k++)
						x[k] *= ccv_nnc_sycl_vector_t<T>::get(scales, k);
					if constexpr (VARIANCE)
						for (int k = 0; k < V; k++)
							x[k] += ccv_nnc_sycl_vector_t<T>::get(biases, k) * context.output_scale;
					store(x);
					continue;
				}
				if (context.data[NORM_SCALE])
				{
					float scale[V];
					_ccv_nnc_norm_load_vector(context.data[NORM_SCALE], context.datatype[NORM_SCALE], offset[NORM_SCALE] + (repeat_scale ? 0 : j), repeat_scale, scale);
					for (int k = 0; k < V; k++)
						x[k] *= scale[k];
				}
				if (context.data[NORM_BIAS])
				{
					float bias[V];
					_ccv_nnc_norm_load_vector(context.data[NORM_BIAS], context.datatype[NORM_BIAS], offset[NORM_BIAS] + (repeat_bias ? 0 : j), repeat_bias, bias);
					if constexpr (VARIANCE)
						for (int k = 0; k < V; k++)
							x[k] += bias[k] * context.output_scale;
					else
						for (int k = 0; k < V; k++)
							x[k] *= _ccv_nnc_norm_gate(context.op, bias[k]);
				}
				store(x);
			}
		}
	});
}

// Several rows for each sub-group, the lanes of a row have consecutive elements. The number of lanes has to be a power of 2.
template<typename T, bool VARIANCE>
static void _ccv_nnc_norm_short_row(sycl::queue& queue, const norm_context_t& norm_context, const norm_views_t& keep_views, const norm_row_t& norm_row)
{
	constexpr int V = NORM_VECTOR_SIZE;
	const norm_context_t context = norm_context;
	const norm_views_t keep = keep_views;
	const bool is_32_bit = keep.count <= UINT32_MAX;
	const float count = (float)norm_row.count;
	const uint32_t lanes = (uint32_t)norm_row.count / V;
	const uint32_t rows = NORM_SUB_GROUP_SIZE / lanes;
	const size_t total = keep.count * lanes;
	const bool repeat_scale = norm_row.scale_stride == 0;
	const bool repeat_bias = norm_row.bias_stride == 0;
	const T* const a = (const T*)context.data[NORM_A];
	T* const b = (T*)context.data[NORM_B];
	queue.parallel_for(ccv_nnc_sycl_nd_range(total), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(NORM_SUB_GROUP_SIZE)]] {
		const sycl::sub_group sub_group = item.get_sub_group();
		const uint32_t lane = sub_group.get_local_linear_id();
		const uint32_t row_id = lane / lanes; // In this sub-group.
		const size_t row = (item.get_group(0) * NORM_GROUP_SUB_GROUPS + sub_group.get_group_linear_id()) * rows + row_id;
		const bool is_valid = row < keep.count;
		int64_t offset[NORM_OPERAND_SIZE] = {};
		if (is_valid)
			ccv_nnc_sycl_unravel<NORM_OPERAND_SIZE>(keep.nd, keep.dim, keep.stride, row, is_32_bit, offset);
		const uint32_t j = (lane - row_id * lanes) * V;
		// Every lane of the sub-group takes part in the reductions.
		const auto reduce = [&](const float x) {
			float y = 0;
			for (uint32_t i = 0; i < rows; i++)
			{
				const float sum = sycl::reduce_over_group(sub_group, i == row_id ? x : 0.f, sycl::plus<float>());
				if (i == row_id)
					y = sum;
			}
			return y;
		};
		float x[V] = {};
		if (is_valid)
			_ccv_nnc_norm_load_vector(a + offset[NORM_A] + j, x);
		float mean = 0, sum2 = 0;
		if constexpr (VARIANCE)
		{
			float sum = 0;
			for (int i = 0; i < V; i++)
				sum += x[i];
			mean = reduce(sum) / count;
		}
		for (int i = 0; i < V; i++)
			sum2 += (x[i] - mean) * (x[i] - mean);
		const float inv_std = _ccv_nnc_norm_inv_std(context, reduce(sum2) / count);
		if (!is_valid)
			return;
		if (j == 0)
			_ccv_nnc_norm_save(context, offset[NORM_SAVED_MEAN], offset[NORM_SAVED_INV_STD], mean, inv_std);
		const float multiplier = inv_std * context.output_scale;
		for (int i = 0; i < V; i++)
			x[i] = (x[i] - mean) * multiplier;
		if (context.data[NORM_SCALE])
		{
			float scale[V];
			_ccv_nnc_norm_load_vector(context.data[NORM_SCALE], context.datatype[NORM_SCALE], offset[NORM_SCALE] + (repeat_scale ? 0 : j), repeat_scale, scale);
			for (int i = 0; i < V; i++)
				x[i] *= scale[i];
		}
		if (context.data[NORM_BIAS])
		{
			float bias[V];
			_ccv_nnc_norm_load_vector(context.data[NORM_BIAS], context.datatype[NORM_BIAS], offset[NORM_BIAS] + (repeat_bias ? 0 : j), repeat_bias, bias);
			if constexpr (VARIANCE)
				for (int i = 0; i < V; i++)
					x[i] += bias[i] * context.output_scale;
			else
				for (int i = 0; i < V; i++)
					x[i] *= _ccv_nnc_norm_gate(context.op, bias[i]);
		}
		_ccv_nnc_norm_store_vector(b + offset[NORM_B] + j, x);
	});
}

// partial is [keep.count][tiles].
template<typename T, bool VARIANCE>
static void _ccv_nnc_norm_row_partial(sycl::queue& queue, const norm_context_t& context, const norm_views_t& keep_views, const size_t count, const size_t tile_count, norm_partial_t* const partial)
{
	constexpr int V = NORM_VECTOR_SIZE;
	const norm_views_t keep = keep_views;
	const size_t tiles = (count + tile_count - 1) / tile_count;
	const size_t total = keep.count * tiles;
	const bool is_32_bit = total <= UINT32_MAX;
	const T* const a = (const T*)context.data[NORM_A];
	queue.parallel_for(ccv_nnc_sycl_nd_range(total * NORM_SUB_GROUP_SIZE), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(NORM_SUB_GROUP_SIZE)]] {
		const sycl::sub_group sub_group = item.get_sub_group();
		const uint32_t lane = sub_group.get_local_linear_id();
		const size_t i = item.get_group(0) * NORM_GROUP_SUB_GROUPS + sub_group.get_group_linear_id();
		if (i >= total)
			return;
		const size_t row = is_32_bit ? (uint32_t)i / (uint32_t)tiles : i / tiles;
		const size_t begin = (i - row * tiles) * tile_count;
		const uint32_t this_count = (uint32_t)sycl::min(tile_count, count - begin);
		int64_t offset[NORM_OPERAND_SIZE];
		ccv_nnc_sycl_unravel<NORM_OPERAND_SIZE>(keep.nd, keep.dim, keep.stride, row, is_32_bit, offset);
		const T* const ap = a + offset[NORM_A] + begin;
		const uint32_t first = lane * V;
		float shift = 0, sum = 0, sum2 = 0;
		if constexpr (VARIANCE)
		{
			if (first < this_count)
			{
				float x[V];
				_ccv_nnc_norm_load_vector(ap + first, x);
				for (int k = 0; k < V; k++)
					sum += x[k];
			}
			shift = sycl::reduce_over_group(sub_group, sum, sycl::plus<float>()) / (float)sycl::min(this_count, (uint32_t)NORM_MESSAGE_COUNT);
			sum = 0;
		}
		const uint32_t steps = (this_count + NORM_MESSAGE_COUNT - 1) / NORM_MESSAGE_COUNT;
		for (uint32_t s = 0; s < steps; s++)
		{
			const uint32_t j = first + s * NORM_MESSAGE_COUNT;
			if (j >= this_count)
				continue;
			float x[V];
			_ccv_nnc_norm_load_vector(ap + j, x);
			for (int k = 0; k < V; k++)
				if constexpr (VARIANCE)
				{
					const float d = x[k] - shift;
					sum += d;
					sum2 += d * d;
				} else
					sum2 += x[k] * x[k];
		}
		sum2 = sycl::reduce_over_group(sub_group, sum2, sycl::plus<float>());
		norm_partial_t x = { 0, sum2 };
		if constexpr (VARIANCE)
			x = _ccv_nnc_norm_partial(shift, sycl::reduce_over_group(sub_group, sum, sycl::plus<float>()), sum2, (float)this_count);
		if (lane == 0)
			partial[i] = x;
	});
}

// mean and inv_std have one value for each row.
template<typename T>
static void _ccv_nnc_norm_row_apply(sycl::queue& queue, const norm_context_t& norm_context, const norm_views_t& keep_views, const norm_row_t& norm_row, const size_t tile_count, const float* const mean, const float* const inv_std)
{
	constexpr int V = NORM_VECTOR_SIZE;
	const norm_context_t context = norm_context;
	const norm_views_t keep = keep_views;
	const norm_row_t row = norm_row;
	const bool elementwise = row.block_count == 1;
	const size_t block_count = elementwise ? row.count : row.block_count;
	const size_t blocks = row.count / block_count;
	const size_t tiles = (block_count + tile_count - 1) / tile_count;
	const size_t total = keep.count * blocks * tiles;
	const bool is_32_bit = total <= UINT32_MAX;
	const T* const a = (const T*)context.data[NORM_A];
	T* const b = (T*)context.data[NORM_B];
	queue.parallel_for(ccv_nnc_sycl_nd_range(total * NORM_SUB_GROUP_SIZE), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(NORM_SUB_GROUP_SIZE)]] {
		const sycl::sub_group sub_group = item.get_sub_group();
		const uint32_t lane = sub_group.get_local_linear_id();
		const size_t i = item.get_group(0) * NORM_GROUP_SUB_GROUPS + sub_group.get_group_linear_id();
		if (i >= total)
			return;
		const size_t block_id = is_32_bit ? (uint32_t)i / (uint32_t)tiles : i / tiles;
		const size_t row_id = is_32_bit ? (uint32_t)block_id / (uint32_t)blocks : block_id / blocks;
		const size_t block = block_id - row_id * blocks;
		const size_t block_begin = (i - block_id * tiles) * tile_count;
		const uint32_t this_count = (uint32_t)sycl::min(tile_count, block_count - block_begin);
		const size_t begin = block * block_count + block_begin;
		int64_t offset[NORM_OPERAND_SIZE];
		ccv_nnc_sycl_unravel<NORM_OPERAND_SIZE>(keep.nd, keep.dim, keep.stride, row_id, is_32_bit, offset);
		const T* const ap = a + offset[NORM_A] + begin;
		T* const bp = b + offset[NORM_B] + begin;
		const float row_mean = mean[row_id];
		float multiplier = inv_std[row_id] * context.output_scale;
		float row_bias = 0;
		if (!elementwise && context.data[NORM_SCALE])
			multiplier *= ccv_nnc_sycl_load(context.data[NORM_SCALE], context.datatype[NORM_SCALE], offset[NORM_SCALE] + (int64_t)block * row.scale_stride);
		if (!elementwise && context.data[NORM_BIAS])
			row_bias = ccv_nnc_sycl_load(context.data[NORM_BIAS], context.datatype[NORM_BIAS], offset[NORM_BIAS] + (int64_t)block * row.bias_stride) * context.output_scale;
		const uint32_t steps = (this_count + NORM_MESSAGE_COUNT - 1) / NORM_MESSAGE_COUNT;
		for (uint32_t s = 0; s < steps; s++)
		{
			const uint32_t j = lane * V + s * NORM_MESSAGE_COUNT;
			if (j >= this_count)
				continue;
			float x[V];
			_ccv_nnc_norm_load_vector(ap + j, x);
			for (int k = 0; k < V; k++)
				x[k] = (x[k] - row_mean) * multiplier + row_bias;
			if (elementwise && context.data[NORM_SCALE])
			{
				float scale[V];
				_ccv_nnc_norm_load_vector(context.data[NORM_SCALE], context.datatype[NORM_SCALE], offset[NORM_SCALE] + (int64_t)(begin + j) * row.scale_stride, row.scale_stride == 0, scale);
				for (int k = 0; k < V; k++)
					x[k] *= scale[k];
			}
			if (elementwise && context.data[NORM_BIAS])
			{
				float bias[V];
				_ccv_nnc_norm_load_vector(context.data[NORM_BIAS], context.datatype[NORM_BIAS], offset[NORM_BIAS] + (int64_t)(begin + j) * row.bias_stride, row.bias_stride == 0, bias);
				for (int k = 0; k < V; k++)
					x[k] += bias[k] * context.output_scale;
			}
			_ccv_nnc_norm_store_vector(bp + j, x);
		}
	});
}

// MARK - Columns

struct norm_column_t {
	size_t count; // The steps in a column.
	int64_t stride[4]; // From step to step.
	size_t groups; // How many statistics there are in the innermost dimension.
	size_t channels; // How many consecutive columns share each.
	int64_t inner_stride[4]; // From column to column. 1 for a and b, 0 or 1 for the scale and the bias.
};

// Each work-item takes NORM_VECTOR_SIZE columns, there has to be one channel in each group.
template<typename T, bool VARIANCE>
static void _ccv_nnc_norm_column(sycl::queue& queue, const norm_context_t& norm_context, const norm_views_t& keep_views, const norm_column_t& norm_column, const int64_t saved_mean_stride, const int64_t saved_inv_std_stride)
{
	constexpr int V = NORM_VECTOR_SIZE;
	const norm_context_t context = norm_context;
	const norm_views_t keep = keep_views;
	const norm_column_t column = norm_column;
	const size_t vectors = column.groups / V;
	const size_t total = keep.count * vectors;
	const bool is_32_bit = total <= UINT32_MAX;
	const uint32_t count = (uint32_t)column.count;
	const T* const a = (const T*)context.data[NORM_A];
	T* const b = (T*)context.data[NORM_B];
	queue.parallel_for(ccv_nnc_sycl_nd_range(total), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(NORM_SUB_GROUP_SIZE)]] {
		const size_t i = item.get_global_id(0);
		if (i >= total)
			return;
		const size_t row = is_32_bit ? (uint32_t)i / (uint32_t)vectors : i / vectors;
		const int64_t inner = (int64_t)(i - row * vectors) * V;
		int64_t offset[NORM_OPERAND_SIZE];
		ccv_nnc_sycl_unravel<NORM_OPERAND_SIZE>(keep.nd, keep.dim, keep.stride, row, is_32_bit, offset);
		for (int j = 0; j < 4; j++)
			offset[j] += inner * column.inner_stride[j];
		const T* const ap = a + offset[NORM_A];
		T* const bp = b + offset[NORM_B];
		float mean[V] = {}, multiplier[V] = {};
		for (uint32_t j = 0; j < count; j++)
		{
			float x[V];
			_ccv_nnc_norm_load_vector(ap + (int64_t)j * column.stride[NORM_A], x);
			if constexpr (VARIANCE)
			{
				const float inv_n = 1.f / (float)(j + 1);
				for (int k = 0; k < V; k++)
				{
					const float d = x[k] - mean[k];
					mean[k] += d * inv_n;
					multiplier[k] += d * (x[k] - mean[k]);
				}
			} else
				for (int k = 0; k < V; k++)
					multiplier[k] += x[k] * x[k];
		}
		for (int k = 0; k < V; k++)
		{
			const float inv_std = _ccv_nnc_norm_inv_std(context, multiplier[k] / (float)count);
			_ccv_nnc_norm_save(context, offset[NORM_SAVED_MEAN] + (inner + k) * saved_mean_stride, offset[NORM_SAVED_INV_STD] + (inner + k) * saved_inv_std_stride, mean[k], inv_std);
			multiplier[k] = inv_std * context.output_scale;
		}
		const bool has_scale = context.data[NORM_SCALE] != 0;
		const bool has_bias = context.data[NORM_BIAS] != 0;
		// These are the same in every step for some, and change with every step for others.
		const bool scale_is_fixed = column.stride[NORM_SCALE] == 0;
		const bool bias_is_fixed = column.stride[NORM_BIAS] == 0;
		float scale[V], bias[V] = {};
		if (has_scale && scale_is_fixed)
		{
			_ccv_nnc_norm_load_vector(context.data[NORM_SCALE], context.datatype[NORM_SCALE], offset[NORM_SCALE], column.inner_stride[NORM_SCALE] == 0, scale);
			for (int k = 0; k < V; k++)
				multiplier[k] *= scale[k];
		}
		if (has_bias && bias_is_fixed)
			_ccv_nnc_norm_load_vector(context.data[NORM_BIAS], context.datatype[NORM_BIAS], offset[NORM_BIAS], column.inner_stride[NORM_BIAS] == 0, bias);
		for (uint32_t j = 0; j < count; j++)
		{
			float x[V];
			_ccv_nnc_norm_load_vector(ap + (int64_t)j * column.stride[NORM_A], x);
			for (int k = 0; k < V; k++)
				x[k] = (x[k] - mean[k]) * multiplier[k];
			if (has_scale && !scale_is_fixed)
			{
				_ccv_nnc_norm_load_vector(context.data[NORM_SCALE], context.datatype[NORM_SCALE], offset[NORM_SCALE] + (int64_t)j * column.stride[NORM_SCALE], column.inner_stride[NORM_SCALE] == 0, scale);
				for (int k = 0; k < V; k++)
					x[k] *= scale[k];
			}
			if (has_bias)
			{
				if (!bias_is_fixed)
					_ccv_nnc_norm_load_vector(context.data[NORM_BIAS], context.datatype[NORM_BIAS], offset[NORM_BIAS] + (int64_t)j * column.stride[NORM_BIAS], column.inner_stride[NORM_BIAS] == 0, bias);
				for (int k = 0; k < V; k++)
					x[k] += bias[k] * context.output_scale;
			}
			_ccv_nnc_norm_store_vector(bp + (int64_t)j * column.stride[NORM_B], x);
		}
	});
}

// partial is [keep.count][groups][channels][tiles].
template<typename T, bool VARIANCE>
static void _ccv_nnc_norm_column_partial(sycl::queue& queue, const norm_context_t& context, const norm_views_t& keep_views, const norm_column_t& norm_column, const size_t tile_count, norm_partial_t* const partial)
{
	constexpr int V = NORM_VECTOR_SIZE;
	const norm_views_t keep = keep_views;
	const norm_column_t column = norm_column;
	const size_t columns = column.groups * column.channels;
	const size_t vectors = columns / V;
	const size_t tiles = (column.count + tile_count - 1) / tile_count;
	const size_t total = keep.count * tiles * vectors;
	const bool is_32_bit = total <= UINT32_MAX;
	const T* const a = (const T*)context.data[NORM_A];
	queue.parallel_for(ccv_nnc_sycl_nd_range(total), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(NORM_SUB_GROUP_SIZE)]] {
		const size_t i = item.get_global_id(0);
		if (i >= total)
			return;
		const size_t tile_id = is_32_bit ? (uint32_t)i / (uint32_t)vectors : i / vectors;
		const size_t row = is_32_bit ? (uint32_t)tile_id / (uint32_t)tiles : tile_id / tiles;
		const size_t tile = tile_id - row * tiles;
		const size_t inner = (i - tile_id * vectors) * V;
		const size_t begin = tile * tile_count;
		const uint32_t this_count = (uint32_t)sycl::min(tile_count, column.count - begin);
		int64_t offset[NORM_OPERAND_SIZE];
		ccv_nnc_sycl_unravel<NORM_OPERAND_SIZE>(keep.nd, keep.dim, keep.stride, row, is_32_bit, offset);
		const T* const ap = a + offset[NORM_A] + (int64_t)inner + (int64_t)begin * column.stride[NORM_A];
		float mean[V] = {}, m2[V] = {};
		for (uint32_t j = 0; j < this_count; j++)
		{
			float x[V];
			_ccv_nnc_norm_load_vector(ap + (int64_t)j * column.stride[NORM_A], x);
			if constexpr (VARIANCE)
			{
				const float inv_n = 1.f / (float)(j + 1);
				for (int k = 0; k < V; k++)
				{
					const float d = x[k] - mean[k];
					mean[k] += d * inv_n;
					m2[k] += d * (x[k] - mean[k]);
				}
			} else
				for (int k = 0; k < V; k++)
					m2[k] += x[k] * x[k];
		}
		norm_partial_t* const partialp = partial + (row * columns + inner) * tiles + tile;
		for (int k = 0; k < V; k++)
			partialp[k * tiles] = { mean[k], m2[k] };
	});
}

// mean and inv_std are [keep.count][groups].
template<typename T>
static void _ccv_nnc_norm_column_apply(sycl::queue& queue, const norm_context_t& norm_context, const norm_views_t& keep_views, const norm_column_t& norm_column, const size_t tile_count, const float* const mean, const float* const inv_std)
{
	constexpr int V = NORM_VECTOR_SIZE;
	const norm_context_t context = norm_context;
	const norm_views_t keep = keep_views;
	const norm_column_t column = norm_column;
	const size_t vectors = column.groups * column.channels / V;
	const size_t tiles = (column.count + tile_count - 1) / tile_count;
	const size_t total = keep.count * tiles * vectors;
	const bool is_32_bit = total <= UINT32_MAX;
	const T* const a = (const T*)context.data[NORM_A];
	T* const b = (T*)context.data[NORM_B];
	queue.parallel_for(ccv_nnc_sycl_nd_range(total), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(NORM_SUB_GROUP_SIZE)]] {
		const size_t i = item.get_global_id(0);
		if (i >= total)
			return;
		const size_t tile_id = is_32_bit ? (uint32_t)i / (uint32_t)vectors : i / vectors;
		const size_t row = is_32_bit ? (uint32_t)tile_id / (uint32_t)tiles : tile_id / tiles;
		const size_t inner = (i - tile_id * vectors) * V;
		const size_t begin = (tile_id - row * tiles) * tile_count;
		const uint32_t this_count = (uint32_t)sycl::min(tile_count, column.count - begin);
		int64_t offset[NORM_OPERAND_SIZE];
		ccv_nnc_sycl_unravel<NORM_OPERAND_SIZE>(keep.nd, keep.dim, keep.stride, row, is_32_bit, offset);
		float means[V], multiplier[V], bias[V] = {};
		for (int k = 0; k < V; k++)
		{
			const size_t group = row * column.groups + (uint32_t)(inner + k) / (uint32_t)column.channels;
			means[k] = mean[group];
			multiplier[k] = inv_std[group] * context.output_scale;
		}
		if (context.data[NORM_SCALE])
		{
			float scale[V];
			_ccv_nnc_norm_load_vector(context.data[NORM_SCALE], context.datatype[NORM_SCALE], offset[NORM_SCALE] + (int64_t)inner * column.inner_stride[NORM_SCALE], column.inner_stride[NORM_SCALE] == 0, scale);
			for (int k = 0; k < V; k++)
				multiplier[k] *= scale[k];
		}
		if (context.data[NORM_BIAS])
		{
			_ccv_nnc_norm_load_vector(context.data[NORM_BIAS], context.datatype[NORM_BIAS], offset[NORM_BIAS] + (int64_t)inner * column.inner_stride[NORM_BIAS], column.inner_stride[NORM_BIAS] == 0, bias);
			for (int k = 0; k < V; k++)
				bias[k] *= context.output_scale;
		}
		const T* const ap = a + offset[NORM_A] + (int64_t)inner + (int64_t)begin * column.stride[NORM_A];
		T* const bp = b + offset[NORM_B] + (int64_t)inner + (int64_t)begin * column.stride[NORM_B];
		for (uint32_t j = 0; j < this_count; j++)
		{
			float x[V];
			_ccv_nnc_norm_load_vector(ap + (int64_t)j * column.stride[NORM_A], x);
			for (int k = 0; k < V; k++)
				x[k] = (x[k] - means[k]) * multiplier[k] + bias[k];
			_ccv_nnc_norm_store_vector(bp + (int64_t)j * column.stride[NORM_B], x);
		}
	});
}

// MARK - Anything Else

// partial is [keep.count][tiles].
template<typename T>
static void _ccv_nnc_norm_any_partial(sycl::queue& queue, const norm_context_t& context, const norm_views_t& keep_views, const norm_reduce_views_t& reduce_views, const size_t tile_count, norm_partial_t* const partial)
{
	const norm_views_t keep = keep_views;
	const norm_reduce_views_t reduce = reduce_views;
	const size_t tiles = (reduce.count + tile_count - 1) / tile_count;
	const size_t total = keep.count * tiles;
	const bool is_32_bit = total <= UINT32_MAX && reduce.count <= UINT32_MAX;
	const bool is_variance = context.op == CCV_NNC_SYCL_NORM_VARIANCE;
	const T* const a = (const T*)context.data[NORM_A];
	queue.parallel_for(ccv_nnc_sycl_nd_range(total * NORM_SUB_GROUP_SIZE), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(NORM_SUB_GROUP_SIZE)]] {
		const sycl::sub_group sub_group = item.get_sub_group();
		const uint32_t lane = sub_group.get_local_linear_id();
		const size_t i = item.get_group(0) * NORM_GROUP_SUB_GROUPS + sub_group.get_group_linear_id();
		if (i >= total)
			return;
		const size_t row = is_32_bit ? (uint32_t)i / (uint32_t)tiles : i / tiles;
		const size_t begin = (i - row * tiles) * tile_count;
		const uint32_t this_count = (uint32_t)sycl::min(tile_count, reduce.count - begin);
		int64_t offset[NORM_OPERAND_SIZE];
		ccv_nnc_sycl_unravel<NORM_OPERAND_SIZE>(keep.nd, keep.dim, keep.stride, row, is_32_bit, offset);
		const T* const ap = a + offset[NORM_A];
		const auto load = [&](const uint32_t j) {
			int64_t reduce_offset;
			ccv_nnc_sycl_unravel<1>(reduce.nd, reduce.dim, reduce.stride, begin + j, is_32_bit, &reduce_offset);
			return (float)ap[reduce_offset];
		};
		const float first = lane < this_count ? load(lane) : 0.f;
		const float shift = is_variance ? sycl::reduce_over_group(sub_group, first, sycl::plus<float>()) / (float)sycl::min(this_count, (uint32_t)NORM_SUB_GROUP_SIZE) : 0.f;
		float sum = 0, sum2 = 0;
		for (uint32_t j = lane; j < this_count; j += NORM_SUB_GROUP_SIZE)
		{
			const float d = (j == lane ? first : load(j)) - shift;
			sum += d;
			sum2 += d * d;
		}
		sum = sycl::reduce_over_group(sub_group, sum, sycl::plus<float>());
		sum2 = sycl::reduce_over_group(sub_group, sum2, sycl::plus<float>());
		if (lane != 0)
			return;
		if (is_variance)
			partial[i] = _ccv_nnc_norm_partial(shift, sum, sum2, (float)this_count);
		else
			partial[i] = { 0, sum2 };
	});
}

// views are over a, b, scale, bias (or gate), and mean / inv_std.
template<typename T>
static void _ccv_nnc_norm_any_apply(sycl::queue& queue, const norm_context_t& norm_context, const ccv_nnc_sycl_views_t<5>& views, const float* const mean, const float* const inv_std)
{
	const norm_context_t context = norm_context;
	const T* const a = (const T*)context.data[NORM_A];
	T* const b = (T*)context.data[NORM_B];
	ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
		float x = ((float)a[offset[NORM_A]] - mean[offset[4]]) * (inv_std[offset[4]] * context.output_scale);
		if (context.data[NORM_SCALE])
			x *= ccv_nnc_sycl_load(context.data[NORM_SCALE], context.datatype[NORM_SCALE], offset[NORM_SCALE]);
		if (context.data[NORM_BIAS])
		{
			const float bias = ccv_nnc_sycl_load(context.data[NORM_BIAS], context.datatype[NORM_BIAS], offset[NORM_BIAS]);
			if (context.op == CCV_NNC_SYCL_NORM_VARIANCE)
				x += bias * context.output_scale;
			else
				x *= _ccv_nnc_norm_gate(context.op, bias);
		}
		b[offset[NORM_B]] = (T)x;
	});
}

// MARK - Merge

// partial is [keep.count][count / tile_count], where count is made of tiles of tile_count elements, except for every tiles-th one,
// which has the rest of column_count. mean and inv_std get one value for each keep.count.
static void _ccv_nnc_norm_merge(sycl::queue& queue, const norm_context_t& norm_context, const norm_views_t& keep_views, const size_t count, const size_t column_count, const size_t tile_count, const norm_partial_t* const partial, float* const mean, float* const inv_std)
{
	const norm_context_t context = norm_context;
	const norm_views_t keep = keep_views;
	const uint32_t tiles = (uint32_t)((column_count + tile_count - 1) / tile_count);
	const size_t partial_count = count / column_count * tiles;
	const float full = (float)tile_count;
	const float last = (float)(column_count - (tiles - 1) * tile_count);
	const bool is_32_bit = keep.count <= UINT32_MAX;
	const bool is_variance = context.op == CCV_NNC_SYCL_NORM_VARIANCE;
	const size_t local_size = ccv_min((size_t)CCV_NNC_SYCL_LOCAL_SIZE, (partial_count + NORM_SUB_GROUP_SIZE - 1) / NORM_SUB_GROUP_SIZE * NORM_SUB_GROUP_SIZE);
	queue.parallel_for(sycl::nd_range<1>(keep.count * local_size, local_size), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(NORM_SUB_GROUP_SIZE)]] {
		const size_t row = item.get_group(0);
		const norm_partial_t* const partialp = partial + row * partial_count;
		float row_mean = 0;
		if (is_variance)
		{
			// Relative to one of them, thus, there is no rounding error if they are all the same.
			const float shift = partialp[0].mean;
			float sum = 0;
			for (size_t i = item.get_local_id(0); i < partial_count; i += local_size)
				sum += (partialp[i].mean - shift) * ((uint32_t)i % tiles == tiles - 1 ? last : full);
			row_mean = shift + sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>()) / (float)count;
		}
		float sum2 = 0;
		for (size_t i = item.get_local_id(0); i < partial_count; i += local_size)
		{
			const norm_partial_t x = partialp[i];
			const float d = x.mean - row_mean; // Both are 0 if there is no mean.
			sum2 += x.m2 + d * d * ((uint32_t)i % tiles == tiles - 1 ? last : full);
		}
		sum2 = sycl::reduce_over_group(item.get_group(), sum2, sycl::plus<float>());
		if (item.get_local_id(0) != 0)
			return;
		const float row_inv_std = _ccv_nnc_norm_inv_std(context, sum2 / (float)count);
		mean[row] = row_mean;
		inv_std[row] = row_inv_std;
		int64_t offset[NORM_OPERAND_SIZE];
		ccv_nnc_sycl_unravel<NORM_OPERAND_SIZE>(keep.nd, keep.dim, keep.stride, row, is_32_bit, offset);
		_ccv_nnc_norm_save(context, offset[NORM_SAVED_MEAN], offset[NORM_SAVED_INV_STD], row_mean, row_inv_std);
	});
}

// MARK - Dimensions

struct norm_dim_t {
	int64_t dim;
	bool reduce;
	int64_t stride[NORM_OPERAND_SIZE];
};

// The dimensions of a without the ones of size 1, outermost first.
struct norm_dims_t {
	int nd;
	norm_dim_t dims[CCV_NNC_MAX_DIM_ALLOC + 1];
	void push(const norm_dim_t& x)
	{
		if (x.dim == 1)
			return;
		if (nd > 0 && dims[nd - 1].reduce == x.reduce)
		{
			bool merge = true;
			for (int i = 0; merge && i < NORM_OPERAND_SIZE; i++)
				merge = dims[nd - 1].stride[i] == x.stride[i] * x.dim;
			if (merge)
			{
				const int64_t dim = dims[nd - 1].dim * x.dim;
				dims[nd - 1] = x;
				dims[nd - 1].dim = dim;
				return;
			}
		}
		dims[nd++] = x;
	}
	// The dimensions out of [0, end) that are reduced, or that are not.
	template<int N>
	CCV_WARN_UNUSED(int) views(const bool reduce, const int end, ccv_nnc_sycl_views_t<N>* const views) const
	{
		int64_t dim[CCV_NNC_MAX_DIM_ALLOC] = { 1 };
		int64_t stride[N][CCV_NNC_MAX_DIM_ALLOC] = {};
		int k = 1;
		for (int i = 0; i < end; i++)
			if (dims[i].reduce == reduce)
			{
				dim[k] = dims[i].dim;
				for (int j = 0; j < N; j++)
					stride[j][k] = dims[i].stride[j];
				k++;
			}
		return ccv_nnc_sycl_views_from_stride<N>(k, dim, stride, views);
	}
};

// Returns 0 if the shapes don't match.
static int _ccv_nnc_norm_dims(const ccv_nnc_sycl_norm_param_t& params, const ccv_nnc_tensor_view_t* const (&tensors)[NORM_OPERAND_SIZE], norm_dims_t* const dims)
{
	const ccv_nnc_tensor_view_t* const a = tensors[NORM_A];
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	int64_t stride[NORM_OPERAND_SIZE][CCV_NNC_MAX_DIM_ALLOC] = {};
	int64_t tensor_dim[NORM_OPERAND_SIZE][CCV_NNC_MAX_DIM_ALLOC] = {};
	bool reduce[CCV_NNC_MAX_DIM_ALLOC] = {};
	int i, j;
	for (i = 0; i < params.reduce_count; i++)
	{
		if (params.reduce_axis[i] < 0 || params.reduce_axis[i] >= nd)
			return 0;
		reduce[params.reduce_axis[i]] = true;
	}
	const int groups = params.groups;
	if (groups && (groups < 0 || params.group_axis < 0 || params.group_axis >= nd || reduce[params.group_axis] || a->info.dim[params.group_axis] % groups != 0))
		return 0;
	for (j = 0; j < NORM_OPERAND_SIZE; j++)
	{
		if (!tensors[j])
			continue;
		const int tensor_nd = ccv_nnc_tensor_nd(tensors[j]->info.dim);
		const int offset = nd - tensor_nd; // The last dimensions align, and there can be more of size 1 in front.
		for (i = 0; i < -offset; i++)
			if (tensors[j]->info.dim[i] != 1)
				return 0;
		int64_t tensor_stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_sycl_tensor_get_stride(tensors[j], tensor_stride);
		for (i = 0; i < nd; i++)
		{
			const int64_t dim = tensor_dim[j][i] = i < offset ? 1 : tensors[j]->info.dim[i - offset];
			stride[j][i] = dim == 1 ? 0 : tensor_stride[i - offset];
			int is_valid;
			if (j == NORM_SCALE || j == NORM_BIAS)
				is_valid = dim == 1 || dim == a->info.dim[i];
			else if (j == NORM_SAVED_MEAN || j == NORM_SAVED_INV_STD)
				is_valid = dim == (reduce[i] ? 1 : (groups && i == params.group_axis ? groups : a->info.dim[i]));
			else
				is_valid = dim == a->info.dim[i];
			if (!is_valid)
				return 0;
		}
	}
	*dims = norm_dims_t();
	for (i = 0; i < nd; i++)
	{
		norm_dim_t x = {};
		x.dim = a->info.dim[i];
		x.reduce = reduce[i];
		for (j = 0; j < NORM_OPERAND_SIZE; j++)
			x.stride[j] = stride[j][i];
		if (groups && i == params.group_axis)
		{
			const int64_t channels = x.dim / groups;
			norm_dim_t group = x;
			group.dim = groups;
			for (j = 0; j < NORM_OPERAND_SIZE; j++)
				if (j != NORM_SAVED_MEAN && j != NORM_SAVED_INV_STD)
					group.stride[j] *= channels;
			dims->push(group);
			x.dim = channels;
			x.reduce = true;
			x.stride[NORM_SAVED_MEAN] = x.stride[NORM_SAVED_INV_STD] = 0;
		}
		dims->push(x);
	}
	return 1;
}

// MARK - Launch

template<typename T>
static bool _ccv_nnc_norm_is_aligned(const norm_context_t& context, const int i)
{
	switch (context.datatype[i])
	{
		case CCV_16F:
			return ccv_nnc_sycl_vector_t<sycl::half>::is_aligned((const sycl::half*)context.data[i]);
		case CCV_16BF:
			return ccv_nnc_sycl_vector_t<ccv_nnc_sycl_bfloat16>::is_aligned((const ccv_nnc_sycl_bfloat16*)context.data[i]);
	}
	return ccv_nnc_sycl_vector_t<float>::is_aligned((const float*)context.data[i]);
}

// Whether every row starts at a multiple of NORM_VECTOR_SIZE elements for this operand.
template<typename T>
static bool _ccv_nnc_norm_is_vectorizable(const norm_context_t& context, const norm_views_t& keep, const int i)
{
	if (!context.data[i])
		return true;
	for (int j = 0; j < keep.nd; j++)
		if (keep.dim[j] > 1 && keep.stride[i][j] % NORM_VECTOR_SIZE != 0)
			return false;
	return _ccv_nnc_norm_is_aligned<T>(context, i);
}

template<typename T>
static bool _ccv_nnc_norm_find_row(const norm_context_t& context, const norm_dims_t& dims, const norm_views_t& keep, const norm_reduce_views_t& reduce, norm_row_t* const row)
{
	ccv_nnc_sycl_views_t<2> dense;
	if (!dims.views(true, dims.nd, &dense) || !dense.contiguous() || dense.count % NORM_VECTOR_SIZE != 0 || dense.count > UINT32_MAX)
		return false;
	if (!_ccv_nnc_norm_is_vectorizable<T>(context, keep, NORM_A) || !_ccv_nnc_norm_is_vectorizable<T>(context, keep, NORM_B))
		return false;
	*row = norm_row_t();
	row->count = dense.count;
	if (reduce.nd == 1 && reduce.stride[NORM_SCALE][0] == 0 && reduce.stride[NORM_BIAS][0] == 0)
	{
		row->block_count = row->count;
		return true;
	}
	if (reduce.nd == 1)
	{
		row->block_count = 1;
		row->scale_stride = reduce.stride[NORM_SCALE][0];
		row->bias_stride = reduce.stride[NORM_BIAS][0];
		if ((row->scale_stride != 0 && row->scale_stride != 1) || (row->bias_stride != 0 && row->bias_stride != 1))
			return false;
		return (row->scale_stride == 0 || _ccv_nnc_norm_is_vectorizable<T>(context, keep, NORM_SCALE)) && (row->bias_stride == 0 || _ccv_nnc_norm_is_vectorizable<T>(context, keep, NORM_BIAS));
	}
	if (reduce.nd != 2 || reduce.stride[NORM_SCALE][0] != 0 || reduce.stride[NORM_BIAS][0] != 0 || reduce.dim[0] % NORM_VECTOR_SIZE != 0)
		return false;
	row->block_count = reduce.dim[0];
	row->scale_stride = reduce.stride[NORM_SCALE][1];
	row->bias_stride = reduce.stride[NORM_BIAS][1];
	return true;
}

// keep is without the groups of the column.
template<typename T>
static bool _ccv_nnc_norm_find_column(const norm_context_t& context, const norm_dims_t& dims, norm_views_t* const keep, norm_column_t* const column, int64_t* const saved_mean_stride, int64_t* const saved_inv_std_stride)
{
	int i, nd = dims.nd;
	if (nd == 0)
		return false;
	*column = norm_column_t();
	column->channels = 1;
	const norm_dim_t* inner = &dims.dims[nd - 1];
	if (inner->reduce)
	{
		column->channels = inner->dim;
		if (nd < 2 || dims.dims[nd - 2].reduce)
			return false;
		for (i = 0; i < 4; i++)
			if (dims.dims[nd - 2].stride[i] != inner->stride[i] * inner->dim)
				return false;
		--nd;
	}
	for (i = 0; i < 4; i++)
		column->inner_stride[i] = inner->stride[i];
	--nd;
	column->groups = dims.dims[nd].dim;
	*saved_mean_stride = dims.dims[nd].stride[NORM_SAVED_MEAN];
	*saved_inv_std_stride = dims.dims[nd].stride[NORM_SAVED_INV_STD];
	const size_t columns = column->groups * column->channels;
	if (column->inner_stride[NORM_A] != 1 || column->inner_stride[NORM_B] != 1 || columns % NORM_VECTOR_SIZE != 0 || columns > UINT32_MAX)
		return false;
	norm_reduce_views_t reduce;
	if (!dims.views(true, nd, &reduce) || !dims.views(false, nd, keep) || reduce.nd != 1)
		return false;
	column->count = reduce.count;
	for (i = 0; i < 4; i++)
	{
		column->stride[i] = reduce.count == 1 ? 0 : reduce.stride[i][0];
		if (!context.data[i] || column->inner_stride[i] == 0)
			continue;
		if (column->inner_stride[i] != 1 || column->stride[i] % NORM_VECTOR_SIZE != 0 || !_ccv_nnc_norm_is_vectorizable<T>(context, *keep, i))
			return false;
	}
	return true;
}

template<typename T>
static int _ccv_nnc_norm(const norm_context_t& context, const norm_dims_t& dims, ccv_nnc_stream_context_t* const stream_context)
{
	norm_views_t keep;
	norm_reduce_views_t reduce;
	if (!dims.views(false, dims.nd, &keep) || !dims.views(true, dims.nd, &reduce))
		return CCV_NNC_EXEC_INVALID;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	ccv_nnc_sycl_workspace_t workspace;
	const bool is_variance = context.op == CCV_NNC_SYCL_NORM_VARIANCE;
	const bool is_gated = context.op == CCV_NNC_SYCL_NORM_RMS_SWISH || context.op == CCV_NNC_SYCL_NORM_RMS_SIGMOID;
	const size_t mean = workspace.reserve(sizeof(float) * keep.count);
	const size_t inv_std = workspace.reserve(sizeof(float) * keep.count);
	norm_row_t row;
	if (_ccv_nnc_norm_find_row<T>(context, dims, keep, reduce, &row))
	{
		if (row.count <= NORM_ROW_SMALL_COUNT && (row.block_count == 1 || row.block_count == row.count))
		{
			// Rows that would leave lanes idle share a sub-group.
			if (row.count == NORM_MESSAGE_COUNT / 2 || row.count == NORM_MESSAGE_COUNT / 4)
			{
				if (is_variance)
					_ccv_nnc_norm_short_row<T, true>(queue, context, keep, row);
				else
					_ccv_nnc_norm_short_row<T, false>(queue, context, keep, row);
				return CCV_NNC_EXEC_SUCCESS;
			}
			const int sub_groups = row.count <= 1024 ? 1 : (row.count <= 2048 ? 2 : (row.count <= 4096 ? 4 : 8));
			const bool back = ccv_nnc_sycl_walk_back({ context.data[NORM_B], context.data[NORM_A], is_gated ? context.data[NORM_BIAS] : 0 }, keep.count * reduce.count * sizeof(T) * 2);
			const auto is_affine = [&](const int i, const int64_t stride) { return context.data[i] && context.datatype[i] == ccv_nnc_sycl_traits_t<T>::datatype && stride == 1; };
			const bool has_scale = is_affine(NORM_SCALE, row.scale_stride);
			if (is_variance && has_scale && is_affine(NORM_BIAS, row.bias_stride))
				_ccv_nnc_norm_row<T, true, true>(queue, context, keep, row, sub_groups, back);
			else if (is_variance)
				_ccv_nnc_norm_row<T, true, false>(queue, context, keep, row, sub_groups, back);
			else if (has_scale && !context.data[NORM_BIAS])
				_ccv_nnc_norm_row<T, false, true>(queue, context, keep, row, sub_groups, back);
			else
				_ccv_nnc_norm_row<T, false, false>(queue, context, keep, row, sub_groups, back);
			return CCV_NNC_EXEC_SUCCESS;
		}
		if (!is_gated)
		{
			const size_t tile_count = NORM_ROW_TILE_COUNT;
			const size_t partial = workspace.reserve(sizeof(norm_partial_t) * keep.count * ((row.count + tile_count - 1) / tile_count));
			workspace.commit(stream_context);
			if (is_variance)
				_ccv_nnc_norm_row_partial<T, true>(queue, context, keep, row.count, tile_count, workspace.at<norm_partial_t>(partial));
			else
				_ccv_nnc_norm_row_partial<T, false>(queue, context, keep, row.count, tile_count, workspace.at<norm_partial_t>(partial));
			_ccv_nnc_norm_merge(queue, context, keep, row.count, row.count, tile_count, workspace.at<norm_partial_t>(partial), workspace.at<float>(mean), workspace.at<float>(inv_std));
			_ccv_nnc_norm_row_apply<T>(queue, context, keep, row, tile_count, workspace.at<float>(mean), workspace.at<float>(inv_std));
			return CCV_NNC_EXEC_SUCCESS;
		}
	}
	norm_views_t outer;
	norm_column_t column;
	int64_t saved_mean_stride, saved_inv_std_stride;
	if (!is_gated && _ccv_nnc_norm_find_column<T>(context, dims, &outer, &column, &saved_mean_stride, &saved_inv_std_stride))
	{
		if (column.channels == 1 && column.count <= NORM_COLUMN_SMALL_COUNT)
		{
			if (is_variance)
				_ccv_nnc_norm_column<T, true>(queue, context, outer, column, saved_mean_stride, saved_inv_std_stride);
			else
				_ccv_nnc_norm_column<T, false>(queue, context, outer, column, saved_mean_stride, saved_inv_std_stride);
			return CCV_NNC_EXEC_SUCCESS;
		}
		if (column.stride[NORM_SCALE] == 0 && column.stride[NORM_BIAS] == 0)
		{
			const size_t messages = outer.count * column.count * column.groups * column.channels / NORM_MESSAGE_COUNT;
			const size_t tile_count = ccv_min(ccv_max(messages / NORM_COLUMN_SUB_GROUPS, (size_t)NORM_COLUMN_MIN_TILE_COUNT), (size_t)NORM_COLUMN_MAX_TILE_COUNT);
			const size_t partial = workspace.reserve(sizeof(norm_partial_t) * outer.count * column.groups * column.channels * ((column.count + tile_count - 1) / tile_count));
			workspace.commit(stream_context);
			if (is_variance)
				_ccv_nnc_norm_column_partial<T, true>(queue, context, outer, column, tile_count, workspace.at<norm_partial_t>(partial));
			else
				_ccv_nnc_norm_column_partial<T, false>(queue, context, outer, column, tile_count, workspace.at<norm_partial_t>(partial));
			_ccv_nnc_norm_merge(queue, context, keep, reduce.count, column.count, tile_count, workspace.at<norm_partial_t>(partial), workspace.at<float>(mean), workspace.at<float>(inv_std));
			_ccv_nnc_norm_column_apply<T>(queue, context, outer, column, tile_count, workspace.at<float>(mean), workspace.at<float>(inv_std));
			return CCV_NNC_EXEC_SUCCESS;
		}
	}
	// mean and inv_std are dense over what is kept.
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC] = { 1 };
	int64_t stride[5][CCV_NNC_MAX_DIM_ALLOC] = {};
	int64_t saved_stride = 1;
	int i, j;
	for (i = dims.nd - 1; i >= 0; i--)
	{
		dim[i + 1] = dims.dims[i].dim;
		for (j = 0; j < 4; j++)
			stride[j][i + 1] = dims.dims[i].stride[j];
		if (dims.dims[i].reduce)
			continue;
		stride[4][i + 1] = saved_stride;
		saved_stride *= dims.dims[i].dim;
	}
	ccv_nnc_sycl_views_t<5> views;
	if (!ccv_nnc_sycl_views_from_stride<5>(dims.nd + 1, dim, stride, &views))
		return CCV_NNC_EXEC_INVALID;
	const size_t tile_count = NORM_ROW_TILE_COUNT;
	const size_t partial = workspace.reserve(sizeof(norm_partial_t) * keep.count * ((reduce.count + tile_count - 1) / tile_count));
	workspace.commit(stream_context);
	_ccv_nnc_norm_any_partial<T>(queue, context, keep, reduce, tile_count, workspace.at<norm_partial_t>(partial));
	_ccv_nnc_norm_merge(queue, context, keep, reduce.count, reduce.count, tile_count, workspace.at<norm_partial_t>(partial), workspace.at<float>(mean), workspace.at<float>(inv_std));
	_ccv_nnc_norm_any_apply<T>(queue, context, views, workspace.at<float>(mean), workspace.at<float>(inv_std));
	return CCV_NNC_EXEC_SUCCESS;
}

static inline int _ccv_nnc_norm_is_float(const int datatype)
{
	return datatype == CCV_32F || datatype == CCV_16F || datatype == CCV_16BF;
}

static int _ccv_nnc_norm_context(const ccv_nnc_sycl_norm_param_t& params, const ccv_nnc_tensor_view_t* const (&tensors)[NORM_OPERAND_SIZE], norm_context_t* const context, norm_dims_t* const dims)
{
	*context = {
		.op = params.op,
		.epsilon = params.epsilon,
		.limit = params.clip ? 1.f / params.output_scale : INFINITY,
		.output_scale = params.output_scale,
	};
	int i;
	for (i = 0; i < NORM_OPERAND_SIZE; i++)
	{
		if (!tensors[i])
			continue;
		if (!_ccv_nnc_norm_is_float(tensors[i]->info.datatype))
			return 0;
		context->datatype[i] = tensors[i]->info.datatype;
		context->data[i] = tensors[i]->data.u8;
	}
	return _ccv_nnc_norm_dims(params, tensors, dims);
}

int ccv_nnc_sycl_norm(const ccv_nnc_sycl_norm_param_t& params, const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const scale, const ccv_nnc_tensor_t* const bias, ccv_nnc_tensor_t* const b, ccv_nnc_tensor_t* const saved_mean, ccv_nnc_tensor_t* const saved_inv_std, ccv_nnc_stream_context_t* const stream_context)
{
	if (ccv_nnc_tensor_count(b->info) == 0 && ccv_nnc_tensor_count(a->info) == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const ccv_nnc_tensor_view_t* const tensors[NORM_OPERAND_SIZE] = {
		(const ccv_nnc_tensor_view_t*)a, (const ccv_nnc_tensor_view_t*)b, (const ccv_nnc_tensor_view_t*)scale,
		(const ccv_nnc_tensor_view_t*)bias, (const ccv_nnc_tensor_view_t*)saved_mean, (const ccv_nnc_tensor_view_t*)saved_inv_std
	};
	norm_context_t context;
	norm_dims_t dims;
	if (a->info.datatype != b->info.datatype || !_ccv_nnc_norm_context(params, tensors, &context, &dims))
		return CCV_NNC_EXEC_INVALID;
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto type) {
		return _ccv_nnc_norm<typename decltype(type)::type>(context, dims, stream_context);
	});
}

// MARK - Chain

// The operands of a chain for each row, in the order of the rows of a. Returns false if a row is not contiguous in one of them.
template<int N>
static bool _ccv_nnc_norm_chain_views(const ccv_nnc_sycl_norm_param_t& params, const ccv_nnc_sycl_chain_t& chain, const ccv_nnc_tensor_view_t* const a, ccv_nnc_sycl_views_t<N>* const views)
{
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	const int keep_nd = nd - params.reduce_count;
	int i, j, k = 0;
	for (i = 0; i < params.reduce_count; i++)
		if (params.reduce_axis[i] < keep_nd)
			return false;
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC] = { 1 };
	int64_t stride[N][CCV_NNC_MAX_DIM_ALLOC] = {};
	for (i = 0; i < keep_nd; i++)
		dim[i + 1] = a->info.dim[i];
	for (i = 0; i < chain.size; i++)
	{
		const ccv_nnc_tensor_view_t* const b = chain.ops[i].b;
		if (!b)
			continue;
		const int b_nd = ccv_nnc_tensor_nd(b->info.dim);
		const int offset = nd - b_nd;
		if (offset < 0 || b_nd < params.reduce_count)
			return false;
		int64_t b_stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_sycl_tensor_get_stride(b, b_stride);
		int64_t count = 1;
		for (j = nd - 1; j >= keep_nd; j--)
		{
			if (b->info.dim[j - offset] != a->info.dim[j] || (a->info.dim[j] != 1 && b_stride[j - offset] != count))
				return false;
			count *= a->info.dim[j];
		}
		for (j = offset; j < keep_nd; j++)
		{
			if (b->info.dim[j - offset] == 1)
				continue;
			if (b->info.dim[j - offset] != a->info.dim[j] || b_stride[j - offset] % NORM_VECTOR_SIZE != 0)
				return false;
			stride[k][j + 1] = b_stride[j - offset];
		}
		if ((uintptr_t)b->data.u8 % (NORM_VECTOR_SIZE * CCV_GET_DATA_TYPE_SIZE(b->info.datatype)) != 0)
			return false;
		k++;
	}
	return ccv_nnc_sycl_views_from_stride<N>(keep_nd + 1, dim, stride, views);
}

template<typename A, typename T, typename B, bool VARIANCE, bool AFFINE, typename... Ops>
static bool _ccv_nnc_norm_chain(const ccv_nnc_sycl_norm_param_t& params, const norm_context_t& context, const norm_dims_t& dims, const ccv_nnc_sycl_chain_t& ops, const ccv_nnc_tensor_view_t* const a, ccv_nnc_stream_context_t* const stream_context)
{
	using Chain = ccv_nnc_sycl_chain_kernel_t<Ops...>;
	if (context.datatype[NORM_A] != ccv_nnc_sycl_traits_t<A>::datatype || context.datatype[NORM_B] != ccv_nnc_sycl_traits_t<B>::datatype || VARIANCE != (context.op == CCV_NNC_SYCL_NORM_VARIANCE) || !Chain::is_same(ops, 0))
		return false;
	norm_views_t keep;
	norm_reduce_views_t reduce;
	norm_row_t row;
	if (!dims.views(false, dims.nd, &keep) || !dims.views(true, dims.nd, &reduce) || !_ccv_nnc_norm_find_row<T>(context, dims, keep, reduce, &row))
		return false;
	if (row.count > NORM_ROW_SMALL_COUNT || row.count == NORM_MESSAGE_COUNT / 2 || row.count == NORM_MESSAGE_COUNT / 4)
		return false;
	const auto is_affine = [&](const int i, const int64_t stride) { return context.data[i] && context.datatype[i] == ccv_nnc_sycl_traits_t<T>::datatype && stride == 1; };
	if (AFFINE ? !is_affine(NORM_SCALE, row.scale_stride) || (VARIANCE && !is_affine(NORM_BIAS, row.bias_stride)) : context.data[NORM_SCALE] || context.data[NORM_BIAS])
		return false;
	norm_chain_views_t<Chain> views = {};
	if (Chain::OPERAND_SIZE > 0 && (!_ccv_nnc_norm_chain_views(params, ops, a, &views) || views.count != keep.count))
		return false;
	Chain chain;
	chain.init(ops, 0);
	const int sub_groups = row.count <= 1024 ? 1 : (row.count <= 2048 ? 2 : (row.count <= 4096 ? 4 : 8));
	const bool back = ccv_nnc_sycl_walk_back({ context.data[NORM_B], context.data[NORM_A] }, keep.count * row.count * (sizeof(A) + sizeof(B)));
	_ccv_nnc_norm_row<T, VARIANCE, AFFINE, A, B, Chain>(ccv_nnc_stream_context_get_queue(stream_context), context, keep, row, sub_groups, back, chain, views);
	return true;
}

int ccv_nnc_sycl_norm_chain(const ccv_nnc_sycl_norm_param_t& params, const ccv_nnc_sycl_chain_t& chain, const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const scale, const ccv_nnc_tensor_t* const bias, ccv_nnc_tensor_t* const b, ccv_nnc_stream_context_t* const stream_context)
{
	const ccv_nnc_tensor_view_t* const tensors[NORM_OPERAND_SIZE] = {
		(const ccv_nnc_tensor_view_t*)a, (const ccv_nnc_tensor_view_t*)b, (const ccv_nnc_tensor_view_t*)scale, (const ccv_nnc_tensor_view_t*)bias
	};
	norm_context_t context;
	norm_dims_t dims;
	if (ccv_nnc_tensor_count(a->info) == 0 || !_ccv_nnc_norm_context(params, tensors, &context, &dims))
		return CCV_NNC_EXEC_INVALID;
	using half = sycl::half;
	const ccv_nnc_tensor_view_t* const av = tensors[NORM_A];
	using add_half_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_ADD, half>;
	using add_float_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_ADD, float>;
	using mul_half_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_MUL, half>;
	using mul_float_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_MUL, float>;
	using cmul_half_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_CMUL, half>;
	using scale_half_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_SCALE, half>;
	using to_half_t = ccv_nnc_sycl_chain_op_t<CCV_NNC_SYCL_CHAIN_CONVERT, half>;
	// <data type of a, of the normalization, and of b, whether it is LAYER_NORM, whether it has a scale, the chain>
	const bool is_done =
		_ccv_nnc_norm_chain<half, float, float, false, true, mul_float_t, add_float_t>(params, context, dims, chain, av, stream_context) ||
		_ccv_nnc_norm_chain<float, float, half, false, true, mul_float_t, to_half_t>(params, context, dims, chain, av, stream_context) ||
		_ccv_nnc_norm_chain<float, float, half, false, true, to_half_t, mul_half_t, add_half_t>(params, context, dims, chain, av, stream_context) ||
		_ccv_nnc_norm_chain<float, float, half, true, false, to_half_t, mul_half_t, add_half_t>(params, context, dims, chain, av, stream_context) ||
		_ccv_nnc_norm_chain<half, half, half, false, true, cmul_half_t, scale_half_t>(params, context, dims, chain, av, stream_context) ||
		_ccv_nnc_norm_chain<half, half, half, false, true, cmul_half_t>(params, context, dims, chain, av, stream_context);
	return is_done ? CCV_NNC_EXEC_SUCCESS : CCV_NNC_EXEC_INVALID;
}

// MARK - Command

static int _ccv_nnc_group_norm_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	const int elementwise_affine = cmd.info.gnorm.elementwise_affine;
	assert(input_size == 3 || input_size == 1);
	assert(output_size >= 1);
	if (cmd.info.gnorm.groups <= 0 || (elementwise_affine && (input_size < 3 || !inputs[1] || !inputs[2])))
		return CCV_NNC_EXEC_INVALID;
	const ccv_nnc_sycl_norm_param_t params = {
		.op = CCV_NNC_SYCL_NORM_VARIANCE,
		.reduce_count = cmd.info.gnorm.reduce_count,
		.reduce_axis = cmd.info.gnorm.reduce_axis,
		.group_axis = cmd.info.gnorm.group_axis,
		.groups = cmd.info.gnorm.groups,
		.clip = 0,
		.epsilon = cmd.info.gnorm.epsilon,
		.output_scale = 1,
	};
	return ccv_nnc_sycl_norm(params, inputs[0], elementwise_affine ? inputs[1] : 0, elementwise_affine ? inputs[2] : 0, outputs[0], output_size > 1 ? outputs[1] : 0, output_size > 2 ? outputs[2] : 0, stream_context);
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GROUP_NORM_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_group_norm_forw;
}
