/**********************************************************
 * C-based/Cached/Core Computer Vision Library
 * Liu Liu, 2010-02-01
 **********************************************************/

/**********************************************************
 * CCV - Neural Network Collection
 **********************************************************/

#ifndef GUARD_ccv_nnc_sycl_sort_hpp
#define GUARD_ccv_nnc_sycl_sort_hpp

#include "ccv_nnc_sycl.hpp"

// Shared by SORT, PARTITION and SCATTER_ADD.
//
// What gets sorted are 64-bit keys, the value in the upper half and the position in the lower half. No two of them are the same,
// thus, however they are compared and merged, elements of the same value stay in the order they had.

// NaN is larger than anything else (hence, the first if descending), whatever its sign. -0 and 0 are the same.
template<typename T>
static inline uint64_t ccv_nnc_sycl_sort_key(const T x, const bool descending, const uint32_t i)
{
	uint32_t key;
	if constexpr (std::is_same_v<T, int32_t>)
		key = (uint32_t)x ^ 0x80000000u;
	else {
		const uint32_t bits = sycl::bit_cast<uint32_t>((float)x);
		const uint32_t magnitude = bits & 0x7fffffffu;
		if (magnitude > 0x7f800000u)
			key = 0xffffffffu;
		else if (magnitude == 0)
			key = 0x80000000u;
		else
			key = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
	}
	return ((uint64_t)(descending ? ~key : key) << 32) | i;
}

enum {
	CCV_NNC_SYCL_SORT_ITEM_COUNT = 16, // The elements each work-item has when sorting a block.
	CCV_NNC_SYCL_SORT_BLOCK_COUNT = CCV_NNC_SYCL_LOCAL_SIZE * CCV_NNC_SYCL_SORT_ITEM_COUNT, // What a work-group sorts, 64KiB of local memory.
	CCV_NNC_SYCL_SORT_MERGE_COUNT = 32, // The elements each work-item has when merging blocks.
	CCV_NNC_SYCL_SORT_SELECT_COUNT = CCV_NNC_SYCL_SORT_BLOCK_COUNT / 4 // Up to this, take the first ones of each block rather than to merge.
};

// How many of the first diagonal elements of merge(a, b) are from a.
template<typename P>
static inline uint32_t ccv_nnc_sycl_sort_merge_path(const P a, const uint32_t a_count, const P b, const uint32_t b_count, const uint32_t diagonal)
{
	uint32_t begin = diagonal > b_count ? diagonal - b_count : 0;
	uint32_t end = sycl::min(diagonal, a_count);
	while (begin < end)
	{
		const uint32_t middle = (begin + end) / 2;
		if (a[middle] < b[diagonal - 1 - middle])
			begin = middle + 1;
		else
			end = middle;
	}
	return begin;
}

// Calls f(k, key) for the count elements of merge(a, b) from diagonal on, there have to be that many.
template<typename P, typename F>
static inline void ccv_nnc_sycl_sort_merge(const P a, const uint32_t a_count, const P b, const uint32_t b_count, const uint32_t diagonal, const uint32_t count, const F& f)
{
	uint32_t i = ccv_nnc_sycl_sort_merge_path(a, a_count, b, b_count, diagonal);
	uint32_t j = diagonal - i;
	uint64_t x = i < a_count ? a[i] : UINT64_MAX;
	uint64_t y = j < b_count ? b[j] : UINT64_MAX;
	for (uint32_t k = 0; k < count; k++)
		if (x < y)
		{
			f(k, x);
			++i;
			x = i < a_count ? a[i] : UINT64_MAX;
		} else {
			f(k, y);
			++j;
			y = j < b_count ? b[j] : UINT64_MAX;
		}
}

// Sort every block of each run on its own. Calls store(run, block, k, key) for the first keep_count elements of a block.
template<typename Load, typename Store>
static void ccv_nnc_sycl_sort_blocks(sycl::queue& queue, const size_t run_count, const uint32_t length, const uint32_t keep_count, const Load& load, const Store& store)
{
	constexpr uint32_t ITEM_COUNT = CCV_NNC_SYCL_SORT_ITEM_COUNT;
	constexpr uint32_t BLOCK_COUNT = CCV_NNC_SYCL_SORT_BLOCK_COUNT;
	const uint32_t blocks_per_run = (uint32_t)(((uint64_t)length + BLOCK_COUNT - 1) / BLOCK_COUNT);
	// Short runs share a work-group.
	uint32_t block_size = ITEM_COUNT;
	while (block_size < BLOCK_COUNT && block_size < length)
		block_size *= 2;
	const uint32_t items_per_block = block_size / ITEM_COUNT;
	const size_t count = run_count * blocks_per_run * items_per_block;
	queue.submit([&](sycl::handler& handler) {
		sycl::local_accessor<uint64_t, 1> local(BLOCK_COUNT * 2, handler);
		handler.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
			const size_t i = item.get_global_id(0);
			const bool is_valid = i < count; // The others still have to be at every barrier.
			const uint32_t block_id = (uint32_t)(i / items_per_block);
			const uint32_t run = block_id / blocks_per_run;
			const uint32_t block = block_id - run * blocks_per_run;
			const uint32_t begin = (uint32_t)(i % items_per_block) * ITEM_COUNT; // In the block.
			const uint32_t block_length = sycl::min(length - block * BLOCK_COUNT, BLOCK_COUNT);
			const auto memory = local.template get_multi_ptr<sycl::access::decorated::yes>().get();
			auto source = memory + (uint32_t)item.get_local_id(0) / items_per_block * block_size;
			auto dest = source + BLOCK_COUNT;
			uint64_t keys[ITEM_COUNT];
			for (uint32_t k = 0; k < ITEM_COUNT; k++)
				keys[k] = is_valid && begin + k < block_length ? load(run, block * BLOCK_COUNT + begin + k) : UINT64_MAX;
			// Count how many go before each of them, that is where it belongs.
			for (uint32_t k = 0; k < ITEM_COUNT; k++)
			{
				uint32_t rank = 0;
				for (uint32_t x = 0; x < ITEM_COUNT; x++)
					rank += x < k ? keys[x] <= keys[k] : keys[x] < keys[k];
				source[begin + rank] = keys[k];
			}
			for (uint32_t width = ITEM_COUNT; width < block_size; width *= 2)
			{
				sycl::group_barrier(item.get_group());
				const auto a = source + (begin & ~(width * 2 - 1));
				ccv_nnc_sycl_sort_merge(a, width, a + width, width, begin & (width * 2 - 1), ITEM_COUNT, [=](const uint32_t k, const uint64_t key) {
					dest[begin + k] = key;
				});
				std::swap(source, dest);
			}
			if (!is_valid)
				return;
			const uint32_t end = sycl::min(block_length, keep_count);
			for (uint32_t k = begin; k < begin + ITEM_COUNT && k < end; k++)
				store(run, block, k, source[k]);
		});
	});
}

// 64-bit keys that the workspace needs for this.
CCV_WARN_UNUSED(static inline size_t) ccv_nnc_sycl_sort_workspace_size(const size_t run_count, const uint32_t length, const uint32_t kth)
{
	constexpr uint32_t BLOCK_COUNT = CCV_NNC_SYCL_SORT_BLOCK_COUNT;
	if (length <= BLOCK_COUNT)
		return 0;
	if (kth <= CCV_NNC_SYCL_SORT_SELECT_COUNT)
	{
		const uint32_t block_count = (uint32_t)(((uint64_t)length + BLOCK_COUNT - 1) / BLOCK_COUNT);
		const uint32_t next_length = (block_count - 1) * kth + sycl::min(length - (block_count - 1) * BLOCK_COUNT, kth);
		return run_count * next_length * sizeof(uint64_t) + ccv_nnc_sycl_sort_workspace_size(run_count, next_length, kth);
	}
	return run_count * length * sizeof(uint64_t) * (length <= BLOCK_COUNT * 2 ? 1 : 2);
}

// Sort run_count runs of length elements each, and call store(run, k, key) with the first kth of each run (kth <= length).
// load(run, i) gives a key with i in its lower half, 0 <= i < length < UINT32_MAX.
template<typename Load, typename Store>
static void ccv_nnc_sycl_sort(sycl::queue& queue, const size_t run_count, const uint32_t length, const uint32_t kth, uint64_t* const workspace, const Load& load, const Store& store)
{
	constexpr uint32_t BLOCK_COUNT = CCV_NNC_SYCL_SORT_BLOCK_COUNT;
	constexpr uint32_t MERGE_COUNT = CCV_NNC_SYCL_SORT_MERGE_COUNT;
	if (!run_count || !length || !kth)
		return;
	if (length <= BLOCK_COUNT)
	{
		ccv_nnc_sycl_sort_blocks(queue, run_count, length, kth, load, [=](const uint32_t run, const uint32_t block, const uint32_t k, const uint64_t key) {
			store(run, k, key);
		});
		return;
	}
	if (!workspace)
		throw std::invalid_argument("this sort needs a workspace");
	if (kth <= CCV_NNC_SYCL_SORT_SELECT_COUNT)
	{
		// Whatever is not among the first of its block isn't among the first of the run.
		const uint32_t block_count = (uint32_t)(((uint64_t)length + BLOCK_COUNT - 1) / BLOCK_COUNT);
		const uint32_t next_length = (block_count - 1) * kth + sycl::min(length - (block_count - 1) * BLOCK_COUNT, kth);
		ccv_nnc_sycl_sort_blocks(queue, run_count, length, kth, load, [=](const uint32_t run, const uint32_t block, const uint32_t k, const uint64_t key) {
			workspace[(size_t)run * next_length + block * kth + k] = key;
		});
		// To have one more type of load for any number of levels, not one for each.
		uint64_t* source = workspace;
		uint32_t source_length = next_length;
		while (source_length > BLOCK_COUNT)
		{
			const uint64_t* const a = source;
			const uint32_t a_length = source_length;
			const uint32_t b_block_count = (a_length + BLOCK_COUNT - 1) / BLOCK_COUNT;
			const uint32_t b_length = (b_block_count - 1) * kth + sycl::min(a_length - (b_block_count - 1) * BLOCK_COUNT, kth);
			uint64_t* const b = source + run_count * a_length;
			ccv_nnc_sycl_sort_blocks(queue, run_count, a_length, kth, [=](const uint32_t run, const uint32_t i) {
				return a[(size_t)run * a_length + i];
			}, [=](const uint32_t run, const uint32_t block, const uint32_t k, const uint64_t key) {
				b[(size_t)run * b_length + block * kth + k] = key;
			});
			source = b;
			source_length = b_length;
		}
		const uint64_t* const a = source;
		ccv_nnc_sycl_sort_blocks(queue, run_count, source_length, kth, [=](const uint32_t run, const uint32_t i) {
			return a[(size_t)run * source_length + i];
		}, [=](const uint32_t run, const uint32_t block, const uint32_t k, const uint64_t key) {
			store(run, k, key);
		});
		return;
	}
	ccv_nnc_sycl_sort_blocks(queue, run_count, length, BLOCK_COUNT, load, [=](const uint32_t run, const uint32_t block, const uint32_t k, const uint64_t key) {
		workspace[(size_t)run * length + block * BLOCK_COUNT + k] = key;
	});
	// Merge the neighbors until there is only one block.
	const auto merge = [&](const uint64_t* const source, const uint64_t width, const uint32_t end, const auto& f) {
		const uint32_t items_per_run = (uint32_t)(((uint64_t)end + MERGE_COUNT - 1) / MERGE_COUNT);
		const size_t count = run_count * items_per_run;
		queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
			const size_t i = item.get_global_id(0);
			if (i >= count)
				return;
			const uint32_t run = (uint32_t)i / items_per_run;
			const uint32_t k0 = ((uint32_t)i - run * items_per_run) * MERGE_COUNT;
			const uint32_t begin = (uint32_t)(k0 & ~(width * 2 - 1));
			const uint32_t a_count = (uint32_t)sycl::min((uint64_t)(length - begin), width);
			const uint32_t b_count = (uint32_t)sycl::min((uint64_t)(length - begin - a_count), width);
			const uint64_t* const a = source + (size_t)run * length + begin;
			ccv_nnc_sycl_sort_merge(a, a_count, a + a_count, b_count, k0 - begin, sycl::min(end - k0, MERGE_COUNT), [=](const uint32_t k, const uint64_t key) {
				f(run, k0 + k, key);
			});
		});
	};
	uint64_t* source = workspace;
	uint64_t* dest = workspace + run_count * length;
	uint64_t width = BLOCK_COUNT;
	for (; width * 2 < length; width *= 2)
	{
		uint64_t* const b = dest;
		merge(source, width, length, [=](const uint32_t run, const uint32_t k, const uint64_t key) {
			b[(size_t)run * length + k] = key;
		});
		std::swap(source, dest);
	}
	merge(source, width, kth, store);
}

// What SORT and PARTITION have in common: the runs along one axis of a, and where their elements go in b and in indices. The strides
// are in elements.
struct ccv_nnc_sycl_sort_views_t {
	ccv_nnc_sycl_views_t<3> runs; // Over the other dimensions of a, b and indices.
	int64_t stride[3]; // Along the axis.
	uint32_t length;
	uint32_t kth;
};

// Returns 0 if the shapes don't match. b and indices are as large as a, but for the axis, where they have the first kth.
CCV_WARN_UNUSED(static inline int) ccv_nnc_sycl_sort_views(const ccv_nnc_tensor_view_t* const a, const ccv_nnc_tensor_view_t* const b, const ccv_nnc_tensor_view_t* const indices, const int along_axis, ccv_nnc_sycl_sort_views_t* const views)
{
	const ccv_nnc_tensor_view_t* const tensors[] = { a, b, indices };
	const int nd = ccv_nnc_tensor_nd(a->info.dim);
	const int axis = nd == 1 ? 0 : along_axis; // The CPU and CUDA implementations ignore it for one dimension.
	if (axis < 0 || axis >= nd || ccv_nnc_tensor_nd(b->info.dim) != nd || ccv_nnc_tensor_nd(indices->info.dim) != nd)
		return 0;
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[3][CCV_NNC_MAX_DIM_ALLOC];
	int i, j, k = 0;
	for (i = 0; i < nd; i++)
	{
		if (b->info.dim[i] != indices->info.dim[i] || (i != axis && a->info.dim[i] != b->info.dim[i]))
			return 0;
		if (i != axis)
			dim[k++] = a->info.dim[i];
	}
	for (j = 0; j < 3; j++)
	{
		int64_t tensor_stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_sycl_tensor_get_stride(tensors[j], tensor_stride);
		for (i = 0, k = 0; i < nd; i++)
			if (i != axis)
				stride[j][k++] = tensor_stride[i];
		if (k == 0)
			stride[j][0] = 1;
		views->stride[j] = tensor_stride[axis];
	}
	if (k == 0)
		dim[k++] = 1;
	views->length = a->info.dim[axis];
	views->kth = b->info.dim[axis];
	return views->kth <= views->length && ccv_nnc_sycl_views_from_stride(k, dim, stride, &views->runs);
}

template<typename T>
static void ccv_nnc_sycl_sort_tensor(sycl::queue& queue, const ccv_nnc_sycl_sort_views_t& sort_views, const bool descending, const T* const a, T* const b, int* const indices, uint64_t* const workspace)
{
	const ccv_nnc_sycl_sort_views_t views = sort_views;
	ccv_nnc_sycl_sort(queue, views.runs.count, views.length, views.kth, workspace, [=](const uint32_t run, const uint32_t i) {
		int64_t offset[3];
		ccv_nnc_sycl_unravel<3>(views.runs.nd, views.runs.dim, views.runs.stride, run, true, offset);
		return ccv_nnc_sycl_sort_key(a[offset[0] + i * views.stride[0]], descending, i);
	}, [=](const uint32_t run, const uint32_t k, const uint64_t key) {
		const uint32_t i = (uint32_t)key;
		int64_t offset[3];
		ccv_nnc_sycl_unravel<3>(views.runs.nd, views.runs.dim, views.runs.stride, run, true, offset);
		b[offset[1] + k * views.stride[1]] = a[offset[0] + i * views.stride[0]]; // Not out of the key, to keep what a NaN or -0 is exactly.
		indices[offset[2] + k * views.stride[2]] = (int)i;
	});
}

#endif
