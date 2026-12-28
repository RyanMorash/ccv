#ifndef GUARD_ccv_nnc_rand_sycl_internal_h
#define GUARD_ccv_nnc_rand_sycl_internal_h

#include <nnc/sycl/ccv_nnc_sycl.hpp>

// Philox4x32-10 (Salmon et al., Parallel Random Numbers: As Easy as 1, 2, 3). It maps a key and a counter to 4 random numbers, without
// any state. The key is the seed, and the counter is the index of the element divided by 4. Thus, an element has the same value for
// any shape, stride, work-group size and device.
static inline void _ccv_nnc_philox(const uint32_t seed, const uint64_t counter, uint32_t r[4])
{
	uint32_t c0 = (uint32_t)counter, c1 = (uint32_t)(counter >> 32), c2 = 0, c3 = 0;
	uint32_t k0 = seed, k1 = 0;
	for (int i = 0; i < 10; i++)
	{
		const uint32_t hi0 = sycl::mul_hi(0xD2511F53u, c0);
		const uint32_t lo0 = 0xD2511F53u * c0;
		const uint32_t hi1 = sycl::mul_hi(0xCD9E8D57u, c2);
		const uint32_t lo1 = 0xCD9E8D57u * c2;
		c0 = hi1 ^ c1 ^ k0;
		c1 = lo1;
		c2 = hi0 ^ c3 ^ k1;
		c3 = lo0;
		k0 += 0x9E3779B9u;
		k1 += 0xBB67AE85u;
	}
	r[0] = c0, r[1] = c1, r[2] = c2, r[3] = c3;
}

// Op is the distribution: void operator()(const uint32_t r[4], float x[4]). It always computes in float, hence, the narrow types get
// the same values, but rounded.
template<typename T, typename Op>
static void _ccv_nnc_random_launch(sycl::queue& queue, const ccv_nnc_sycl_views_t<1>& views, const uint32_t seed, T* const a, const Op op)
{
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	static_assert(V == 4);
	using vector = ccv_nnc_sycl_vector_t<T>;
	const size_t count = views.count;
	const bool is_32_bit = count <= UINT32_MAX;
	const bool is_vector = views.contiguous() && vector::is_aligned(a);
	const ccv_nnc_sycl_views_t<1> v = views;
	queue.parallel_for(ccv_nnc_sycl_nd_range((count + V - 1) / V), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i * V >= count)
			return;
		uint32_t r[4];
		float x[4];
		_ccv_nnc_philox(seed, i, r);
		op(r, x);
		if (is_vector && (i + 1) * V <= count)
		{
			typename vector::type y;
			for (int j = 0; j < V; j++)
				vector::set(y, j, x[j]);
			vector::store(a, i, y);
			return;
		}
		for (int j = 0; j < V && i * V + j < count; j++)
		{
			int64_t offset;
			ccv_nnc_sycl_unravel<1>(v.nd, v.dim, v.stride, i * V + j, is_32_bit, &offset);
			a[offset] = (T)x[j];
		}
	});
}

template<typename Op>
static int _ccv_nnc_random(const ccv_nnc_cmd_t cmd, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context, const Op op)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	assert(output_size == 1);
	ccv_nnc_tensor_view_t* const a = (ccv_nnc_tensor_view_t*)outputs[0];
	const uint32_t seed = ccv_nnc_stream_context_genrand_uint32(stream_context);
	ccv_nnc_sycl_views_t<1> views;
	if (!ccv_nnc_sycl_views<1>({ a }, &views))
		return CCV_NNC_EXEC_INVALID;
	if (!views.count)
		return CCV_NNC_EXEC_SUCCESS;
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(a->info.datatype, [&](const auto type) {
		using T = typename decltype(type)::type;
		_ccv_nnc_random_launch(queue, views, seed, (T*)a->data.u8, op);
	});
	CCV_NNC_SYCL_END(cmd)
}

#endif
