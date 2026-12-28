#include <nnc/sycl/ccv_nnc_sycl.hpp>
#include <mutex>

// The views in units of T instead of elements, if every row consists of whole and aligned Ts on both sides.
template<typename T>
static bool _ccv_nnc_sycl_views_in(const ccv_nnc_sycl_views_t<2>& views, const void* const a, const void* const b, const size_t datatype_size, ccv_nnc_sycl_views_t<2>* const units)
{
	if (((uintptr_t)a | (uintptr_t)b) % sizeof(T) != 0 || sizeof(T) % datatype_size != 0)
		return false;
	const int64_t unit = sizeof(T) / datatype_size;
	*units = views;
	if (unit == 1)
		return true;
	if (views.stride[0][0] != 1 || views.stride[1][0] != 1 || views.dim[0] % unit != 0)
		return false;
	units->count /= unit;
	units->dim[0] /= unit;
	for (int i = 0; i < 2; i++)
		for (int j = 1; j < views.nd; j++)
		{
			if (views.stride[i][j] % unit != 0)
				return false;
			units->stride[i][j] /= unit;
		}
	return true;
}

template<typename T>
static bool _ccv_nnc_sycl_move_in(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const void* const a, void* const b, const size_t datatype_size)
{
	ccv_nnc_sycl_views_t<2> units;
	if (!_ccv_nnc_sycl_views_in<T>(views, a, b, datatype_size, &units))
		return false;
	const T* const ap = (const T*)a;
	T* const bp = (T*)b;
	ccv_nnc_sycl_for_each(queue, units, [=](const int64_t* const offset) {
		bp[offset[1]] = ap[offset[0]];
	});
	return true;
}

// The rows of b are contiguous, but these of a are not (i.e. a transpose): load one by one, and store 16 bytes at once.
template<typename T>
static bool _ccv_nnc_sycl_gather(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const void* const a, void* const b)
{
	constexpr int V = 16 / sizeof(T);
	using vector = sycl::vec<T, V>;
	if ((uintptr_t)b % sizeof(vector) != 0 || views.stride[1][0] != 1 || views.dim[0] % V != 0)
		return false;
	ccv_nnc_sycl_views_t<2> units = views;
	units.count /= V;
	units.dim[0] /= V;
	units.stride[0][0] *= V;
	for (int i = 1; i < views.nd; i++)
	{
		if (views.stride[1][i] % V != 0)
			return false;
		units.stride[1][i] /= V;
	}
	const int64_t stride = views.stride[0][0];
	const T* const ap = (const T*)a;
	vector* const bp = (vector*)b;
	ccv_nnc_sycl_for_each(queue, units, [=](const int64_t* const offset) {
		vector v;
		for (int i = 0; i < V; i++)
			v[i] = ap[offset[0] + i * stride];
		bp[offset[1]] = v;
	});
	return true;
}

static void _ccv_nnc_sycl_move_elements(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const void* const a, void* const b, const size_t datatype_size)
{
	switch (datatype_size)
	{
		case 1:
			if (_ccv_nnc_sycl_gather<uint8_t>(queue, views, a, b) || _ccv_nnc_sycl_move_in<uint8_t>(queue, views, a, b, datatype_size))
				return;
			break;
		case 2:
			if (_ccv_nnc_sycl_gather<uint16_t>(queue, views, a, b) || _ccv_nnc_sycl_move_in<uint16_t>(queue, views, a, b, datatype_size))
				return;
			break;
		case 4:
			if (_ccv_nnc_sycl_gather<uint32_t>(queue, views, a, b) || _ccv_nnc_sycl_move_in<uint32_t>(queue, views, a, b, datatype_size))
				return;
			break;
		case 8:
			if (_ccv_nnc_sycl_gather<uint64_t>(queue, views, a, b) || _ccv_nnc_sycl_move_in<uint64_t>(queue, views, a, b, datatype_size))
				return;
			break;
	}
	throw std::invalid_argument("cannot move elements of this size or alignment");
}

enum {
	CCV_NNC_SYCL_MOVE_BLOCK_SIZE = 256
};

void ccv_nnc_sycl_move(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const void* const a, void* const b, const size_t datatype_size)
{
	if (!views.count)
		return;
	if (views.contiguous())
	{
		queue.memcpy(b, a, views.count * datatype_size);
		return;
	}
	if (_ccv_nnc_sycl_move_in<sycl::vec<uint32_t, 4>>(queue, views, a, b, datatype_size))
		return;
	const int64_t block_size = CCV_NNC_SYCL_MOVE_BLOCK_SIZE;
	int i, j, k = 0;
	if (views.stride[1][0] == 1 && views.stride[0][0] != 1 && views.dim[0] >= block_size * 2 && views.nd < CCV_NNC_SYCL_MAX_DIM)
		for (i = 1; i < views.nd; i++)
			if (views.stride[0][i] == 1)
				k = i;
	if (!k)
	{
		_ccv_nnc_sycl_move_elements(queue, views, a, b, datatype_size);
		return;
	}
	// A long row of b takes one element out of each cache line of a, and these lines are gone from the cache when the next row needs
	// them. Do a block of every row that shares these lines, before the next block. dimension k is where a is contiguous.
	const int64_t block_count = views.dim[0] / block_size;
	ccv_nnc_sycl_views_t<2> blocks = views;
	blocks.nd = 0;
	const auto append = [&](const int64_t dim, const int64_t a_stride, const int64_t b_stride) {
		blocks.dim[blocks.nd] = dim;
		blocks.stride[0][blocks.nd] = a_stride;
		blocks.stride[1][blocks.nd++] = b_stride;
	};
	append(block_size, views.stride[0][0], 1);
	append(views.dim[k], 1, views.stride[1][k]);
	append(block_count, views.stride[0][0] * block_size, block_size);
	for (j = 1; j < views.nd; j++)
		if (j != k)
			append(views.dim[j], views.stride[0][j], views.stride[1][j]);
	blocks.count = views.count / views.dim[0] * block_count * block_size;
	_ccv_nnc_sycl_move_elements(queue, blocks, a, b, datatype_size);
	ccv_nnc_sycl_views_t<2> rest = views;
	rest.dim[0] = views.dim[0] - block_count * block_size;
	rest.count = views.count / views.dim[0] * rest.dim[0];
	if (rest.count)
		_ccv_nnc_sycl_move_elements(queue, rest, (const uint8_t*)a + block_count * block_size * views.stride[0][0] * datatype_size, (uint8_t*)b + block_count * block_size * datatype_size, datatype_size);
}

// The kernels of the last few launches, in a ring. Streams and cards share it. If two of them get mixed up, a kernel starts at the less good end,
// that is all.
bool ccv_nnc_sycl_walk_back(const std::initializer_list<const void*> operands, const size_t bytes)
{
	enum {
		WALK_MIN_BYTES = 1 << 20,
		WALK_COUNT = 8
	};
	static std::mutex mutex;
	static struct {
		const void* operand;
		bool back;
	} walks[WALK_COUNT];
	static unsigned int next;
	if (bytes < WALK_MIN_BYTES)
		return false;
	const std::lock_guard<std::mutex> lock(mutex);
	bool back = false;
	for (unsigned int i = 1; i <= WALK_COUNT; i++)
	{
		const auto& walk = walks[(next - i) % WALK_COUNT];
		if (walk.operand && std::find(operands.begin(), operands.end(), walk.operand) != operands.end())
		{
			back = !walk.back;
			break;
		}
	}
	for (const void* const operand : operands)
		if (operand)
			walks[next++ % WALK_COUNT] = { operand, back };
	return back;
}
