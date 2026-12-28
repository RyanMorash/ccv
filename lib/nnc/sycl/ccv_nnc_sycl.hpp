/**********************************************************
 * C-based/Cached/Core Computer Vision Library
 * Liu Liu, 2010-02-01
 **********************************************************/

/**********************************************************
 * CCV - Neural Network Collection
 **********************************************************/

#ifndef GUARD_ccv_nnc_sycl_hpp
#define GUARD_ccv_nnc_sycl_hpp

#ifndef HAVE_SYCL
#error "This file requires to be compiled with SYCL support."
#endif

// ccv_internal.h has a function-like macro called parallel_for, which breaks sycl::queue::parallel_for whether it is
// defined before sycl.hpp or before the kernels.
#undef parallel_for
#undef parallel_endfor
#include <sycl/sycl.hpp>
#ifdef HAVE_ONEDNN
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#endif
#include <algorithm>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
extern "C" {
#include <ccv.h>
#include <ccv_internal.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/ccv_nnc_internal.h>
}
#include <nnc/gpu/ccv_nnc_compat.h>
#undef parallel_for
#undef parallel_endfor

// MARK - Stream

// The in-order queue behind a stream. The NULL stream has one queue per device that every thread shares, and it starts
// after everything that was submitted to the device before, hence, get the queue once per command.
CCV_WARN_UNUSED(sycl::queue&) ccv_nnc_stream_context_get_queue(const ccv_nnc_stream_context_t* const stream_context);
// The device id as ccv knows it (before ccv_nnc_set_device_permutation is applied).
CCV_WARN_UNUSED(int) ccv_nnc_stream_context_get_device(const ccv_nnc_stream_context_t* const stream_context);
// Make the device that owns this memory the current one, i.e. the one the NULL stream runs on. ccv_nnc_cmd_exec does this for
// commands, only functions that are called without a command need it.
void ccv_nnc_sycl_use_device_of(const void* const ptr);
#ifdef HAVE_ONEDNN
// One engine per device, one stream per queue, both cached.
CCV_WARN_UNUSED(const dnnl::engine&) ccv_nnc_stream_context_get_dnnl_engine(const ccv_nnc_stream_context_t* const stream_context);
CCV_WARN_UNUSED(const dnnl::stream&) ccv_nnc_stream_context_get_dnnl_stream(const ccv_nnc_stream_context_t* const stream_context);
#endif
// Everything that writes memory on a device without a command around it calls this, before and after. The weight cache relies on it. For
// the outputs of a command, ccv_nnc_sycl_managed_scope_t does that.
void ccv_nnc_sycl_written(const void* const ptr);
// Copy between any two memories in stream order. The types are ccv_nnc_tensor_param_t.type of each side. If either side is
// pageable host memory, or a side is on another device than the stream, this returns after the copy finished. On the NULL stream,
// it starts after everything on the devices of both sides.
void ccv_nnc_sycl_copy(const ccv_nnc_stream_context_t* const stream_context, void* const dest, const int dest_type, const void* const src, const int src_type, const size_t size);

// MARK - Command Boundary

// Keeps the workspace of the stream alive: a memory pressure handler can run on another thread at any time, and it must not
// free the workspace between ccv_nnc_stream_context_get_workspace and the submission of the kernel that uses it.
struct ccv_nnc_sycl_scope_t {
	explicit ccv_nnc_sycl_scope_t(const ccv_nnc_stream_context_t* const stream_context);
	~ccv_nnc_sycl_scope_t();
	ccv_nnc_sycl_scope_t(const ccv_nnc_sycl_scope_t&) = delete;
	ccv_nnc_sycl_scope_t& operator=(const ccv_nnc_sycl_scope_t&) = delete;
private:
	void* const local;
};

// Prints one line and returns the kind of error, CCV_NNC_SYCL_ERROR_*. Doesn't return if the GPU is lost, unless that is turned off.
// Everything that catches an exception and doesn't handle it calls this.
int ccv_nnc_sycl_report(const char* const where, const std::exception& e);

// Only call this in a catch block. Reports the exception, returns CCV_NNC_EXEC_INVALID.
CCV_WARN_UNUSED(int) ccv_nnc_sycl_exception(const uint32_t cmd);

// Throws if a tensor has elements but no memory (its allocation failed). A kernel that touches it would fault, and that takes
// down the device for the whole process.
void ccv_nnc_sycl_check_tensors(ccv_nnc_tensor_t* const* const tensors, const int tensor_size);
// Whether a kernel on this stream can access this memory, i.e. it is on the same device. Same fault as above otherwise.
CCV_WARN_UNUSED(bool) ccv_nnc_sycl_is_accessible(const ccv_nnc_stream_context_t* const stream_context, const void* const ptr);
// Throws if a tensor on GPU is not accessible from this stream.
void ccv_nnc_sycl_check_devices(const ccv_nnc_stream_context_t* const stream_context, ccv_nnc_tensor_t* const* const tensors, const int tensor_size);

// Whether every output is empty because an input is (or because there are no inputs). An empty output of inputs that all have elements is
// a mistake in the shapes, thus, it is left to the command.
CCV_WARN_UNUSED(bool) ccv_nnc_sycl_is_empty(ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size);

// Weights that are offloaded are in managed memory (see cumallocmanaged), which is slow to read from a kernel. The inputs here are the
// same as the ones given, except that such a tensor points to a copy on the device, which is valid for what this command submits to
// its stream until the end of this scope. Kernels that write to managed memory do so directly, and are finished at the end of this
// scope.
struct ccv_nnc_sycl_managed_scope_t {
	ccv_nnc_sycl_managed_scope_t(const ccv_nnc_stream_context_t* const stream_context, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size);
	~ccv_nnc_sycl_managed_scope_t();
	ccv_nnc_sycl_managed_scope_t(const ccv_nnc_sycl_managed_scope_t&) = delete;
	ccv_nnc_sycl_managed_scope_t& operator=(const ccv_nnc_sycl_managed_scope_t&) = delete;
	ccv_nnc_tensor_t* const* inputs;
private:
	struct state_t;
	std::unique_ptr<state_t> state;
	ccv_nnc_tensor_t* const* const outputs;
	const int output_size;
};

// The body of every command goes between BEGIN and END. No C++ exception may leave a command, the callers are C. There is nothing to
// do if every output is empty, whatever data types and shapes the tensors have. BEGIN replaces inputs, that has to be the name of a parameter.
#define CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context) \
	CCV_NNC_SYCL_BEGIN_UNSTAGED(inputs, input_size, outputs, output_size, stream_context) \
		const ccv_nnc_sycl_managed_scope_t _ccv_nnc_sycl_managed_inputs_(stream_context, inputs, input_size, 0, 0); \
		ccv_nnc_tensor_t* const* const inputs = _ccv_nnc_sycl_managed_inputs_.inputs; \
		(void)inputs;

// For a command that reads little of a large input. Offloaded weights are not copied to the device, kernels read them from the host.
#define CCV_NNC_SYCL_BEGIN_UNSTAGED(inputs, input_size, outputs, output_size, stream_context) \
	try { \
		if (ccv_nnc_sycl_is_empty(inputs, input_size, outputs, output_size)) \
			return CCV_NNC_EXEC_SUCCESS; \
		const ccv_nnc_sycl_scope_t _ccv_nnc_sycl_scope_(stream_context); \
		ccv_nnc_sycl_check_tensors(inputs, input_size); \
		ccv_nnc_sycl_check_tensors(outputs, output_size); \
		ccv_nnc_sycl_check_devices(stream_context, inputs, input_size); \
		ccv_nnc_sycl_check_devices(stream_context, outputs, output_size); \
		const ccv_nnc_sycl_managed_scope_t _ccv_nnc_sycl_managed_outputs_(stream_context, 0, 0, outputs, output_size);

#define CCV_NNC_SYCL_END(cmd) \
	} catch (...) { \
		return ccv_nnc_sycl_exception((cmd).cmd); \
	}

// MARK - Workspace

// The log only gets the first few of these.
struct ccv_nnc_sycl_no_memory_t : public std::runtime_error {
	using std::runtime_error::runtime_error;
};

// A stream has one workspace, asking for a larger one invalidates the pointer from before. Reserve everything the command
// needs first, then commit once.
struct ccv_nnc_sycl_workspace_t {
	size_t size = 0;
	uint8_t* data = 0;
	size_t reserve(const size_t bytes)
	{
		const size_t offset = size;
		size += (bytes + 127) & ~(size_t)127;
		return offset;
	}
	void commit(ccv_nnc_stream_context_t* const stream_context)
	{
		if (!size)
			return;
		data = (uint8_t*)ccv_nnc_stream_context_get_workspace(stream_context, size, CCV_TENSOR_GPU_MEMORY);
		if (!data)
			throw ccv_nnc_sycl_no_memory_t("cannot allocate the workspace");
	}
	template<typename T>
	T* at(const size_t offset) const
	{
		return data ? (T*)(data + offset) : 0;
	}
};

// MARK - Data Types

using ccv_nnc_sycl_bfloat16 = sycl::ext::oneapi::bfloat16;

// Tensors of different data types pick theirs in the kernel, that is one kernel in place of 24. The branches are the same for
// every work-item.
CCV_WARN_UNUSED(static inline bool) ccv_nnc_sycl_is_float(const int datatype)
{
	return datatype == CCV_32F || datatype == CCV_16F || datatype == CCV_16BF;
}

CCV_WARN_UNUSED(static inline float) ccv_nnc_sycl_load(const void* const a, const int datatype, const int64_t i)
{
	if (datatype == CCV_32F)
		return ((const float*)a)[i];
	return datatype == CCV_16F ? (float)((const sycl::half*)a)[i] : (float)((const ccv_nnc_sycl_bfloat16*)a)[i];
}

static inline void ccv_nnc_sycl_store(void* const a, const int datatype, const int64_t i, const float x)
{
	if (datatype == CCV_32F)
		((float*)a)[i] = x;
	else if (datatype == CCV_16F)
		((sycl::half*)a)[i] = (sycl::half)x;
	else
		((ccv_nnc_sycl_bfloat16*)a)[i] = (ccv_nnc_sycl_bfloat16)x;
}

// datatype: the ccv data type, 0 if there is none (ccv has no signed 8-bit type, int8_t is only for the QX payloads).
// type: what the kernels compute with. Narrow floating points accumulate in float.
template<typename T> struct ccv_nnc_sycl_traits_t;
template<> struct ccv_nnc_sycl_traits_t<sycl::half> { static constexpr int datatype = CCV_16F; using type = float; };
template<> struct ccv_nnc_sycl_traits_t<ccv_nnc_sycl_bfloat16> { static constexpr int datatype = CCV_16BF; using type = float; };
template<> struct ccv_nnc_sycl_traits_t<float> { static constexpr int datatype = CCV_32F; using type = float; };
template<> struct ccv_nnc_sycl_traits_t<double> { static constexpr int datatype = CCV_64F; using type = double; };
template<> struct ccv_nnc_sycl_traits_t<int32_t> { static constexpr int datatype = CCV_32S; using type = int32_t; };
template<> struct ccv_nnc_sycl_traits_t<int64_t> { static constexpr int datatype = CCV_64S; using type = int64_t; };
template<> struct ccv_nnc_sycl_traits_t<uint8_t> { static constexpr int datatype = CCV_8U; using type = int32_t; };
template<> struct ccv_nnc_sycl_traits_t<int8_t> { static constexpr int datatype = 0; using type = int32_t; };
template<typename T> using ccv_nnc_sycl_compute_t = typename ccv_nnc_sycl_traits_t<T>::type;

template<typename T> struct ccv_nnc_sycl_type_t { using type = T; };

#define CCV_NNC_SYCL_FLOAT_TYPES sycl::half, float, ccv_nnc_sycl_bfloat16
#define CCV_NNC_SYCL_REAL_TYPES CCV_NNC_SYCL_FLOAT_TYPES, double
#define CCV_NNC_SYCL_ALL_TYPES CCV_NNC_SYCL_REAL_TYPES, int32_t, int64_t, uint8_t

// Calls f(ccv_nnc_sycl_type_t<T>()) with the T out of Ts that matches the data type. Returns what f returns (or
// CCV_NNC_EXEC_SUCCESS if that is void), and CCV_NNC_EXEC_INVALID if there is no match.
template<typename T, typename... Ts, typename F>
static inline int ccv_nnc_sycl_dispatch(const int datatype, F&& f)
{
	if (ccv_nnc_sycl_traits_t<T>::datatype == datatype)
	{
		if constexpr (std::is_void_v<decltype(f(ccv_nnc_sycl_type_t<T>()))>)
		{
			f(ccv_nnc_sycl_type_t<T>());
			return CCV_NNC_EXEC_SUCCESS;
		} else
			return f(ccv_nnc_sycl_type_t<T>());
	}
	if constexpr (sizeof...(Ts) > 0)
		return ccv_nnc_sycl_dispatch<Ts...>(datatype, std::forward<F>(f));
	else
		return CCV_NNC_EXEC_INVALID;
}

// MARK - Strided Views

enum {
	CCV_NNC_SYCL_MAX_DIM = 8
};

// The iteration space shared by N operands, innermost dimension first. Strides are in elements, 0 broadcasts. Dimensions of
// size 1 are dropped, and neighbors that every operand walks contiguously are merged, thus, most tensors end up with 1.
template<int N>
struct ccv_nnc_sycl_views_t {
	int nd;
	size_t count;
	int64_t dim[CCV_NNC_SYCL_MAX_DIM];
	int64_t stride[N][CCV_NNC_SYCL_MAX_DIM];
	bool contiguous(void) const
	{
		if (nd != 1)
			return false;
		for (int i = 0; i < N; i++)
			if (stride[i][0] != 1)
				return false;
		return true;
	}
};

// The strides of a tensor or a tensor view, outermost first (as in info.dim). Unlike ccv_nnc_tensor_get_stride these cannot
// overflow.
static inline void ccv_nnc_sycl_tensor_get_stride(const ccv_nnc_tensor_view_t* const tensor, int64_t stride[CCV_NNC_MAX_DIM_ALLOC])
{
	const int nd = ccv_nnc_tensor_nd(tensor->info.dim);
	int64_t cstride = 1;
	for (int i = nd - 1; i >= 0; i--)
	{
		stride[i] = CCV_IS_TENSOR_VIEW(tensor) ? tensor->stride[i] : cstride;
		cstride *= tensor->info.dim[i];
	}
}

// Build the views out of explicit dimensions and strides, both outermost first. Permute the strides for a transpose. Returns 0
// if more than CCV_NNC_SYCL_MAX_DIM dimensions are left after merging.
template<int N>
CCV_WARN_UNUSED(static inline int) ccv_nnc_sycl_views_from_stride(const int nd, const int64_t* const dim, const int64_t (&stride)[N][CCV_NNC_MAX_DIM_ALLOC], ccv_nnc_sycl_views_t<N>* const views)
{
	int64_t merged_dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t merged_stride[N][CCV_NNC_MAX_DIM_ALLOC];
	int i, j, k = 0;
	*views = ccv_nnc_sycl_views_t<N>();
	views->nd = 1;
	views->count = nd > 0 ? 1 : 0;
	for (i = 0; i < nd; i++)
		views->count *= dim[i];
	if (!views->count)
		return 1;
	for (i = 0; i < nd; i++)
	{
		if (dim[i] == 1)
			continue;
		bool merge = k > 0;
		for (j = 0; merge && j < N; j++)
			merge = merged_stride[j][k - 1] == stride[j][i] * dim[i];
		if (merge)
			merged_dim[k - 1] *= dim[i];
		else
			merged_dim[k++] = dim[i];
		for (j = 0; j < N; j++)
			merged_stride[j][k - 1] = stride[j][i];
	}
	if (k > CCV_NNC_SYCL_MAX_DIM)
		return 0;
	if (k == 0) // One element.
	{
		views->dim[0] = 1;
		for (j = 0; j < N; j++)
			views->stride[j][0] = 1;
		return 1;
	}
	views->nd = k;
	for (i = 0; i < k; i++)
	{
		views->dim[i] = merged_dim[k - 1 - i];
		for (j = 0; j < N; j++)
			views->stride[j][i] = merged_stride[j][k - 1 - i];
	}
	return 1;
}

// Build the views for tensors that broadcast against each other: shapes align at the last dimension, and a size of 1 repeats.
// Returns 0 if the shapes don't match, or if some tensors are empty and others are not: an empty tensor has no dimension and no
// memory, and must not repeat like a scalar. If all of them are empty, the count is 0. An output that is smaller than the iteration
// space gets stride 0 on that dimension, which is a reduction, hence, use ccv_nnc_sycl_views_is_broadcast to reject it for
// anything else.
template<int N>
CCV_WARN_UNUSED(static inline int) ccv_nnc_sycl_views(const ccv_nnc_tensor_view_t* const (&tensors)[N], ccv_nnc_sycl_views_t<N>* const views)
{
	int64_t dim[CCV_NNC_MAX_DIM_ALLOC];
	int64_t stride[N][CCV_NNC_MAX_DIM_ALLOC];
	int nds[N];
	int i, j, nd = 0;
	for (j = 0; j < N; j++)
	{
		nds[j] = ccv_nnc_tensor_nd(tensors[j]->info.dim);
		nd = ccv_max(nd, nds[j]);
	}
	for (j = 0; j < N; j++)
		if (nd > 0 && nds[j] == 0)
			return 0;
	for (i = 0; i < nd; i++)
		dim[i] = 1;
	for (j = 0; j < N; j++)
	{
		int64_t tensor_stride[CCV_NNC_MAX_DIM_ALLOC];
		ccv_nnc_sycl_tensor_get_stride(tensors[j], tensor_stride);
		const int offset = nd - nds[j];
		for (i = 0; i < offset; i++)
			stride[j][i] = 0;
		for (i = offset; i < nd; i++)
		{
			const int tensor_dim = tensors[j]->info.dim[i - offset];
			stride[j][i] = tensor_dim == 1 ? 0 : tensor_stride[i - offset];
			if (tensor_dim == 1)
				continue;
			if (dim[i] != 1 && dim[i] != tensor_dim)
				return 0;
			dim[i] = tensor_dim;
		}
	}
	return ccv_nnc_sycl_views_from_stride(nd, dim, stride, views);
}

// Whether operand i repeats, i.e. it has fewer elements than the iteration space.
template<int N>
CCV_WARN_UNUSED(static inline bool) ccv_nnc_sycl_views_is_broadcast(const ccv_nnc_sycl_views_t<N>& views, const int i)
{
	for (int j = 0; j < views.nd; j++)
		if (views.dim[j] > 1 && views.stride[i][j] == 0)
			return true;
	return false;
}

// MARK - Launch

// Every launch here has an explicit local size and rounds the global size up. A plain sycl::range leaves the local size to the
// driver, which can only pick 1 if the size is a prime number.
enum {
	CCV_NNC_SYCL_LOCAL_SIZE = 256,
	CCV_NNC_SYCL_VECTOR_SIZE = 4
};

static inline sycl::nd_range<1> ccv_nnc_sycl_nd_range(const size_t count)
{
	const size_t local_size = CCV_NNC_SYCL_LOCAL_SIZE;
	return sycl::nd_range<1>((count + local_size - 1) / local_size * local_size, local_size);
}

// The offset of element i for each of the N operands.
template<int N>
static inline void ccv_nnc_sycl_unravel(const int nd, const int64_t* const dim, const int64_t (*const stride)[CCV_NNC_SYCL_MAX_DIM], const size_t i, const bool is_32_bit, int64_t* const offset)
{
	for (int j = 0; j < N; j++)
		offset[j] = 0;
	// 64-bit divisions are emulated, avoid them when we can.
	if (is_32_bit)
	{
		uint32_t rest = (uint32_t)i;
		for (int k = 0; k < nd - 1; k++)
		{
			const uint32_t size = (uint32_t)dim[k];
			const uint32_t next = rest / size;
			for (int j = 0; j < N; j++)
				offset[j] += stride[j][k] * (int64_t)(rest - next * size);
			rest = next;
		}
		for (int j = 0; j < N; j++)
			offset[j] += stride[j][nd - 1] * (int64_t)rest;
	} else {
		size_t rest = i;
		for (int k = 0; k < nd - 1; k++)
		{
			const size_t next = rest / (size_t)dim[k];
			for (int j = 0; j < N; j++)
				offset[j] += stride[j][k] * (int64_t)(rest - next * (size_t)dim[k]);
			rest = next;
		}
		for (int j = 0; j < N; j++)
			offset[j] += stride[j][nd - 1] * (int64_t)rest;
	}
}

// Calls f(offset) for every element, offset[i] is where the element is in operand i.
template<int N, typename F>
static void ccv_nnc_sycl_for_each(sycl::queue& queue, const ccv_nnc_sycl_views_t<N>& views, const F f)
{
	const size_t count = views.count;
	if (!count)
		return;
	const bool is_32_bit = count <= UINT32_MAX;
	const ccv_nnc_sycl_views_t<N> v = views;
	queue.parallel_for(ccv_nnc_sycl_nd_range(count), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if (i >= count)
			return;
		int64_t offset[N];
		ccv_nnc_sycl_unravel<N>(v.nd, v.dim, v.stride, i, is_32_bit, offset);
		f((const int64_t*)offset);
	});
}

template<size_t SIZE> struct ccv_nnc_sycl_bits_t;
template<> struct ccv_nnc_sycl_bits_t<1> { using type = uint8_t; };
template<> struct ccv_nnc_sycl_bits_t<2> { using type = uint16_t; };
template<> struct ccv_nnc_sycl_bits_t<4> { using type = uint32_t; };
template<> struct ccv_nnc_sycl_bits_t<8> { using type = uint64_t; };

// Load / store CCV_NNC_SYCL_VECTOR_SIZE elements at once. Moving them as integers is what the compiler turns into one message.
template<typename T>
struct ccv_nnc_sycl_vector_t {
	using bits = typename ccv_nnc_sycl_bits_t<sizeof(T)>::type;
	using type = sycl::vec<bits, CCV_NNC_SYCL_VECTOR_SIZE>;
	static bool is_aligned(const T* const ptr)
	{
		return ((uintptr_t)ptr & (sizeof(type) - 1)) == 0;
	}
	static type load(const T* const ptr, const size_t i)
	{
		return ((const type*)ptr)[i];
	}
	static void store(T* const ptr, const size_t i, const type& v)
	{
		((type*)ptr)[i] = v;
	}
	// From views of ccv_nnc_sycl_views_vectorize.
	static type load(const T* const ptr, const int64_t offset, const bool repeat)
	{
		if (repeat)
			return type(((const bits*)ptr)[offset]);
		return ((const type*)ptr)[offset];
	}
	static ccv_nnc_sycl_compute_t<T> get(const type& v, const int i)
	{
		const bits x = v[i];
		return (ccv_nnc_sycl_compute_t<T>)sycl::bit_cast<T>(x);
	}
	template<typename C>
	static void set(type& v, const int i, const C x)
	{
		v[i] = sycl::bit_cast<bits>((T)(ccv_nnc_sycl_compute_t<T>)x);
	}
};

// Whether each work-item can take CCV_NNC_SYCL_VECTOR_SIZE elements along the innermost dimension. In the new views, an operand
// that walks the innermost dimension counts in vectors, and one that repeats along it still counts in elements.
template<int N>
CCV_WARN_UNUSED(static inline bool) ccv_nnc_sycl_views_vectorize(const ccv_nnc_sycl_views_t<N>& views, ccv_nnc_sycl_views_t<N>* const vectors)
{
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	if (!views.count || views.dim[0] % V != 0)
		return false;
	*vectors = views;
	vectors->count /= V;
	vectors->dim[0] /= V;
	for (int i = 0; i < N; i++)
	{
		if (views.stride[i][0] == 0)
			continue;
		if (views.stride[i][0] != 1)
			return false;
		for (int j = 1; j < views.nd; j++)
		{
			if (views.stride[i][j] % V != 0)
				return false;
			vectors->stride[i][j] /= V;
		}
	}
	return true;
}

// b = op(a). views are over {a, b}. op takes and returns ccv_nnc_sycl_compute_t. a and b can be the same memory.
template<typename A, typename B, typename Op>
static void ccv_nnc_sycl_unary(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const A* const a, B* const b, const Op op)
{
	using vector_a = ccv_nnc_sycl_vector_t<A>;
	using vector_b = ccv_nnc_sycl_vector_t<B>;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	if (!views.count)
		return;
	const bool is_aligned = vector_a::is_aligned(a) && vector_b::is_aligned(b);
	if (!views.contiguous() || !is_aligned)
	{
		ccv_nnc_sycl_views_t<2> vectors;
		if (is_aligned && ccv_nnc_sycl_views_vectorize(views, &vectors) && vectors.stride[1][0] == 1)
		{
			const bool repeat_a = vectors.stride[0][0] == 0;
			ccv_nnc_sycl_for_each(queue, vectors, [=](const int64_t* const offset) {
				const typename vector_a::type va = vector_a::load(a, offset[0], repeat_a);
				typename vector_b::type vb;
				for (int j = 0; j < V; j++)
					vector_b::set(vb, j, op(vector_a::get(va, j)));
				vector_b::store(b, offset[1], vb);
			});
			return;
		}
		ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
			b[offset[1]] = (B)(ccv_nnc_sycl_compute_t<B>)op((ccv_nnc_sycl_compute_t<A>)a[offset[0]]);
		});
		return;
	}
	const size_t count = views.count;
	queue.parallel_for(ccv_nnc_sycl_nd_range((count + V - 1) / V), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if ((i + 1) * V <= count)
		{
			const typename vector_a::type va = vector_a::load(a, i);
			typename vector_b::type vb;
			for (int j = 0; j < V; j++)
				vector_b::set(vb, j, op(vector_a::get(va, j)));
			vector_b::store(b, i, vb);
		} else
			for (size_t j = i * V; j < count; j++)
				b[j] = (B)(ccv_nnc_sycl_compute_t<B>)op((ccv_nnc_sycl_compute_t<A>)a[j]);
	});
}

// b = a, bit by bit, for any data type. views are over {a, b}. Use this to make a strided tensor dense, or for anything else that
// only changes where the elements are.
void ccv_nnc_sycl_move(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const void* const a, void* const b, const size_t datatype_size);

// c = op(a, b), either input can broadcast. views are over {a, b, c}. c can be the same memory as an input that doesn't
// broadcast.
template<typename A, typename B, typename C, typename Op>
static void ccv_nnc_sycl_binary(sycl::queue& queue, const ccv_nnc_sycl_views_t<3>& views, const A* const a, const B* const b, C* const c, const Op op)
{
	using vector_a = ccv_nnc_sycl_vector_t<A>;
	using vector_b = ccv_nnc_sycl_vector_t<B>;
	using vector_c = ccv_nnc_sycl_vector_t<C>;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	if (!views.count)
		return;
	const bool is_aligned = vector_a::is_aligned(a) && vector_b::is_aligned(b) && vector_c::is_aligned(c);
	if (!views.contiguous() || !is_aligned)
	{
		ccv_nnc_sycl_views_t<3> vectors;
		if (is_aligned && ccv_nnc_sycl_views_vectorize(views, &vectors) && vectors.stride[2][0] == 1)
		{
			const bool repeat_a = vectors.stride[0][0] == 0;
			const bool repeat_b = vectors.stride[1][0] == 0;
			ccv_nnc_sycl_for_each(queue, vectors, [=](const int64_t* const offset) {
				const typename vector_a::type va = vector_a::load(a, offset[0], repeat_a);
				const typename vector_b::type vb = vector_b::load(b, offset[1], repeat_b);
				typename vector_c::type vc;
				for (int j = 0; j < V; j++)
					vector_c::set(vc, j, op(vector_a::get(va, j), vector_b::get(vb, j)));
				vector_c::store(c, offset[2], vc);
			});
			return;
		}
		ccv_nnc_sycl_for_each(queue, views, [=](const int64_t* const offset) {
			c[offset[2]] = (C)(ccv_nnc_sycl_compute_t<C>)op((ccv_nnc_sycl_compute_t<A>)a[offset[0]], (ccv_nnc_sycl_compute_t<B>)b[offset[1]]);
		});
		return;
	}
	const size_t count = views.count;
	queue.parallel_for(ccv_nnc_sycl_nd_range((count + V - 1) / V), [=](sycl::nd_item<1> item) {
		const size_t i = item.get_global_id(0);
		if ((i + 1) * V <= count)
		{
			const typename vector_a::type va = vector_a::load(a, i);
			const typename vector_b::type vb = vector_b::load(b, i);
			typename vector_c::type vc;
			for (int j = 0; j < V; j++)
				vector_c::set(vc, j, op(vector_a::get(va, j), vector_b::get(vb, j)));
			vector_c::store(c, i, vc);
		} else
			for (size_t j = i * V; j < count; j++)
				c[j] = (C)(ccv_nnc_sycl_compute_t<C>)op((ccv_nnc_sycl_compute_t<A>)a[j], (ccv_nnc_sycl_compute_t<B>)b[j]);
	});
}

// MARK - Walk

// The end of what a kernel touched is still in the L3 cache (18 MB on a B60) when the next one starts. If that takes the same tensor from the end
// to the beginning, it doesn't have to read this part from memory, and if both work in place, it isn't even written in between. Measured for 64 MB:
// 262 us in place of 338. Only the order of the work-groups changes, the results are the same either way.

// Whether the next kernel should start at the end, and remembers what it touches: call it once for each launch, with its large operands. bytes is
// about how much it reads and writes, nothing is done for small ones, which are in the cache anyway.
CCV_WARN_UNUSED(bool) ccv_nnc_sycl_walk_back(const std::initializer_list<const void*> operands, const size_t bytes);

// The same as ccv_nnc_sycl_unravel for less than 2^31 elements and offsets: no divisions and no 64-bit multiplications.
template<int N>
struct ccv_nnc_sycl_index_t {
	int nd;
	uint32_t dim[CCV_NNC_SYCL_MAX_DIM];
	uint32_t magic[CCV_NNC_SYCL_MAX_DIM];
	uint32_t shift[CCV_NNC_SYCL_MAX_DIM];
	int32_t stride[N][CCV_NNC_SYCL_MAX_DIM];
	// x / dim is (x * magic) >> (32 + shift), with magic = ceil(2^(31 + bits) / dim) and 2^bits >= dim. That is exact for x < 2^31 and dim > 1.
	CCV_WARN_UNUSED(bool) init(const ccv_nnc_sycl_views_t<N>& views)
	{
		if (views.count > INT32_MAX)
			return false;
		nd = 0;
		int64_t most[N] = {};
		for (int i = 0; i < views.nd; i++)
		{
			if (views.dim[i] == 1 && (nd > 0 || i < views.nd - 1)) // Can be left after vectorizing.
				continue;
			uint32_t bits = 1;
			while (((int64_t)1 << bits) < views.dim[i])
				bits++;
			dim[nd] = (uint32_t)views.dim[i];
			magic[nd] = (uint32_t)((((uint64_t)1 << (31 + bits)) + views.dim[i] - 1) / views.dim[i]);
			shift[nd] = bits - 1;
			for (int j = 0; j < N; j++)
			{
				if (views.stride[j][i] < 0 || views.stride[j][i] > INT32_MAX)
					return false;
				most[j] += (views.dim[i] - 1) * views.stride[j][i];
				if (most[j] > INT32_MAX)
					return false;
				stride[j][nd] = (int32_t)views.stride[j][i];
			}
			nd++;
		}
		return true;
	}
	void operator()(const uint32_t i, int64_t* const offset) const
	{
		uint32_t rest = i;
		int32_t x[N] = {};
		const auto step = [&](const int k) {
			const uint32_t next = sycl::mul_hi(rest, magic[k]) >> shift[k];
			const int32_t at = (int32_t)(rest - next * dim[k]);
			for (int j = 0; j < N; j++)
				x[j] += at * stride[j][k];
			rest = next;
		};
		if (nd > 1)
			step(0);
		if (nd > 2)
			step(1);
		for (int k = 2; k < nd - 1; k++)
			step(k);
		for (int j = 0; j < N; j++)
			offset[j] = x[j] + (int32_t)rest * stride[j][nd - 1];
	}
};

// ccv_nnc_sycl_for_each in either direction.
template<int N, typename F>
static void ccv_nnc_sycl_walk_each(sycl::queue& queue, const ccv_nnc_sycl_views_t<N>& views, const bool back, const F f)
{
	const size_t count = views.count;
	if (!count)
		return;
	const sycl::nd_range<1> range = ccv_nnc_sycl_nd_range(count);
	const size_t last = range.get_group_range()[0] - 1;
	ccv_nnc_sycl_index_t<N> index;
	if (index.init(views))
	{
		queue.parallel_for(range, [=](sycl::nd_item<1> item) {
			const uint32_t group = (uint32_t)(back ? last - item.get_group(0) : item.get_group(0));
			const uint32_t i = group * CCV_NNC_SYCL_LOCAL_SIZE + (uint32_t)item.get_local_id(0);
			if (i >= (uint32_t)count)
				return;
			int64_t offset[N];
			index(i, offset);
			f((const int64_t*)offset);
		});
		return;
	}
	const bool is_32_bit = count <= UINT32_MAX;
	const ccv_nnc_sycl_views_t<N> v = views;
	queue.parallel_for(range, [=](sycl::nd_item<1> item) {
		const size_t i = (back ? last - item.get_group(0) : item.get_group(0)) * CCV_NNC_SYCL_LOCAL_SIZE + item.get_local_id(0);
		if (i >= count)
			return;
		int64_t offset[N];
		ccv_nnc_sycl_unravel<N>(v.nd, v.dim, v.stride, i, is_32_bit, offset);
		f((const int64_t*)offset);
	});
}

// ccv_nnc_sycl_unary, but it picks the direction.
template<typename A, typename B, typename Op>
static void ccv_nnc_sycl_walk_unary(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const A* const a, B* const b, const Op op)
{
	using vector_a = ccv_nnc_sycl_vector_t<A>;
	using vector_b = ccv_nnc_sycl_vector_t<B>;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	if (!views.count)
		return;
	const bool is_aligned = vector_a::is_aligned(a) && vector_b::is_aligned(b);
	const bool back = ccv_nnc_sycl_walk_back({ b, a }, views.count * (sizeof(A) + sizeof(B)));
	if (views.contiguous() && is_aligned)
	{
		const size_t count = views.count;
		const sycl::nd_range<1> range = ccv_nnc_sycl_nd_range((count + V - 1) / V);
		const size_t last = range.get_group_range()[0] - 1;
		queue.parallel_for(range, [=](sycl::nd_item<1> item) {
			const size_t i = (back ? last - item.get_group(0) : item.get_group(0)) * CCV_NNC_SYCL_LOCAL_SIZE + item.get_local_id(0);
			if ((i + 1) * V <= count)
			{
				const typename vector_a::type va = vector_a::load(a, i);
				typename vector_b::type vb;
				for (int j = 0; j < V; j++)
					vector_b::set(vb, j, op(vector_a::get(va, j)));
				vector_b::store(b, i, vb);
			} else
				for (size_t j = i * V; j < count; j++)
					b[j] = (B)(ccv_nnc_sycl_compute_t<B>)op((ccv_nnc_sycl_compute_t<A>)a[j]);
		});
		return;
	}
	ccv_nnc_sycl_views_t<2> vectors;
	if (is_aligned && ccv_nnc_sycl_views_vectorize(views, &vectors) && vectors.stride[1][0] == 1)
	{
		const bool repeat_a = vectors.stride[0][0] == 0;
		ccv_nnc_sycl_walk_each(queue, vectors, back, [=](const int64_t* const offset) {
			const typename vector_a::type va = vector_a::load(a, offset[0], repeat_a);
			typename vector_b::type vb;
			for (int j = 0; j < V; j++)
				vector_b::set(vb, j, op(vector_a::get(va, j)));
			vector_b::store(b, offset[1], vb);
		});
		return;
	}
	ccv_nnc_sycl_walk_each(queue, views, back, [=](const int64_t* const offset) {
		b[offset[1]] = (B)(ccv_nnc_sycl_compute_t<B>)op((ccv_nnc_sycl_compute_t<A>)a[offset[0]]);
	});
}

// ccv_nnc_sycl_binary, but it picks the direction.
template<typename A, typename B, typename C, typename Op>
static void ccv_nnc_sycl_walk_binary(sycl::queue& queue, const ccv_nnc_sycl_views_t<3>& views, const A* const a, const B* const b, C* const c, const Op op)
{
	using vector_a = ccv_nnc_sycl_vector_t<A>;
	using vector_b = ccv_nnc_sycl_vector_t<B>;
	using vector_c = ccv_nnc_sycl_vector_t<C>;
	constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	if (!views.count)
		return;
	const bool is_aligned = vector_a::is_aligned(a) && vector_b::is_aligned(b) && vector_c::is_aligned(c);
	// An input that repeats is small, and its place in the cache doesn't matter.
	const bool back = ccv_nnc_sycl_walk_back({ c, ccv_nnc_sycl_views_is_broadcast(views, 0) ? 0 : (const void*)a, ccv_nnc_sycl_views_is_broadcast(views, 1) ? 0 : (const void*)b }, views.count * (sizeof(A) + sizeof(B) + sizeof(C)));
	if (views.contiguous() && is_aligned)
	{
		const size_t count = views.count;
		const sycl::nd_range<1> range = ccv_nnc_sycl_nd_range((count + V - 1) / V);
		const size_t last = range.get_group_range()[0] - 1;
		queue.parallel_for(range, [=](sycl::nd_item<1> item) {
			const size_t i = (back ? last - item.get_group(0) : item.get_group(0)) * CCV_NNC_SYCL_LOCAL_SIZE + item.get_local_id(0);
			if ((i + 1) * V <= count)
			{
				const typename vector_a::type va = vector_a::load(a, i);
				const typename vector_b::type vb = vector_b::load(b, i);
				typename vector_c::type vc;
				for (int j = 0; j < V; j++)
					vector_c::set(vc, j, op(vector_a::get(va, j), vector_b::get(vb, j)));
				vector_c::store(c, i, vc);
			} else
				for (size_t j = i * V; j < count; j++)
					c[j] = (C)(ccv_nnc_sycl_compute_t<C>)op((ccv_nnc_sycl_compute_t<A>)a[j], (ccv_nnc_sycl_compute_t<B>)b[j]);
		});
		return;
	}
	ccv_nnc_sycl_views_t<3> vectors;
	if (is_aligned && ccv_nnc_sycl_views_vectorize(views, &vectors) && vectors.stride[2][0] == 1)
	{
		const bool repeat_a = vectors.stride[0][0] == 0;
		const bool repeat_b = vectors.stride[1][0] == 0;
		ccv_nnc_sycl_walk_each(queue, vectors, back, [=](const int64_t* const offset) {
			const typename vector_a::type va = vector_a::load(a, offset[0], repeat_a);
			const typename vector_b::type vb = vector_b::load(b, offset[1], repeat_b);
			typename vector_c::type vc;
			for (int j = 0; j < V; j++)
				vector_c::set(vc, j, op(vector_a::get(va, j), vector_b::get(vb, j)));
			vector_c::store(c, offset[2], vc);
		});
		return;
	}
	ccv_nnc_sycl_walk_each(queue, views, back, [=](const int64_t* const offset) {
		c[offset[2]] = (C)(ccv_nnc_sycl_compute_t<C>)op((ccv_nnc_sycl_compute_t<A>)a[offset[0]], (ccv_nnc_sycl_compute_t<B>)b[offset[1]]);
	});
}

// MARK - Reduction

// b = reduce(a). views are over {a, b}, the dimensions that b repeats are the ones to reduce. Op describes the reduction:
//
// struct mean_t {
//     using type = float; // The accumulator.
//     using combine = sycl::plus<float>; // Has to have a sycl::known_identity.
//     static float load(const float x) { return x; } // From ccv_nnc_sycl_compute_t<A>.
//     static float store(const float x, const size_t count) { return x / count; } // To ccv_nnc_sycl_compute_t<B>.
// };
//
// Each work-group reduces up to CCV_NNC_SYCL_REDUCE_GROUP_COUNT elements. If that doesn't cover the reduction, the partial
// results go to the workspace, and are reduced again.
enum {
	CCV_NNC_SYCL_REDUCE_SMALL_COUNT = 64,
	CCV_NNC_SYCL_REDUCE_GROUP_COUNT = CCV_NNC_SYCL_LOCAL_SIZE * 64
};

template<typename Op>
struct ccv_nnc_sycl_reduce_partial_t {
	using type = typename Op::type;
	using combine = typename Op::combine;
	using next = ccv_nnc_sycl_reduce_partial_t<Op>;
	static type load(const type x) { return x; }
	static auto store(const type x, const size_t count) { return Op::store(x, count); }
};
template<typename Op> struct ccv_nnc_sycl_reduce_next_t { using type = ccv_nnc_sycl_reduce_partial_t<Op>; };
template<typename Op> struct ccv_nnc_sycl_reduce_next_t<ccv_nnc_sycl_reduce_partial_t<Op>> { using type = ccv_nnc_sycl_reduce_partial_t<Op>; };

struct ccv_nnc_sycl_reduce_dims_t {
	int keep_nd;
	int reduce_nd;
	size_t keep_count;
	size_t reduce_count;
	int64_t keep_dim[CCV_NNC_SYCL_MAX_DIM];
	int64_t keep_stride[2][CCV_NNC_SYCL_MAX_DIM];
	int64_t reduce_dim[CCV_NNC_SYCL_MAX_DIM];
	int64_t reduce_stride[1][CCV_NNC_SYCL_MAX_DIM];
};

static inline ccv_nnc_sycl_reduce_dims_t ccv_nnc_sycl_reduce_dims(const ccv_nnc_sycl_views_t<2>& views)
{
	ccv_nnc_sycl_reduce_dims_t dims = {};
	dims.keep_count = dims.reduce_count = 1;
	for (int i = 0; i < views.nd; i++)
		if (views.stride[1][i] == 0)
		{
			dims.reduce_dim[dims.reduce_nd] = views.dim[i];
			dims.reduce_stride[0][dims.reduce_nd++] = views.stride[0][i];
			dims.reduce_count *= views.dim[i];
		} else {
			dims.keep_dim[dims.keep_nd] = views.dim[i];
			dims.keep_stride[0][dims.keep_nd] = views.stride[0][i];
			dims.keep_stride[1][dims.keep_nd++] = views.stride[1][i];
			dims.keep_count *= views.dim[i];
		}
	if (!dims.reduce_nd)
		dims.reduce_dim[dims.reduce_nd++] = 1;
	if (!dims.keep_nd)
		dims.keep_dim[dims.keep_nd++] = 1;
	return dims;
}

template<typename Op>
CCV_WARN_UNUSED(static inline size_t) ccv_nnc_sycl_reduce_workspace_size(const ccv_nnc_sycl_views_t<2>& views)
{
	if (!views.count)
		return 0;
	const ccv_nnc_sycl_reduce_dims_t dims = ccv_nnc_sycl_reduce_dims(views);
	size_t size = 0;
	size_t reduce_count = dims.reduce_count;
	while (reduce_count > CCV_NNC_SYCL_REDUCE_GROUP_COUNT)
	{
		reduce_count = (reduce_count + CCV_NNC_SYCL_REDUCE_GROUP_COUNT - 1) / CCV_NNC_SYCL_REDUCE_GROUP_COUNT;
		size += (dims.keep_count * reduce_count * sizeof(typename Op::type) + 127) & ~(size_t)127;
	}
	return size;
}

template<typename Op, bool CONTIGUOUS, typename A, typename B>
static void ccv_nnc_sycl_reduce_launch(sycl::queue& queue, const ccv_nnc_sycl_reduce_dims_t& reduce_dims, const size_t total_count, const A* const a, B* const b, typename Op::type* const partial)
{
	using type = typename Op::type;
	using combine = typename Op::combine;
	const ccv_nnc_sycl_reduce_dims_t dims = reduce_dims;
	const bool is_32_bit = dims.keep_count <= UINT32_MAX && dims.reduce_count <= UINT32_MAX;
	const auto keep_offset = [=](const size_t i, int64_t* const offset) {
		if constexpr (CONTIGUOUS)
			offset[0] = (int64_t)(i * dims.reduce_count), offset[1] = (int64_t)i;
		else
			ccv_nnc_sycl_unravel<2>(dims.keep_nd, dims.keep_dim, dims.keep_stride, i, is_32_bit, offset);
	};
	const auto load = [=](const int64_t offset, const size_t i) {
		int64_t reduce_offset;
		if constexpr (CONTIGUOUS)
			reduce_offset = (int64_t)i;
		else
			ccv_nnc_sycl_unravel<1>(dims.reduce_nd, dims.reduce_dim, dims.reduce_stride, i, is_32_bit, &reduce_offset);
		if constexpr (std::is_same_v<A, type>)
			return (type)Op::load(a[offset + reduce_offset]);
		else
			return (type)Op::load((ccv_nnc_sycl_compute_t<A>)a[offset + reduce_offset]);
	};
	if (dims.reduce_count <= CCV_NNC_SYCL_REDUCE_SMALL_COUNT) // One work-item each.
	{
		queue.parallel_for(ccv_nnc_sycl_nd_range(dims.keep_count), [=](sycl::nd_item<1> item) {
			const size_t i = item.get_global_id(0);
			if (i >= dims.keep_count)
				return;
			int64_t offset[2];
			keep_offset(i, offset);
			type x = sycl::known_identity_v<combine, type>;
			for (size_t j = 0; j < dims.reduce_count; j++)
				x = combine()(x, load(offset[0], j));
			b[offset[1]] = (B)(ccv_nnc_sycl_compute_t<B>)Op::store(x, total_count);
		});
		return;
	}
	const size_t local_size = CCV_NNC_SYCL_LOCAL_SIZE;
	const size_t group_count = (dims.reduce_count + CCV_NNC_SYCL_REDUCE_GROUP_COUNT - 1) / CCV_NNC_SYCL_REDUCE_GROUP_COUNT;
	queue.parallel_for(sycl::nd_range<1>(dims.keep_count * group_count * local_size, local_size), [=](sycl::nd_item<1> item) {
		const size_t group_id = item.get_group(0);
		const size_t i = group_id / group_count;
		const size_t begin = (group_id - i * group_count) * CCV_NNC_SYCL_REDUCE_GROUP_COUNT;
		const size_t end = sycl::min(begin + CCV_NNC_SYCL_REDUCE_GROUP_COUNT, dims.reduce_count);
		int64_t offset[2];
		keep_offset(i, offset);
		type x = sycl::known_identity_v<combine, type>;
		for (size_t j = begin + item.get_local_id(0); j < end; j += local_size)
			x = combine()(x, load(offset[0], j));
		x = sycl::reduce_over_group(item.get_group(), x, combine());
		if (item.get_local_id(0) != 0)
			return;
		if (group_count == 1)
			b[offset[1]] = (B)(ccv_nnc_sycl_compute_t<B>)Op::store(x, total_count);
		else
			partial[group_id] = x;
	});
}

template<typename Op, typename A, typename B>
static void ccv_nnc_sycl_reduce(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const A* const a, B* const b, void* const workspace, const size_t total_count = 0)
{
	using type = typename Op::type;
	if (!views.count)
		return;
	const ccv_nnc_sycl_reduce_dims_t dims = ccv_nnc_sycl_reduce_dims(views);
	const size_t count = total_count ? total_count : dims.reduce_count;
	const size_t group_count = (dims.reduce_count + CCV_NNC_SYCL_REDUCE_GROUP_COUNT - 1) / CCV_NNC_SYCL_REDUCE_GROUP_COUNT;
	if (group_count > 1 && !workspace)
		throw std::invalid_argument("this reduction needs a workspace");
	type* const partial = (type*)workspace;
	if (dims.reduce_nd == 1 && dims.reduce_stride[0][0] == 1 && dims.keep_nd == 1 && (dims.keep_count == 1 || (dims.keep_stride[0][0] == dims.reduce_dim[0] && dims.keep_stride[1][0] == 1)))
		ccv_nnc_sycl_reduce_launch<Op, true>(queue, dims, count, a, b, partial);
	else
		ccv_nnc_sycl_reduce_launch<Op, false>(queue, dims, count, a, b, partial);
	if (group_count == 1)
		return;
	// The partial results are group_count consecutive values per output.
	ccv_nnc_sycl_views_t<2> next = {};
	next.nd = 1;
	next.count = dims.keep_count * group_count;
	next.dim[0] = group_count;
	next.stride[0][0] = 1;
	int64_t stride = group_count;
	for (int i = 0; i < dims.keep_nd && dims.keep_count > 1; i++)
	{
		next.dim[next.nd] = dims.keep_dim[i];
		next.stride[0][next.nd] = stride;
		next.stride[1][next.nd++] = dims.keep_stride[1][i];
		stride *= dims.keep_dim[i];
	}
	const size_t partial_size = (next.count * sizeof(type) + 127) & ~(size_t)127;
	ccv_nnc_sycl_reduce<typename ccv_nnc_sycl_reduce_next_t<Op>::type>(queue, next, (const type*)partial, b, (uint8_t*)workspace + partial_size, count);
}

// MARK - Quantized Weights

// A weight tensor can be dense, palettized or row-wise int8. Reserve ccv_nnc_sycl_dense_workspace_size in the workspace, then
// ccv_nnc_sycl_dense_data gives the dense values: the tensor itself, or decoded into the workspace in stream order.
CCV_WARN_UNUSED(static inline int) ccv_nnc_sycl_dense_datatype(const ccv_nnc_tensor_param_t params)
{
	return CCV_GET_DATA_TYPE(params.datatype) == CCV_QX ? (params.datatype & 0xff) << 12 : params.datatype;
}

CCV_WARN_UNUSED(static inline size_t) ccv_nnc_sycl_dense_workspace_size(const ccv_nnc_tensor_param_t params)
{
	return CCV_GET_DATA_TYPE(params.datatype) == CCV_QX ? ccv_nnc_compat_qx_dense_data_size(params) : 0;
}

// Throws if the format is not supported.
void ccv_nnc_sycl_decode_qx(const void* const input, const ccv_nnc_tensor_param_t params, void* const output, ccv_nnc_stream_context_t* const stream_context);

// The int8 codes of a packed row-wise tensor, then, from the next multiple of 128 bytes on, the scale of each row. Throws too. With
// CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, these are the codes as they are stored, of W R. See below.
void ccv_nnc_sycl_unpack_8i_rowwise_x(const void* const input, const ccv_nnc_tensor_param_t params, void* const output, ccv_nnc_stream_context_t* const stream_context);

CCV_WARN_UNUSED(static inline const uint8_t*) ccv_nnc_sycl_dense_data(const ccv_nnc_tensor_t* const tensor, void* const workspace, ccv_nnc_stream_context_t* const stream_context)
{
	if (CCV_GET_DATA_TYPE(tensor->info.datatype) != CCV_QX)
		return tensor->data.u8;
	ccv_nnc_sycl_decode_qx(tensor->data.u8, tensor->info, workspace, stream_context);
	return (const uint8_t*)workspace;
}

// MARK - Hadamard

// With CCV_NNC_QX_8I_ROWWISE_HADAMARD_256, a tensor has the codes of W R rather than of W. For every 256 columns, R is the Kronecker
// product H x H x H x H / 16, where H is 4x4, and 1 except for -1 on the anti-diagonal. R is symmetric and its own inverse. Thus, either
// rotate what is stored once more to get W (ccv_nnc_sycl_decode_qx does), or leave it, and rotate the other side: a W^T = (a R) (W R)^T.
enum {
	CCV_NNC_SYCL_HADAMARD_SIZE = 256,
	CCV_NNC_SYCL_HADAMARD_SUB_GROUP_SIZE = 16 // Work-item i has 16 consecutive values, from i * 16 on.
};

template<typename T>
static inline void ccv_nnc_sycl_hadamard_4(T* const v, const int stride)
{
	const T ab = v[0] + v[stride], a_b = v[0] - v[stride];
	const T cd = v[stride * 2] + v[stride * 3], c_d = v[stride * 2] - v[stride * 3];
	v[0] = ab + c_d;
	v[stride] = ab - c_d;
	v[stride * 2] = cd + a_b;
	v[stride * 3] = cd - a_b;
}

// Rotates the 256 values of a sub-group, without the factor of 1 / 16. Integers of 8 bits stay exact in FP32.
template<typename T>
static inline void ccv_nnc_sycl_hadamard_256(const sycl::sub_group& sub_group, T (&v)[CCV_NNC_SYCL_HADAMARD_SIZE / CCV_NNC_SYCL_HADAMARD_SUB_GROUP_SIZE])
{
	for (int i = 0; i < 16; i += 4)
		ccv_nnc_sycl_hadamard_4(v + i, 1);
	for (int i = 0; i < 4; i++)
		ccv_nnc_sycl_hadamard_4(v + i, 4);
	// The same between the work-items, bits 0 and 1 of the id first, then 2 and 3.
	for (int mask = 1; mask < 16; mask *= 4)
		for (int i = 0; i < 16; i++)
		{
			const T other = sycl::permute_group_by_xor(sub_group, v[i], mask);
			const T difference = v[i] - other;
			v[i] = v[i] + other + sycl::permute_group_by_xor(sub_group, difference, mask * 2);
		}
}

// b = a R. views are over the blocks of 256 values in {a, b}. The values of a block are a_stride elements apart in a, and contiguous in b.
// Throws for any data type other than FP32, FP16 and BF16.
void ccv_nnc_sycl_hadamard_256_launch(sycl::queue& queue, const ccv_nnc_sycl_views_t<2>& views, const int datatype, const void* const a, const int64_t a_stride, void* const b);

// MARK - Weight Cache

// Weights that are decoded, or in the layout that a primitive prefers. To prepare them takes about as long as some of the kernels that
// use them, thus, they stay on the device for the next command. See ccv_nnc_compat_sycl.cpp for what makes sure that they are current.
// Keep this until everything that uses the data is submitted to the stream.
struct ccv_nnc_sycl_weight_t {
	ccv_nnc_sycl_weight_t() : copy(0), is_new(false) {}
	ccv_nnc_sycl_weight_t(ccv_nnc_sycl_weight_t&& other) : copy(other.copy), is_new(other.is_new) { other.copy = 0; }
	ccv_nnc_sycl_weight_t& operator=(ccv_nnc_sycl_weight_t&& other) { std::swap(copy, other.copy); std::swap(is_new, other.is_new); return *this; }
	~ccv_nnc_sycl_weight_t();
	// Where the prepared weights are, size bytes. 0 if they are not in the cache, prepare them in the workspace then. The key is
	// everything that they depend on, apart from the values in source: two commands with the same key would prepare the same.
	uint8_t* find(const ccv_nnc_stream_context_t* const stream_context, const void* const source, const std::string& key, const size_t size);
	// Whether there is only space for them so far. Submit what prepares them to this stream, and then call set_ready.
	bool is_empty(void) const { return is_new; }
	void set_ready(const ccv_nnc_stream_context_t* const stream_context);
private:
	struct ccv_nnc_sycl_copy_t* copy;
	bool is_new;
};

CCV_WARN_UNUSED(static inline std::string) ccv_nnc_sycl_weight_key(const char* const name, const ccv_nnc_tensor_param_t params, const void* const data = 0, const size_t size = 0)
{
	int values[3 + CCV_NNC_MAX_DIM_ALLOC] = { params.format, params.datatype, params.reserved };
	const int nd = ccv_nnc_tensor_nd(params.dim);
	for (int i = 0; i < nd; i++)
		values[i + 3] = params.dim[i];
	std::string key(name);
	key.append((const char*)values, sizeof(values));
	if (size)
		key.append((const char*)data, size);
	return key;
}

// MARK - oneDNN

#ifdef HAVE_ONEDNN
CCV_WARN_UNUSED(static inline dnnl::memory::data_type) ccv_nnc_sycl_dnnl_datatype(const int datatype)
{
	switch (datatype)
	{
		case CCV_16F:
			return dnnl::memory::data_type::f16;
		case CCV_16BF:
			return dnnl::memory::data_type::bf16;
		case CCV_32F:
			return dnnl::memory::data_type::f32;
		case CCV_64F:
			return dnnl::memory::data_type::f64;
		case CCV_32S:
			return dnnl::memory::data_type::s32;
		case CCV_8U:
			return dnnl::memory::data_type::u8;
	}
	return dnnl::memory::data_type::undef;
}

// Attributes with the scratchpad in our hands. Otherwise oneDNN allocates it, outside of the memory accounting in cumalloc.
CCV_WARN_UNUSED(static inline dnnl::primitive_attr) ccv_nnc_sycl_dnnl_attr(void)
{
	dnnl::primitive_attr attr;
	attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
	return attr;
}

// For matrix multiplications: without this, some of the kernels split k over threads that add up in any order, and the last bits are
// different each time. That is not worse, but the same seed should give the same image.
CCV_WARN_UNUSED(static inline dnnl::primitive_attr) ccv_nnc_sycl_dnnl_matmul_attr(void)
{
	dnnl::primitive_attr attr = ccv_nnc_sycl_dnnl_attr();
	attr.set_deterministic(true);
	return attr;
}

// Moves the primitive descriptor to the first implementation that is not a reference one (these are correct, but can be 1000
// times slower, and nothing else would tell). Create it with allow_empty = true. Returns 0 if there is none.
template<typename PD>
CCV_WARN_UNUSED(static inline int) ccv_nnc_sycl_dnnl_select(PD& pd)
{
	if (!pd)
		return 0;
	do {
		if (!strstr(pd.impl_info_str(), "ref"))
			return 1;
	} while (pd.next_impl());
	return 0;
}

CCV_WARN_UNUSED(static inline dnnl::memory) ccv_nnc_sycl_dnnl_memory(const dnnl::memory::desc& desc, const void* const data, const ccv_nnc_stream_context_t* const stream_context)
{
	return dnnl::sycl_interop::make_memory(desc, ccv_nnc_stream_context_get_dnnl_engine(stream_context), dnnl::sycl_interop::memory_kind::usm, (void*)data);
}

// Submits the primitive. scratchpad needs pd.scratchpad_desc().get_size() bytes, 0 if that is 0.
template<typename P>
static inline void ccv_nnc_sycl_dnnl_execute(const typename P::primitive_desc& pd, std::unordered_map<int, dnnl::memory> args, void* const scratchpad, const ccv_nnc_stream_context_t* const stream_context)
{
	const dnnl::memory::desc scratchpad_desc = pd.scratchpad_desc();
	if (scratchpad_desc.get_size() > 0)
	{
		if (!scratchpad)
			throw std::invalid_argument("this primitive needs a scratchpad");
		args.insert({DNNL_ARG_SCRATCHPAD, ccv_nnc_sycl_dnnl_memory(scratchpad_desc, scratchpad, stream_context)});
	}
	(void)dnnl::sycl_interop::execute(P(pd), ccv_nnc_stream_context_get_dnnl_stream(stream_context), args);
}
#endif

#endif
