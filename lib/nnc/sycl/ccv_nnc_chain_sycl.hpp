/**********************************************************
 * C-based/Cached/Core Computer Vision Library
 * Liu Liu, 2010-02-01
 **********************************************************/

/**********************************************************
 * CCV - Neural Network Collection
 **********************************************************/

#ifndef GUARD_ccv_nnc_chain_sycl_hpp
#define GUARD_ccv_nnc_chain_sycl_hpp

#include <nnc/sycl/ccv_nnc_sycl.hpp>

// Commands that take the output of the one before element by element can share a kernel, if nobody else reads the tensors in between: these
// are never written, and memory bandwidth is what such commands wait for. The results are the same as the ones of the separate commands bit
// by bit, because x goes through the data type of each tensor in between.

enum {
	CCV_NNC_SYCL_CHAIN_MAX_SIZE = 4, // Without the command that the chain starts with.
	CCV_NNC_SYCL_CHAIN_MAX_OPERAND_SIZE = 3
};

enum {
	CCV_NNC_SYCL_CHAIN_CONVERT, // x
	CCV_NNC_SYCL_CHAIN_SCALE, // p * x
	CCV_NNC_SYCL_CHAIN_MUL, // p * x * b
	CCV_NNC_SYCL_CHAIN_ADD, // x + b
	CCV_NNC_SYCL_CHAIN_CMUL, // x * b, complex numbers. The imaginary part of b is multiplied with p, which is -1 for the conjugate.
	CCV_NNC_SYCL_CHAIN_SWISH, // p is beta.
	CCV_NNC_SYCL_CHAIN_GELU, // Without the approximation.
};

typedef struct {
	int size;
	struct {
		int op;
		int datatype; // Of the tensor that it writes, and of b.
		float p;
		const ccv_nnc_tensor_view_t* b;
	} ops[CCV_NNC_SYCL_CHAIN_MAX_SIZE];
} ccv_nnc_sycl_chain_t;

// For the commands that a chain can have before the elementwise ones. The chain is for what cmd writes, b is what the chain writes. a is converted if it doesn't
// have the data type of scale. Returns CCV_NNC_EXEC_INVALID if there is no kernel for that, nothing is submitted then.
CCV_WARN_UNUSED(int) ccv_nnc_sycl_rmsnorm_chain(const ccv_nnc_cmd_t& cmd, const ccv_nnc_sycl_chain_t& chain, const ccv_nnc_tensor_t* const a, const ccv_nnc_tensor_t* const scale, ccv_nnc_tensor_t* const b, ccv_nnc_stream_context_t* const stream_context);
CCV_WARN_UNUSED(int) ccv_nnc_sycl_layer_norm_chain(const ccv_nnc_cmd_t& cmd, const ccv_nnc_sycl_chain_t& chain, const ccv_nnc_tensor_t* const a, ccv_nnc_tensor_t* const b, ccv_nnc_stream_context_t* const stream_context);

// MARK - Kernel

static inline float ccv_nnc_sycl_swish(const float x, const float beta)
{
	return x / (1.f + sycl::exp(-beta * x));
}

// 1 + erf(y) is erfc(-y), which is exact where the sum cancels out.
static inline float ccv_nnc_sycl_gelu(const float x)
{
	return x * 0.5f * sycl::erfc(x * -0.70710678118654752440f);
}

// zero is 0, but it comes from the host, thus, the compiler doesn't know that. Otherwise, a product in one command and a sum in the next one would become a
// fused multiply-add, which doesn't round in between.
template<typename T>
static inline float ccv_nnc_sycl_chain_round(const float x, const uint32_t zero)
{
	if constexpr (std::is_same_v<T, float>)
		return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(x) ^ zero);
	else
		return (float)(T)x;
}

template<int OP, typename T>
struct ccv_nnc_sycl_chain_op_t {
	static constexpr int V = CCV_NNC_SYCL_VECTOR_SIZE;
	static constexpr bool HAS_OPERAND = OP == CCV_NNC_SYCL_CHAIN_MUL || OP == CCV_NNC_SYCL_CHAIN_ADD || OP == CCV_NNC_SYCL_CHAIN_CMUL;
	const T* data;
	float p;
	uint32_t zero;
	void apply(const typename ccv_nnc_sycl_vector_t<T>::type& b, float (&x)[V]) const
	{
		if constexpr (OP == CCV_NNC_SYCL_CHAIN_CMUL)
		{
			for (int i = 0; i < V; i += 2)
			{
				const float a0 = x[i], a1 = x[i + 1];
				const float b0 = ccv_nnc_sycl_vector_t<T>::get(b, i);
				const float b1 = p * ccv_nnc_sycl_vector_t<T>::get(b, i + 1);
				x[i] = a0 * b0 - a1 * b1;
				x[i + 1] = a0 * b1 + a1 * b0;
			}
		} else
			for (int i = 0; i < V; i++)
			{
				if constexpr (OP == CCV_NNC_SYCL_CHAIN_SCALE)
					x[i] = p * x[i];
				else if constexpr (OP == CCV_NNC_SYCL_CHAIN_MUL)
					x[i] = p * x[i] * ccv_nnc_sycl_vector_t<T>::get(b, i);
				else if constexpr (OP == CCV_NNC_SYCL_CHAIN_ADD)
					x[i] = x[i] + ccv_nnc_sycl_vector_t<T>::get(b, i);
				else if constexpr (OP == CCV_NNC_SYCL_CHAIN_SWISH)
					x[i] = ccv_nnc_sycl_swish(x[i], p);
				else if constexpr (OP == CCV_NNC_SYCL_CHAIN_GELU)
					x[i] = ccv_nnc_sycl_gelu(x[i]);
			}
		for (int i = 0; i < V; i++)
			x[i] = ccv_nnc_sycl_chain_round<T>(x[i], zero);
	}
};

// All loads come first, thus, they are under way at the same time. offset has one value for each operation with an operand.
template<typename... Ops>
struct ccv_nnc_sycl_chain_kernel_t;

template<>
struct ccv_nnc_sycl_chain_kernel_t<> {
	static constexpr int SIZE = 0;
	static constexpr int OPERAND_SIZE = 0;
	struct values_t {};
	static bool is_same(const ccv_nnc_sycl_chain_t& chain, const int i) { return i == chain.size; }
	void init(const ccv_nnc_sycl_chain_t& chain, const int i) {}
	void load(const int64_t* const offset, const int64_t j, values_t& values) const {}
	void apply(const values_t& values, float (&x)[CCV_NNC_SYCL_VECTOR_SIZE]) const {}
};

template<int OP, typename T, typename... Ops>
struct ccv_nnc_sycl_chain_kernel_t<ccv_nnc_sycl_chain_op_t<OP, T>, Ops...> {
	using op_t = ccv_nnc_sycl_chain_op_t<OP, T>;
	using next_t = ccv_nnc_sycl_chain_kernel_t<Ops...>;
	static constexpr int SIZE = 1 + next_t::SIZE;
	static constexpr int OPERAND_SIZE = (op_t::HAS_OPERAND ? 1 : 0) + next_t::OPERAND_SIZE;
	struct values_t {
		typename ccv_nnc_sycl_vector_t<T>::type b;
		typename next_t::values_t next;
	};
	op_t op;
	next_t next;
	static bool is_same(const ccv_nnc_sycl_chain_t& chain, const int i)
	{
		return i < chain.size && chain.ops[i].op == OP && chain.ops[i].datatype == ccv_nnc_sycl_traits_t<T>::datatype && next_t::is_same(chain, i + 1);
	}
	void init(const ccv_nnc_sycl_chain_t& chain, const int i)
	{
		op.data = chain.ops[i].b ? (const T*)chain.ops[i].b->data.u8 : 0;
		op.p = chain.ops[i].p;
		op.zero = 0;
		next.init(chain, i + 1);
	}
	void load(const int64_t* const offset, const int64_t j, values_t& values) const
	{
		if constexpr (op_t::HAS_OPERAND)
			values.b = ccv_nnc_sycl_vector_t<T>::load(op.data + offset[0] + j, (size_t)0);
		next.load(offset + (op_t::HAS_OPERAND ? 1 : 0), j, values.next);
	}
	void apply(const values_t& values, float (&x)[CCV_NNC_SYCL_VECTOR_SIZE]) const
	{
		op.apply(values.b, x);
		next.apply(values.next, x);
	}
};

#endif
