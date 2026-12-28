#ifndef GUARD_ccv_nnc_gemm_sycl_internal_h
#define GUARD_ccv_nnc_gemm_sycl_internal_h

#include <nnc/sycl/ccv_nnc_sycl.hpp>
#ifdef HAVE_ONEDNN
#include <memory>
#include <vector>

// b[i, m, n] = sum_k a[i, m, k] * w[i, k, n] + bias[i, m, n], where i is any number of batch dimensions. Every operand has a
// stride (in elements) for every dimension, and repeats where that is 0 (for example, a along n). A transpose is just other strides.
enum {
	CCV_NNC_SYCL_GEMM_MAX_DIM = CCV_NNC_MAX_DIM_ALLOC + 1,
	CCV_NNC_SYCL_GEMM_8I = CCV_8U // The data type of row-wise int8 codes, these are signed.
};

struct ccv_nnc_sycl_gemm_operand_t {
	int datatype; // 0 if there is none (only for the scale and the bias).
	const uint8_t* data; // 0 if it is in the workspace.
	size_t offset; // From data, or from the beginning of the workspace, in bytes.
	int64_t stride[CCV_NNC_SYCL_GEMM_MAX_DIM];
	bool is_rotated; // Only for w: these are the codes of W R, see ccv_nnc_sycl_hadamard_256. a has to be rotated for this multiplication.
};

struct ccv_nnc_sycl_gemm_param_t {
	int nd; // The last 3 are m, k and n.
	int64_t dim[CCV_NNC_SYCL_GEMM_MAX_DIM];
	ccv_nnc_sycl_gemm_operand_t a;
	ccv_nnc_sycl_gemm_operand_t w;
	ccv_nnc_sycl_gemm_operand_t scale; // For row-wise int8 weights, one for each n.
	ccv_nnc_sycl_gemm_operand_t a_scale; // For row-wise int8 activations, one for each m. Only add sets this.
	ccv_nnc_sycl_gemm_operand_t a_dense; // What these are quantized from. Then a and a_scale have no memory of their own, see run.
	ccv_nnc_sycl_gemm_operand_t bias;
	ccv_nnc_sycl_gemm_operand_t b;
};

struct ccv_nnc_sycl_gemm_primitive_t;

// All multiplications of one command. There is only one workspace, hence, everything is prepared first, and submitted in run.
struct ccv_nnc_sycl_gemm_t {
	explicit ccv_nnc_sycl_gemm_t(ccv_nnc_stream_context_t* const stream_context) : stream_context(stream_context) {}
	// Sets the data, the offset and the data type. Quantized tensors are decoded into the workspace or the weight cache. With a scale,
	// row-wise int8 weights stay as they are, and the packed ones are only unpacked: the data type is CCV_NNC_SYCL_GEMM_8I, and scale is
	// set too.
	// Returns 0 if the tensor is not supported.
	CCV_WARN_UNUSED(int) tensor(const ccv_nnc_tensor_view_t* const tensor, ccv_nnc_sycl_gemm_operand_t* const operand, ccv_nnc_sycl_gemm_operand_t* const scale);
	// Returns 0 if this multiplication is not supported.
	CCV_WARN_UNUSED(int) add(const ccv_nnc_sycl_gemm_param_t& params);
	void run(void);
private:
	struct decode_t {
		const ccv_nnc_tensor_view_t* tensor;
		uint8_t* data; // 0 for the workspace.
		size_t offset;
		bool is_8i;
		ccv_nnc_sycl_weight_t weight;
	};
	struct copy_t {
		ccv_nnc_sycl_views_t<2> views;
		ccv_nnc_sycl_gemm_operand_t from;
		ccv_nnc_sycl_gemm_operand_t to;
		int64_t rotate_stride; // 0 for a copy as it is, otherwise, where the next value along k is, and the views are over blocks of these.
	};
	struct multiplication_t {
		std::shared_ptr<const ccv_nnc_sycl_gemm_primitive_t> primitive;
		ccv_nnc_sycl_gemm_operand_t a, w, scale, a_scale, a_dense, bias, b;
		int64_t m, k;
	};
	void decode(const ccv_nnc_tensor_view_t* const tensor, const bool is_8i, const size_t size, ccv_nnc_sycl_gemm_operand_t* const operand);
	CCV_WARN_UNUSED(int) dense(const ccv_nnc_sycl_gemm_param_t& params, const int datatype, const bool is_output, ccv_nnc_sycl_gemm_operand_t* const operand, const bool is_rotated = false);
	CCV_WARN_UNUSED(int) split(const ccv_nnc_sycl_gemm_param_t& params, const int i);
	uint8_t* at(const ccv_nnc_sycl_gemm_operand_t& operand) const { return operand.data ? (uint8_t*)operand.data + operand.offset : workspace.at<uint8_t>(operand.offset); }
	void copy(sycl::queue& queue, const copy_t& copy) const;
	void quantize(sycl::queue& queue, const multiplication_t& multiplication) const;
	ccv_nnc_stream_context_t* const stream_context;
	ccv_nnc_sycl_workspace_t workspace;
	std::vector<decode_t> decodes;
	std::vector<copy_t> copies;
	std::vector<multiplication_t> multiplications;
	std::vector<copy_t> output_copies;
};

// Sets the strides from a tensor. The dimensions of params are known already, row and col tell which of them are the rows and the
// columns of this tensor after the transpose. Returns 0 if the shape doesn't match.
CCV_WARN_UNUSED(int) ccv_nnc_sycl_gemm_stride(const ccv_nnc_tensor_view_t* const tensor, const int transpose[2], const ccv_nnc_sycl_gemm_param_t& params, const int row, const int col, ccv_nnc_sycl_gemm_operand_t* const operand);
#endif

#endif
