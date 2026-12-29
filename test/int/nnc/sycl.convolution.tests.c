#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <nnc/gpu/ccv_nnc_compat.h>
#include <unistd.h>
#include "nnc_parity.h"

// CONVOLUTION and CONVOLUTION_TRANSPOSE. Kernels are OIHW on GPU for both formats.

TEST_SETUP()
{
	ccv_nnc_init();
}

// For what the CPU backend doesn't take: OIHW kernels in 3-D for NHWC, a transpose in 3-D or without a batch. The kernel is outer,
// inner, size or outer, size, inner. The outer channel belongs to the output of the convolution, or to the input of the transpose.
typedef struct {
	int dim[5]; // Batch, channel, depth, height, width.
	int stride[5];
} conv_shape_t;

static conv_shape_t _conv_shape(const ccv_nnc_tensor_param_t params, const int size_nd)
{
	conv_shape_t shape = {
		.dim = { 1, 1, 1, 1, 1 },
	};
	int stride[CCV_NNC_MAX_DIM_ALLOC];
	const int nd = ccv_nnc_tensor_nd(params.dim);
	const int batch = nd == size_nd + 2;
	int i;
	parity_get_stride(params.dim, stride);
	if (batch)
		shape.dim[0] = params.dim[0], shape.stride[0] = stride[0];
	const int c = params.format == CCV_TENSOR_FORMAT_NCHW ? batch : nd - 1;
	shape.dim[1] = params.dim[c], shape.stride[1] = stride[c];
	for (i = 0; i < size_nd; i++)
	{
		const int j = i + batch + (params.format == CCV_TENSOR_FORMAT_NCHW);
		shape.dim[5 - size_nd + i] = params.dim[j], shape.stride[5 - size_nd + i] = stride[j];
	}
	return shape;
}

static int _conv_reference(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	const int transpose = op->cmd.cmd == CCV_NNC_CONVOLUTION_TRANSPOSE_FORWARD;
	const int size_nd = ccv_nnc_tensor_nd(op->cmd.info.size.dim) - 1;
	const int groups = transpose ? op->cmd.info.convolution_transpose.groups : op->cmd.info.convolution.groups;
	const int* const dilations = transpose ? op->cmd.info.convolution_transpose.dilation : op->cmd.info.convolution.dilation;
	const conv_shape_t a = _conv_shape(inputs[0]->info, size_nd);
	const conv_shape_t w = _conv_shape(inputs[1]->info, size_nd);
	const conv_shape_t b = _conv_shape(outputs[0]->info, size_nd);
	const float* const bias = op->input_size > 2 && inputs[2] ? inputs[2]->data.f32 : 0;
	const conv_shape_t small = transpose ? a : b;
	const conv_shape_t large = transpose ? b : a;
	int stride[3] = { 1, 1, 1 }, begin[3] = {}, dilation[3] = { 1, 1, 1 };
	int i;
	for (i = 0; i < size_nd; i++)
	{
		stride[3 - size_nd + i] = ccv_max(op->hint.stride.dim[i], 1);
		begin[3 - size_nd + i] = op->hint.border.begin[i];
		dilation[3 - size_nd + i] = ccv_max(dilations[i], 1);
	}
	const int channels = b.dim[1];
	const size_t count = ccv_nnc_tensor_count(outputs[0]->info);
	double* const sum = (double*)cccalloc(count, sizeof(double));
	const float* const ap = inputs[0]->data.f32;
	const float* const wp = inputs[1]->data.f32;
	int n, outer, inner, x[3], k[3];
	for (n = 0; n < a.dim[0]; n++)
		for (outer = 0; outer < w.dim[0]; outer++)
			for (inner = 0; inner < w.dim[1]; inner++)
			{
				const int c = outer / (w.dim[0] / groups) * w.dim[1] + inner;
				const size_t small_offset = n * (size_t)small.stride[0] + outer * (size_t)small.stride[1];
				const size_t large_offset = n * (size_t)large.stride[0] + c * (size_t)large.stride[1];
				for (x[0] = 0; x[0] < small.dim[2]; x[0]++)
					for (x[1] = 0; x[1] < small.dim[3]; x[1]++)
						for (x[2] = 0; x[2] < small.dim[4]; x[2]++)
							for (k[0] = 0; k[0] < w.dim[2]; k[0]++)
								for (k[1] = 0; k[1] < w.dim[3]; k[1]++)
									for (k[2] = 0; k[2] < w.dim[4]; k[2]++)
									{
										size_t s = small_offset, l = large_offset, v = outer * (size_t)w.stride[0] + inner * (size_t)w.stride[1];
										int is_in = 1;
										for (i = 0; i < 3; i++)
										{
											const int y = x[i] * stride[i] - begin[i] + k[i] * dilation[i];
											is_in = is_in && y >= 0 && y < large.dim[i + 2];
											s += x[i] * (size_t)small.stride[i + 2];
											l += y * (ptrdiff_t)large.stride[i + 2];
											v += k[i] * (size_t)w.stride[i + 2];
										}
										if (!is_in)
											continue;
										if (transpose)
											sum[l] += (double)wp[v] * ap[s];
										else
											sum[s] += (double)wp[v] * ap[l];
									}
			}
	size_t j;
	for (j = 0; j < count; j++)
		outputs[0]->data.f32[j] = sum[j] + (bias ? bias[j / b.stride[1] % channels] : 0);
	ccfree(sum);
	return CCV_NNC_EXEC_SUCCESS;
}

// CMD_CONVOLUTION_FORWARD and CMD_CONVOLUTION_TRANSPOSE_FORWARD have no dilation.
#define DILATION(...) { __VA_ARGS__ }
#define CMD_CONVOLUTION_DILATION_FORWARD(_groups, _count, _dilation, ...) ((ccv_nnc_cmd_t){ .cmd = CCV_NNC_CONVOLUTION_FORWARD, .info = { .size = { .dim = { __VA_ARGS__ } }, .convolution = { .count = _count, .groups = _groups, .dilation = _dilation } } })
#define CMD_CONVOLUTION_TRANSPOSE_DILATION_FORWARD(_groups, _count, _dilation, ...) ((ccv_nnc_cmd_t){ .cmd = CCV_NNC_CONVOLUTION_TRANSPOSE_FORWARD, .info = { .size = { .dim = { __VA_ARGS__ } }, .convolution_transpose = { .count = _count, .groups = _groups, .dilation = _dilation } } })

PARITY_CASE("parity convolution",
	{ .name = "3x3 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 64, 3, 3, 32), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(2, 32, 32, 32)), IN(NCHW(64, 32, 3, 3), .std = 0.06, .oihw = 1), IN(NHWC(64)) }, .output_size = 1, .outputs = { NHWC(2, 32, 32, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 stride 2 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 48, 3, 3, 32), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 33, 31, 32)), IN(NCHW(48, 32, 3, 3), .std = 0.06, .oihw = 1), IN(NHWC(48)) }, .output_size = 1, .outputs = { NHWC(1, 17, 16, 48) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 stride 2 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 48, 3, 3, 32), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 32, 33, 31)), IN(NCHW(48, 32, 3, 3), .std = 0.06), IN(NCHW(48)) }, .output_size = 1, .outputs = { NCHW(1, 48, 17, 16) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "1x1 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 64, 1, 1, 128), .hint = HINT((1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 24, 24, 128)), IN(NCHW(64, 128, 1, 1), .std = 0.1, .oihw = 1), IN(NHWC(64)) }, .output_size = 1, .outputs = { NHWC(1, 24, 24, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "2x2 stride 2 no bias NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 128, 2, 2, 16), .hint = HINT((2, 2)), .input_size = 2, .inputs = { IN(NHWC(1, 32, 32, 16)), IN(NCHW(128, 16, 2, 2), .std = 0.1, .oihw = 1) }, .output_size = 1, .outputs = { NHWC(1, 16, 16, 128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 4 groups NHWC", .cmd = CMD_CONVOLUTION_FORWARD(4, 64, 3, 3, 8), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 24, 24, 32)), IN(NCHW(64, 8, 3, 3), .std = 0.1, .oihw = 1), IN(NHWC(64)) }, .output_size = 1, .outputs = { NHWC(1, 24, 24, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 640 channels NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 640, 3, 3, 320), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(2, 16, 16, 320)), IN(NCHW(640, 320, 3, 3), .std = 0.02, .oihw = 1), IN(NHWC(640)) }, .output_size = 1, .outputs = { NHWC(2, 16, 16, 640) }, .kind = PARITY_ACCUM, .datatypes = PARITY_16F },
	{ .name = "OHWI kernel NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 40, 3, 5, 24), .hint = HINT((1, 1), (1, 2)), .input_size = 3, .inputs = { IN(NHWC(2, 20, 18, 24)), IN(NHWC(40, 3, 5, 24), .std = 0.06), IN(NHWC(40)) }, .output_size = 1, .outputs = { NHWC(2, 20, 18, 40) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "OHWI kernel 2 groups NHWC", .cmd = CMD_CONVOLUTION_FORWARD(2, 40, 3, 3, 12), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(2, 20, 18, 24)), IN(NHWC(40, 3, 3, 12), .std = 0.06), IN(NHWC(40)) }, .output_size = 1, .outputs = { NHWC(2, 20, 18, 40) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

PARITY_CASE("parity convolution with channel first",
	{ .name = "3x3 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 64, 3, 3, 32), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(2, 32, 33, 47)), IN(NCHW(64, 32, 3, 3), .std = 0.06), IN(NCHW(64)) }, .output_size = 1, .outputs = { NCHW(2, 64, 33, 47) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "1x1 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 128, 1, 1, 64), .hint = HINT((1, 1)), .input_size = 3, .inputs = { IN(NCHW(2, 64, 24, 20)), IN(NCHW(128, 64, 1, 1), .std = 0.1), IN(NCHW(128)) }, .output_size = 1, .outputs = { NCHW(2, 128, 24, 20) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "1x1 stride 2 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 32, 1, 1, 64), .hint = HINT((2, 2)), .input_size = 3, .inputs = { IN(NCHW(1, 64, 24, 21)), IN(NCHW(32, 64, 1, 1), .std = 0.1), IN(NCHW(32)) }, .output_size = 1, .outputs = { NCHW(1, 32, 12, 11) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "1x1 with rows left NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 32, 1, 1, 64), .hint = HINT((1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 64, 24, 21)), IN(NCHW(32, 64, 1, 1), .std = 0.1), IN(NCHW(32)) }, .output_size = 1, .outputs = { NCHW(1, 32, 20, 18) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 latent to 512 channels NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 512, 3, 3, 4), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 4, 32, 32)), IN(NCHW(512, 4, 3, 3), .std = 0.16), IN(NCHW(512)) }, .output_size = 1, .outputs = { NCHW(1, 512, 32, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 128 channels to image NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 3, 3, 3, 128), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 128, 64, 65)), IN(NCHW(3, 128, 3, 3), .std = 0.03), IN(NCHW(3)) }, .output_size = 1, .outputs = { NCHW(1, 3, 64, 65) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 512 channels NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 512, 3, 3, 512), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 512, 24, 24)), IN(NCHW(512, 512, 3, 3), .std = 0.015), IN(NCHW(512)) }, .output_size = 1, .outputs = { NCHW(1, 512, 24, 24) }, .kind = PARITY_ACCUM, .datatypes = PARITY_16F },
	{ .name = "3x3 2 groups NCHW", .cmd = CMD_CONVOLUTION_FORWARD(2, 10, 3, 3, 3), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 6, 24, 23)), IN(NCHW(10, 3, 3, 3), .std = 0.2), IN(NCHW(10)) }, .output_size = 1, .outputs = { NCHW(1, 10, 24, 23) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "17 to 1 channels no bias NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 1, 5, 3, 17), .hint = HINT((1, 1), (2, 1)), .input_size = 2, .inputs = { IN(NCHW(3, 17, 19, 23)), IN(NCHW(1, 17, 5, 3), .std = 0.06) }, .output_size = 1, .outputs = { NCHW(3, 1, 19, 23) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "1 to 1 channels NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 1, 3, 3, 1), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 1, 31, 37)), IN(NCHW(1, 1, 3, 3)), IN(NCHW(1)) }, .output_size = 1, .outputs = { NCHW(1, 1, 31, 37) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

PARITY_CASE("parity convolution with padding, stride and dilation",
	{ .name = "stride 2 begin 2 end 1 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 48, 3, 3, 32), .hint = HINT((2, 2), (2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 32, 32, 40)), IN(NCHW(48, 32, 3, 3), .std = 0.06), IN(NCHW(48)) }, .output_size = 1, .outputs = { NCHW(1, 48, 17, 21) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "stride 2 begin 2 end 1 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 48, 3, 3, 32), .hint = HINT((2, 2), (2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 32, 40, 32)), IN(NCHW(48, 32, 3, 3), .std = 0.06, .oihw = 1), IN(NHWC(48)) }, .output_size = 1, .outputs = { NHWC(1, 17, 21, 48) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "stride 2 begin 1 end 0 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 48, 3, 3, 32), .hint = HINT((2, 2), (1, 1), (0, 0)), .input_size = 3, .inputs = { IN(NHWC(1, 32, 40, 32)), IN(NCHW(48, 32, 3, 3), .std = 0.06, .oihw = 1), IN(NHWC(48)) }, .output_size = 1, .outputs = { NHWC(1, 16, 20, 48) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "stride 2 begin 0 end 1 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 48, 3, 3, 32), .hint = HINT((2, 2), (0, 0), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 32, 32, 40)), IN(NCHW(48, 32, 3, 3), .std = 0.06), IN(NCHW(48)) }, .output_size = 1, .outputs = { NCHW(1, 48, 16, 20) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x1 begin 1, 0 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 32, 3, 1, 32), .hint = HINT((1, 1), (1, 0), (1, 0)), .input_size = 3, .inputs = { IN(NHWC(2, 14, 48, 32)), IN(NCHW(32, 32, 3, 1), .std = 0.1, .oihw = 1), IN(NHWC(32)) }, .output_size = 1, .outputs = { NHWC(2, 14, 48, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "1x1 stride 1, 3 2 channels NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 17, 1, 1, 2), .hint = HINT((1, 3)), .input_size = 3, .inputs = { IN(NHWC(1, 14, 2)), IN(NCHW(17, 2, 1, 1), .oihw = 1), IN(NHWC(17)) }, .output_size = 1, .outputs = { NHWC(1, 5, 17) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "stride 3 with rows left NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 16, 2, 2, 32), .hint = HINT((3, 3)), .input_size = 3, .inputs = { IN(NHWC(1, 32, 40, 32)), IN(NCHW(16, 32, 2, 2), .std = 0.1, .oihw = 1), IN(NHWC(16)) }, .output_size = 1, .outputs = { NHWC(1, 9, 13, 16) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	// oneDNN gets these two wrong if the source is channel last.
	{ .name = "5x7 stride 3 begin 4 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 24, 5, 7, 32), .hint = HINT((3, 3), (4, 4)), .input_size = 3, .inputs = { IN(NHWC(1, 24, 21, 32)), IN(NCHW(24, 32, 5, 7), .std = 0.06, .oihw = 1), IN(NHWC(24)) }, .output_size = 1, .outputs = { NHWC(1, 10, 8, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "9x1 stride 3 begin 8 end 0 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 24, 9, 1, 32), .hint = HINT((3, 1), (8, 0), (0, 0)), .input_size = 3, .inputs = { IN(NCHW(1, 32, 48, 1)), IN(NCHW(24, 32, 9, 1), .std = 0.06), IN(NCHW(24)) }, .output_size = 1, .outputs = { NCHW(1, 24, 16, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "14x14 patches NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 256, 14, 14, 3), .hint = HINT((14, 14)), .input_size = 2, .inputs = { IN(NHWC(1, 112, 112, 3)), IN(NCHW(256, 3, 14, 14), .std = 0.04, .oihw = 1) }, .output_size = 1, .outputs = { NHWC(1, 8, 8, 256) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "1x7 dilation 5 NCHW", .cmd = CMD_CONVOLUTION_DILATION_FORWARD(1, 64, DILATION(1, 5), 1, 7, 64), .hint = HINT((1, 1), (0, 15)), .input_size = 3, .inputs = { IN(NCHW(1, 64, 1, 200)), IN(NCHW(64, 64, 1, 7), .std = 0.05), IN(NCHW(64)) }, .output_size = 1, .outputs = { NCHW(1, 64, 1, 200) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 dilation 4 NHWC", .cmd = CMD_CONVOLUTION_DILATION_FORWARD(1, 32, DILATION(4, 4), 3, 3, 32), .hint = HINT((1, 1), (4, 4)), .input_size = 3, .inputs = { IN(NHWC(1, 28, 30, 32)), IN(NCHW(32, 32, 3, 3), .std = 0.06, .oihw = 1), IN(NHWC(32)) }, .output_size = 1, .outputs = { NHWC(1, 28, 30, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 dilation 2, 3 stride 2, 1 NCHW", .cmd = CMD_CONVOLUTION_DILATION_FORWARD(1, 24, DILATION(2, 3), 3, 3, 32), .hint = HINT((2, 1), (1, 3)), .input_size = 3, .inputs = { IN(NCHW(1, 32, 28, 30)), IN(NCHW(24, 32, 3, 3), .std = 0.06), IN(NCHW(24)) }, .output_size = 1, .outputs = { NCHW(1, 24, 13, 30) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

PARITY_CASE("parity depthwise convolution",
	{ .name = "3x3 depthwise NHWC", .cmd = CMD_CONVOLUTION_FORWARD(64, 64, 3, 3, 1), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(2, 24, 25, 64)), IN(NCHW(64, 1, 3, 3), .std = 0.3, .oihw = 1), IN(NHWC(64)) }, .output_size = 1, .outputs = { NHWC(2, 24, 25, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 depthwise NCHW", .cmd = CMD_CONVOLUTION_FORWARD(64, 64, 3, 3, 1), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(2, 64, 24, 25)), IN(NCHW(64, 1, 3, 3), .std = 0.3), IN(NCHW(64)) }, .output_size = 1, .outputs = { NCHW(2, 64, 24, 25) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "9x1 depthwise begin 8 end 0 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(48, 48, 9, 1, 1), .hint = HINT((1, 1), (8, 0), (0, 0)), .input_size = 3, .inputs = { IN(NHWC(1, 100, 1, 48)), IN(NCHW(48, 1, 9, 1), .std = 0.3, .oihw = 1), IN(NHWC(48)) }, .output_size = 1, .outputs = { NHWC(1, 100, 1, 48) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "4x4 depthwise stride 2 3 channels NCHW", .cmd = CMD_CONVOLUTION_FORWARD(3, 3, 4, 4, 1), .hint = HINT((2, 2), (1, 1)), .input_size = 2, .inputs = { IN(NCHW(1, 3, 32, 34)), IN(NCHW(3, 1, 4, 4), .std = 0.3) }, .output_size = 1, .outputs = { NCHW(1, 3, 16, 17) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	// oneDNN gets these four wrong in some data types.
	{ .name = "1x2x2 2 outputs for each input NHWC", .cmd = CMD_CONVOLUTION_DILATION_FORWARD(16, 32, DILATION(1, 1, 3), 1, 2, 2, 1), .hint = HINT((4, 2, 4)), .input_size = 3, .inputs = { IN(NHWC(3, 4, 7, 6, 16)), IN(NCHW(32, 1, 1, 2, 2), .std = 0.4), IN(NHWC(32)) }, .output_size = 1, .outputs = { NHWC(3, 1, 3, 1, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "3x3 2 outputs for each input NCHW", .cmd = CMD_CONVOLUTION_FORWARD(2, 4, 3, 3, 1), .hint = HINT((1, 1), (1, 0), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 2, 50, 2)), IN(NCHW(4, 1, 3, 3), .std = 0.3), IN(NCHW(4)) }, .output_size = 1, .outputs = { NCHW(1, 4, 50, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "10x2 2 outputs for each input no bias NCHW", .cmd = CMD_CONVOLUTION_FORWARD(16, 32, 10, 2, 1), .hint = HINT((1, 1)), .input_size = 2, .inputs = { IN(NCHW(1, 16, 21, 2)), IN(NCHW(32, 1, 10, 2), .std = 0.2) }, .output_size = 1, .outputs = { NCHW(1, 32, 12, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "9x3 3 outputs for each input NHWC", .cmd = CMD_CONVOLUTION_FORWARD(8, 24, 9, 3, 1), .hint = HINT((1, 1), (4, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 34, 1, 8)), IN(NCHW(24, 1, 9, 3), .std = 0.3, .oihw = 1), IN(NHWC(24)) }, .output_size = 1, .outputs = { NHWC(1, 34, 1, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 depthwise 2 outputs for each input NHWC", .cmd = CMD_CONVOLUTION_FORWARD(32, 64, 3, 3, 1), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 24, 25, 32)), IN(NCHW(64, 1, 3, 3), .std = 0.3, .oihw = 1), IN(NHWC(64)) }, .output_size = 1, .outputs = { NHWC(1, 24, 25, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

PARITY_CASE("parity convolution without batch",
	{ .name = "3x3 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 48, 3, 3, 32), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(20, 24, 32)), IN(NCHW(48, 32, 3, 3), .std = 0.06, .oihw = 1), IN(NHWC(48)) }, .output_size = 1, .outputs = { NHWC(20, 24, 48) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 48, 3, 3, 32), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(32, 20, 24)), IN(NCHW(48, 32, 3, 3), .std = 0.06), IN(NCHW(48)) }, .output_size = 1, .outputs = { NCHW(48, 20, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "3x3x3 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 24, 3, 3, 3, 16), .hint = HINT((1, 1, 1), (1, 1, 1)), .input_size = 3, .inputs = { IN(NCHW(16, 4, 12, 13)), IN(NCHW(24, 16, 3, 3, 3), .std = 0.05), IN(NCHW(24)) }, .output_size = 1, .outputs = { NCHW(24, 4, 12, 13) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference })

PARITY_CASE("parity 3D convolution",
	{ .name = "3x3x3 begin 0, 1, 1 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 32, 3, 3, 3, 16), .hint = HINT((1, 1, 1), (0, 1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 16, 5, 20, 24)), IN(NCHW(32, 16, 3, 3, 3), .std = 0.05), IN(NCHW(32)) }, .output_size = 1, .outputs = { NCHW(1, 32, 3, 20, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "3x3x3 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 32, 3, 3, 3, 16), .hint = HINT((1, 1, 1), (1, 1, 1)), .input_size = 3, .inputs = { IN(NCHW(2, 16, 5, 11, 14)), IN(NCHW(32, 16, 3, 3, 3), .std = 0.05), IN(NCHW(32)) }, .output_size = 1, .outputs = { NCHW(2, 32, 5, 11, 14) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "3x1x1 stride 2, 1, 1 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 32, 3, 1, 1, 32), .hint = HINT((2, 1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 32, 7, 16, 18)), IN(NCHW(32, 32, 3, 1, 1), .std = 0.1), IN(NCHW(32)) }, .output_size = 1, .outputs = { NCHW(1, 32, 3, 16, 18) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "1x1x1 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 48, 1, 1, 1, 32), .hint = HINT((1, 1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 32, 4, 16, 18)), IN(NCHW(48, 32, 1, 1, 1), .std = 0.2), IN(NCHW(48)) }, .output_size = 1, .outputs = { NCHW(1, 48, 4, 16, 18) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "1x2x2 stride 1, 2, 2 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(1, 96, 1, 2, 2, 16), .hint = HINT((1, 2, 2)), .input_size = 3, .inputs = { IN(NHWC(1, 5, 16, 18, 16)), IN(NCHW(96, 16, 1, 2, 2), .std = 0.1), IN(NHWC(96)) }, .output_size = 1, .outputs = { NHWC(1, 5, 8, 9, 96) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "3x3x3 stride 2, 2, 2 begin 2, 1, 0 end 0, 1, 1 NHWC", .cmd = CMD_CONVOLUTION_FORWARD(2, 32, 3, 3, 3, 8), .hint = HINT((2, 2, 2), (2, 1, 0), (0, 1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 5, 15, 16, 16)), IN(NCHW(32, 8, 3, 3, 3), .std = 0.1), IN(NHWC(32)) }, .output_size = 1, .outputs = { NHWC(1, 3, 8, 8, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference })

// The CPU truncates when it decodes row-wise int8 to 16 bits, the GPU rounds to the nearest value.
PARITY_CASE("parity convolution with quantized weights",
	{ .name = "8-bit palette 3x3", .cmd = CMD_CONVOLUTION_FORWARD(1, 64, 3, 3, 32), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(2, 32, 32, 32)), IN(NCHW(64, 32, 3, 3), .std = 0.06, .oihw = 1, .qx = 8), IN(NHWC(64)) }, .output_size = 1, .outputs = { NHWC(2, 32, 32, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "6-bit palette 1x1", .cmd = CMD_CONVOLUTION_FORWARD(1, 64, 1, 1, 128), .hint = HINT((1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 24, 24, 128)), IN(NCHW(64, 128, 1, 1), .std = 0.1, .oihw = 1, .qx = 6), IN(NHWC(64)) }, .output_size = 1, .outputs = { NHWC(1, 24, 24, 64) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "4-bit palette 3x3 stride 2 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 64, 3, 3, 32), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 32, 32, 30)), IN(NCHW(64, 32, 3, 3), .std = 0.06, .qx = 4), IN(NCHW(64)) }, .output_size = 1, .outputs = { NCHW(1, 64, 16, 15) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "row-wise int8 3x3", .cmd = CMD_CONVOLUTION_FORWARD(1, 64, 3, 3, 32), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 24, 22, 32)), IN(NCHW(64, 32, 3, 3), .std = 0.06, .oihw = 1, .qx = PARITY_8I_ROWWISE), IN(NHWC(64)) }, .output_size = 1, .outputs = { NHWC(1, 24, 22, 64) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "row-wise int8 1x1 NCHW", .cmd = CMD_CONVOLUTION_FORWARD(1, 64, 1, 1, 96), .hint = HINT((1, 1)), .input_size = 2, .inputs = { IN(NCHW(1, 96, 24, 22)), IN(NCHW(64, 96, 1, 1), .std = 0.1, .qx = PARITY_8I_ROWWISE) }, .output_size = 1, .outputs = { NCHW(1, 64, 24, 22) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "rotated Q6_K, a row is the width of the kernel", .cmd = CMD_CONVOLUTION_FORWARD(1, 24, 1, 256, 4), .hint = HINT((1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 4, 3, 300)), IN(NCHW(24, 4, 1, 256), .std = 0.06, .qx = PARITY_8I_ROWWISE_X | CCV_NNC_QX_8I_ROWWISE_Q6_K | CCV_NNC_QX_8I_ROWWISE_HADAMARD_256), IN(NCHW(24)) }, .output_size = 1, .outputs = { NCHW(1, 24, 3, 45) }, .kind = PARITY_ACCUM, .k = 2, .views = PARITY_VIEWS },
	{ .name = "8-bit palette transpose", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 24, 0, 2, 2, 32), .hint = HINT((2, 2)), .input_size = 3, .inputs = { IN(NHWC(1, 16, 16, 32)), IN(NCHW(32, 24, 2, 2), .std = 0.1, .oihw = 1, .qx = 8), IN(NHWC(24)) }, .output_size = 1, .outputs = { NHWC(1, 32, 32, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS })

PARITY_CASE("parity convolution transpose",
	{ .name = "4x4 stride 2 NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 32, 0, 4, 4, 32), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 16, 16, 32)), IN(NCHW(32, 32, 4, 4), .std = 0.06, .oihw = 1), IN(NHWC(32)) }, .output_size = 1, .outputs = { NHWC(1, 32, 32, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "4x4 stride 4 NCHW", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 24, 0, 4, 4, 48), .hint = HINT((4, 4)), .input_size = 3, .inputs = { IN(NCHW(2, 48, 12, 13)), IN(NCHW(48, 24, 4, 4), .std = 0.1), IN(NCHW(24)) }, .output_size = 1, .outputs = { NCHW(2, 24, 48, 52) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "2x2 stride 2 NCHW", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 128, 0, 2, 2, 64), .hint = HINT((2, 2)), .input_size = 3, .inputs = { IN(NCHW(1, 64, 16, 17)), IN(NCHW(64, 128, 2, 2), .std = 0.1), IN(NCHW(128)) }, .output_size = 1, .outputs = { NCHW(1, 128, 32, 34) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "4x4 stride 2 NCHW", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 32, 0, 4, 4, 48), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 48, 16, 15)), IN(NCHW(48, 32, 4, 4), .std = 0.06), IN(NCHW(32)) }, .output_size = 1, .outputs = { NCHW(1, 32, 32, 30) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "1x12 stride 1, 2 1 filter no bias NCHW", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 1, 0, 1, 12, 1), .hint = HINT((1, 2), (0, 5)), .input_size = 2, .inputs = { IN(NCHW(1, 1, 24, 100)), IN(NCHW(1, 1, 1, 12), .std = 0.3) }, .output_size = 1, .outputs = { NCHW(1, 1, 24, 200) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "1x16 stride 1, 8 NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 32, 0, 1, 16, 64), .hint = HINT((1, 8), (0, 4)), .input_size = 3, .inputs = { IN(NHWC(1, 1, 50, 64)), IN(NCHW(64, 32, 1, 16), .std = 0.1, .oihw = 1), IN(NHWC(32)) }, .output_size = 1, .outputs = { NHWC(1, 1, 400, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 stride 2 output padding 1 NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 32, 1, 3, 3, 48), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 16, 15, 48)), IN(NCHW(48, 32, 3, 3), .std = 0.06, .oihw = 1), IN(NHWC(32)) }, .output_size = 1, .outputs = { NHWC(1, 32, 30, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "2x2 stride 3 output padding 2 NCHW", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 32, 2, 2, 2, 48), .hint = HINT((3, 3)), .input_size = 3, .inputs = { IN(NCHW(1, 48, 10, 9)), IN(NCHW(48, 32, 2, 2), .std = 0.1), IN(NCHW(32)) }, .output_size = 1, .outputs = { NCHW(1, 32, 31, 28) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	// In FP32, oneDNN gets these two wrong.
	{ .name = "2x2 stride 2, 1 to 2 columns NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 128, 0, 2, 2, 96), .hint = HINT((2, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 14, 1, 96)), IN(NCHW(96, 128, 2, 2), .std = 0.1, .oihw = 1), IN(NHWC(128)) }, .output_size = 1, .outputs = { NHWC(1, 28, 2, 128) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	// oneDNN divides by 0 for some views of this one.
	{ .name = "1x3 stride 1, 8 NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 31, 0, 1, 3, 160), .hint = HINT((1, 8), (0, 2), (0, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 1, 16, 160)), IN(NHWC(160, 1, 3, 31), .std = 0.1), IN(NHWC(31)) }, .output_size = 1, .outputs = { NHWC(1, 1, 122, 31) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "2x3x1 stride 2, 1, 1 NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 16, 0, 2, 3, 1, 48), .hint = HINT((2, 1, 1), (1, 0, 0), (0, 2, 0)), .input_size = 3, .inputs = { IN(NHWC(3, 3, 4, 4, 48)), IN(NCHW(48, 16, 2, 3, 1), .std = 0.1), IN(NHWC(16)) }, .output_size = 1, .outputs = { NHWC(3, 5, 4, 4, 16) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "3x3 stride 2 begin 0 end 1 NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 24, 0, 3, 3, 32), .hint = HINT((2, 2), (0, 0), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 11, 12, 32)), IN(NCHW(32, 24, 3, 3), .std = 0.1, .oihw = 1), IN(NHWC(24)) }, .output_size = 1, .outputs = { NHWC(1, 22, 24, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "4x4 stride 2 depthwise NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(32, 32, 0, 4, 4, 32), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 16, 14, 32)), IN(NCHW(32, 1, 4, 4), .std = 0.3, .oihw = 1), IN(NHWC(32)) }, .output_size = 1, .outputs = { NHWC(1, 32, 28, 32) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 2 groups NCHW", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(2, 12, 0, 3, 3, 8), .hint = HINT((1, 1), (1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 8, 16, 14)), IN(NCHW(8, 6, 3, 3), .std = 0.2), IN(NCHW(12)) }, .output_size = 1, .outputs = { NCHW(1, 12, 16, 14) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "3x3 dilation 2 NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_DILATION_FORWARD(1, 24, DILATION(2, 2), 3, 3, 32), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 11, 12, 32)), IN(NCHW(32, 24, 3, 3), .std = 0.1, .oihw = 1), IN(NHWC(24)) }, .output_size = 1, .outputs = { NHWC(1, 23, 25, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "OHWI kernel NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 24, 0, 4, 4, 32), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(1, 11, 12, 32)), IN(NHWC(32, 4, 4, 24), .std = 0.1), IN(NHWC(24)) }, .output_size = 1, .outputs = { NHWC(1, 22, 24, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "4x4 stride 2 without batch NHWC", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 24, 0, 4, 4, 32), .hint = HINT((2, 2), (1, 1)), .input_size = 3, .inputs = { IN(NHWC(11, 12, 32)), IN(NCHW(32, 24, 4, 4), .std = 0.1), IN(NHWC(24)) }, .output_size = 1, .outputs = { NHWC(22, 24, 24) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference },
	{ .name = "3x4x4 stride 1, 2, 2 NCHW", .cmd = CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 16, 0, 3, 4, 4, 24), .hint = HINT((1, 2, 2), (1, 1, 1)), .input_size = 3, .inputs = { IN(NCHW(1, 24, 4, 9, 10)), IN(NCHW(24, 16, 3, 4, 4), .std = 0.1), IN(NCHW(16)) }, .output_size = 1, .outputs = { NCHW(1, 16, 4, 18, 20) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _conv_reference })

// MARK - Values That Are Not Finite, Data Types, Large Sources

static ccv_nnc_tensor_t* _conv_device_tensor(const ccv_nnc_tensor_t* const reference, const int datatype, const int device_id)
{
	ccv_nnc_tensor_param_t params = reference->info;
	params.datatype = datatype;
	const parity_tensor_t t = parity_tensor_new(params, 0, device_id);
	parity_from_float(reference->data.f32, t.host->data.u8, ccv_nnc_tensor_count(params), datatype);
	parity_tensor_upload(t);
	ccv_nnc_tensor_free(t.host);
	return t.device;
}

typedef struct {
	const char* name;
	ccv_nnc_cmd_t cmd;
	ccv_nnc_hint_t hint;
	ccv_nnc_tensor_param_t a, w, reference_w, bias, b;
} conv_row_t;

#define CONV_ROWS { \
	{ "3x3 NHWC", CMD_CONVOLUTION_FORWARD(1, 32, 3, 3, 48), HINT((1, 1), (1, 1)), NHWC(1, 24, 26, 48), NCHW(32, 48, 3, 3), NHWC(32, 3, 3, 48), NHWC(32), NHWC(1, 24, 26, 32) }, \
	{ "3x3 NCHW", CMD_CONVOLUTION_FORWARD(1, 32, 3, 3, 48), HINT((1, 1), (1, 1)), NCHW(1, 48, 24, 26), NCHW(32, 48, 3, 3), NCHW(32, 48, 3, 3), NCHW(32), NCHW(1, 32, 24, 26) }, \
	{ "1x1 NCHW", CMD_CONVOLUTION_FORWARD(1, 32, 1, 1, 48), HINT((1, 1)), NCHW(1, 48, 24, 26), NCHW(32, 48, 1, 1), NCHW(32, 48, 1, 1), NCHW(32), NCHW(1, 32, 24, 26) }, \
	{ "4x4 stride 2 transpose NCHW", CMD_CONVOLUTION_TRANSPOSE_FORWARD(1, 32, 0, 4, 4, 48), HINT((2, 2), (1, 1)), NCHW(1, 48, 24, 26), NCHW(48, 32, 4, 4), NCHW(48, 32, 4, 4), NCHW(32), NCHW(1, 32, 48, 52) }, \
}

// Runs a row with these data types, and compares with the CPU. Returns whether it is off.
static int _conv_compare(const conv_row_t* const row, const int a_datatype, const int w_datatype, const int bias_datatype, const int b_datatype, const int is_special, const double tolerance, const int device_id, long* const nonfinite)
{
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, row->a, 0);
	ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new(0, row->w, 0);
	ccv_nnc_tensor_t* const rw = ccv_nnc_tensor_new(0, row->reference_w, 0);
	ccv_nnc_tensor_t* const bias = ccv_nnc_tensor_new(0, row->bias, 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, row->b, 0);
	const size_t count = ccv_nnc_tensor_count(row->b);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 10);
	int i;
	// Values that every data type here can represent.
	for (i = 0; i < ccv_nnc_tensor_count(row->a); i++)
		a->data.f32[i] = (int)(dsfmt_genrand_open_close(&dsfmt) * 64 - 32) / 16.;
	for (i = 0; i < ccv_nnc_tensor_count(row->w); i++)
		w->data.f32[i] = ((int)(dsfmt_genrand_open_close(&dsfmt) * 32) + 0.5) / 256.;
	for (i = 0; i < ccv_nnc_tensor_count(row->bias); i++)
		bias->data.f32[i] = (int)(dsfmt_genrand_open_close(&dsfmt) * 32) / 16.;
	if (is_special)
	{
		a->data.f32[ccv_nnc_tensor_count(row->a) / 7] = NAN;
		a->data.f32[ccv_nnc_tensor_count(row->a) / 5] = INFINITY;
		a->data.f32[ccv_nnc_tensor_count(row->a) / 3] = -INFINITY;
		// The input is finite, but the output is too large for FP16.
		for (i = ccv_nnc_tensor_count(row->a) / 2; i < ccv_nnc_tensor_count(row->a); i++)
			a->data.f32[i] = 60000;
	}
	if (row->reference_w.format == CCV_TENSOR_FORMAT_NHWC)
		parity_oihw_to_ohwi(row->w.dim, w->data.f32, rw->data.f32);
	else
		memcpy(rw->data.f32, w->data.f32, sizeof(float) * ccv_nnc_tensor_count(row->w));
	ccv_nnc_cmd_t cmd = row->cmd;
	cmd.backend = CCV_NNC_BACKEND_CPU_REF;
	int is_bad = ccv_nnc_cmd_exec(cmd, row->hint, 0, TENSOR_LIST(a, rw, bias), TENSOR_LIST(b), 0) != CCV_NNC_EXEC_SUCCESS;
	ccv_nnc_tensor_t* const ga = _conv_device_tensor(a, a_datatype, device_id);
	ccv_nnc_tensor_t* const gw = _conv_device_tensor(w, w_datatype, device_id);
	ccv_nnc_tensor_t* const gbias = _conv_device_tensor(bias, bias_datatype, device_id);
	ccv_nnc_tensor_param_t b_params = row->b;
	b_params.datatype = b_datatype;
	const parity_tensor_t gb = parity_tensor_new(b_params, 0, device_id);
	cmd.backend = PARITY_BACKEND;
	is_bad = ccv_nnc_cmd_exec(cmd, row->hint, 0, TENSOR_LIST(ga, gw, gbias), TENSOR_LIST(gb.device), 0) != CCV_NNC_EXEC_SUCCESS || is_bad;
	parity_tensor_download(gb);
	float* const values = (float*)ccmalloc(sizeof(float) * count);
	float* const expected = (float*)ccmalloc(sizeof(float) * count);
	uint8_t* const typed = (uint8_t*)ccmalloc(sizeof(float) * count);
	parity_to_float(gb.host->data.u8, values, count, b_datatype);
	parity_from_float(b->data.f32, typed, count, b_datatype);
	parity_to_float(typed, expected, count, b_datatype);
	for (i = 0; i < count; i++)
		*nonfinite += !isfinite(expected[i]);
	const parity_stat_t stat = parity_compare(values, expected, count, PARITY_ACCUM, tolerance);
	is_bad = is_bad || stat.nonfinite > 0 || stat.over > 0;
	if (is_bad)
		printf("\n\tfailed: %s, %s * %s + %s = %s on GPU %d, %ld elements over, %ld not finite, max error %.3g\n", row->name, parity_datatype_name(a_datatype), parity_datatype_name(w_datatype), parity_datatype_name(bias_datatype), parity_datatype_name(b_datatype), device_id, stat.over, stat.nonfinite, stat.max_rel);
	ccfree(values);
	ccfree(expected);
	ccfree(typed);
	ccv_nnc_tensor_free(ga);
	ccv_nnc_tensor_free(gw);
	ccv_nnc_tensor_free(gbias);
	parity_tensor_free(gb);
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(rw);
	ccv_nnc_tensor_free(bias);
	ccv_nnc_tensor_free(b);
	return is_bad;
}

TEST_CASE("convolution propagates values that are not finite")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	const conv_row_t rows[] = CONV_ROWS;
	const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };
	int i, j, k, failed = 0;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
		for (j = 0; j < sizeof(rows) / sizeof(rows[0]); j++)
			for (k = 0; k < 3; k++)
			{
				long nonfinite = 0;
				failed += _conv_compare(rows + j, datatypes[k], datatypes[k], datatypes[k], datatypes[k], 1, 4 * parity_epsilon(datatypes[k]) * (datatypes[k] == CCV_32F ? 16 : 1), i, &nonfinite);
				REQUIRE(nonfinite > (datatypes[k] == CCV_16F ? 200 : 60), "the reference should have values that are not finite");
			}
	REQUIRE_EQ(failed, 0, "%d combinations differ from the reference", failed);
}

TEST_CASE("convolution with several data types")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	const conv_row_t rows[] = CONV_ROWS;
	// Input, weights, bias, output.
	const int datatypes[][4] = {
		{ CCV_16F, CCV_32F, CCV_32F, CCV_16F },
		{ CCV_16F, CCV_16F, CCV_16F, CCV_32F },
		{ CCV_32F, CCV_16F, CCV_16F, CCV_32F },
		{ CCV_32F, CCV_32F, CCV_32F, CCV_16F },
		{ CCV_16BF, CCV_16F, CCV_16F, CCV_16BF },
		{ CCV_16F, CCV_16BF, CCV_32F, CCV_16F },
		{ CCV_16F, CCV_16F, CCV_16F, CCV_16BF },
		{ CCV_32F, CCV_32F, CCV_32F, CCV_16BF },
	};
	int i, j, k, failed = 0;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
		for (j = 0; j < sizeof(rows) / sizeof(rows[0]); j++)
			for (k = 0; k < sizeof(datatypes) / sizeof(datatypes[0]); k++)
			{
				long nonfinite = 0;
				const int* const d = datatypes[k];
				failed += _conv_compare(rows + j, d[0], d[1], d[2], d[3], 0, d[3] == CCV_32F ? 1e-5 : 4 * parity_epsilon(d[3]), i, &nonfinite);
				REQUIRE_EQ(nonfinite, 0, "the reference should be finite");
			}
	REQUIRE_EQ(failed, 0, "%d combinations differ from the reference", failed);
}

// Move the channel to the end, or back.
static void _conv_transpose_channel(const int dim[CCV_NNC_MAX_DIM_ALLOC], const float* const nchw, float* const nhwc)
{
	const size_t count = ccv_nnc_dimension_count(dim) / dim[0] / dim[1];
	int n;
	for (n = 0; n < dim[0]; n++)
		parallel_for(i, count) {
			int c;
			for (c = 0; c < dim[1]; c++)
				nhwc[(n * count + i) * dim[1] + c] = nchw[((size_t)n * dim[1] + c) * count + i];
		} parallel_endfor
}

static ccv_nnc_tensor_param_t _conv_channel_last(ccv_nnc_tensor_param_t params)
{
	const int nd = ccv_nnc_tensor_nd(params.dim);
	const int c = params.dim[1];
	int i;
	for (i = 1; i < nd - 1; i++)
		params.dim[i] = params.dim[i + 1];
	params.dim[nd - 1] = c;
	params.format = CCV_TENSOR_FORMAT_NHWC;
	return params;
}

TEST_CASE("large convolution with channel first, compare with channel last")
{
	// These sources are above 64 MiB, thus, they go through the primitive in several parts, while channel last is one piece.
	const struct {
		const char* name;
		ccv_nnc_cmd_t cmd;
		ccv_nnc_hint_t hint;
		ccv_nnc_tensor_param_t a, w, b;
		int is_view;
	} rows[] = {
		{ "3x3", CMD_CONVOLUTION_FORWARD(1, 8, 3, 3, 32), HINT((1, 1), (1, 1)), NCHW(1, 32, 1337, 1000), NCHW(8, 32, 3, 3), NCHW(1, 8, 1337, 1000) },
		{ "3x3 view", CMD_CONVOLUTION_FORWARD(1, 8, 3, 3, 32), HINT((1, 1), (1, 1)), NCHW(1, 32, 1337, 1000), NCHW(8, 32, 3, 3), NCHW(1, 8, 1337, 1000), 1 },
		{ "stride 2 begin 2 end 1", CMD_CONVOLUTION_FORWARD(1, 16, 3, 3, 64), HINT((2, 2), (2, 2), (1, 1)), NCHW(1, 64, 1100, 1002), NCHW(16, 64, 3, 3), NCHW(1, 16, 551, 502) },
		{ "stride 2 begin 0 end 1", CMD_CONVOLUTION_FORWARD(1, 16, 3, 3, 64), HINT((2, 2), (0, 0), (1, 1)), NCHW(1, 64, 1100, 1002), NCHW(16, 64, 3, 3), NCHW(1, 16, 550, 501) },
		{ "5x3 dilation 9, 2 of 2", CMD_CONVOLUTION_DILATION_FORWARD(1, 8, DILATION(9, 2), 5, 3, 24), HINT((1, 1), (18, 2)), NCHW(2, 24, 700, 1111), NCHW(8, 24, 5, 3), NCHW(2, 8, 700, 1111) },
		{ "3x3x3 begin 0, 1, 1", CMD_CONVOLUTION_FORWARD(1, 8, 3, 3, 3, 48), HINT((1, 1, 1), (0, 1, 1)), NCHW(1, 48, 3, 333, 1025), NCHW(8, 48, 3, 3, 3), NCHW(1, 8, 1, 333, 1025) },
		{ "3x3x3", CMD_CONVOLUTION_FORWARD(1, 8, 3, 3, 3, 32), HINT((1, 1, 1), (1, 1, 1)), NCHW(1, 32, 5, 260, 1025), NCHW(8, 32, 3, 3, 3), NCHW(1, 8, 5, 260, 1025) },
	};
	const int datatypes[] = { CCV_32F, CCV_16F };
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	int i, j, k, failed = 0;
	size_t l;
	for (j = 0; j < sizeof(rows) / sizeof(rows[0]); j++)
	{
		const size_t a_count = ccv_nnc_tensor_count(rows[j].a), b_count = ccv_nnc_tensor_count(rows[j].b);
		float* const values = (float*)ccmalloc(sizeof(float) * a_count);
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, _conv_channel_last(rows[j].a), 0);
		ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new(0, rows[j].w, 0);
		uint32_t seed = 10;
		for (l = 0; l < a_count; l++)
		{
			seed = seed * 1664525 + 1013904223;
			values[l] = (int)(seed >> 24) / 128. - 1;
		}
		values[a_count / 3] = NAN;
		values[a_count / 5] = INFINITY;
		for (l = 0; l < ccv_nnc_tensor_count(rows[j].w); l++)
		{
			seed = seed * 1664525 + 1013904223;
			w->data.f32[l] = (int)(seed >> 24) / 1024. - 0.125;
		}
		_conv_transpose_channel(rows[j].a.dim, values, a->data.f32);
		for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
			for (k = 0; k < 2; k++)
			{
				const int datatype = datatypes[k];
				ccv_nnc_tensor_param_t a_params = rows[j].a, b_params = rows[j].b;
				a_params.datatype = b_params.datatype = datatype;
				const parity_tensor_t ga = parity_tensor_new(a_params, rows[j].is_view, i);
				const parity_tensor_t gb = parity_tensor_new(b_params, rows[j].is_view, i);
				uint8_t* const typed = (uint8_t*)ccmalloc(sizeof(float) * a_count);
				parity_from_float(values, typed, a_count, datatype);
				parity_tensor_copy(ga, ga.host->data.u8, typed, 1);
				ccfree(typed);
				parity_tensor_upload(ga);
				parity_tensor_upload(gb);
				ccv_nnc_tensor_t* const gw = _conv_device_tensor(w, datatype, i);
				ccv_nnc_tensor_t* const last_a = _conv_device_tensor(a, datatype, i);
				const parity_tensor_t last_b = parity_tensor_new(_conv_channel_last(b_params), 0, i);
				ccv_nnc_cmd_t cmd = rows[j].cmd;
				cmd.backend = PARITY_BACKEND;
				int is_bad = ccv_nnc_cmd_exec(cmd, rows[j].hint, 0, TENSOR_LIST(ga.tensor, gw), TENSOR_LIST(gb.tensor), 0) != CCV_NNC_EXEC_SUCCESS;
				is_bad = ccv_nnc_cmd_exec(cmd, rows[j].hint, 0, TENSOR_LIST(last_a, gw), TENSOR_LIST(last_b.tensor), 0) != CCV_NNC_EXEC_SUCCESS || is_bad;
				parity_tensor_download(gb);
				parity_tensor_download(last_b);
				float* const x = (float*)ccmalloc(sizeof(float) * b_count);
				float* const y = (float*)ccmalloc(sizeof(float) * b_count);
				uint8_t* const b_typed = (uint8_t*)ccmalloc(sizeof(float) * b_count);
				parity_tensor_copy(gb, gb.host->data.u8, b_typed, 0);
				parity_to_float(b_typed, x, b_count, datatype);
				_conv_transpose_channel(b_params.dim, x, (float*)b_typed);
				parity_to_float(last_b.host->data.u8, y, b_count, datatype);
				const parity_stat_t stat = parity_compare((float*)b_typed, y, b_count, PARITY_ACCUM, parity_tolerance(PARITY_ACCUM, datatype) * parity_epsilon(datatype));
				const long damage = parity_tensor_damage(gb);
				if (is_bad || stat.over || stat.nonfinite || damage)
				{
					printf("\n\tfailed: %s, %s on GPU %d, %ld of %ld elements over, %ld not finite, max error %.3g, %ld bytes out of bounds\n", rows[j].name, parity_datatype_name(datatype), i, stat.over, (long)b_count, stat.nonfinite, stat.max_rel, damage);
					++failed;
				}
				ccfree(x);
				ccfree(y);
				ccfree(b_typed);
				parity_tensor_free(ga);
				parity_tensor_free(gb);
				parity_tensor_free(last_b);
				ccv_nnc_tensor_free(gw);
				ccv_nnc_tensor_free(last_a);
			}
		ccfree(values);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(w);
	}
	REQUIRE_EQ(failed, 0, "%d combinations differ from channel last", failed);
}

TEST_CASE("convolution that is split because one kernel would run for too long")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	enum { CHANNEL = 1024, ROWS = 90 };
	const struct {
		int datatype, rows, cols;
	} cases[] = { { CCV_32F, 256, 192 }, { CCV_16F, 512, 448 } };
	int i, j;
	for (j = 0; j < 2; j++)
	{
		const int device_id = j % ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
		const int datatype = cases[j].datatype, rows = cases[j].rows, cols = cases[j].cols;
		// Rows from the first part to the second one are the same as if there was nothing else.
		ccv_nnc_tensor_param_t params[5] = { NHWC(1, rows, cols, CHANNEL), NCHW(CHANNEL, CHANNEL, 3, 3), NHWC(1, rows, cols, CHANNEL), NHWC(1, ROWS + 2, cols, CHANNEL), NHWC(1, ROWS, cols, CHANNEL) };
		for (i = 0; i < 5; i++)
			params[i].datatype = datatype, params[i] = parity_device_params(params[i], device_id);
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, params[0], 0);
		ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new(0, params[1], 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, params[2], 0);
		ccv_nnc_tensor_t* const c = ccv_nnc_tensor_new(0, params[4], 0);
		ccv_nnc_cmd_exec(CMD_RANDOM_UNIFORM_FORWARD(-1, 1), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(a), 0);
		ccv_nnc_cmd_exec(CMD_RANDOM_UNIFORM_FORWARD(-0.1, 0.1), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(w), 0);
		ccv_nnc_cmd_t cmd = CMD_CONVOLUTION_FORWARD(1, CHANNEL, 3, 3, CHANNEL);
		cmd.backend = PARITY_BACKEND;
		REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, HINT((1, 1), (1, 1)), 0, TENSOR_LIST(a, w), TENSOR_LIST(b), 0), CCV_NNC_EXEC_SUCCESS, "should run");
		// The first part ends close to the middle.
		const int first = rows / 2 - ROWS / 2;
		const size_t row_size = (size_t)cols * CHANNEL * CCV_GET_DATA_TYPE_SIZE(datatype);
		ccv_nnc_tensor_t some_a = ccv_nnc_tensor(a->data.u8 + (first - 1) * row_size, params[3], 0);
		ccv_nnc_tensor_t some_b = ccv_nnc_tensor(b->data.u8 + first * row_size, params[4], 0);
		REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, HINT((1, 1), (0, 1)), 0, TENSOR_LIST(&some_a, w), TENSOR_LIST(c), 0), CCV_NNC_EXEC_SUCCESS, "should run");
		ccv_nnc_tensor_param_t cpu_params = params[4];
		cpu_params.type = CCV_TENSOR_CPU_MEMORY;
		ccv_nnc_tensor_t* const hb = ccv_nnc_tensor_new(0, cpu_params, 0);
		ccv_nnc_tensor_t* const hc = ccv_nnc_tensor_new(0, cpu_params, 0);
		ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(&some_b, c), TENSOR_LIST(hb, hc), 0);
		const size_t count = ccv_nnc_tensor_count(cpu_params);
		float* const x = (float*)ccmalloc(sizeof(float) * count);
		float* const y = (float*)ccmalloc(sizeof(float) * count);
		parity_to_float(hb->data.u8, x, count, datatype);
		parity_to_float(hc->data.u8, y, count, datatype);
		const parity_stat_t stat = parity_compare(x, y, count, PARITY_ACCUM, parity_tolerance(PARITY_ACCUM, datatype) * parity_epsilon(datatype));
		REQUIRE(stat.over == 0 && stat.nonfinite == 0, "%s on GPU %d: %ld over, %ld not finite, max error %g", parity_datatype_name(datatype), device_id, stat.over, stat.nonfinite, stat.max_abs);
		ccfree(x);
		ccfree(y);
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(w);
		ccv_nnc_tensor_free(b);
		ccv_nnc_tensor_free(c);
		ccv_nnc_tensor_free(hb);
		ccv_nnc_tensor_free(hc);
	}
}

TEST_CASE("convolution refuses a part of quantized weights")
{
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	// The palette is at the beginning, and how many codes it is for depends on the shape.
	ccv_nnc_tensor_t* const w = ccv_nnc_tensor_new(0, parity_device_params(ccv_nnc_tensor_palettize(NCHW(32, 16, 3, 3), 8, 128), 0), 0);
	ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, parity_device_params(NHWC(1, 8, 8, 16), 0), 0);
	ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, parity_device_params(NHWC(1, 8, 8, 16), 0), 0);
	ccv_nnc_cmd_exec(CMD_SET_FORWARD(1), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(a), 0);
	ccv_nnc_tensor_param_t params = w->info;
	params.dim[0] = 16;
	ccv_nnc_tensor_view_t part = ccv_nnc_tensor_view(w, params, DIM_ALLOC(16), DIM_ALLOC(144, 9, 3, 1));
	ccv_nnc_cmd_t cmd = CMD_CONVOLUTION_FORWARD(1, 16, 3, 3, 16);
	cmd.backend = PARITY_BACKEND;
	REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, HINT((1, 1), (1, 1)), 0, TENSOR_LIST(a, (ccv_nnc_tensor_t*)&part), TENSOR_LIST(b), 0), CCV_NNC_EXEC_INVALID, "should refuse it");
	ccv_nnc_tensor_free(a);
	ccv_nnc_tensor_free(w);
	ccv_nnc_tensor_free(b);
}

// The backend keeps the weights in the layout that oneDNN prefers (see "Weight Cache" in ccv_nnc_compat_sycl.cpp). If it is eager, it does so
// from the second command on that uses them, however long that takes. Nobody tells it when they change. Whatever was done to the weights,
// commands have to use what is there now.
void ccv_nnc_sycl_weight_cache_info(const int device_id, size_t* const size, size_t* const hit_count, size_t* const new_count);
void ccv_nnc_sycl_weight_cache_set_eager(const int is_eager);

enum {
	CONV_WRITE_CUMEMCPY,
	CONV_WRITE_FROM_CPU,
	CONV_WRITE_SCALE, // By kernels, in place.
	CONV_WRITE_ADD,
	CONV_WRITE_VIEW,
	CONV_WRITE_CONVERT,
	CONV_WRITE_TRANSPOSE,
	CONV_WRITE_DECODE,
	CONV_WRITE_FILE,
	CONV_WRITE_NEW_TENSOR,
	CONV_WRITE_COUNT
};

static int _conv_run(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, ccv_nnc_tensor_t* const a, ccv_nnc_tensor_t* const w, ccv_nnc_tensor_t* const b, ccv_nnc_stream_context_t* const stream)
{
	return ccv_nnc_cmd_exec(cmd, hint, 0, TENSOR_LIST(a, w), TENSOR_LIST(b), stream) != CCV_NNC_EXEC_SUCCESS;
}

static ccv_nnc_tensor_t* _conv_copy(const ccv_nnc_tensor_t* const tensor, const int type)
{
	ccv_nnc_tensor_param_t params = tensor->info;
	params.type = type;
	ccv_nnc_tensor_t* const copy = ccv_nnc_tensor_new(0, params, 0);
	ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)tensor), TENSOR_LIST(copy), 0);
	return copy;
}

TEST_CASE("convolution with weights that change")
{
	const struct {
		const char* name;
		ccv_nnc_cmd_t cmd;
		ccv_nnc_hint_t hint;
		ccv_nnc_tensor_param_t a, w, b;
	} rows[] = {
		{ "3x3 NHWC", CMD_CONVOLUTION_FORWARD(1, 320, 3, 3, 320), HINT((1, 1), (1, 1)), NHWC(2, 32, 32, 320), NCHW(320, 320, 3, 3), NHWC(2, 32, 32, 320) },
		{ "3x3 stride 2 NHWC", CMD_CONVOLUTION_FORWARD(1, 128, 3, 3, 64), HINT((2, 2), (1, 1)), NHWC(1, 64, 64, 64), NCHW(128, 64, 3, 3), NHWC(1, 32, 32, 128) },
		{ "1x1 NHWC", CMD_CONVOLUTION_FORWARD(1, 256, 1, 1, 128), HINT((1, 1)), NHWC(1, 48, 48, 128), NCHW(256, 128, 1, 1), NHWC(1, 48, 48, 256) },
		{ "3x3 NCHW", CMD_CONVOLUTION_FORWARD(1, 64, 3, 3, 96), HINT((1, 1), (1, 1)), NCHW(1, 96, 40, 40), NCHW(64, 96, 3, 3), NCHW(1, 64, 40, 40) },
	};
	enum { RUNS = 3 };
	const int device_count = ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU);
	GUARD_ELSE_RETURN(device_count > 0);
	ccv_nnc_sycl_weight_cache_set_eager(1);
	int d, r, i, j, k, round;
	for (d = 0; d < device_count; d++)
	{
		int type = CCV_STREAM_CONTEXT_GPU;
		CCV_STREAM_SET_DEVICE_ID(type, d);
		ccv_nnc_stream_context_t* const stream = ccv_nnc_stream_context_new(type);
		size_t size, hit_count, new_count, last_hit_count;
		ccv_nnc_sycl_weight_cache_info(d, &size, &last_hit_count, &new_count);
		int reused = 0;
		for (r = 0; r < sizeof(rows) / sizeof(rows[0]); r++)
		{
			dsfmt_t dsfmt;
			dsfmt_init_gen_rand(&dsfmt, r + 1);
			ccv_nnc_tensor_t* const fa = ccv_nnc_tensor_new(0, rows[r].a, 0);
			for (i = 0; i < ccv_nnc_tensor_count(rows[r].a); i++)
				fa->data.f32[i] = dsfmt_genrand_open_close(&dsfmt) * 2 - 1;
			ccv_nnc_tensor_t* const a = _conv_device_tensor(fa, CCV_16F, d);
			ccv_nnc_tensor_param_t w_params = rows[r].w, b_params = rows[r].b;
			w_params.datatype = b_params.datatype = CCV_16F;
			const size_t count = ccv_nnc_tensor_count(w_params);
			const size_t w_size = ccv_nnc_tensor_data_size_without_padding(w_params);
			const size_t b_size = ccv_nnc_tensor_data_size_without_padding(b_params);
			// What the weights are after each write, and what this gives if nothing can be kept because they are new and only used once.
			ccv_nnc_tensor_t* hw[CONV_WRITE_COUNT];
			ccv_nnc_tensor_t* expected[CONV_WRITE_COUNT];
			int failed = 0;
			ccv_nnc_tensor_t* const fw = ccv_nnc_tensor_new(0, rows[r].w, 0);
			for (i = 0; i < CONV_WRITE_COUNT; i++)
			{
				hw[i] = ccv_nnc_tensor_new(0, w_params, 0);
				for (j = 0; j < count; j++)
					fw->data.f32[j] = ((int)(dsfmt_genrand_open_close(&dsfmt) * 64) - 31.5) / 512.;
				parity_from_float(fw->data.f32, hw[i]->data.u8, count, CCV_16F);
			}
			ccv_nnc_tensor_t* const qw = ccv_nnc_tensor_new(0, ccv_nnc_tensor_palettize(w_params, 8, 1280), 0);
			const size_t qw_size = ccv_nnc_tensor_data_size_without_padding(qw->info);
			REQUIRE_EQ(ccv_nnc_palettize(hw[CONV_WRITE_DECODE]->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, count, 8, 1280, qw->data.u8, qw_size), qw_size, "should palettize the weights");
			ccv_nnc_tensor_t* const gqw = _conv_copy(qw, parity_device_params(w_params, d).type);
			ccv_nnc_depalettize(qw->data.u8, CCV_16F, CCV_TENSOR_CPU_MEMORY, qw_size, 8, 1280, hw[CONV_WRITE_DECODE]->data.u8, count);
			// Half of what the one before is.
			parity_to_float(hw[CONV_WRITE_SCALE - 1]->data.u8, fw->data.f32, count, CCV_16F);
			for (j = 0; j < count; j++)
				fw->data.f32[j] *= 0.5;
			parity_from_float(fw->data.f32, hw[CONV_WRITE_SCALE]->data.u8, count, CCV_16F);
			// And that plus something.
			for (j = 0; j < count; j++)
				fw->data.f32[j] += (j % 7 - 3) / 64.;
			parity_from_float(fw->data.f32, hw[CONV_WRITE_ADD]->data.u8, count, CCV_16F);
			ccv_nnc_tensor_t* const fdelta = ccv_nnc_tensor_new(0, rows[r].w, 0);
			for (j = 0; j < count; j++)
				fdelta->data.f32[j] = (j % 7 - 3) / 64.;
			ccv_nnc_tensor_t* const delta = _conv_device_tensor(fdelta, CCV_16F, d);
			// Then only some of the outer channels are written.
			const int part_ofs = w_params.dim[0] / 4, part_dim = w_params.dim[0] / 2;
			const size_t row_size = w_size / w_params.dim[0];
			memcpy(hw[CONV_WRITE_VIEW]->data.u8, hw[CONV_WRITE_ADD]->data.u8, part_ofs * row_size);
			memcpy(hw[CONV_WRITE_VIEW]->data.u8 + (part_ofs + part_dim) * row_size, hw[CONV_WRITE_ADD]->data.u8 + (part_ofs + part_dim) * row_size, w_size - (part_ofs + part_dim) * row_size);
			for (i = 0; i < CONV_WRITE_COUNT; i++)
			{
				ccv_nnc_tensor_t* const w = _conv_copy(hw[i], parity_device_params(w_params, d).type);
				ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, parity_device_params(b_params, d), 0);
				failed += _conv_run(rows[r].cmd, rows[r].hint, a, w, b, 0);
				expected[i] = _conv_copy(b, CCV_TENSOR_CPU_MEMORY);
				ccv_nnc_tensor_free(w);
				ccv_nnc_tensor_free(b);
				if (i > 0)
					{ REQUIRE(memcmp(expected[i]->data.u8, expected[i - 1]->data.u8, b_size) != 0, "other weights should give another result"); }
			}
			ccv_nnc_tensor_t* gw[CONV_WRITE_COUNT];
			for (i = 0; i < CONV_WRITE_COUNT; i++)
				gw[i] = _conv_copy(hw[i], parity_device_params(w_params, d).type);
			parity_to_float(hw[CONV_WRITE_CONVERT]->data.u8, fw->data.f32, count, CCV_16F);
			ccv_nnc_tensor_t* const convert = _conv_device_tensor(fw, CCV_32F, d);
			// The same with the first two dimensions swapped.
			ccv_nnc_tensor_param_t swapped_params = w_params;
			swapped_params.dim[0] = w_params.dim[1], swapped_params.dim[1] = w_params.dim[0];
			ccv_nnc_tensor_t* const swapped = ccv_nnc_tensor_new(0, parity_device_params(swapped_params, d), 0);
			failed += ccv_nnc_cmd_exec(CMD_TRANSPOSE_FORWARD(0, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(gw[CONV_WRITE_TRANSPOSE]), TENSOR_LIST(swapped), 0) != CCV_NNC_EXEC_SUCCESS;
			char path[] = "/tmp/sycl.convolution.tests.XXXXXX";
			const int fd = mkstemp(path);
			REQUIRE(fd >= 0, "should be able to create a file");
			unlink(path);
			REQUIRE_EQ(pwrite(fd, hw[CONV_WRITE_FILE]->data.u8, w_size, 0), w_size, "should be able to write the file");
			ccv_nnc_tensor_t* w = _conv_copy(hw[CONV_WRITE_NEW_TENSOR], parity_device_params(w_params, d).type);
			ccv_nnc_tensor_t* b[RUNS];
			for (k = 0; k < RUNS; k++)
			{
				b[k] = ccv_nnc_tensor_new(0, parity_device_params(b_params, d), 0);
				failed += _conv_run(rows[r].cmd, rows[r].hint, a, w, b[k], stream);
			}
			REQUIRE_EQ(failed, 0, "%s should run on GPU %d", rows[r].name, d);
			for (round = 0; round < 3 * CONV_WRITE_COUNT; round++)
			{
				const int write = round % CONV_WRITE_COUNT;
				int status = CCV_NNC_EXEC_SUCCESS;
				switch (write)
				{
					case CONV_WRITE_CUMEMCPY:
						cumemcpy(w->data.u8, w->info.type, hw[write]->data.u8, CCV_TENSOR_CPU_MEMORY, w_size);
						break;
					case CONV_WRITE_FROM_CPU:
						status = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(hw[write]), TENSOR_LIST(w), stream);
						break;
					case CONV_WRITE_SCALE:
						status = ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(0.5), ccv_nnc_no_hint, 0, TENSOR_LIST(w), TENSOR_LIST(w), stream);
						break;
					case CONV_WRITE_ADD: // Like a LoRA.
						status = ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(w, delta), TENSOR_LIST(w), stream);
						break;
					case CONV_WRITE_VIEW: {
						ccv_nnc_tensor_param_t part_params = w->info;
						part_params.dim[0] = part_dim;
						int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
						parity_get_stride(w->info.dim, stride);
						ccv_nnc_tensor_view_t from = ccv_nnc_tensor_view(gw[write], part_params, DIM_ALLOC(part_ofs), stride);
						ccv_nnc_tensor_view_t to = ccv_nnc_tensor_view(w, part_params, DIM_ALLOC(part_ofs), stride);
						status = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)&from), TENSOR_LIST((ccv_nnc_tensor_t*)&to), stream);
						break;
					}
					case CONV_WRITE_CONVERT:
						status = ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(convert), TENSOR_LIST(w), stream);
						break;
					case CONV_WRITE_TRANSPOSE:
						status = ccv_nnc_cmd_exec(CMD_TRANSPOSE_FORWARD(0, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(swapped), TENSOR_LIST(w), stream);
						break;
					case CONV_WRITE_DECODE:
						ccv_nnc_depalettize(gqw->data.u8, CCV_16F, CCV_TENSOR_GET_MEMORY(w->info.type), qw_size, 8, 1280, w->data.u8, count);
						break;
					case CONV_WRITE_FILE:
						cufileread(fd, 0, w->data.u8, w_size);
						break;
					case CONV_WRITE_NEW_TENSOR: {
						const uint8_t* const old = w->data.u8;
						ccv_nnc_tensor_free(w);
						w = _conv_copy(hw[write], parity_device_params(w_params, d).type);
						reused += w->data.u8 == old;
						break;
					}
				}
				REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "write %d of %s should run", write, rows[r].name);
				for (k = 0; k < RUNS; k++) // The first time these are new, then they are kept, then used again.
					failed += _conv_run(rows[r].cmd, rows[r].hint, a, w, b[k], stream);
				ccv_nnc_stream_context_wait(stream);
				for (k = 0; k < RUNS; k++)
				{
					ccv_nnc_tensor_t* const hb = _conv_copy(b[k], CCV_TENSOR_CPU_MEMORY);
					const int is_different = memcmp(hb->data.u8, expected[write]->data.u8, b_size) != 0;
					ccv_nnc_tensor_free(hb);
					REQUIRE(!is_different, "run %d after write %d in round %d should use the new weights, %s on GPU %d", k, write, round, rows[r].name, d);
				}
			}
			REQUIRE_EQ(failed, 0, "all commands should run");
			close(fd);
			for (i = 0; i < CONV_WRITE_COUNT; i++)
			{
				ccv_nnc_tensor_free(hw[i]);
				ccv_nnc_tensor_free(gw[i]);
				ccv_nnc_tensor_free(expected[i]);
			}
			for (k = 0; k < RUNS; k++)
				ccv_nnc_tensor_free(b[k]);
			ccv_nnc_tensor_free(fa);
			ccv_nnc_tensor_free(a);
			ccv_nnc_tensor_free(fw);
			ccv_nnc_tensor_free(w);
			ccv_nnc_tensor_free(qw);
			ccv_nnc_tensor_free(gqw);
			ccv_nnc_tensor_free(fdelta);
			ccv_nnc_tensor_free(delta);
			ccv_nnc_tensor_free(convert);
			ccv_nnc_tensor_free(swapped);
		}
		REQUIRE(reused > 0, "one of the new weights should have the address of the old ones, otherwise this doesn't test it");
		ccv_nnc_sycl_weight_cache_info(d, &size, &hit_count, &new_count);
		if (!getenv("CCV_SYCL_WEIGHT_CACHE_MEMORY_MB"))
			{ REQUIRE(hit_count - last_hit_count >= CONV_WRITE_COUNT, "weights should be kept, otherwise this doesn't test it, there were %d", (int)(hit_count - last_hit_count)); }
		ccv_nnc_stream_context_free(stream);
	}
	ccv_nnc_sycl_weight_cache_set_eager(0);
}

#include "case_main.h"
