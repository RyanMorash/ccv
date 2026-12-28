#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include "nnc_parity.h"

// UPSAMPLE, AVERAGE_POOL, MAX_POOL, PAD and GRID_SAMPLE.

TEST_SETUP()
{
	ccv_nnc_init();
}

// The definition, for any scale. The CPU backend only makes images larger, and for some sizes, such as bilinear from 3 to 19, takes the
// pixel after the next one where the coordinate is right below an integer.
static int _upsample_reference(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	const int is_nchw = inputs[0]->info.format == CCV_TENSOR_FORMAT_NCHW;
	const int nd = ccv_nnc_tensor_nd(inputs[0]->info.dim);
	const int* const adim = inputs[0]->info.dim + nd - 3;
	const int* const bdim = outputs[0]->info.dim + nd - 3;
	const int batch_size = nd == 4 ? inputs[0]->info.dim[0] : 1;
	const int channels = is_nchw ? adim[0] : adim[2];
	const int align_corners = op->cmd.info.upsample.align_corners;
	const int asize[2] = { adim[is_nchw], adim[is_nchw + 1] };
	const int bsize[2] = { bdim[is_nchw], bdim[is_nchw + 1] };
	int i, j, k, x[2];
	for (i = 0; i < batch_size; i++)
		for (x[0] = 0; x[0] < bsize[0]; x[0]++)
			for (x[1] = 0; x[1] < bsize[1]; x[1]++)
			{
				int x0[2], x1[2];
				double w1[2];
				for (j = 0; j < 2; j++)
				{
					const float scale = align_corners ? (float)(asize[j] - 1) / ccv_max(1, bsize[j] - 1) : (float)asize[j] / bsize[j];
					if (op->cmd.info.upsample.type == CCV_NNC_UPSAMPLE_NEAREST)
					{
						x0[j] = x1[j] = ccv_min((int)(align_corners ? (float)(x[j] * scale) + 0.5 : (x[j] + 0.5) * scale), asize[j] - 1);
						w1[j] = 0;
						continue;
					}
					const float center = align_corners ? (float)(x[j] * scale) : (float)((x[j] + 0.5) * scale - 0.5);
					x0[j] = ccv_min((int)ccv_max(center, 0), asize[j] - 1);
					x1[j] = center < 0 ? 0 : ccv_min(x0[j] + 1, asize[j] - 1);
					w1[j] = center - x0[j];
				}
				for (k = 0; k < channels; k++)
				{
#define AT(_t, _size, _h, _w) (_t)->data.f32[is_nchw ? (((size_t)i * channels + k) * _size[0] + (_h)) * _size[1] + (_w) : (((size_t)i * _size[0] + (_h)) * _size[1] + (_w)) * channels + k]
					double sum = AT(inputs[0], asize, x0[0], x0[1]);
					if (op->cmd.info.upsample.type == CCV_NNC_UPSAMPLE_BILINEAR)
						sum = sum * (1 - w1[0]) * (1 - w1[1]) + AT(inputs[0], asize, x0[0], x1[1]) * (1 - w1[0]) * w1[1] +
							AT(inputs[0], asize, x1[0], x0[1]) * w1[0] * (1 - w1[1]) + AT(inputs[0], asize, x1[0], x1[1]) * w1[0] * w1[1];
					AT(outputs[0], bsize, x[0], x[1]) = sum;
#undef AT
				}
			}
	return CCV_NNC_EXEC_SUCCESS;
}

PARITY_CASE("parity upsample nearest",
	{ .name = "nearest NHWC", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .input_size = 1, .inputs = { IN(NHWC(1, 32, 24, 64)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .input_size = 1, .inputs = { IN(NCHW(1, 12, 31, 24)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW VAE", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .input_size = 1, .inputs = { IN(NCHW(1, 512, 64, 64)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NHWC UNet", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .input_size = 1, .inputs = { IN(NHWC(2, 32, 32, 320)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW narrow", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .input_size = 1, .inputs = { IN(NCHW(2, 5, 9, 3)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW odd", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .input_size = 1, .inputs = { IN(NCHW(2, 3, 7, 13)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NHWC RGB", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .input_size = 1, .inputs = { IN(NHWC(2, 17, 13, 3)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW without batch", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .input_size = 1, .inputs = { IN(NCHW(16, 9, 11)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NHWC without batch", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .input_size = 1, .inputs = { IN(NHWC(9, 11, 16)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW x4", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 4, 4, 0), .input_size = 1, .inputs = { IN(NCHW(1, 8, 16, 17)) }, .output_size = 1, .outputs = { NCHW(1, 8, 64, 68) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW x3", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 3, 3, 0), .input_size = 1, .inputs = { IN(NCHW(1, 8, 16, 17)) }, .output_size = 1, .outputs = { NCHW(1, 8, 48, 51) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW only width", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 1, 0), .input_size = 1, .inputs = { IN(NCHW(1, 8, 16, 17)) }, .output_size = 1, .outputs = { NCHW(1, 8, 16, 34) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NHWC only height", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 1, 2, 0), .input_size = 1, .inputs = { IN(NHWC(1, 16, 17, 8)) }, .output_size = 1, .outputs = { NHWC(1, 32, 17, 8) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW same size", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 1, 1, 0), .input_size = 1, .inputs = { IN(NCHW(1, 8, 16, 17)) }, .output_size = 1, .outputs = { NCHW(1, 8, 16, 17) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW fractional", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 1.5667, 1.65, 0), .input_size = 1, .inputs = { IN(NCHW(1, 8, 20, 30)) }, .output_size = 1, .outputs = { NCHW(1, 8, 33, 47) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NHWC fractional", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 1.5667, 1.65, 0), .input_size = 1, .inputs = { IN(NHWC(1, 20, 30, 12)) }, .output_size = 1, .outputs = { NHWC(1, 33, 47, 12) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW long fractional", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 1.3, 1, 0), .input_size = 1, .inputs = { IN(NCHW(1, 1, 2, 3001)) }, .output_size = 1, .outputs = { NCHW(1, 1, 2, 4099) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW align corners", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 1), .input_size = 1, .inputs = { IN(NCHW(1, 8, 21, 30)) }, .output_size = 1, .outputs = { NCHW(1, 8, 42, 60) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NHWC align corners", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 1.9, 1.7, 1), .input_size = 1, .inputs = { IN(NHWC(1, 20, 30, 12)) }, .output_size = 1, .outputs = { NHWC(1, 34, 57, 12) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "nearest NCHW smaller", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 0.4, 0.5, 0), .input_size = 1, .inputs = { IN(NCHW(1, 8, 32, 35)) }, .output_size = 1, .outputs = { NCHW(1, 8, 16, 14) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _upsample_reference },
	{ .name = "nearest NHWC smaller align corners", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 0.4, 0.5, 1), .input_size = 1, .inputs = { IN(NHWC(1, 32, 35, 8)) }, .output_size = 1, .outputs = { NHWC(1, 16, 14, 8) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _upsample_reference })

PARITY_CASE("parity upsample bilinear",
	{ .name = "bilinear NHWC", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 2, 2, 0), .input_size = 1, .inputs = { IN(NHWC(1, 32, 24, 16)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NCHW", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 2, 2, 0), .input_size = 1, .inputs = { IN(NCHW(2, 16, 33, 31)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NCHW x8", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 8, 8, 0), .input_size = 1, .inputs = { IN(NCHW(1, 1, 60, 80)) }, .output_size = 1, .outputs = { NCHW(1, 1, 480, 640) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NHWC RGB", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 2, 2, 0), .input_size = 1, .inputs = { IN(NHWC(1, 17, 13, 3)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NCHW narrow", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 2, 2, 0), .input_size = 1, .inputs = { IN(NCHW(1, 4, 5, 1)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NCHW without batch", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 2, 2, 0), .input_size = 1, .inputs = { IN(NCHW(16, 9, 11)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NHWC without batch", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 2, 2, 0), .input_size = 1, .inputs = { IN(NHWC(9, 11, 16)) }, .output_size = 1, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NCHW fractional", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 1.5667, 1.65, 0), .input_size = 1, .inputs = { IN(NCHW(1, 8, 20, 30)) }, .output_size = 1, .outputs = { NCHW(1, 8, 33, 47) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NHWC fractional", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 1.5667, 1.65, 0), .input_size = 1, .inputs = { IN(NHWC(1, 20, 30, 12)) }, .output_size = 1, .outputs = { NHWC(1, 33, 47, 12) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NHWC align corners", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 2, 2, 1), .input_size = 1, .inputs = { IN(NHWC(1, 37, 37, 32)) }, .output_size = 1, .outputs = { NHWC(1, 74, 74, 32) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS },
	{ .name = "bilinear NCHW align corners", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 1.75, 1.75, 1), .input_size = 1, .inputs = { IN(NCHW(1, 4, 148, 148)) }, .output_size = 1, .outputs = { NCHW(1, 4, 259, 259) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS, .reference = _upsample_reference },
	{ .name = "bilinear NCHW right below an integer", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 6.3333, 6.3333, 0), .input_size = 1, .inputs = { IN(NCHW(1, 4, 3, 3)) }, .output_size = 1, .outputs = { NCHW(1, 4, 19, 19) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS, .reference = _upsample_reference },
	{ .name = "bilinear NHWC align corners right below an integer", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 27.6667, 27.6667, 1), .input_size = 1, .inputs = { IN(NHWC(1, 3, 3, 4)) }, .output_size = 1, .outputs = { NHWC(1, 83, 83, 4) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS, .reference = _upsample_reference },
	{ .name = "bilinear NCHW smaller", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 0.4, 0.5, 0), .input_size = 1, .inputs = { IN(NCHW(1, 8, 32, 35)) }, .output_size = 1, .outputs = { NCHW(1, 8, 16, 14) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS, .reference = _upsample_reference },
	{ .name = "bilinear NHWC smaller align corners", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 0.4, 0.5, 1), .input_size = 1, .inputs = { IN(NHWC(1, 32, 35, 8)) }, .output_size = 1, .outputs = { NHWC(1, 16, 14, 8) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS, .reference = _upsample_reference },
	{ .name = "bilinear NCHW to one pixel", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 0.1, 0.1, 1), .input_size = 1, .inputs = { IN(NCHW(1, 8, 10, 10)) }, .output_size = 1, .outputs = { NCHW(1, 8, 1, 1) }, .kind = PARITY_POINTWISE, .views = PARITY_VIEWS, .reference = _upsample_reference })

// The CPU backends only pool a single image in NHWC.
static int _pool_reference(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	ccv_nnc_tensor_t* const x[] = { inputs[0], outputs[0] };
	const int is_nchw = inputs[0]->info.format == CCV_TENSOR_FORMAT_NCHW;
	const int nd = ccv_nnc_tensor_nd(inputs[0]->info.dim);
	const int batch_size = nd == 4 ? inputs[0]->info.dim[0] : 1;
	ccv_nnc_cmd_t cmd = op->cmd;
	ccv_nnc_tensor_t* y[2];
	int i, j, k, c, status = CCV_NNC_EXEC_SUCCESS;
	cmd.backend = CCV_NNC_BACKEND_CPU_REF;
	for (i = 0; i < 2; i++)
	{
		const int* const dim = x[i]->info.dim + nd - 3;
		y[i] = ccv_nnc_tensor_new(0, is_nchw ? NHWC(dim[1], dim[2], dim[0]) : NHWC(dim[0], dim[1], dim[2]), 0);
	}
	for (i = 0; status == CCV_NNC_EXEC_SUCCESS && i < batch_size; i++)
		for (j = 0; j < 2; j++)
		{
			const int channels = y[j]->info.dim[2];
			const int count = y[j]->info.dim[0] * y[j]->info.dim[1];
			float* const xp = x[j]->data.f32 + (size_t)i * count * channels;
			float* const yp = y[j]->data.f32;
			if (j == 1)
				status = ccv_nnc_cmd_exec(cmd, op->hint, op->flags, TENSOR_LIST(y[0]), TENSOR_LIST(y[1]), 0);
			for (k = 0; k < count; k++)
				for (c = 0; c < channels; c++)
				{
					float* const p = xp + (is_nchw ? c * count + k : k * channels + c);
					if (j == 0)
						yp[k * channels + c] = *p;
					else
						*p = yp[k * channels + c];
				}
		}
	for (i = 0; i < 2; i++)
		ccv_nnc_tensor_free(y[i]);
	return status;
}

PARITY_CASE("parity pool",
	{ .name = "average pool 2x2 NHWC", .cmd = CMD_AVERAGE_POOL_FORWARD(2, 2), .hint = HINT((2, 2)), .input_size = 1, .inputs = { IN(NHWC(2, 32, 32, 16)) }, .output_size = 1, .outputs = { NHWC(2, 16, 16, 16) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "average pool 2x2 NCHW", .cmd = CMD_AVERAGE_POOL_FORWARD(2, 2), .hint = HINT((2, 2)), .input_size = 1, .inputs = { IN(NCHW(2, 320, 32, 32)) }, .output_size = 1, .outputs = { NCHW(2, 320, 16, 16) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "average pool 3x3 with border NCHW", .cmd = CMD_AVERAGE_POOL_FORWARD(3, 3), .hint = HINT((2, 2), (1, 1)), .input_size = 1, .inputs = { IN(NCHW(2, 16, 33, 31)) }, .output_size = 1, .outputs = { NCHW(2, 16, 17, 16) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "average pool 3x3 with border NHWC", .cmd = CMD_AVERAGE_POOL_FORWARD(3, 3), .hint = HINT((1, 1), (1, 1)), .input_size = 1, .inputs = { IN(NHWC(2, 33, 31, 5)) }, .output_size = 1, .outputs = { NHWC(2, 33, 31, 5) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "average pool 8x8 NHWC", .cmd = CMD_AVERAGE_POOL_FORWARD(8, 8), .hint = HINT((8, 8)), .input_size = 1, .inputs = { IN(NHWC(1, 64, 48, 12)) }, .output_size = 1, .outputs = { NHWC(1, 8, 6, 12) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "average pool 16x16 NCHW", .cmd = CMD_AVERAGE_POOL_FORWARD(16, 16), .hint = HINT((16, 16)), .input_size = 1, .inputs = { IN(NCHW(1, 8, 64, 48)) }, .output_size = 1, .outputs = { NCHW(1, 8, 4, 3) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "average pool 9x9 with border NCHW", .cmd = CMD_AVERAGE_POOL_FORWARD(9, 9), .hint = HINT((3, 2), (4, 3)), .input_size = 1, .inputs = { IN(NCHW(1, 8, 21, 19)) }, .output_size = 1, .outputs = { NCHW(1, 8, 7, 9) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "average pool of the image NCHW", .cmd = CMD_AVERAGE_POOL_FORWARD(37, 41), .hint = HINT((1, 1)), .input_size = 1, .inputs = { IN(NCHW(2, 64, 37, 41)) }, .output_size = 1, .outputs = { NCHW(2, 64, 1, 1) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "average pool of the image NHWC", .cmd = CMD_AVERAGE_POOL_FORWARD(64, 64), .hint = HINT((1, 1)), .input_size = 1, .inputs = { IN(NHWC(2, 64, 64, 15)) }, .output_size = 1, .outputs = { NHWC(2, 1, 1, 15) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "average pool without batch NCHW", .cmd = CMD_AVERAGE_POOL_FORWARD(2, 3), .hint = HINT((2, 3)), .input_size = 1, .inputs = { IN(NCHW(16, 22, 33)) }, .output_size = 1, .outputs = { NCHW(16, 11, 11) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "max pool 2x2 NHWC", .cmd = CMD_MAX_POOL_FORWARD(2, 2), .hint = HINT((2, 2)), .input_size = 1, .inputs = { IN(NHWC(2, 32, 32, 16)) }, .output_size = 1, .outputs = { NHWC(2, 16, 16, 16) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "max pool 3x3 with border NCHW", .cmd = CMD_MAX_POOL_FORWARD(3, 3), .hint = HINT((2, 2), (1, 1)), .input_size = 1, .inputs = { IN(NCHW(2, 16, 33, 31)) }, .output_size = 1, .outputs = { NCHW(2, 16, 17, 16) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "max pool 5x5 with border NCHW", .cmd = CMD_MAX_POOL_FORWARD(5, 5), .hint = HINT((1, 1), (2, 2)), .input_size = 1, .inputs = { IN(NCHW(1, 1, 64, 80)) }, .output_size = 1, .outputs = { NCHW(1, 1, 64, 80) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "max pool 5x5 with border NHWC", .cmd = CMD_MAX_POOL_FORWARD(5, 5), .hint = HINT((1, 1), (2, 2)), .input_size = 1, .inputs = { IN(NHWC(1, 64, 80, 1)) }, .output_size = 1, .outputs = { NHWC(1, 64, 80, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "max pool 11x9 NHWC", .cmd = CMD_MAX_POOL_FORWARD(11, 9), .hint = HINT((3, 2), (5, 4)), .input_size = 1, .inputs = { IN(NHWC(1, 33, 28, 7)) }, .output_size = 1, .outputs = { NHWC(1, 11, 14, 7) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "max pool of the image NCHW", .cmd = CMD_MAX_POOL_FORWARD(37, 41), .hint = HINT((1, 1)), .input_size = 1, .inputs = { IN(NCHW(2, 64, 37, 41)) }, .output_size = 1, .outputs = { NCHW(2, 64, 1, 1) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pool_reference },
	{ .name = "max pool without batch NHWC", .cmd = CMD_MAX_POOL_FORWARD(2, 2), .hint = HINT((2, 2)), .input_size = 1, .inputs = { IN(NHWC(22, 34, 16)) }, .output_size = 1, .outputs = { NHWC(11, 17, 16) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pool_reference })

// The definition, for any number of dimensions. The CPU backend has up to 4.
static int _pad_reference(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	const int* const adim = inputs[0]->info.dim;
	const int* const bdim = outputs[0]->info.dim;
	const int nd = ccv_nnc_tensor_nd(adim);
	const size_t count = ccv_nnc_tensor_count(outputs[0]->info);
	int index[CCV_NNC_MAX_DIM_ALLOC] = {};
	size_t i;
	int j;
	for (i = 0; i < count; i++)
	{
		size_t offset = 0;
		int is_inside = 1;
		for (j = 0; j < nd; j++)
		{
			int x = index[j] - op->cmd.info.size.dim[j];
			if (op->cmd.info.pad.type == CCV_NNC_PAD_REFLECT)
			{
				x = abs(x);
				x = x >= adim[j] ? 2 * (adim[j] - 1) - x : x;
			} else if (op->cmd.info.pad.type == CCV_NNC_PAD_REPLICATE)
				x = ccv_clamp(x, 0, adim[j] - 1);
			is_inside = is_inside && x >= 0 && x < adim[j];
			offset = offset * adim[j] + x;
		}
		outputs[0]->data.f32[i] = is_inside ? inputs[0]->data.f32[offset] : 0;
		for (j = nd - 1; j >= 0 && ++index[j] == bdim[j]; j--)
			index[j] = 0;
	}
	return CCV_NNC_EXEC_SUCCESS;
}

PARITY_CASE("parity pad",
	{ .name = "pad zero", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (0, 1, 2, 0), (0, 2, 1, 0)), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 16)) }, .output_size = 1, .outputs = { NHWC(2, 34, 36, 16) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad zero NCHW", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (0, 0, 0, 0), (0, 0, 1, 1)), .input_size = 1, .inputs = { IN(NCHW(1, 96, 32, 40)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad zero NHWC end", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (0, 0, 0, 0), (0, 1, 1, 0)), .input_size = 1, .inputs = { IN(NHWC(1, 32, 40, 96)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad zero frames", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (2, 0, 0, 0), (0, 0, 0, 0)), .input_size = 1, .inputs = { IN(NHWC(3, 16, 20, 32)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad zero 3-D", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (0, 1, 0), (0, 0, 0)), .input_size = 1, .inputs = { IN(NHWC(8, 77, 64)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad zero 2-D", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (1, 0), (0, 0)), .input_size = 1, .inputs = { IN(NHWC(77, 768)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad zero 1-D", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (3), (7)), .input_size = 1, .inputs = { IN(NHWC(123)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pad_reference },
	{ .name = "pad zero audio", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (0, 0, 2, 1), (0, 0, 0, 1)), .input_size = 1, .inputs = { IN(NCHW(1, 8, 25, 16)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad zero everywhere", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (1, 2, 3, 5), (2, 1, 1, 4)), .input_size = 1, .inputs = { IN(NHWC(2, 3, 5, 13)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad zero nothing", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (0, 0, 0, 0), (0, 0, 0, 0)), .input_size = 1, .inputs = { IN(NHWC(2, 3, 5, 13)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad replicate", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REPLICATE, (0, 1, 2, 0), (0, 2, 1, 0)), .input_size = 1, .inputs = { IN(NHWC(2, 31, 33, 16)) }, .output_size = 1, .outputs = { NHWC(2, 34, 36, 16) }, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad replicate frames NHWC", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REPLICATE, (2, 0, 0, 0), (0, 0, 0, 0)), .input_size = 1, .inputs = { IN(NHWC(5, 16, 20, 32)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad replicate frames NCHW", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REPLICATE, (0, 3, 0, 0), (0, 0, 0, 0)), .input_size = 1, .inputs = { IN(NCHW(32, 5, 16, 20)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad replicate one frame", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REPLICATE, (2, 0, 0, 0), (1, 0, 0, 0)), .input_size = 1, .inputs = { IN(NHWC(1, 16, 20, 32)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad replicate audio", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REPLICATE, (0, 0, 3), (0, 0, 3)), .input_size = 1, .inputs = { IN(NCHW(1, 64, 201)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad replicate everywhere", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REPLICATE, (1, 2, 3, 5), (2, 1, 1, 14)), .input_size = 1, .inputs = { IN(NCHW(2, 3, 5, 7)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad reflect NHWC", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REFLECT, (0, 1, 1, 0), (0, 1, 1, 0)), .input_size = 1, .inputs = { IN(NHWC(3, 32, 40, 64)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad reflect NCHW", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REFLECT, (0, 0, 1, 1), (0, 0, 1, 1)), .input_size = 1, .inputs = { IN(NCHW(16, 3, 32, 41)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad reflect everywhere", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REFLECT, (1, 2, 3, 5), (1, 1, 4, 6)), .input_size = 1, .inputs = { IN(NHWC(2, 3, 5, 7)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad reflect as much as there is", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REFLECT, (2, 1, 1, 0), (1, 1, 0, 0)), .input_size = 1, .inputs = { IN(NHWC(3, 2, 2, 1)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS },
	{ .name = "pad zero 5-D", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (0, 2, 1, 1, 0), (0, 0, 1, 1, 0)), .input_size = 1, .inputs = { IN(NHWC(1, 3, 12, 14, 32)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pad_reference },
	{ .name = "pad replicate 5-D", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REPLICATE, (0, 0, 2, 1, 1), (0, 0, 0, 1, 1)), .input_size = 1, .inputs = { IN(NCHW(1, 16, 3, 12, 14)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pad_reference },
	{ .name = "pad reflect 5-D", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REFLECT, (0, 0, 1, 1, 3), (0, 0, 1, 1, 2)), .input_size = 1, .inputs = { IN(NCHW(2, 5, 3, 12, 14)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pad_reference },
	{ .name = "pad replicate 5-D everywhere", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REPLICATE, (1, 2, 1, 3, 2), (2, 1, 1, 1, 3)), .input_size = 1, .inputs = { IN(NHWC(2, 3, 2, 4, 5)) }, .output_size = 1, .kind = PARITY_EXACT, .views = PARITY_VIEWS, .reference = _pad_reference })

// The CPU backend asserts if there is no batch dimension.
static int _grid_sample_reference(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	ccv_nnc_tensor_t x[3] = { *inputs[0], *inputs[1], *outputs[0] };
	int i, j;
	for (i = 0; i < 3; i++)
	{
		for (j = 3; j > 0; j--)
			x[i].info.dim[j] = x[i].info.dim[j - 1];
		x[i].info.dim[0] = 1;
		x[i].info.dim[4] = 0; // A tensor with 3 dimensions is a matrix too, and has its step here.
	}
	ccv_nnc_cmd_t cmd = op->cmd;
	cmd.backend = CCV_NNC_BACKEND_CPU_REF;
	return ccv_nnc_cmd_exec(cmd, op->hint, op->flags, TENSOR_LIST(x, x + 1), TENSOR_LIST(x + 2), 0);
}

PARITY_CASE("parity grid sample",
	{ .name = "grid sample align corners", .cmd = CMD_GRID_SAMPLE_FORWARD(1), .input_size = 2, .inputs = { IN(NCHW(2, 8, 13, 17)), IN(NHWC(2, 21, 19, 2), -1.2, 1.2) }, .output_size = 1, .outputs = { NCHW(2, 8, 21, 19) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grid sample", .cmd = CMD_GRID_SAMPLE_FORWARD(0), .input_size = 2, .inputs = { IN(NCHW(2, 8, 13, 17)), IN(NHWC(2, 21, 19, 2), -1.2, 1.2) }, .output_size = 1, .outputs = { NCHW(2, 8, 21, 19) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grid sample NHWC", .cmd = CMD_GRID_SAMPLE_FORWARD(0), .input_size = 2, .inputs = { IN(NHWC(2, 13, 17, 7)), IN(NHWC(2, 21, 19, 2), -1.2, 1.2) }, .output_size = 1, .outputs = { NHWC(2, 21, 19, 7) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS },
	{ .name = "grid sample without batch", .cmd = CMD_GRID_SAMPLE_FORWARD(1), .input_size = 2, .inputs = { IN(NCHW(3, 13, 17)), IN(NHWC(21, 19, 2), -3, 3) }, .output_size = 1, .outputs = { NCHW(3, 21, 19) }, .kind = PARITY_ACCUM, .views = PARITY_VIEWS, .reference = _grid_sample_reference })

static const int datatypes[] = { CCV_32F, CCV_16F, CCV_16BF };

// Runs with these values on GPU, and returns what the output has as float (allocated with ccmalloc).
static float* _run(ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const ccv_nnc_tensor_param_t* const input_params, const int* const input_datatypes, float* const* const x, const int input_size, ccv_nnc_tensor_param_t output_params, const int datatype, const int device_id, int* const status)
{
	parity_tensor_t inputs[2], output;
	ccv_nnc_tensor_t* input_tensors[2];
	int i;
	for (i = 0; i < input_size; i++)
	{
		ccv_nnc_tensor_param_t params = input_params[i];
		params.datatype = input_datatypes[i];
		inputs[i] = parity_tensor_new(params, 0, device_id);
		parity_from_float(x[i], inputs[i].host->data.u8, ccv_nnc_tensor_count(params), params.datatype);
		parity_tensor_upload(inputs[i]);
		input_tensors[i] = inputs[i].tensor;
	}
	const size_t count = ccv_nnc_tensor_count(output_params);
	output_params.datatype = datatype;
	output = parity_tensor_new(output_params, 0, device_id);
	parity_tensor_upload(output);
	cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
	*status = ccv_nnc_cmd_exec(cmd, hint, 0, input_tensors, input_size, TENSOR_LIST(output.tensor), 0);
	parity_tensor_download(output);
	float* const y = (float*)ccmalloc(sizeof(float) * count);
	parity_to_float(output.host->data.u8, y, count, datatype);
	parity_tensor_free(output);
	for (i = 0; i < input_size; i++)
		parity_tensor_free(inputs[i]);
	return y;
}

// What the CPU has is no reference for max pooling, it loses NaNs.
static int _pool_nonfinite_reference(const parity_op_t* const op, ccv_nnc_tensor_t* const* const inputs, ccv_nnc_tensor_t* const* const outputs)
{
	const int* const adim = inputs[0]->info.dim;
	const int* const bdim = outputs[0]->info.dim;
	const int is_max = op->cmd.cmd == CCV_NNC_MAX_POOL_FORWARD;
	int i, j, k, y, x;
	for (i = 0; i < bdim[0]; i++)
		for (j = 0; j < bdim[1]; j++)
			for (k = 0; k < bdim[2]; k++)
			{
				double max = -INFINITY, sum = 0;
				int count = 0;
				for (y = j * op->hint.stride.dim[0]; y < ccv_min(adim[1], j * op->hint.stride.dim[0] + op->cmd.info.size.dim[0]); y++)
					for (x = k * op->hint.stride.dim[1]; x < ccv_min(adim[2], k * op->hint.stride.dim[1] + op->cmd.info.size.dim[1]); x++, count++)
					{
						const double v = inputs[0]->data.f32[(i * adim[1] + y) * adim[2] + x];
						sum += v;
						max = isnan(v) || isnan(max) ? NAN : ccv_max(max, v);
					}
				outputs[0]->data.f32[(i * bdim[1] + j) * bdim[2] + k] = is_max ? max : sum / count;
			}
	return CCV_NNC_EXEC_SUCCESS;
}

TEST_CASE("NaN and Inf propagate")
{
	const parity_op_t ops[] = {
		{ .name = "nearest", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .inputs = { IN(NCHW(16, 30, 32)) }, .outputs = { NCHW(16, 60, 64) }, .reference = _upsample_reference },
		{ .name = "bilinear", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 2, 2, 0), .inputs = { IN(NCHW(16, 30, 32)) }, .outputs = { NCHW(16, 60, 64) }, .reference = _upsample_reference },
		{ .name = "bilinear NHWC", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_BILINEAR, 2, 2, 1), .inputs = { IN(NHWC(30, 32, 16)) }, .outputs = { NHWC(60, 64, 16) }, .reference = _upsample_reference },
		{ .name = "average pool", .cmd = CMD_AVERAGE_POOL_FORWARD(2, 2), .hint = HINT((2, 2)), .inputs = { IN(NCHW(16, 30, 32)) }, .outputs = { NCHW(16, 15, 16) }, .reference = _pool_nonfinite_reference },
		{ .name = "average pool with groups", .cmd = CMD_AVERAGE_POOL_FORWARD(10, 8), .hint = HINT((10, 8)), .inputs = { IN(NCHW(64, 30, 32)) }, .outputs = { NCHW(64, 3, 4) }, .reference = _pool_nonfinite_reference },
		{ .name = "max pool", .cmd = CMD_MAX_POOL_FORWARD(2, 2), .hint = HINT((2, 2)), .inputs = { IN(NCHW(16, 30, 32)) }, .outputs = { NCHW(16, 15, 16) }, .reference = _pool_nonfinite_reference },
		{ .name = "max pool with groups", .cmd = CMD_MAX_POOL_FORWARD(10, 8), .hint = HINT((10, 8)), .inputs = { IN(NCHW(64, 30, 32)) }, .outputs = { NCHW(64, 3, 4) }, .reference = _pool_nonfinite_reference },
		{ .name = "pad zero", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_ZERO, (0, 1, 1), (0, 1, 1)), .inputs = { IN(NCHW(16, 30, 32)) }, .outputs = { NCHW(16, 32, 34) }, .reference = _pad_reference },
		{ .name = "pad reflect", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REFLECT, (0, 1, 0), (0, 1, 0)), .inputs = { IN(NCHW(16, 30, 32)) }, .outputs = { NCHW(16, 32, 32) }, .reference = _pad_reference },
	};
	int i, j, k, l;
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, 7);
	for (i = 0; i < sizeof(ops) / sizeof(ops[0]); i++)
	{
		ccv_nnc_tensor_t* const a = ccv_nnc_tensor_new(0, ops[i].inputs[0].info, 0);
		ccv_nnc_tensor_t* const b = ccv_nnc_tensor_new(0, ops[i].outputs[0], 0);
		const int count = ccv_nnc_tensor_count(a->info);
		const int output_count = ccv_nnc_tensor_count(b->info);
		for (j = 0; j < count; j++) // These values are exact in every data type.
			a->data.f32[j] = (int)(dsfmt_genrand_close_open(&dsfmt) * 128) - 64;
		for (j = 0; j < count; j += 1 + (int)(dsfmt_genrand_close_open(&dsfmt) * 600))
			a->data.f32[j] = j % 3 == 0 ? NAN : (j % 3 == 1 ? INFINITY : -INFINITY);
		ops[i].reference(ops + i, &a, &b);
		int nonfinite = 0;
		for (j = 0; j < output_count; j++)
			nonfinite += !isfinite(b->data.f32[j]);
		REQUIRE(nonfinite > 0 && nonfinite < output_count, "%s should have both kinds of values", ops[i].name);
		for (k = 0; k < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); k++)
			for (l = 0; l < 3; l++)
			{
				int status;
				float* const y = _run(ops[i].cmd, ops[i].hint, &a->info, datatypes + l, &a->data.f32, 1, b->info, datatypes[l], k, &status);
				const parity_stat_t stat = parity_compare(y, b->data.f32, output_count, PARITY_POINTWISE, 4 * parity_epsilon(datatypes[l]));
				ccfree(y);
				REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "%s should run in %s", ops[i].name, parity_datatype_name(datatypes[l]));
				REQUIRE_EQ((int)stat.nonfinite, 0, "%s should have NaN and Inf at the same places in %s", ops[i].name, parity_datatype_name(datatypes[l]));
				REQUIRE_EQ((int)stat.over, 0, "%s should have the same values in %s", ops[i].name, parity_datatype_name(datatypes[l]));
			}
		ccv_nnc_tensor_free(a);
		ccv_nnc_tensor_free(b);
	}
}

TEST_CASE("grid sample with a grid in 32F, and coordinates that are far away")
{
	const ccv_nnc_tensor_param_t params[] = { NCHW(3, 8, 9), NHWC(5, 7, 2) };
	float a[3 * 8 * 9], grid[5 * 7 * 2], b[3 * 5 * 7];
	float* const x[] = { a, grid };
	int i, j, k, l;
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	for (i = 0; i < 3 * 8 * 9; i++)
		a[i] = (i * 37) % 64 + 1;
	for (i = 0; i < 5 * 7 * 2; i++)
		grid[i] = ((i * 29) % 70) / 35.0 - 1;
	ccv_nnc_tensor_t a_tensor = ccv_nnc_tensor(a, params[0], 0);
	ccv_nnc_tensor_t grid_tensor = ccv_nnc_tensor(grid, params[1], 0);
	ccv_nnc_tensor_t b_tensor = ccv_nnc_tensor(b, NCHW(3, 5, 7), 0);
	const ccv_nnc_cmd_t cmd = CMD_GRID_SAMPLE_FORWARD(0);
	const parity_op_t op = { .cmd = cmd };
	ccv_nnc_tensor_t* const b_tensors[] = { &b_tensor };
	ccv_nnc_tensor_t* const inputs[] = { &a_tensor, &grid_tensor };
	REQUIRE_EQ(_grid_sample_reference(&op, inputs, b_tensors), CCV_NNC_EXEC_SUCCESS, "should run on CPU");
	grid[0] = 1e30;
	grid[2] = -1e30;
	for (i = 0; i < 3; i++)
		b[i * 35] = b[i * 35 + 1] = 0; // Out of bounds.
	grid[4] = NAN;
	for (k = 0; k < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); k++)
		for (l = 0; l < 3; l++)
		{
			int status;
			const int types[] = { datatypes[l], CCV_32F };
			float* const y = _run(cmd, ccv_nnc_no_hint, params, types, x, 2, NCHW(3, 5, 7), datatypes[l], k, &status);
			REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "should run in %s", parity_datatype_name(datatypes[l]));
			for (i = 0; i < 3; i++)
			{
				REQUIRE(isnan(y[i * 35 + 2]), "NaN in the grid should propagate in %s", parity_datatype_name(datatypes[l]));
				for (j = 0; j < 35; j++)
					if (j != 2)
						REQUIRE_EQ_WITH_TOLERANCE(y[i * 35 + j], b[i * 35 + j], 64 * parity_epsilon(datatypes[l]) + 1e-4, "should be the same at %d, %d in %s", i, j, parity_datatype_name(datatypes[l]));
			}
			ccfree(y);
		}
}

TEST_CASE("pad and upsample a transposed view")
{
	enum { M = 6, N = 9, K = 16 };
	int i, j, k, l, d;
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	for (d = 0; d < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); d++)
		for (l = 0; l < 3; l++)
		{
			ccv_nnc_tensor_param_t params = NHWC(M, N, K), transposed = NHWC(N, M, K), padded = NHWC(N + 2, M + 1, K), upsampled = NHWC(N * 2, M * 2, K);
			params.datatype = transposed.datatype = padded.datatype = upsampled.datatype = datatypes[l];
			float x[M * N * K], y[(N + 2) * (M + 1) * K], z[N * 2 * M * 2 * K];
			for (i = 0; i < M * N * K; i++)
				x[i] = (i * 37) % 127;
			const parity_tensor_t a = parity_tensor_new(params, 0, d);
			const parity_tensor_t b = parity_tensor_new(padded, 0, d);
			const parity_tensor_t c = parity_tensor_new(upsampled, 0, d);
			parity_from_float(x, a.host->data.u8, M * N * K, datatypes[l]);
			parity_tensor_upload(a);
			ccv_nnc_tensor_view_t* const view = ccv_nnc_tensor_view_new(a.device, parity_device_params(transposed, d), ccv_nnc_no_ofs, DIM_ALLOC(K, N * K, 1));
			ccv_nnc_cmd_t cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REPLICATE, (2, 0, 0), (0, 1, 0));
			cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)view), TENSOR_LIST(b.tensor), 0), CCV_NNC_EXEC_SUCCESS, "should pad");
			cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0);
			cmd.backend = CCV_NNC_BACKEND_GPU_SYCL;
			REQUIRE_EQ(ccv_nnc_cmd_exec(cmd, ccv_nnc_no_hint, 0, TENSOR_LIST((ccv_nnc_tensor_t*)view), TENSOR_LIST(c.tensor), 0), CCV_NNC_EXEC_SUCCESS, "should upsample");
			parity_tensor_download(b);
			parity_tensor_download(c);
			parity_to_float(b.host->data.u8, y, (N + 2) * (M + 1) * K, datatypes[l]);
			parity_to_float(c.host->data.u8, z, N * 2 * M * 2 * K, datatypes[l]);
			int differ = 0;
			for (i = 0; i < N + 2; i++)
				for (j = 0; j < M + 1; j++)
					for (k = 0; k < K; k++)
						differ += y[(i * (M + 1) + j) * K + k] != x[(ccv_min(j, M - 1) * N + ccv_max(i - 2, 0)) * K + k];
			REQUIRE_EQ(differ, 0, "should pad the transposed values in %s", parity_datatype_name(datatypes[l]));
			for (i = 0; i < N * 2; i++)
				for (j = 0; j < M * 2; j++)
					for (k = 0; k < K; k++)
						differ += z[(i * M * 2 + j) * K + k] != x[(j / 2 * N + i / 2) * K + k];
			REQUIRE_EQ(differ, 0, "should upsample the transposed values in %s", parity_datatype_name(datatypes[l]));
			ccv_nnc_tensor_view_free(view);
			parity_tensor_free(a);
			parity_tensor_free(b);
			parity_tensor_free(c);
		}
}

TEST_CASE("refuse parameters without a meaning")
{
	const parity_op_t ops[] = {
		{ .name = "reflect more than there is", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REFLECT, (0, 4), (0, 0)), .inputs = { IN(NHWC(4, 2)) }, .outputs = { NHWC(4, 6) } },
		{ .name = "reflect one element", .cmd = CMD_PAD_FORWARD(CCV_NNC_PAD_REFLECT, (0, 0), (1, 0)), .inputs = { IN(NHWC(1, 8)) }, .outputs = { NHWC(2, 8) } },
		{ .name = "pool only the border", .cmd = CMD_AVERAGE_POOL_FORWARD(2, 2), .hint = HINT((2, 2), (2, 2)), .inputs = { IN(NHWC(8, 8, 4)) }, .outputs = { NHWC(4, 4, 4) } },
		{ .name = "pool behind the image", .cmd = CMD_MAX_POOL_FORWARD(2, 2), .hint = HINT((2, 2)), .inputs = { IN(NHWC(8, 8, 4)) }, .outputs = { NHWC(5, 4, 4) } },
		{ .name = "upsample other channels", .cmd = CMD_UPSAMPLE_FORWARD(CCV_NNC_UPSAMPLE_NEAREST, 2, 2, 0), .inputs = { IN(NHWC(8, 8, 4)) }, .outputs = { NHWC(16, 16, 8) } },
	};
	int i;
	GUARD_ELSE_RETURN(ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU) > 0);
	for (i = 0; i < sizeof(ops) / sizeof(ops[0]); i++)
	{
		int status;
		float x[8 * 8 * 4] = {};
		float* const xp = x;
		ccfree(_run(ops[i].cmd, ops[i].hint, &ops[i].inputs[0].info, datatypes, &xp, 1, ops[i].outputs[0], CCV_32F, 0, &status));
		REQUIRE_EQ(status, CCV_NNC_EXEC_INVALID, "should refuse to %s", ops[i].name);
	}
}

#include "case_main.h"
