#include "case.h"
#include "ccv_case.h"
#include "ccv_nnc_case.h"
#include <ccv.h>
#include <nnc/ccv_nnc.h>
#include <nnc/ccv_nnc_easy.h>
#include <3rdparty/dsfmt/dSFMT.h>
#include <unistd.h>

// Commands of a graph that share a kernel (see ccv_nnc_chain_sycl.cpp) have to give the same bits as these commands on their own. A case is a sequence of commands,
// each one reads what the one before wrote. It runs in a graph and with ccv_nnc_cmd_exec.
#define CHAIN_MAX_SIZE (5)
#define CHAIN_MAX_COPY (3)
#define CHAIN_MARGIN (4) // Around a view.
#define CHAIN_PATTERN (-97.5)
#define CHAIN_COMPUTED_COUNT (64) // The first dimension of what the operand is the sum of.

// This is read once, when there is the first managed memory: with it, none of the weights below fit, and all of them have a copy on the GPU.
__attribute__((constructor)) static void _chain_offload_memory(void)
{
	setenv("CCV_SYCL_OFFLOAD_MEMORY_MB", "256", 1);
}

enum {
	CHAIN_A_VIEW = 1,
	CHAIN_OPERAND_VIEW = 2, // Of the operands that don't repeat.
	CHAIN_B_VIEW = 4,
	CHAIN_VIEWS = CHAIN_A_VIEW | CHAIN_OPERAND_VIEW | CHAIN_B_VIEW,
	CHAIN_B_ON_OPERAND = 8, // The last command works in place.
	CHAIN_B_ON_A = 0x10, // The output has the memory of the input of the first command, which nobody needs any more at this point.
	CHAIN_B_BEHIND_A = 0x20, // The same, but it starts a few rows later.
	CHAIN_OFFLOAD = 0x40, // The operands are weights in managed memory.
	CHAIN_ALIAS = 0x80, // What the first command writes has an alias, that nobody uses.
	CHAIN_SEPARATE = 0x100, // The first command cannot share a kernel with the next one.
};

typedef struct {
	ccv_nnc_cmd_t cmd;
	ccv_nnc_tensor_param_t operand; // No dimension if there is none.
	int datatype; // Of what it writes, 0 for the one of what it reads.
	int is_second; // Whether the operand is the first input, and what the command before wrote is the second one.
	int is_computed; // Whether another command, on another stream, writes the operand.
	int is_read_later; // Whether there is one more command that reads the output.
	int is_kept; // Whether the caller gets the output.
	int saved_size; // The number of other outputs, of a normalization.
	int is_saved_kept; // Whether the caller gets the last one of these.
} chain_step_t;

typedef struct {
	const char* name;
	ccv_nnc_tensor_param_t a;
	int size;
	chain_step_t steps[CHAIN_MAX_SIZE];
	int flags;
	int copies; // More than one of the same next to each other, on other streams. 0 means 1.
} chain_case_t;

typedef struct {
	int size;
	ccv_nnc_tensor_t* tensors[256];
	ccv_nnc_tensor_view_t* views[256];
} chain_pool_t;

static ccv_nnc_tensor_t* _chain_pool_push(chain_pool_t* const pool, ccv_nnc_tensor_t* const tensor)
{
	assert(tensor && pool->size < 256);
	return pool->tensors[pool->size++] = tensor;
}

static void _chain_pool_free(chain_pool_t* const pool)
{
	int i;
	for (i = 0; i < pool->size; i++)
	{
		if (pool->views[i])
			ccv_nnc_tensor_view_free(pool->views[i]);
		ccv_nnc_tensor_free(pool->tensors[i]);
	}
	pool->size = 0;
}

static ccv_nnc_tensor_param_t _chain_on(const int type, ccv_nnc_tensor_param_t params, const int device)
{
	params.type = type;
	if (type == CCV_TENSOR_GPU_MEMORY)
		CCV_TENSOR_SET_DEVICE_ID(params.type, device);
	return params;
}

static ccv_nnc_tensor_t* _chain_random(chain_pool_t* const pool, const ccv_nnc_tensor_param_t params, const int seed)
{
	dsfmt_t dsfmt;
	dsfmt_init_gen_rand(&dsfmt, seed);
	ccv_nnc_tensor_t* const tensor = _chain_pool_push(pool, ccv_nnc_tensor_new(0, _chain_on(CCV_TENSOR_CPU_MEMORY, params, 0), 0));
	const size_t count = ccv_nnc_tensor_count(params);
	float* const values = (float*)ccmalloc(sizeof(float) * count);
	size_t i;
	for (i = 0; i < count; i++)
		values[i] = dsfmt_genrand_open_close(&dsfmt) * 4 - 2;
	if (params.datatype == CCV_32F)
		memcpy(tensor->data.f32, values, sizeof(float) * count);
	else if (params.datatype == CCV_16F)
		ccv_float_to_half_precision(values, (uint16_t*)tensor->data.f16, count);
	else
		ccv_float_to_bfloat(values, (uint16_t*)tensor->data.f16, count);
	ccfree(values);
	return tensor;
}

static void _chain_transfer(ccv_nnc_tensor_t* const from, ccv_nnc_tensor_t* const to)
{
	const int status = ccv_nnc_cmd_exec(CMD_DATA_TRANSFER_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(from), TENSOR_LIST(to), 0);
	assert(status == CCV_NNC_EXEC_SUCCESS);
	(void)status;
}

static ccv_nnc_tensor_t* _chain_to_gpu(chain_pool_t* const pool, ccv_nnc_tensor_t* const tensor, const int device)
{
	ccv_nnc_tensor_t* const copy = _chain_pool_push(pool, ccv_nnc_tensor_new(0, _chain_on(CCV_TENSOR_GPU_MEMORY, tensor->info, device), 0));
	_chain_transfer(tensor, copy);
	return copy;
}

static ccv_nnc_tensor_t* _chain_to_cpu(chain_pool_t* const pool, ccv_nnc_tensor_t* const tensor)
{
	ccv_nnc_tensor_t* const copy = _chain_pool_push(pool, ccv_nnc_tensor_new(0, _chain_on(CCV_TENSOR_CPU_MEMORY, tensor->info, 0), 0));
	_chain_transfer(tensor, copy);
	return copy;
}

// As a model with offload does.
static ccv_nnc_tensor_t* _chain_to_managed(chain_pool_t* const pool, ccv_nnc_tensor_t* const tensor, const int device)
{
	char path[] = "/tmp/ccv-sycl-chain-XXXXXX";
	const int fd = mkstemp(path);
	assert(fd >= 0);
	const size_t size = ccv_nnc_tensor_data_size_without_padding(tensor->info);
	const ssize_t written = write(fd, tensor->data.u8, size);
	assert(written == (ssize_t)size);
	(void)written;
	close(fd);
	ccv_nnc_tensor_t* const mapped = _chain_pool_push(pool, ccv_nnc_tensor_new_from_file(_chain_on(CCV_TENSOR_GPU_MEMORY, tensor->info, device), path, 0, CCV_NNC_TENSOR_MEMORY_MAP_ON_DEMAND));
	unlink(path);
	return mapped;
}

static void _chain_stride(const int dim[CCV_NNC_MAX_DIM_ALLOC], int stride[CCV_NNC_MAX_DIM_ALLOC])
{
	int i, size = 1;
	for (i = ccv_nnc_tensor_nd(dim) - 1; i >= 0; i--)
		stride[i] = size, size *= dim[i];
}

// With a margin in the last dimension: what is around the rows must not change.
static ccv_nnc_tensor_param_t _chain_with_margin(ccv_nnc_tensor_param_t params, const int is_view)
{
	const int nd = ccv_nnc_tensor_nd(params.dim);
	if (is_view)
		params.dim[nd - 1] += CHAIN_MARGIN * 2;
	return params;
}

static ccv_nnc_tensor_t* _chain_view(chain_pool_t* const pool, ccv_nnc_tensor_t* const tensor, const ccv_nnc_tensor_param_t params, const int is_view)
{
	if (!is_view)
		return tensor;
	ccv_nnc_tensor_param_t info = tensor->info;
	memcpy(info.dim, params.dim, sizeof(info.dim));
	int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	_chain_stride(tensor->info.dim, stride);
	int ofs[CCV_NNC_MAX_DIM_ALLOC] = {};
	ofs[ccv_nnc_tensor_nd(params.dim) - 1] = CHAIN_MARGIN;
	int i;
	for (i = 0; i < pool->size; i++)
		if (pool->tensors[i] == tensor)
		{
			if (!pool->views[i])
				pool->views[i] = ccv_nnc_tensor_view_new(tensor, info, ofs, stride);
			return (ccv_nnc_tensor_t*)pool->views[i];
		}
	assert(0);
	return 0;
}

static ccv_nnc_tensor_symbol_t _chain_view_symbol(ccv_nnc_symbolic_graph_t* const graph, const ccv_nnc_tensor_symbol_t symbol, const ccv_nnc_tensor_t* const tensor, const ccv_nnc_tensor_param_t params, const int is_view)
{
	if (!is_view)
		return symbol;
	ccv_nnc_tensor_param_t info = tensor->info;
	memcpy(info.dim, params.dim, sizeof(info.dim));
	int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
	_chain_stride(tensor->info.dim, stride);
	int ofs[CCV_NNC_MAX_DIM_ALLOC] = {};
	ofs[ccv_nnc_tensor_nd(params.dim) - 1] = CHAIN_MARGIN;
	return ccv_nnc_tensor_symbol_alias_new(graph, symbol, ofs, stride, info, 0);
}

static int _chain_is_same(chain_pool_t* const pool, ccv_nnc_tensor_t* const a, ccv_nnc_tensor_t* const b)
{
	ccv_nnc_tensor_t* const ha = _chain_to_cpu(pool, a);
	ccv_nnc_tensor_t* const hb = _chain_to_cpu(pool, b);
	return memcmp(ha->data.u8, hb->data.u8, ccv_nnc_tensor_data_size_without_padding(ha->info)) == 0;
}

static int _chain_repeats(const ccv_nnc_tensor_param_t operand, const ccv_nnc_tensor_param_t a)
{
	return memcmp(operand.dim, a.dim, sizeof(a.dim)) != 0;
}

// Returns 0 if everything is fine, and the reason otherwise.
static const char* _chain_run(const chain_case_t* const chain, const int device, const int seed)
{
	const char* error = 0;
	const int flags = chain->flags;
	const int copies = chain->copies ? chain->copies : 1;
	chain_pool_t pool = {};
	ccv_nnc_symbolic_graph_t* const symbolic_graph = ccv_nnc_symbolic_graph_new();
	ccv_nnc_tensor_bind_t binds[128];
	ccv_nnc_tensor_t* kept[128][2]; // From the graph and from the commands.
	ccv_nnc_tensor_symbol_t between[CHAIN_MAX_COPY][CHAIN_MAX_SIZE];
	int bind_size = 0, kept_size = 0;
	int i, j, k;
#define BIND(_symbol, _tensor) do { binds[bind_size].symbol = _symbol; binds[bind_size++].tensor = _tensor; } while (0)
#define KEEP(_x, _y) do { kept[kept_size][0] = _x; kept[kept_size++][1] = _y; } while (0)
	for (k = 0; k < copies; k++)
	{
		const ccv_nnc_tensor_param_t a_params = _chain_with_margin(chain->a, flags & CHAIN_A_VIEW);
		ccv_nnc_tensor_t* const ha = _chain_random(&pool, a_params, seed * 100 + k * 10);
		ccv_nnc_tensor_t* a[2];
		ccv_nnc_tensor_param_t x_params = chain->a;
		int last_datatype = chain->a.datatype;
		for (i = 0; i < chain->size; i++)
			last_datatype = chain->steps[i].datatype ? chain->steps[i].datatype : last_datatype;
		ccv_nnc_tensor_param_t b_params = chain->a;
		b_params.datatype = last_datatype;
		b_params = _chain_with_margin(b_params, flags & CHAIN_B_VIEW);
		ccv_nnc_tensor_t* b[2];
		// If the output has the memory of a, both are in here.
		if (flags & (CHAIN_B_ON_A | CHAIN_B_BEHIND_A))
			for (j = 0; j < 2; j++)
			{
				const size_t offset = flags & CHAIN_B_BEHIND_A ? ccv_nnc_tensor_data_size_without_padding(a_params) / chain->a.dim[0] / chain->a.dim[1] * 3 : 0;
				ccv_nnc_tensor_param_t params = _chain_on(CCV_TENSOR_GPU_MEMORY, b_params, device);
				params.datatype = CCV_32F;
				params.dim[0] += 1 + (int)(offset * params.dim[0] / (sizeof(float) * ccv_nnc_tensor_count(params)));
				ccv_nnc_tensor_t* const both = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
				a[j] = _chain_pool_push(&pool, ccv_nnc_tensor_new(both->data.u8, _chain_on(CCV_TENSOR_GPU_MEMORY, a_params, device), 0));
				b[j] = _chain_pool_push(&pool, ccv_nnc_tensor_new(both->data.u8 + offset, _chain_on(CCV_TENSOR_GPU_MEMORY, b_params, device), 0));
				_chain_transfer(ha, a[j]);
			}
		else {
			for (j = 0; j < 2; j++)
				a[j] = _chain_to_gpu(&pool, ha, device);
			if (!(flags & CHAIN_B_ON_OPERAND))
			{
				ccv_nnc_tensor_t* const hb = _chain_random(&pool, b_params, seed * 100 + k * 10 + 9);
				for (j = 0; j < 2; j++)
					b[j] = _chain_to_gpu(&pool, hb, device);
			}
		}
		ccv_nnc_tensor_symbol_t x = ccv_nnc_tensor_symbol_new(symbolic_graph, a[0]->info, 0);
		BIND(x, a[0]);
		x = _chain_view_symbol(symbolic_graph, x, a[0], chain->a, flags & CHAIN_A_VIEW);
		ccv_nnc_tensor_t* y = _chain_view(&pool, a[1], chain->a, flags & CHAIN_A_VIEW);
		ccv_nnc_tensor_symbol_t sum_symbols[CHAIN_MAX_SIZE];
		ccv_nnc_tensor_t* sums[CHAIN_MAX_SIZE];
		for (i = 0; i < chain->size; i++) // Before the chain, otherwise these commands are not next to each other.
			if (chain->steps[i].is_computed)
			{
				const ccv_nnc_cmd_t reduce = CMD_REDUCE_SUM_FORWARD(0);
				ccv_nnc_tensor_param_t params = _chain_on(CCV_TENSOR_GPU_MEMORY, chain->steps[i].operand, device);
				ccv_nnc_tensor_t* const o = _chain_to_gpu(&pool, _chain_random(&pool, params, seed * 100 + k * 10 + i + 1), device);
				const ccv_nnc_tensor_symbol_t operand_symbol = ccv_nnc_tensor_symbol_new(symbolic_graph, params, 0);
				BIND(operand_symbol, o);
				assert(params.dim[0] == CHAIN_COMPUTED_COUNT);
				params.dim[0] = 1;
				sum_symbols[i] = ccv_nnc_tensor_symbol_new(symbolic_graph, params, 0);
				sums[i] = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
				ccv_nnc_graph_exec_symbol_new(symbolic_graph, reduce, TENSOR_SYMBOL_LIST(operand_symbol), TENSOR_SYMBOL_LIST(sum_symbols[i]), 0);
				if (ccv_nnc_cmd_exec(reduce, ccv_nnc_no_hint, 0, TENSOR_LIST(o), TENSOR_LIST(sums[i]), 0) != CCV_NNC_EXEC_SUCCESS)
					error = "the command that writes an operand failed on its own";
				// Somebody else reads it first and gets its stream, thus, the chain has its own one, and waits for this one.
				const ccv_nnc_tensor_symbol_t reader = ccv_nnc_tensor_symbol_new(symbolic_graph, params, 0);
				ccv_nnc_tensor_t* const x_reader = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
				ccv_nnc_tensor_t* const y_reader = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
				BIND(reader, x_reader);
				KEEP(x_reader, y_reader);
				ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_SCALAR_MUL_FORWARD(0.3), TENSOR_SYMBOL_LIST(sum_symbols[i]), TENSOR_SYMBOL_LIST(reader), 0);
				if (ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(0.3), ccv_nnc_no_hint, 0, TENSOR_LIST(sums[i]), TENSOR_LIST(y_reader), 0) != CCV_NNC_EXEC_SUCCESS)
					error = "the command that reads an operand failed on its own";
			}
		for (i = 0; i < chain->size; i++)
		{
			const chain_step_t* const step = chain->steps + i;
			const int is_last = i == chain->size - 1;
			ccv_nnc_tensor_symbol_t operand_symbol = NO_TENSOR_SYMBOL;
			ccv_nnc_tensor_t* operand = 0;
			const int has_operand = step->operand.dim[0] > 0;
			if (step->is_computed)
				operand_symbol = sum_symbols[i], operand = sums[i];
			else if (has_operand) {
				const int is_view = (flags & CHAIN_OPERAND_VIEW) && !_chain_repeats(step->operand, chain->a);
				const ccv_nnc_tensor_param_t operand_params = _chain_with_margin(step->operand, is_view);
				ccv_nnc_tensor_t* const h = _chain_random(&pool, operand_params, seed * 100 + k * 10 + i + 1);
				ccv_nnc_tensor_t* const o = flags & CHAIN_OFFLOAD ? _chain_to_managed(&pool, h, device) : _chain_to_gpu(&pool, h, device);
				operand_symbol = ccv_nnc_tensor_symbol_new(symbolic_graph, _chain_on(CCV_TENSOR_GPU_MEMORY, operand_params, device), 0);
				BIND(operand_symbol, o);
				if (is_last && (flags & CHAIN_B_ON_OPERAND))
				{
					b[0] = o;
					b[1] = _chain_to_gpu(&pool, h, device);
					operand = _chain_view(&pool, b[1], step->operand, is_view);
				} else
					operand = _chain_view(&pool, o, step->operand, is_view);
				operand_symbol = _chain_view_symbol(symbolic_graph, operand_symbol, o, step->operand, is_view);
			}
			if (step->datatype)
				x_params.datatype = step->datatype;
			ccv_nnc_tensor_symbol_t next;
			ccv_nnc_tensor_t* next_y;
			if (is_last)
			{
				const int is_view = flags & CHAIN_B_ON_OPERAND ? flags & CHAIN_OPERAND_VIEW : flags & CHAIN_B_VIEW;
				next = ccv_nnc_tensor_symbol_new(symbolic_graph, b[0]->info, 0);
				BIND(next, b[0]);
				next = _chain_view_symbol(symbolic_graph, next, b[0], chain->a, is_view);
				next_y = _chain_view(&pool, b[1], chain->a, is_view);
				KEEP(b[0], b[1]);
			} else {
				const ccv_nnc_tensor_param_t params = _chain_on(CCV_TENSOR_GPU_MEMORY, x_params, device);
				next = ccv_nnc_tensor_symbol_new(symbolic_graph, params, 0);
				next_y = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
				if (step->is_kept)
				{
					ccv_nnc_tensor_t* const tensor = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
					BIND(next, tensor);
					KEEP(tensor, next_y);
				}
				if (i == 0 && (flags & CHAIN_ALIAS))
				{
					int stride[CCV_NNC_MAX_DIM_ALLOC] = {};
					_chain_stride(params.dim, stride);
					(void)ccv_nnc_tensor_symbol_alias_new(symbolic_graph, next, ccv_nnc_no_ofs, stride, params, 0);
				}
				between[k][i] = next;
			}
			ccv_nnc_tensor_symbol_t outputs[3] = { next };
			ccv_nnc_tensor_t* output_tensors[3] = { next_y };
			for (j = 1; j <= step->saved_size; j++)
			{
				ccv_nnc_tensor_param_t params = _chain_on(CCV_TENSOR_GPU_MEMORY, x_params, device);
				params.dim[ccv_nnc_tensor_nd(params.dim) - 1] = 1;
				outputs[j] = ccv_nnc_tensor_symbol_new(symbolic_graph, params, 0);
				output_tensors[j] = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
				if (step->is_saved_kept && j == step->saved_size)
				{
					ccv_nnc_tensor_t* const tensor = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
					BIND(outputs[j], tensor);
					KEEP(tensor, output_tensors[j]);
				}
			}
			const ccv_nnc_tensor_symbol_t inputs[2] = { step->is_second ? operand_symbol : x, step->is_second ? x : operand_symbol };
			ccv_nnc_graph_exec_symbol_new(symbolic_graph, step->cmd, inputs, has_operand ? 2 : 1, outputs, 1 + step->saved_size, 0);
			ccv_nnc_tensor_t* const input_tensors[2] = { step->is_second ? operand : y, step->is_second ? y : operand };
			if (ccv_nnc_cmd_exec(step->cmd, ccv_nnc_no_hint, 0, input_tensors, has_operand ? 2 : 1, output_tensors, 1 + step->saved_size, 0) != CCV_NNC_EXEC_SUCCESS)
				error = "one of the commands failed on its own";
			if (step->is_read_later)
			{
				const ccv_nnc_tensor_param_t params = _chain_on(CCV_TENSOR_GPU_MEMORY, x_params, device);
				ccv_nnc_tensor_symbol_t later = ccv_nnc_tensor_symbol_new(symbolic_graph, params, 0);
				ccv_nnc_tensor_t* const x_later = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
				ccv_nnc_tensor_t* const y_later = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
				BIND(later, x_later);
				KEEP(x_later, y_later);
				ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_SCALAR_MUL_FORWARD(0.3), TENSOR_SYMBOL_LIST(next), TENSOR_SYMBOL_LIST(later), 0);
				if (ccv_nnc_cmd_exec(CMD_SCALAR_MUL_FORWARD(0.3), ccv_nnc_no_hint, 0, TENSOR_LIST(next_y), TENSOR_LIST(y_later), 0) != CCV_NNC_EXEC_SUCCESS)
					error = "the command that reads later failed on its own";
			}
			x = next;
			y = next_y;
		}
	}
	ccv_nnc_graph_exec_symbol_autogen(symbolic_graph, 0, 0, CCV_NNC_AUTOGEN_ALL_EXECS | CCV_NNC_AUTOGEN_SOURCES_AND_DESTINATIONS);
	ccv_nnc_graph_t* graph = 0;
	ccv_nnc_tensor_arena_t* tensor_arena = 0;
	ccv_nnc_graph_exec_arena_t* graph_exec_arena = 0;
	ccv_nnc_symbolic_graph_compile(symbolic_graph, ccv_nnc_default_compile_params, binds, bind_size, 0, 0, SYMBOLIC_GRAPH_SOURCES(symbolic_graph), SYMBOLIC_GRAPH_DESTINATIONS(symbolic_graph), &graph, &tensor_arena, &graph_exec_arena);
	ccv_nnc_graph_autotune(graph, 0, 0, TRAVERSE_FULL); // Finds the backends, as it does for a model.
	ccv_nnc_graph_set_default_static_schedule(graph, CCV_STREAM_CONTEXT_GPU, 0);
	// If a tensor in between doesn't change, the commands shared a kernel.
	ccv_nnc_tensor_t* const first = ccv_nnc_tensor_from_symbol(tensor_arena, between[0][0]);
	ccv_nnc_cmd_exec(CMD_SET_FORWARD(CHAIN_PATTERN), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(first), 0);
	ccv_nnc_tensor_t* const before = _chain_to_cpu(&pool, first);
	ccv_nnc_graph_run_with_schedule(graph, 0, 0, 0, 0);
	const int is_shared = memcmp(before->data.u8, _chain_to_cpu(&pool, first)->data.u8, ccv_nnc_tensor_data_size_without_padding(before->info)) == 0;
	for (i = 0; !error && i < kept_size; i++)
		if (!_chain_is_same(&pool, kept[i][0], kept[i][1]))
			error = "the graph and the commands on their own give different results";
	if (!error && is_shared != !(flags & CHAIN_SEPARATE))
		error = is_shared ? "these commands must not share a kernel" : "these commands should share a kernel";
	ccv_nnc_graph_free(graph);
	ccv_nnc_tensor_arena_free(tensor_arena);
	ccv_nnc_graph_exec_arena_free(graph_exec_arena);
	ccv_nnc_symbolic_graph_free(symbolic_graph);
	_chain_pool_free(&pool);
	return error;
#undef BIND
#undef KEEP
}

// CHAIN_FILTER=text only runs the cases with this text in the name, CHAIN_DEVICE=n is for one GPU.
static int _chain_cases(const char* const title, const chain_case_t* const cases, const int size)
{
	const char* const filter = getenv("CHAIN_FILTER");
	const char* const only = getenv("CHAIN_DEVICE");
	int i, j, failures = 0;
	for (i = 0; i < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); i++)
		for (j = 0; j < size; j++)
		{
			if ((only && atoi(only) != i) || (filter && !strstr(cases[j].name, filter)))
				continue;
			const char* const error = _chain_run(cases + j, i, j + 1);
			if (error)
				printf("%s, %s, GPU %d: %s\n", title, cases[j].name, i, error);
			failures += !!error;
		}
	return failures;
}

#define CHAIN_CASE(_title, ...) \
TEST_CASE(_title) \
{ \
	const chain_case_t cases[] = { __VA_ARGS__ }; \
	REQUIRE_EQ(_chain_cases(_title, cases, sizeof(cases) / sizeof(cases[0])), 0, "every case should give the same bits, with as many kernels as expected"); \
}

TEST_SETUP()
{
	ccv_nnc_init();
}

#define NHWC(_datatype, ...) CPU_TENSOR_NHWC(_datatype, __VA_ARGS__)
#define TO(_datatype) { .cmd = CMD_DATATYPE_CONVERSION_FORWARD(), .datatype = CCV_##_datatype }
#define RMS(_axis, ...) { .cmd = CMD_RMSNORM_FORWARD(1e-6, 1, _axis), .operand = __VA_ARGS__, .saved_size = 1 }
#define LAYER(_axis) { .cmd = CMD_LAYER_NORM_FORWARD(1e-6, 0, _axis), .saved_size = 2 }
#define MUL(...) { .cmd = CMD_MUL_FORWARD(1), .operand = __VA_ARGS__ }
#define MUL_2ND(...) { .cmd = CMD_MUL_FORWARD(1), .operand = __VA_ARGS__, .is_second = 1 }
#define ADD(...) { .cmd = CMD_ADD_FORWARD(1, 1), .operand = __VA_ARGS__ }
#define ADD_2ND(...) { .cmd = CMD_ADD_FORWARD(1, 1), .operand = __VA_ARGS__, .is_second = 1 }
#define MUL_COMPUTED(...) { .cmd = CMD_MUL_FORWARD(1), .operand = __VA_ARGS__, .is_second = 1, .is_computed = 1 }
#define ADD_COMPUTED(...) { .cmd = CMD_ADD_FORWARD(1, 1), .operand = __VA_ARGS__, .is_computed = 1 }
#define CMUL(...) { .cmd = CMD_CMUL_FORWARD(), .operand = __VA_ARGS__ }
#define SCALE(_p) { .cmd = CMD_SCALAR_MUL_FORWARD(_p) }
#define GELU() { .cmd = CMD_GELU_FORWARD(0) }
#define SWISH(_beta) { .cmd = CMD_SWISH_FORWARD(_beta) }

// The sizes are the ones of 1, 2, 4 and 8 sub-groups for a row.
CHAIN_CASE("to FP32, RMS norm, scale, add",
	{ "rows of 3840", NHWC(16F, 1, 65, 3840), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 3840)), ADD_2ND(NHWC(32F, 1, 65, 3840)) } },
	{ "in place", NHWC(16F, 1, 65, 3840), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 3840)), ADD_2ND(NHWC(32F, 1, 65, 3840)) }, .flags = CHAIN_B_ON_OPERAND },
	{ "rows of 1024", NHWC(16F, 2, 131, 1024), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 1024)), MUL(NHWC(32F, 2, 1, 1024)), ADD(NHWC(32F, 2, 131, 1024)) } },
	{ "rows of 2048, everything has its own row", NHWC(16F, 2, 33, 2048), 4, { TO(32F), RMS(2, NHWC(32F, 2, 33, 2048)), MUL_2ND(NHWC(32F, 2, 33, 2048)), ADD(NHWC(32F, 1, 33, 2048)) } },
	{ "rows of 6144", NHWC(16F, 1, 33, 6144), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 6144)), MUL(NHWC(32F, 6144)), ADD_2ND(NHWC(32F, 1, 33, 6144)) }, .flags = CHAIN_B_ON_OPERAND },
	{ "views", NHWC(16F, 3, 33, 1280), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 1280)), MUL(NHWC(32F, 1, 1280)), ADD(NHWC(32F, 3, 33, 1280)) }, .flags = CHAIN_VIEWS },
	{ "views, in place", NHWC(16F, 3, 33, 1280), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 1280)), MUL(NHWC(32F, 1, 1280)), ADD(NHWC(32F, 3, 33, 1280)) }, .flags = CHAIN_A_VIEW | CHAIN_OPERAND_VIEW | CHAIN_B_ON_OPERAND },
	{ "offloaded weights", NHWC(16F, 1, 65, 3840), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 3840)), ADD_2ND(NHWC(32F, 1, 65, 3840)) }, .flags = CHAIN_OFFLOAD },
	{ "streams", NHWC(16F, 1, 1025, 3840), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 3840)), ADD_2ND(NHWC(32F, 1, 1025, 3840)) }, .flags = CHAIN_B_ON_OPERAND, .copies = 3 })

CHAIN_CASE("RMS norm, scale, to FP16",
	{ "rows of 3840", NHWC(32F, 1, 65, 3840), 3, { RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 3840)), TO(16F) } },
	{ "rows of 128", NHWC(32F, 2, 513, 7, 128), 3, { RMS(3, NHWC(32F, 1, 1, 1, 128)), MUL(NHWC(32F, 2, 1, 1, 128)), TO(16F) } },
	{ "views", NHWC(32F, 3, 33, 1280), 3, { RMS(2, NHWC(32F, 1, 1, 1280)), MUL_2ND(NHWC(32F, 1, 1280)), TO(16F) }, .flags = CHAIN_VIEWS },
	{ "p is not 1", NHWC(32F, 1, 65, 3840), 3, { RMS(2, NHWC(32F, 1, 1, 3840)), { .cmd = CMD_MUL_FORWARD(0.7), .operand = NHWC(32F, 1, 3840) }, TO(16F) } },
	{ "offloaded weights", NHWC(32F, 1, 65, 3840), 3, { RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 3840)), TO(16F) }, .flags = CHAIN_OFFLOAD },
	{ "streams", NHWC(32F, 1, 1025, 3840), 3, { RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 3840)), TO(16F) }, .copies = 3 })

CHAIN_CASE("RMS norm, to FP16, scale and shift",
	{ "rows of 6144", NHWC(32F, 1, 65, 6144), 4, { RMS(2, NHWC(32F, 1, 1, 6144)), TO(16F), MUL_2ND(NHWC(16F, 1, 1, 6144)), ADD(NHWC(16F, 1, 1, 6144)) } },
	{ "views", NHWC(32F, 3, 33, 1280), 4, { RMS(2, NHWC(32F, 1, 1, 1280)), TO(16F), MUL(NHWC(16F, 3, 33, 1280)), ADD_2ND(NHWC(16F, 3, 1, 1280)) }, .flags = CHAIN_VIEWS },
	{ "streams", NHWC(32F, 1, 1025, 6144), 4, { RMS(2, NHWC(32F, 1, 1, 6144)), TO(16F), MUL_2ND(NHWC(16F, 1, 1, 6144)), ADD(NHWC(16F, 1, 1, 6144)) }, .copies = 2 },
	{ "scale from another stream", NHWC(32F, 1, 65, 6144), 4, { RMS(2, NHWC(32F, 1, 1, 6144)), TO(16F), MUL_COMPUTED(NHWC(16F, 64, 1, 6144)), ADD(NHWC(16F, 1, 1, 6144)) } },
	{ "scale and shift from other streams", NHWC(32F, 1, 65, 6144), 4, { RMS(2, NHWC(32F, 1, 1, 6144)), TO(16F), MUL_COMPUTED(NHWC(16F, 64, 1, 6144)), ADD_COMPUTED(NHWC(16F, 64, 1, 6144)) } })

CHAIN_CASE("layer norm, to FP16, scale and shift",
	{ "rows of 3072", NHWC(32F, 1, 65, 3072), 4, { LAYER(2), TO(16F), MUL(NHWC(16F, 1, 1, 3072)), ADD(NHWC(16F, 1, 1, 3072)) } },
	{ "rows of 640", NHWC(32F, 2, 77, 640), 4, { LAYER(2), TO(16F), MUL_2ND(NHWC(16F, 1, 1, 640)), ADD_2ND(NHWC(16F, 2, 77, 640)) } },
	{ "rows of 1536", NHWC(32F, 2, 77, 1536), 4, { LAYER(2), TO(16F), MUL_2ND(NHWC(16F, 1, 1, 1536)), ADD_2ND(NHWC(16F, 2, 77, 1536)) } },
	{ "views", NHWC(32F, 3, 33, 1280), 4, { LAYER(2), TO(16F), MUL(NHWC(16F, 1, 1, 1280)), ADD(NHWC(16F, 3, 33, 1280)) }, .flags = CHAIN_VIEWS },
	{ "views, in place", NHWC(32F, 3, 33, 1280), 4, { LAYER(2), TO(16F), MUL(NHWC(16F, 1, 1, 1280)), ADD(NHWC(16F, 3, 33, 1280)) }, .flags = CHAIN_A_VIEW | CHAIN_OPERAND_VIEW | CHAIN_B_ON_OPERAND })

CHAIN_CASE("RMS norm, rotary embedding",
	{ "with a factor", NHWC(16F, 1, 1025, 30, 128), 3, { RMS(3, NHWC(16F, 1, 1, 1, 128)), CMUL(NHWC(16F, 1, 1025, 1, 128)), SCALE(0.0883883461) } },
	{ "without a factor", NHWC(16F, 1, 1025, 24, 128), 2, { RMS(3, NHWC(16F, 1, 1, 1, 128)), CMUL(NHWC(16F, 1, 1025, 1, 128)) } },
	{ "in place of a", NHWC(16F, 1, 1025, 30, 128), 3, { RMS(3, NHWC(16F, 1, 1, 1, 128)), CMUL(NHWC(16F, 1, 1025, 1, 128)), SCALE(0.0883883461) }, .flags = CHAIN_B_ON_A },
	{ "conjugate", NHWC(16F, 2, 65, 12, 256), 3, { RMS(3, NHWC(16F, 1, 1, 1, 256)), { .cmd = { .cmd = CCV_NNC_CMUL_FORWARD, .info = { .size = { .dim = { 1, 1, 1 } }, .cmul = { .conjugate = 1 } } }, .operand = NHWC(16F, 1, 65, 1, 256) }, SCALE(-0.3) } },
	{ "views", NHWC(16F, 2, 65, 12, 128), 3, { RMS(3, NHWC(16F, 1, 1, 1, 128)), CMUL(NHWC(16F, 2, 65, 12, 128)), SCALE(0.0883883461) }, .flags = CHAIN_VIEWS },
	{ "offloaded weights", NHWC(16F, 2, 65, 12, 128), 2, { RMS(3, NHWC(16F, 1, 1, 1, 128)), CMUL(NHWC(16F, 2, 65, 1, 128)) }, .flags = CHAIN_OFFLOAD },
	{ "streams", NHWC(16F, 1, 4097, 30, 128), 3, { RMS(3, NHWC(16F, 1, 1, 1, 128)), CMUL(NHWC(16F, 1, 4097, 1, 128)), SCALE(0.0883883461) }, .copies = 3 })

CHAIN_CASE("scale and shift, to FP32, add",
	{ "shift and scale", NHWC(16F, 1, 129, 3072), 4, { ADD(NHWC(16F, 1, 129, 3072)), MUL(NHWC(16F, 1, 1, 3072)), TO(32F), ADD_2ND(NHWC(32F, 1, 129, 3072)) } },
	{ "shift and scale, in place", NHWC(16F, 1, 129, 3072), 4, { ADD_2ND(NHWC(16F, 1, 129, 3072)), MUL_2ND(NHWC(16F, 1, 1, 3072)), TO(32F), ADD(NHWC(32F, 1, 129, 3072)) }, .flags = CHAIN_B_ON_OPERAND },
	{ "scale", NHWC(16F, 1, 129, 6144), 3, { MUL_2ND(NHWC(16F, 1, 1, 6144)), TO(32F), ADD_2ND(NHWC(32F, 1, 129, 6144)) } },
	{ "scale, in place", NHWC(16F, 1, 129, 6144), 3, { MUL(NHWC(16F, 1, 1, 6144)), TO(32F), ADD(NHWC(32F, 1, 129, 6144)) }, .flags = CHAIN_B_ON_OPERAND },
	{ "scale, small rows", NHWC(16F, 2, 77, 12), 3, { MUL(NHWC(16F, 2, 1, 12)), TO(32F), ADD(NHWC(32F, 1, 77, 12)) } },
	{ "views", NHWC(16F, 3, 77, 320), 4, { ADD(NHWC(16F, 3, 77, 320)), MUL(NHWC(16F, 3, 1, 320)), TO(32F), ADD(NHWC(32F, 3, 77, 320)) }, .flags = CHAIN_VIEWS },
	{ "views, in place", NHWC(16F, 3, 77, 320), 3, { MUL(NHWC(16F, 3, 1, 320)), TO(32F), ADD(NHWC(32F, 3, 77, 320)) }, .flags = CHAIN_A_VIEW | CHAIN_OPERAND_VIEW | CHAIN_B_ON_OPERAND },
	{ "offloaded weights", NHWC(16F, 1, 129, 6144), 3, { MUL(NHWC(16F, 1, 1, 6144)), TO(32F), ADD(NHWC(32F, 1, 129, 6144)) }, .flags = CHAIN_OFFLOAD },
	{ "streams", NHWC(16F, 1, 1025, 6144), 3, { MUL(NHWC(16F, 1, 1, 6144)), TO(32F), ADD(NHWC(32F, 1, 1025, 6144)) }, .flags = CHAIN_B_ON_OPERAND, .copies = 3 })

CHAIN_CASE("gated activations",
	{ "GELU", NHWC(16F, 2, 1024, 640), 2, { GELU(), MUL_2ND(NHWC(16F, 2, 1024, 640)) } },
	{ "GELU, in place", NHWC(16F, 2, 1024, 640), 2, { GELU(), MUL(NHWC(16F, 2, 1024, 640)) }, .flags = CHAIN_B_ON_OPERAND },
	{ "GELU, in place of a", NHWC(16F, 2, 1024, 640), 2, { GELU(), MUL(NHWC(16F, 2, 1024, 640)) }, .flags = CHAIN_B_ON_A },
	{ "SWISH", NHWC(16F, 1, 1024, 1152), 2, { SWISH(1), MUL(NHWC(16F, 1, 1024, 1152)) } },
	{ "SWISH with beta", NHWC(16F, 1, 1024, 1152), 2, { SWISH(1.7), MUL(NHWC(16F, 1, 1024, 1152)) } },
	{ "views", NHWC(16F, 3, 129, 320), 2, { GELU(), MUL(NHWC(16F, 3, 129, 320)) }, .flags = CHAIN_VIEWS },
	{ "streams", NHWC(16F, 2, 4096, 1280), 2, { SWISH(1), MUL(NHWC(16F, 2, 4096, 1280)) }, .copies = 3 })

// The kernels of several streams mostly run in the order they were submitted, thus, the cases above cannot tell if a chain doesn't wait for a command on another
// stream. Here, that is a copy from pinned memory, it is late and has other values each time. Only the last command of the chain reads them.
TEST_CASE("the last command waits for a copy on another stream")
{
	enum { ROWS = 2049, COLS = 3840, ROUNDS = 6 };
	int d, i, round;
	for (d = 0; d < ccv_nnc_device_count(CCV_STREAM_CONTEXT_GPU); d++)
	{
		chain_pool_t pool = {};
		const ccv_nnc_tensor_param_t row = NHWC(32F, 1, 1, COLS);
		const ccv_nnc_tensor_param_t cpu_params = NHWC(32F, 1, ROWS, COLS);
		const ccv_nnc_tensor_param_t params = _chain_on(CCV_TENSOR_GPU_MEMORY, cpu_params, d);
		ccv_nnc_tensor_t* const a = _chain_to_gpu(&pool, _chain_random(&pool, NHWC(16F, 1, ROWS, COLS), 1), d);
		ccv_nnc_tensor_t* const w = _chain_to_gpu(&pool, _chain_random(&pool, row, 2), d);
		ccv_nnc_tensor_t* const g = _chain_to_gpu(&pool, _chain_random(&pool, row, 3), d);
		ccv_nnc_tensor_t* const h = _chain_random(&pool, cpu_params, 4);
		ccv_nnc_tensor_pin_memory(h);
		ccv_nnc_tensor_param_t inv_params = params;
		inv_params.dim[2] = 1;
		ccv_nnc_tensor_t* const inv = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, inv_params, 0));
		ccv_nnc_tensor_t* t[7]; // The outputs of the graph, then the copy and the outputs of the commands on their own.
		for (i = 0; i < 7; i++)
			t[i] = _chain_pool_push(&pool, ccv_nnc_tensor_new(0, params, 0));
		ccv_nnc_symbolic_graph_t* const symbolic_graph = ccv_nnc_symbolic_graph_new();
		const ccv_nnc_tensor_symbol_t h_symbol = ccv_nnc_tensor_symbol_new(symbolic_graph, h->info, 0);
		const ccv_nnc_tensor_symbol_t a_symbol = ccv_nnc_tensor_symbol_new(symbolic_graph, a->info, 0);
		const ccv_nnc_tensor_symbol_t w_symbol = ccv_nnc_tensor_symbol_new(symbolic_graph, w->info, 0);
		const ccv_nnc_tensor_symbol_t g_symbol = ccv_nnc_tensor_symbol_new(symbolic_graph, g->info, 0);
		const ccv_nnc_tensor_symbol_t inv_symbol = ccv_nnc_tensor_symbol_new(symbolic_graph, inv_params, 0);
		const ccv_nnc_tensor_symbol_t copy = ccv_nnc_tensor_symbol_new(symbolic_graph, params, 0);
		const ccv_nnc_tensor_symbol_t reader = ccv_nnc_tensor_symbol_new(symbolic_graph, params, 0);
		ccv_nnc_tensor_symbol_t x[4];
		for (i = 0; i < 4; i++)
			x[i] = ccv_nnc_tensor_symbol_new(symbolic_graph, params, 0);
		const ccv_nnc_cmd_t rmsnorm = CMD_RMSNORM_FORWARD(1e-6, 1, 2);
		ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_DATA_TRANSFER_FORWARD(), TENSOR_SYMBOL_LIST(h_symbol), TENSOR_SYMBOL_LIST(copy), 0);
		// Somebody else reads it first and gets its stream, as above.
		ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_SCALAR_MUL_FORWARD(0.3), TENSOR_SYMBOL_LIST(copy), TENSOR_SYMBOL_LIST(reader), 0);
		ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_DATATYPE_CONVERSION_FORWARD(), TENSOR_SYMBOL_LIST(a_symbol), TENSOR_SYMBOL_LIST(x[0]), 0);
		ccv_nnc_graph_exec_symbol_new(symbolic_graph, rmsnorm, TENSOR_SYMBOL_LIST(x[0], w_symbol), TENSOR_SYMBOL_LIST(x[1], inv_symbol), 0);
		ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_MUL_FORWARD(1), TENSOR_SYMBOL_LIST(x[1], g_symbol), TENSOR_SYMBOL_LIST(x[2]), 0);
		ccv_nnc_graph_exec_symbol_new(symbolic_graph, CMD_ADD_FORWARD(1, 1), TENSOR_SYMBOL_LIST(x[2], copy), TENSOR_SYMBOL_LIST(x[3]), 0);
		ccv_nnc_graph_exec_symbol_autogen(symbolic_graph, 0, 0, CCV_NNC_AUTOGEN_ALL_EXECS | CCV_NNC_AUTOGEN_SOURCES_AND_DESTINATIONS);
		ccv_nnc_graph_t* graph = 0;
		ccv_nnc_tensor_arena_t* tensor_arena = 0;
		ccv_nnc_graph_exec_arena_t* graph_exec_arena = 0;
		ccv_nnc_symbolic_graph_compile(symbolic_graph, ccv_nnc_default_compile_params,
			TENSOR_BIND_MAP(KV(h_symbol, h), KV(a_symbol, a), KV(w_symbol, w), KV(g_symbol, g), KV(x[3], t[0]), KV(reader, t[1])), 0, 0,
			SYMBOLIC_GRAPH_SOURCES(symbolic_graph), SYMBOLIC_GRAPH_DESTINATIONS(symbolic_graph), &graph, &tensor_arena, &graph_exec_arena);
		ccv_nnc_graph_autotune(graph, 0, 0, TRAVERSE_FULL);
		ccv_nnc_graph_set_default_static_schedule(graph, CCV_STREAM_CONTEXT_GPU, 0);
		ccv_nnc_tensor_t* const first = ccv_nnc_tensor_from_symbol(tensor_arena, x[0]);
		ccv_nnc_cmd_exec(CMD_SET_FORWARD(CHAIN_PATTERN), ccv_nnc_no_hint, 0, 0, 0, TENSOR_LIST(first), 0);
		ccv_nnc_tensor_t* const before = _chain_to_cpu(&pool, first);
		for (round = 0; round < ROUNDS; round++)
		{
			for (i = 0; i < ROWS * COLS; i++)
				h->data.f32[i] = (round + 1) * 8 + i % 1000 * 0.001;
			ccv_nnc_graph_run_with_schedule(graph, 0, 0, 0, 0);
			_chain_transfer(h, t[2]);
			int status = ccv_nnc_cmd_exec(CMD_DATATYPE_CONVERSION_FORWARD(), ccv_nnc_no_hint, 0, TENSOR_LIST(a), TENSOR_LIST(t[3]), 0);
			status |= ccv_nnc_cmd_exec(rmsnorm, ccv_nnc_no_hint, 0, TENSOR_LIST(t[3], w), TENSOR_LIST(t[4], inv), 0);
			status |= ccv_nnc_cmd_exec(CMD_MUL_FORWARD(1), ccv_nnc_no_hint, 0, TENSOR_LIST(t[4], g), TENSOR_LIST(t[5]), 0);
			status |= ccv_nnc_cmd_exec(CMD_ADD_FORWARD(1, 1), ccv_nnc_no_hint, 0, TENSOR_LIST(t[5], t[2]), TENSOR_LIST(t[6]), 0);
			REQUIRE_EQ(status, CCV_NNC_EXEC_SUCCESS, "the commands should run on their own on GPU %d", d);
			REQUIRE(_chain_is_same(&pool, t[0], t[6]), "the graph should give the same result in round %d on GPU %d", round, d);
		}
		REQUIRE(memcmp(before->data.u8, _chain_to_cpu(&pool, first)->data.u8, ccv_nnc_tensor_data_size_without_padding(before->info)) == 0, "these commands should share a kernel");
		ccv_nnc_graph_free(graph);
		ccv_nnc_tensor_arena_free(tensor_arena);
		ccv_nnc_graph_exec_arena_free(graph_exec_arena);
		ccv_nnc_symbolic_graph_free(symbolic_graph);
		_chain_pool_free(&pool);
	}
}

// Here, somebody else needs a tensor in between, or there is no kernel for the shapes or the parameters.
CHAIN_CASE("commands that run on their own",
	{ "read later", NHWC(16F, 2, 1024, 640), 2, { { .cmd = CMD_GELU_FORWARD(0), .is_read_later = 1 }, MUL(NHWC(16F, 2, 1024, 640)) }, .flags = CHAIN_SEPARATE },
	{ "the caller reads it", NHWC(16F, 2, 1024, 640), 2, { { .cmd = CMD_GELU_FORWARD(0), .is_kept = 1 }, MUL(NHWC(16F, 2, 1024, 640)) }, .flags = CHAIN_SEPARATE },
	{ "an alias", NHWC(16F, 2, 1024, 640), 2, { GELU(), MUL(NHWC(16F, 2, 1024, 640)) }, .flags = CHAIN_SEPARATE | CHAIN_ALIAS },
	{ "the third one is read later", NHWC(16F, 1, 65, 3840), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 3840)), { .cmd = CMD_MUL_FORWARD(1), .operand = NHWC(32F, 1, 3840), .is_read_later = 1 }, ADD(NHWC(32F, 1, 65, 3840)) }, .flags = CHAIN_SEPARATE },
	{ "the inverse of the standard deviation is read later", NHWC(32F, 1, 65, 3840), 3, { { .cmd = CMD_RMSNORM_FORWARD(1e-6, 1, 2), .operand = NHWC(32F, 1, 1, 3840), .saved_size = 1, .is_saved_kept = 1 }, MUL(NHWC(32F, 1, 3840)), TO(16F) }, .flags = CHAIN_SEPARATE },
	{ "the output is on a, with another data type", NHWC(16F, 1, 65, 3840), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 3840)), ADD(NHWC(32F, 1, 65, 3840)) }, .flags = CHAIN_SEPARATE | CHAIN_B_ON_A },
	{ "the output is a few rows behind a", NHWC(16F, 1, 1025, 30, 128), 3, { RMS(3, NHWC(16F, 1, 1, 1, 128)), CMUL(NHWC(16F, 1, 1025, 1, 128)), SCALE(0.0883883461) }, .flags = CHAIN_SEPARATE | CHAIN_B_BEHIND_A },
	{ "not a multiple of 4", NHWC(16F, 3, 77, 321), 2, { GELU(), MUL(NHWC(16F, 3, 77, 321)) }, .flags = CHAIN_SEPARATE },
	{ "rows that are not a multiple of 4", NHWC(16F, 1, 65, 1282), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 1282)), MUL(NHWC(32F, 1, 1282)), ADD(NHWC(32F, 1, 65, 1282)) }, .flags = CHAIN_SEPARATE },
	{ "short rows", NHWC(16F, 1, 65, 12, 64), 3, { RMS(3, NHWC(16F, 1, 1, 1, 64)), CMUL(NHWC(16F, 1, 65, 1, 64)), SCALE(0.125) }, .flags = CHAIN_SEPARATE },
	{ "one value for a row", NHWC(32F, 1, 65, 3840), 3, { RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 65, 1)), TO(16F) }, .flags = CHAIN_SEPARATE },
	{ "a sum with factors", NHWC(16F, 1, 65, 3840), 4, { TO(32F), RMS(2, NHWC(32F, 1, 1, 3840)), MUL(NHWC(32F, 1, 3840)), { .cmd = CMD_ADD_FORWARD(0.7, 0.3), .operand = NHWC(32F, 1, 65, 3840) } }, .flags = CHAIN_SEPARATE },
	{ "p * b * x", NHWC(32F, 1, 65, 3840), 3, { RMS(2, NHWC(32F, 1, 1, 3840)), { .cmd = CMD_MUL_FORWARD(0.7), .operand = NHWC(32F, 1, 3840), .is_second = 1 }, TO(16F) }, .flags = CHAIN_SEPARATE },
	{ "BF16", NHWC(16BF, 2, 1024, 640), 2, { GELU(), MUL(NHWC(16BF, 2, 1024, 640)) }, .flags = CHAIN_SEPARATE })

#include "case_main.h"
