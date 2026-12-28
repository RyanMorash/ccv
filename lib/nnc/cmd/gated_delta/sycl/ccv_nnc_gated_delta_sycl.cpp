#include <nnc/sycl/ccv_nnc_sycl.hpp>

enum {
	GATED_DELTA_SUB_GROUP_SIZE = 32,
	GATED_DELTA_VECTOR_SIZE = CCV_NNC_SYCL_VECTOR_SIZE,
	GATED_DELTA_MESSAGE_COUNT = GATED_DELTA_SUB_GROUP_SIZE * GATED_DELTA_VECTOR_SIZE,
	// How many rows * tokens * messages one kernel takes, a longer sequence continues in the next kernel.
	GATED_DELTA_KERNEL_COUNT = 1 << 27,
};

struct gated_delta_tensor_t {
	const void* data;
	int64_t stride[4]; // Batch, token (or nothing for the states), head, and the rest.
};

struct gated_delta_t {
	int B, T, Hk, Dk, Hv, Dv;
	int checkpoints;
	int log_decay, channel_decay, qk_l2norm, sigmoid_gate, softplus_gate, sigmoid_beta;
	int decay_datatype, beta_datatype;
	float q_scale;
	float gate_lower_bound;
	gated_delta_tensor_t q, k, v, decay, beta, y, state_in, state_out;
	const float* gate_bias;
	const float* gate_scale;
};

template<int V, typename T>
static inline void _ccv_nnc_gated_delta_load_vector(const T* const data, float (&x)[V])
{
	if constexpr (V == 1)
		x[0] = (float)data[0];
	else {
		const typename ccv_nnc_sycl_vector_t<T>::type v = ccv_nnc_sycl_vector_t<T>::load(data, (size_t)0);
		for (int i = 0; i < V; i++)
			x[i] = ccv_nnc_sycl_vector_t<T>::get(v, i);
	}
}

template<int V>
static inline void _ccv_nnc_gated_delta_load_vector(const void* const data, const int datatype, const int64_t offset, float (&x)[V])
{
	switch (datatype)
	{
		case CCV_16F:
			_ccv_nnc_gated_delta_load_vector<V>((const sycl::half*)data + offset, x);
			return;
		case CCV_16BF:
			_ccv_nnc_gated_delta_load_vector<V>((const ccv_nnc_sycl_bfloat16*)data + offset, x);
			return;
	}
	_ccv_nnc_gated_delta_load_vector<V>((const float*)data + offset, x);
}

template<int V>
static inline void _ccv_nnc_gated_delta_store_vector(float* const data, const float (&x)[V])
{
	if constexpr (V == 1)
		data[0] = x[0];
	else {
		ccv_nnc_sycl_vector_t<float>::type v;
		for (int i = 0; i < V; i++)
			ccv_nnc_sycl_vector_t<float>::set(v, i, x[i]);
		ccv_nnc_sycl_vector_t<float>::store(data, (size_t)0, v);
	}
}

static inline float _ccv_nnc_gated_delta_sigmoid(const float x)
{
	return 1.f / (1.f + sycl::exp(-x));
}

static inline float _ccv_nnc_gated_delta_softplus(const float x)
{
	return x > 0 ? x + sycl::log1p(sycl::exp(-x)) : sycl::log1p(sycl::exp(x));
}

// One sub-group owns one row of a head's state (Dk channels), and walks the tokens in [begin, end). If MESSAGES is not 0, the row
// stays in registers, that many messages of GATED_DELTA_MESSAGE_COUNT channels. Otherwise, it streams through state_out, and Dk can
// be anything.
template<typename T, int MESSAGES>
static void _ccv_nnc_gated_delta_kernel(sycl::queue& queue, const gated_delta_t& gated_delta, const int begin, const int end)
{
	constexpr int V = MESSAGES > 0 ? GATED_DELTA_VECTOR_SIZE : 1;
	constexpr int MESSAGE_COUNT = GATED_DELTA_SUB_GROUP_SIZE * V;
	const gated_delta_t p = gated_delta;
	const size_t rows = (size_t)p.B * p.Hv * p.Dv;
	const int messages = MESSAGES > 0 ? MESSAGES : (p.Dk + MESSAGE_COUNT - 1) / MESSAGE_COUNT;
	// Consecutive rows of a head are in the same work-group, they share q and k through the cache.
	queue.parallel_for(ccv_nnc_sycl_nd_range(rows * GATED_DELTA_SUB_GROUP_SIZE), [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(GATED_DELTA_SUB_GROUP_SIZE)]] {
		const sycl::sub_group sub_group = item.get_sub_group();
		const int lane = sub_group.get_local_linear_id();
		const size_t row = item.get_group(0) * (CCV_NNC_SYCL_LOCAL_SIZE / GATED_DELTA_SUB_GROUP_SIZE) + sub_group.get_group_linear_id();
		if (row >= rows)
			return;
		const int head = (int)(row / p.Dv);
		const int dv = (int)(row - (size_t)head * p.Dv);
		const int b = head / p.Hv;
		const int hv = head - b * p.Hv;
		const int hk = hv / (p.Hv / p.Hk);
		const T* const q = (const T*)p.q.data + b * p.q.stride[0] + hk * p.q.stride[2];
		const T* const k = (const T*)p.k.data + b * p.k.stride[0] + hk * p.k.stride[2];
		const T* const v = (const T*)p.v.data + b * p.v.stride[0] + hv * p.v.stride[2] + dv * p.v.stride[3];
		T* const y = (T*)p.y.data + b * p.y.stride[0] + hv * p.y.stride[2] + dv * p.y.stride[3];
		const int64_t decay_offset = b * p.decay.stride[0] + hv * p.decay.stride[2];
		const int64_t beta_offset = b * p.beta.stride[0] + hv * p.beta.stride[2];
		float* const state_out = (float*)p.state_out.data + b * p.state_out.stride[0] + hv * p.state_out.stride[2] + dv * p.state_out.stride[3];
		const float* const state_in = begin == 0 ? (const float*)p.state_in.data + b * p.state_in.stride[0] + hv * p.state_in.stride[2] + dv * p.state_in.stride[3] : state_out;
		const float gate_scale = p.gate_scale ? p.gate_scale[hv] : 1;
		const float head_bias = p.softplus_gate ? p.gate_bias[hv] : 0;
		float cached[MESSAGES > 0 ? MESSAGES : 1][V] = {};
		for (int i = 0; i < messages; i++)
		{
			const int dk = i * MESSAGE_COUNT + lane * V;
			if (dk >= p.Dk)
				continue;
			if constexpr (MESSAGES > 0)
				_ccv_nnc_gated_delta_load_vector<V>(state_in + dk, cached[i]);
			else if (state_in != state_out)
				state_out[dk] = state_in[dk];
		}
		for (int t = begin; t < end; t++)
		{
			const T* const qp = q + t * p.q.stride[1];
			const T* const kp = k + t * p.k.stride[1];
			// Load everything at once if there are enough registers for it, a token takes little time besides waiting for the memory.
			float cached_q[MESSAGES > 0 ? MESSAGES : 1][V], cached_k[MESSAGES > 0 ? MESSAGES : 1][V];
			if constexpr (MESSAGES > 0)
				for (int i = 0; i < messages; i++)
				{
					const int dk = i * MESSAGE_COUNT + lane * V;
					if (dk >= p.Dk)
						continue;
					_ccv_nnc_gated_delta_load_vector<V>(qp + dk, cached_q[i]);
					_ccv_nnc_gated_delta_load_vector<V>(kp + dk, cached_k[i]);
				}
			const auto load_q = [&](const int i, const int dk, float (&x)[V]) {
				if constexpr (MESSAGES > 0)
					for (int j = 0; j < V; j++)
						x[j] = cached_q[i][j];
				else
					_ccv_nnc_gated_delta_load_vector<V>(qp + dk, x);
			};
			const auto load_k = [&](const int i, const int dk, float (&x)[V]) {
				if constexpr (MESSAGES > 0)
					for (int j = 0; j < V; j++)
						x[j] = cached_k[i][j];
				else
					_ccv_nnc_gated_delta_load_vector<V>(kp + dk, x);
			};
			float q_norm = 1, k_norm = 1;
			if (p.qk_l2norm)
			{
				float q_sum = 0, k_sum = 0;
				for (int i = 0; i < messages; i++)
				{
					const int dk = i * MESSAGE_COUNT + lane * V;
					if (dk >= p.Dk)
						continue;
					float qx[V], kx[V];
					load_q(i, dk, qx);
					load_k(i, dk, kx);
					for (int j = 0; j < V; j++)
					{
						q_sum += qx[j] * qx[j];
						k_sum += kx[j] * kx[j];
					}
				}
				const float epsilon = 1e-6f;
				q_norm = p.q_scale / sycl::sqrt(sycl::reduce_over_group(sub_group, q_sum, sycl::plus<float>()) + epsilon);
				k_norm = 1.f / sycl::sqrt(sycl::reduce_over_group(sub_group, k_sum, sycl::plus<float>()) + epsilon);
			}
			const int64_t token_decay_offset = decay_offset + t * p.decay.stride[1];
			float head_decay = 1;
			if (!p.channel_decay)
			{
				head_decay = ccv_nnc_sycl_load(p.decay.data, p.decay_datatype, token_decay_offset);
				if (p.softplus_gate)
					head_decay = -gate_scale * _ccv_nnc_gated_delta_softplus(head_decay + head_bias);
				if (p.log_decay)
					head_decay = sycl::exp(head_decay);
			}
			float memory = 0;
			for (int i = 0; i < messages; i++)
			{
				const int dk = i * MESSAGE_COUNT + lane * V;
				if (dk >= p.Dk)
					continue;
				float kx[V], state[V];
				load_k(i, dk, kx);
				if constexpr (MESSAGES > 0)
					for (int j = 0; j < V; j++)
						state[j] = cached[i][j];
				else
					state[0] = state_out[dk];
				if (p.channel_decay)
				{
					float decay[V];
					_ccv_nnc_gated_delta_load_vector<V>(p.decay.data, p.decay_datatype, token_decay_offset + dk, decay);
					if (p.sigmoid_gate)
					{
						float bias[V];
						_ccv_nnc_gated_delta_load_vector<V>(p.gate_bias + (int64_t)hv * p.Dk + dk, bias);
						for (int j = 0; j < V; j++)
							decay[j] = p.gate_lower_bound * _ccv_nnc_gated_delta_sigmoid(gate_scale * (decay[j] + bias[j]));
					}
					for (int j = 0; j < V; j++)
						state[j] *= p.log_decay ? sycl::exp(decay[j]) : decay[j];
				} else
					for (int j = 0; j < V; j++)
						state[j] *= head_decay;
				for (int j = 0; j < V; j++)
					memory = sycl::fma(state[j], kx[j], memory);
				if constexpr (MESSAGES > 0)
					for (int j = 0; j < V; j++)
						cached[i][j] = state[j];
				else
					state_out[dk] = state[0];
			}
			// k_norm and q_norm are the same for every channel, multiply once.
			memory = sycl::reduce_over_group(sub_group, memory, sycl::plus<float>()) * k_norm;
			float beta = ccv_nnc_sycl_load(p.beta.data, p.beta_datatype, beta_offset + t * p.beta.stride[1]);
			if (p.sigmoid_beta)
				beta = _ccv_nnc_gated_delta_sigmoid(beta);
			const float delta = ((float)v[t * p.v.stride[1]] - memory) * beta * k_norm;
			const int history = p.T - 1 - t;
			float* const checkpoint = history > 0 && history <= p.checkpoints ? state_out + (int64_t)history * p.Hv * p.state_out.stride[2] : 0;
			float out = 0;
			for (int i = 0; i < messages; i++)
			{
				const int dk = i * MESSAGE_COUNT + lane * V;
				if (dk >= p.Dk)
					continue;
				float kx[V], qx[V], state[V];
				load_k(i, dk, kx);
				load_q(i, dk, qx);
				for (int j = 0; j < V; j++)
				{
					state[j] = sycl::fma(delta, kx[j], MESSAGES > 0 ? cached[i][j] : state_out[dk]);
					out = sycl::fma(state[j], qx[j], out);
				}
				if constexpr (MESSAGES > 0)
					for (int j = 0; j < V; j++)
						cached[i][j] = state[j];
				else
					state_out[dk] = state[0];
				if (checkpoint)
					_ccv_nnc_gated_delta_store_vector<V>(checkpoint + dk, state);
			}
			out = sycl::reduce_over_group(sub_group, out, sycl::plus<float>()) * q_norm;
			if (lane == 0)
				y[t * p.y.stride[1]] = (T)out;
		}
		if constexpr (MESSAGES > 0)
			for (int i = 0; i < messages; i++)
			{
				const int dk = i * MESSAGE_COUNT + lane * V;
				if (dk < p.Dk)
					_ccv_nnc_gated_delta_store_vector<V>(state_out + dk, cached[i]);
			}
	});
}

// Returns 0 if the shape is not [d0, d1, d2, d3], or [d0, d1, d2] if d3 is 0.
static int _ccv_nnc_gated_delta_tensor(const ccv_nnc_tensor_t* const tensor, const int d0, const int d1, const int d2, const int d3, gated_delta_tensor_t* const x)
{
	const int nd = d3 > 0 ? 4 : 3;
	const int* const dim = tensor->info.dim;
	if (ccv_nnc_tensor_nd(dim) != nd || dim[0] != d0 || dim[1] != d1 || dim[2] != d2 || (d3 > 0 && dim[3] != d3))
		return 0;
	int64_t stride[CCV_NNC_MAX_DIM_ALLOC];
	ccv_nnc_sycl_tensor_get_stride((const ccv_nnc_tensor_view_t*)tensor, stride);
	*x = gated_delta_tensor_t();
	x->data = tensor->data.u8;
	for (int i = 0; i < nd; i++)
		x->stride[i] = stride[i];
	return 1;
}

template<typename T>
static bool _ccv_nnc_gated_delta_is_vectorizable(const gated_delta_tensor_t& x, const int nd)
{
	if (!ccv_nnc_sycl_vector_t<T>::is_aligned((const T*)x.data))
		return false;
	for (int i = 0; i < nd; i++)
		if (x.stride[i] % GATED_DELTA_VECTOR_SIZE != 0)
			return false;
	return true;
}

template<typename T>
static void _ccv_nnc_gated_delta(const gated_delta_t& p, ccv_nnc_stream_context_t* const stream_context)
{
	sycl::queue& queue = ccv_nnc_stream_context_get_queue(stream_context);
	bool is_vectorizable = p.Dk % GATED_DELTA_VECTOR_SIZE == 0 &&
		_ccv_nnc_gated_delta_is_vectorizable<T>(p.q, 3) && _ccv_nnc_gated_delta_is_vectorizable<T>(p.k, 3) &&
		_ccv_nnc_gated_delta_is_vectorizable<float>(p.state_in, 4) && _ccv_nnc_gated_delta_is_vectorizable<float>(p.state_out, 4);
	if (p.channel_decay)
		is_vectorizable = is_vectorizable && (p.decay_datatype == CCV_32F ? _ccv_nnc_gated_delta_is_vectorizable<float>(p.decay, 3) : _ccv_nnc_gated_delta_is_vectorizable<T>(p.decay, 3));
	if (p.sigmoid_gate)
		is_vectorizable = is_vectorizable && ccv_nnc_sycl_vector_t<float>::is_aligned(p.gate_bias);
	const int messages = is_vectorizable ? (p.Dk + GATED_DELTA_MESSAGE_COUNT - 1) / GATED_DELTA_MESSAGE_COUNT : 0;
	const size_t row_size = (size_t)p.B * p.Hv * p.Dv * ((p.Dk + GATED_DELTA_MESSAGE_COUNT - 1) / GATED_DELTA_MESSAGE_COUNT);
	const int tokens = (int)ccv_min((size_t)p.T, ccv_max((size_t)1, (size_t)GATED_DELTA_KERNEL_COUNT / row_size));
	for (int begin = 0; begin < p.T; begin += tokens)
	{
		const int end = p.T - begin > tokens ? begin + tokens : p.T;
		if (messages == 1)
			_ccv_nnc_gated_delta_kernel<T, 1>(queue, p, begin, end);
		else if (messages == 2)
			_ccv_nnc_gated_delta_kernel<T, 2>(queue, p, begin, end);
		else
			_ccv_nnc_gated_delta_kernel<T, 0>(queue, p, begin, end);
		if (end == p.T)
			break;
	}
}

static int _ccv_nnc_gated_delta_forw(const ccv_nnc_cmd_t cmd, const ccv_nnc_hint_t hint, const int flags, ccv_nnc_tensor_t* const* const inputs, const int input_size, ccv_nnc_tensor_t* const* const outputs, const int output_size, ccv_nnc_stream_context_t* const stream_context)
{
	CCV_NNC_SYCL_BEGIN(inputs, input_size, outputs, output_size, stream_context)
	const int sigmoid_gate = cmd.info.gated_delta.sigmoid_gate;
	const int softplus_gate = cmd.info.gated_delta.softplus_gate;
	const int is_gated = sigmoid_gate || softplus_gate;
	if (input_size != (is_gated ? 8 : 6) || output_size != 2)
		return CCV_NNC_EXEC_INVALID;
	int i;
	for (i = 0; i < input_size; i++)
		if (!inputs[i])
			return CCV_NNC_EXEC_INVALID;
	if (!outputs[0] || !outputs[1])
		return CCV_NNC_EXEC_INVALID;
	if (ccv_nnc_tensor_count(outputs[0]->info) == 0)
		return CCV_NNC_EXEC_SUCCESS;
	const ccv_nnc_tensor_t* const q = inputs[0];
	const ccv_nnc_tensor_t* const v = inputs[2];
	const ccv_nnc_tensor_t* const decay = inputs[3];
	if (ccv_nnc_tensor_nd(q->info.dim) != 4 || ccv_nnc_tensor_nd(v->info.dim) != 4)
		return CCV_NNC_EXEC_INVALID;
	gated_delta_t p = {};
	p.B = q->info.dim[0];
	p.T = q->info.dim[1];
	p.Hk = q->info.dim[2];
	p.Dk = q->info.dim[3];
	p.Hv = v->info.dim[2];
	p.Dv = v->info.dim[3];
	p.checkpoints = cmd.info.gated_delta.state_checkpoint_count;
	p.log_decay = cmd.info.gated_delta.log_decay;
	p.channel_decay = ccv_nnc_tensor_nd(decay->info.dim) == 4;
	p.qk_l2norm = cmd.info.gated_delta.qk_l2norm;
	p.sigmoid_gate = sigmoid_gate;
	p.softplus_gate = softplus_gate;
	p.sigmoid_beta = cmd.info.gated_delta.sigmoid_beta;
	p.decay_datatype = decay->info.datatype;
	p.beta_datatype = inputs[4]->info.datatype;
	p.q_scale = cmd.info.gated_delta.q_scale;
	p.gate_lower_bound = cmd.info.gated_delta.gate_lower_bound;
	const int datatype = q->info.datatype;
	if (inputs[1]->info.datatype != datatype || v->info.datatype != datatype || outputs[0]->info.datatype != datatype ||
		// The decay is precise, only a raw gate comes straight from a projection.
		(p.decay_datatype != CCV_32F && !(is_gated && p.decay_datatype == datatype)) ||
		(p.beta_datatype != CCV_32F && p.beta_datatype != datatype) ||
		inputs[5]->info.datatype != CCV_32F || outputs[1]->info.datatype != CCV_32F)
		return CCV_NNC_EXEC_INVALID;
	if (p.checkpoints < 0 || p.checkpoints >= p.T || p.Hv % p.Hk != 0 ||
		(sigmoid_gate && (softplus_gate || !p.log_decay || !p.channel_decay)) || (softplus_gate && (!p.log_decay || p.channel_decay)))
		return CCV_NNC_EXEC_INVALID;
	if (!_ccv_nnc_gated_delta_tensor(q, p.B, p.T, p.Hk, p.Dk, &p.q) || !_ccv_nnc_gated_delta_tensor(inputs[1], p.B, p.T, p.Hk, p.Dk, &p.k) ||
		!_ccv_nnc_gated_delta_tensor(v, p.B, p.T, p.Hv, p.Dv, &p.v) || !_ccv_nnc_gated_delta_tensor(decay, p.B, p.T, p.Hv, p.channel_decay ? p.Dk : 0, &p.decay) ||
		!_ccv_nnc_gated_delta_tensor(inputs[4], p.B, p.T, p.Hv, 0, &p.beta) || !_ccv_nnc_gated_delta_tensor(outputs[0], p.B, p.T, p.Hv, p.Dv, &p.y))
		return CCV_NNC_EXEC_INVALID;
	// The states are [B, Hv, Dv, Dk], [B, Hv * (checkpoints + 1), Dv, Dk], and their rows go in the same order.
	const int state_history_count = p.checkpoints + 1;
	const int* const state_in_dim = inputs[5]->info.dim;
	const int* const state_out_dim = outputs[1]->info.dim;
	if (ccv_nnc_tensor_nd(state_in_dim) != 4 || ccv_nnc_tensor_nd(state_out_dim) != 4 || !CCV_IS_TENSOR_CONTIGUOUS(inputs[5]) || !CCV_IS_TENSOR_CONTIGUOUS(outputs[1]) ||
		state_in_dim[0] != p.B || state_in_dim[1] != p.Hv || state_in_dim[2] != p.Dv || state_in_dim[3] != p.Dk ||
		state_out_dim[0] != p.B || state_out_dim[1] != p.Hv * state_history_count || state_out_dim[2] != p.Dv || state_out_dim[3] != p.Dk)
		return CCV_NNC_EXEC_INVALID;
	p.state_in.data = inputs[5]->data.u8;
	p.state_out.data = outputs[1]->data.u8;
	p.state_in.stride[3] = p.state_out.stride[3] = p.Dk;
	p.state_in.stride[2] = p.state_out.stride[2] = (int64_t)p.Dv * p.Dk;
	p.state_in.stride[0] = p.Hv * p.state_in.stride[2];
	p.state_out.stride[0] = state_history_count * p.state_in.stride[0];
	// The channels of the keys are consecutive.
	if ((p.q.stride[3] != 1 || p.k.stride[3] != 1 || (p.channel_decay && p.decay.stride[3] != 1)) && p.Dk > 1)
		return CCV_NNC_EXEC_INVALID;
	if (is_gated)
	{
		const size_t bias_count = sigmoid_gate ? (size_t)p.Hv * p.Dk : p.Hv;
		if (inputs[6]->info.datatype != CCV_32F || !CCV_IS_TENSOR_CONTIGUOUS(inputs[6]) || ccv_nnc_tensor_count(inputs[6]->info) != bias_count ||
			inputs[7]->info.datatype != CCV_32F || !CCV_IS_TENSOR_CONTIGUOUS(inputs[7]) || ccv_nnc_tensor_count(inputs[7]->info) != (size_t)p.Hv)
			return CCV_NNC_EXEC_INVALID;
		p.gate_bias = inputs[6]->data.f32;
		p.gate_scale = inputs[7]->data.f32;
	}
	return ccv_nnc_sycl_dispatch<CCV_NNC_SYCL_FLOAT_TYPES>(datatype, [&](const auto type) {
		_ccv_nnc_gated_delta<typename decltype(type)::type>(p, stream_context);
	});
	CCV_NNC_SYCL_END(cmd)
}

REGISTER_COMMAND_BACKEND(CCV_NNC_GATED_DELTA_FORWARD, CCV_NNC_BACKEND_GPU_SYCL)(ccv_nnc_cmd_backend_registry_t* const registry)
{
	registry->tensor_formats = CCV_TENSOR_FORMAT_NCHW | CCV_TENSOR_FORMAT_NHWC | CCV_TENSOR_FORMAT_CHWN;
	registry->tensor_datatypes = CCV_32F | CCV_16F | CCV_16BF;
	registry->tensor_memory = CCV_TENSOR_GPU_MEMORY;
	registry->algorithms = 1;
	registry->exec = _ccv_nnc_gated_delta_forw;
}
