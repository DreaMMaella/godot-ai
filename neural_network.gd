extends Resource
class_name NeuralNetwork

@export var layer_sizes: Array[int] = [3, 4, 1]
@export var learning_rate: float = 0.1
@export var use_adam: bool = true  # Adam optimizer (быстрее SGD)
@export var momentum: float = 0.9  # Momentum для ускорения
@export var beta1: float = 0.9     # Adam beta1
@export var beta2: float = 0.999   # Adam beta2
@export var epsilon: float = 1e-8  # Adam epsilon

# Flat packed arrays for cache-friendly, zero-alloc computation
var weights: Array[PackedFloat64Array] = []   # [layer] flat: prev_size * curr_size
var biases: Array[PackedFloat64Array] = []    # [layer] flat: curr_size
var activations: Array[PackedFloat64Array] = [] # [layer_idx] flat: size
var z_values: Array[PackedFloat64Array] = []    # [layer_idx] flat: size

# Pre-allocated scratch buffers for backprop (avoid per-train allocations)
var _deltas: Array[PackedFloat64Array] = []   # [layer_idx] gradient deltas

# Adam optimizer state
var _m_weights: Array[PackedFloat64Array] = []  # First moment (momentum)
var _v_weights: Array[PackedFloat64Array] = []  # Second moment (RMSprop)
var _m_biases: Array[PackedFloat64Array] = []
var _v_biases: Array[PackedFloat64Array] = []
var _t: int = 0  # Time step for Adam

# Momentum state (fallback if not using Adam)
var _velocity_weights: Array[PackedFloat64Array] = []
var _velocity_biases: Array[PackedFloat64Array] = []

var _is_setup: bool = false

func setup(p_layers: Array = [2, 16, 16, 1]):
	layer_sizes.clear()
	for i in p_layers:
		layer_sizes.append(int(i))
	
	weights.clear()
	biases.clear()
	activations.clear()
	z_values.clear()
	_deltas.clear()
	_m_weights.clear()
	_v_weights.clear()
	_m_biases.clear()
	_v_biases.clear()
	_velocity_weights.clear()
	_velocity_biases.clear()
	_t = 0
	
	# Pre-allocate activations and z_values for ALL layers (including input at [0])
	for i in range(layer_sizes.size()):
		var sz = layer_sizes[i]
		var a = PackedFloat64Array()
		a.resize(sz)
		a.fill(0.0)
		activations.append(a)
		
		var z = PackedFloat64Array()
		z.resize(sz)
		z.fill(0.0)
		z_values.append(z)
		
		var d = PackedFloat64Array()
		d.resize(sz)
		d.fill(0.0)
		_deltas.append(d)
	
	# Pre-allocate weight and bias arrays + optimizer state
	for i in range(1, layer_sizes.size()):
		var prev_size = layer_sizes[i - 1]
		var curr_size = layer_sizes[i]
		
		# He initialization (better for ReLU, but works well for sigmoid too)
		var limit = sqrt(2.0 / prev_size)
		
		# Flat weight array: index = from * curr_size + to
		var w = PackedFloat64Array()
		w.resize(prev_size * curr_size)
		for idx in range(w.size()):
			w[idx] = randf_range(-limit, limit)
		weights.append(w)
		
		var b = PackedFloat64Array()
		b.resize(curr_size)
		b.fill(0.0)
		biases.append(b)
		
		# Adam optimizer state
		if use_adam:
			var mw = PackedFloat64Array()
			mw.resize(prev_size * curr_size)
			mw.fill(0.0)
			_m_weights.append(mw)
			
			var vw = PackedFloat64Array()
			vw.resize(prev_size * curr_size)
			vw.fill(0.0)
			_v_weights.append(vw)
			
			var mb = PackedFloat64Array()
			mb.resize(curr_size)
			mb.fill(0.0)
			_m_biases.append(mb)
			
			var vb = PackedFloat64Array()
			vb.resize(curr_size)
			vb.fill(0.0)
			_v_biases.append(vb)
		else:
			# Momentum state
			var vw = PackedFloat64Array()
			vw.resize(prev_size * curr_size)
			vw.fill(0.0)
			_velocity_weights.append(vw)
			
			var vb = PackedFloat64Array()
			vb.resize(curr_size)
			vb.fill(0.0)
			_velocity_biases.append(vb)
	
	_is_setup = true

# Inline sigmoid — clamp input to avoid exp() overflow/NaN
func _sigmoid(x: float) -> float:
	var cx = clampf(x, -500.0, 500.0)
	return 1.0 / (1.0 + exp(-cx))

func forward_propagate(p_inputs: Array) -> Array:
	var input_size = layer_sizes[0]
	if p_inputs.size() != input_size:
		push_error("Input size mismatch: expected %d, got %d" % [input_size, p_inputs.size()])
		return []
	
	# Copy inputs into pre-allocated activation buffer [0]
	var act0 = activations[0]
	for i in range(input_size):
		act0[i] = p_inputs[i]
	activations[0] = act0  # Packed arrays are value types — write back
	
	# Forward pass through each weight layer
	var num_layers = weights.size()
	for layer_idx in range(num_layers):
		var prev_size = layer_sizes[layer_idx]
		var curr_size = layer_sizes[layer_idx + 1]
		var w = weights[layer_idx]
		var b = biases[layer_idx]
		var prev_act = activations[layer_idx]
		var curr_z = z_values[layer_idx + 1]
		var curr_act = activations[layer_idx + 1]
		
		for j in range(curr_size):
			var sum_val = b[j]
			var _base_idx = j  # column-major: w[from * curr_size + to]
			for k in range(prev_size):
				sum_val += prev_act[k] * w[k * curr_size + j]
			
			# Inline sigmoid
			var cx = clampf(sum_val, -500.0, 500.0)
			var sig = 1.0 / (1.0 + exp(-cx))
			
			curr_z[j] = sum_val
			curr_act[j] = sig
		
		z_values[layer_idx + 1] = curr_z
		activations[layer_idx + 1] = curr_act
	
	# Return output as regular Array for compatibility
	var last_act = activations[activations.size() - 1]
	var result = []
	result.resize(last_act.size())
	for i in range(last_act.size()):
		result[i] = last_act[i]
	return result

func forward_propagate_packed(p_inputs: PackedFloat64Array) -> PackedFloat64Array:
	# Fast path: no conversion overhead
	var input_size = layer_sizes[0]
	
	# Direct copy into buffer
	var act0 = activations[0]
	for i in range(input_size):
		act0[i] = p_inputs[i]
	activations[0] = act0
	
	var num_layers = weights.size()
	for layer_idx in range(num_layers):
		var prev_size = layer_sizes[layer_idx]
		var curr_size = layer_sizes[layer_idx + 1]
		var w = weights[layer_idx]
		var b = biases[layer_idx]
		var prev_act = activations[layer_idx]
		var curr_z = z_values[layer_idx + 1]
		var curr_act = activations[layer_idx + 1]
		
		for j in range(curr_size):
			var sum_val = b[j]
			for k in range(prev_size):
				sum_val += prev_act[k] * w[k * curr_size + j]
			
			var cx = clampf(sum_val, -500.0, 500.0)
			curr_z[j] = sum_val
			curr_act[j] = 1.0 / (1.0 + exp(-cx))
		
		z_values[layer_idx + 1] = curr_z
		activations[layer_idx + 1] = curr_act
	
	return activations[activations.size() - 1]

func train_packed(p_inputs: PackedFloat64Array, p_targets: PackedFloat64Array):
	# ---------- 1. Forward ----------
	forward_propagate_packed(p_inputs)
	
	# ---------- 2. Output layer deltas ----------
	var last_idx = layer_sizes.size() - 1
	var out_size = layer_sizes[last_idx]
	var out_act = activations[last_idx]
	var _out_z = z_values[last_idx]
	var out_d = _deltas[last_idx]
	
	for i in range(out_size):
		var s = out_act[i]
		out_d[i] = (p_targets[i] - s) * s * (1.0 - s)
	_deltas[last_idx] = out_d
	
	# ---------- 3. Hidden layer deltas (backprop) ----------
	for layer_idx in range(last_idx - 1, 0, -1):
		var curr_size = layer_sizes[layer_idx]
		var next_size = layer_sizes[layer_idx + 1]
		var w_next = weights[layer_idx]  # weights FROM this layer TO next
		var curr_act = activations[layer_idx]
		var next_d = _deltas[layer_idx + 1]
		var curr_d = _deltas[layer_idx]
		
		for j in range(curr_size):
			var err = 0.0
			var base = j * next_size
			for k in range(next_size):
				err += next_d[k] * w_next[base + k]
			var s = curr_act[j]
			curr_d[j] = err * s * (1.0 - s)
		_deltas[layer_idx] = curr_d
	
	# ---------- 4. Update weights & biases with Adam or Momentum ----------
	_t += 1
	
	if use_adam:
		# Adam optimizer (faster convergence)
		var lr_t = learning_rate * sqrt(1.0 - pow(beta2, _t)) / (1.0 - pow(beta1, _t))
		
		for layer_idx in range(weights.size()):
			var prev_size = layer_sizes[layer_idx]
			var curr_size = layer_sizes[layer_idx + 1]
			var w = weights[layer_idx]
			var b = biases[layer_idx]
			var prev_act = activations[layer_idx]
			var d = _deltas[layer_idx + 1]
			
			var mw = _m_weights[layer_idx]
			var vw = _v_weights[layer_idx]
			var mb = _m_biases[layer_idx]
			var vb = _v_biases[layer_idx]
			
			# Update weights
			for j in range(prev_size):
				var act_j = prev_act[j]
				var base = j * curr_size
				for k in range(curr_size):
					var idx = base + k
					var grad = d[k] * act_j
					
					# Adam update
					mw[idx] = beta1 * mw[idx] + (1.0 - beta1) * grad
					vw[idx] = beta2 * vw[idx] + (1.0 - beta2) * grad * grad
					w[idx] += lr_t * mw[idx] / (sqrt(vw[idx]) + epsilon)
			
			# Update biases
			for j in range(curr_size):
				var grad = d[j]
				mb[j] = beta1 * mb[j] + (1.0 - beta1) * grad
				vb[j] = beta2 * vb[j] + (1.0 - beta2) * grad * grad
				b[j] += lr_t * mb[j] / (sqrt(vb[j]) + epsilon)
			
			weights[layer_idx] = w
			biases[layer_idx] = b
			_m_weights[layer_idx] = mw
			_v_weights[layer_idx] = vw
			_m_biases[layer_idx] = mb
			_v_biases[layer_idx] = vb
	else:
		# Momentum SGD (fallback)
		var lr = learning_rate
		
		for layer_idx in range(weights.size()):
			var prev_size = layer_sizes[layer_idx]
			var curr_size = layer_sizes[layer_idx + 1]
			var w = weights[layer_idx]
			var b = biases[layer_idx]
			var prev_act = activations[layer_idx]
			var d = _deltas[layer_idx + 1]
			
			var vw = _velocity_weights[layer_idx]
			var vb = _velocity_biases[layer_idx]
			
			# Update weights with momentum
			for j in range(prev_size):
				var act_j = prev_act[j]
				var base = j * curr_size
				for k in range(curr_size):
					var idx = base + k
					var grad = d[k] * act_j
					vw[idx] = momentum * vw[idx] + lr * grad
					w[idx] += vw[idx]
			
			# Update biases with momentum
			for j in range(curr_size):
				var grad = d[j]
				vb[j] = momentum * vb[j] + lr * grad
				b[j] += vb[j]
			
			weights[layer_idx] = w
			biases[layer_idx] = b
			_velocity_weights[layer_idx] = vw
			_velocity_biases[layer_idx] = vb

func train(p_inputs: Array, p_targets: Array):
	# Legacy wrapper — converts to packed arrays for internal fast path
	var inp = PackedFloat64Array()
	inp.resize(p_inputs.size())
	for i in range(p_inputs.size()):
		inp[i] = float(p_inputs[i])
	
	var tgt = PackedFloat64Array()
	tgt.resize(p_targets.size())
	for i in range(p_targets.size()):
		tgt[i] = float(p_targets[i])
	
	train_packed(inp, tgt)

func get_weights_summary() -> String:
	var parts: PackedStringArray = PackedStringArray()
	for i in range(weights.size()):
		parts.append("Layer %d: %d×%d (%d params)" % [
			i + 1, layer_sizes[i], layer_sizes[i + 1], weights[i].size()
		])
	return "\n".join(parts)

func get_weight(layer: int, from_idx: int, to_idx: int) -> float:
	var curr_size = layer_sizes[layer + 1]
	return weights[layer][from_idx * curr_size + to_idx]

func load_pretrained(path: String) -> Dictionary:
	"""Load pre-trained weights from JSON file exported by pretrain.py.
	Returns dict with vocab info: {vocab, int_to_char, vocab_size, sequence_length, final_loss}"""
	if not FileAccess.file_exists(path):
		push_error("Pretrained weights not found: " + path)
		return {}
	
	var file = FileAccess.open(path, FileAccess.READ)
	var json_text = file.get_as_text()
	file.close()
	
	var json = JSON.new()
	var err = json.parse(json_text)
	if err != OK:
		push_error("Failed to parse pretrained weights JSON: " + json.get_error_message())
		return {}
	
	var data = json.data
	
	# Reconstruct layer_sizes
	var layers = []
	for s in data["layer_sizes"]:
		layers.append(int(s))
	
	# Setup network structure (allocates buffers, but we'll overwrite weights)
	setup(layers)
	
	# Load weights
	for i in range(data["weights"].size()):
		var w_data = data["weights"][i]
		var w = PackedFloat64Array()
		w.resize(w_data.size())
		for j in range(w_data.size()):
			w[j] = float(w_data[j])
		weights[i] = w
	
	# Load biases
	for i in range(data["biases"].size()):
		var b_data = data["biases"][i]
		var b = PackedFloat64Array()
		b.resize(b_data.size())
		for j in range(b_data.size()):
			b[j] = float(b_data[j])
		biases[i] = b
	
	learning_rate = float(data.get("learning_rate", 0.15))
	
	# Return vocab info for the caller
	var result = {
		"vocab": data.get("vocab", {}),
		"int_to_char": data.get("int_to_char", {}),
		"vocab_size": int(data.get("vocab_size", 0)),
		"sequence_length": int(data.get("sequence_length", 4)),
		"total_epochs": int(data.get("total_epochs", 1000)),
		"final_loss": float(data.get("final_loss", 0.0))
	}
	
	print("Loaded pretrained network: ", layers, " loss=", result["final_loss"])
	return result
