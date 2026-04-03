extends Control

var nn: RefCounted

func set_network(p_nn: RefCounted):
	nn = p_nn
	queue_redraw()

func _draw():
	if not nn or not nn._is_setup:
		return
	
	var layer_sizes = nn.layer_sizes
	var num_layers = layer_sizes.size()
	var h_spacing = size.x / num_layers
	
	var node_positions: Array[PackedVector2Array] = []
	
	# Compute node positions
	for i in range(num_layers):
		var positions = PackedVector2Array()
		var display_size = mini(layer_sizes[i], 16)
		var v_spacing = size.y / (display_size + 1)
		positions.resize(display_size)
		for j in range(display_size):
			positions[j] = Vector2(h_spacing * (i + 0.5), v_spacing * (j + 1))
		node_positions.append(positions)
	
	# Draw connections (weights) — adapted for flat PackedFloat64Array storage
	for i in range(nn.weights.size()):
		var w: PackedFloat64Array = nn.weights[i]
		var from_count = node_positions[i].size()
		var to_count = node_positions[i + 1].size()
		var curr_size = layer_sizes[i + 1]
		
		for j in range(from_count):
			var from_pos = node_positions[i][j]
			for k in range(to_count):
				var weight = w[j * curr_size + k]
				# Skip negligible weights for performance
				if absf(weight) < 0.1:
					continue
				
				var to_pos = node_positions[i + 1][k]
				var color = Color(0.3, 0.5, 1.0, 0.4) if weight > 0 else Color(1.0, 0.2, 0.3, 0.4)
				var thickness = clampf(absf(weight) * 3.0, 0.5, 3.0)
				draw_line(from_pos, to_pos, color, thickness)
	
	# Draw neurons
	for i in range(num_layers):
		var r = 10 if layer_sizes[i] < 16 else 6
		var positions = node_positions[i]
		for j in range(positions.size()):
			var pos = positions[j]
			draw_circle(pos, r, Color(0.1, 0.12, 0.18))
			draw_arc(pos, r, 0, TAU, 16, Color(0.7, 0.8, 1.0, 0.8), 1.0)
