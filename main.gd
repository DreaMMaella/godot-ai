extends Control

# === UI References (two-column layout) ===
# Left column
@onready var visualizer = $ScrollContainer/MarginContainer/Columns/LeftColumn/VisualizerBlock/VisualizerPanel/VisualizerMargin/Visualizer
@onready var status_label = $ScrollContainer/MarginContainer/Columns/LeftColumn/VisualizerBlock/StatusLabel
@onready var loss_value = $ScrollContainer/MarginContainer/Columns/LeftColumn/StatsPanel/StatsMargin/StatsGrid/LossValue
@onready var epoch_value = $ScrollContainer/MarginContainer/Columns/LeftColumn/StatsPanel/StatsMargin/StatsGrid/EpochValue
@onready var speed_value = $ScrollContainer/MarginContainer/Columns/LeftColumn/StatsPanel/StatsMargin/StatsGrid/SpeedValue
@onready var time_value = $ScrollContainer/MarginContainer/Columns/LeftColumn/StatsPanel/StatsMargin/StatsGrid/TimeValue
@onready var train_progress_bar = $ScrollContainer/MarginContainer/Columns/LeftColumn/TrainProgressBar

@onready var input1 = $ScrollContainer/MarginContainer/Columns/LeftColumn/XORBlock/XORMargin/XORContent/InputRow/Input1
@onready var input2 = $ScrollContainer/MarginContainer/Columns/LeftColumn/XORBlock/XORMargin/XORContent/InputRow/Input2
@onready var predict_button = $ScrollContainer/MarginContainer/Columns/LeftColumn/XORBlock/XORMargin/XORContent/InputRow/PredictButton
@onready var result_label = $ScrollContainer/MarginContainer/Columns/LeftColumn/XORBlock/XORMargin/XORContent/ResultLabel
@onready var xor_progress_bar = $ScrollContainer/MarginContainer/Columns/LeftColumn/XORBlock/XORMargin/XORContent/XORProgressBar
@onready var train_button = $ScrollContainer/MarginContainer/Columns/LeftColumn/XORBlock/XORMargin/XORContent/ActionButtons/TrainButton
@onready var reset_button = $ScrollContainer/MarginContainer/Columns/LeftColumn/XORBlock/XORMargin/XORContent/ActionButtons/ResetButton
@onready var weights_label = $ScrollContainer/MarginContainer/Columns/LeftColumn/WeightsTextEdit

# Right column
@onready var training_text_area = $ScrollContainer/MarginContainer/Columns/RightColumn/TextBlock/TextMargin/TextContent/TrainingTextArea
@onready var text_train_button = $ScrollContainer/MarginContainer/Columns/RightColumn/TextBlock/TextMargin/TextContent/ControlButtons/TextTrainButton
@onready var stop_train_button = $ScrollContainer/MarginContainer/Columns/RightColumn/TextBlock/TextMargin/TextContent/ControlButtons/StopTrainButton
@onready var text_progress_bar = $ScrollContainer/MarginContainer/Columns/RightColumn/TextBlock/TextMargin/TextContent/TextProgressBar
@onready var seed_input = $ScrollContainer/MarginContainer/Columns/RightColumn/TextBlock/TextMargin/TextContent/ControlButtons/SeedInput
@onready var generate_button = $ScrollContainer/MarginContainer/Columns/RightColumn/TextBlock/TextMargin/TextContent/ControlButtons/GenerateButton
@onready var generated_label = $ScrollContainer/MarginContainer/Columns/RightColumn/TextBlock/TextMargin/TextContent/GeneratedLabel
@onready var lr_slider = $ScrollContainer/MarginContainer/Columns/RightColumn/TextBlock/TextMargin/TextContent/SlirdersRow/VBoxL/LRSlider
@onready var temp_slider = $ScrollContainer/MarginContainer/Columns/RightColumn/TextBlock/TextMargin/TextContent/SlirdersRow/VBoxR/TempSlider

var NeuralNetworkScript = load("res://neural_network.gd")

# Separate networks for XOR and text — prevents size mismatch crashes
var nn_xor: RefCounted
var nn_text: RefCounted
# nn points to the currently displayed network (for visualizer)
var nn: RefCounted

# Text AI properties
var vocab: Dictionary = {}
var int_to_char: Dictionary = {}
var vocab_size: int = 0
var current_sequence_length: int = 4
var is_training: bool = false

# XOR Training Data — pre-packed
var xor_inputs: Array[PackedFloat64Array] = []
var xor_targets: Array[PackedFloat64Array] = []

# Text training — pre-packed samples
var _text_inputs: Array[PackedFloat64Array] = []
var _text_targets: Array[PackedFloat64Array] = []

# Training timing control
const FRAME_BUDGET_USEC: int = 8000  # Уменьшено с 12000 для более частых обновлений UI

# Training metrics
var _current_loss: float = 0.0
var _train_start_time: int = 0
var _samples_trained: int = 0

func _ready():
	# Create separate network instances
	nn_xor = NeuralNetworkScript.new()
	nn_xor.setup([2, 16, 16, 1])
	
	nn_text = NeuralNetworkScript.new()
	
	nn = nn_xor
	visualizer.set_network(nn)
	
	_pack_xor_data()
	load_knowledge_base()
	update_ui()
	
	predict_button.pressed.connect(_on_predict_pressed)
	train_button.pressed.connect(_on_train_pressed)
	reset_button.pressed.connect(_on_reset_pressed)
	text_train_button.pressed.connect(_on_text_train_pressed)
	stop_train_button.pressed.connect(_on_stop_train_pressed)
	generate_button.pressed.connect(_on_generate_pressed)
	
	# Auto-train on startup
	_auto_train_startup()

func _auto_train_startup():
	await get_tree().process_frame
	await get_tree().process_frame
	
	# Auto-train XOR (fast, no UI blocking)
	status_label.text = "Автообучение XOR..."
	nn_xor.learning_rate = 0.2
	for epoch in range(100):
		for j in range(100):
			var idx = randi() % xor_inputs.size()
			nn_xor.train_packed(xor_inputs[idx], xor_targets[idx])
		if epoch % 20 == 0:
			await get_tree().process_frame
	
	xor_progress_bar.value = 100.0
	status_label.text = "XOR усвоен ✓"
	update_ui()
	await get_tree().process_frame
	
	# Load pre-trained text network (instant!)
	_load_pretrained_text()

func _pack_xor_data():
	var raw = [
		{i = [0.0, 0.0], t = [0.0]},
		{i = [0.0, 1.0], t = [1.0]},
		{i = [1.0, 0.0], t = [1.0]},
		{i = [1.0, 1.0], t = [0.0]}
	]
	xor_inputs.clear()
	xor_targets.clear()
	for d in raw:
		xor_inputs.append(PackedFloat64Array(d.i))
		xor_targets.append(PackedFloat64Array(d.t))

func _load_pretrained_text():
	var path = "res://pretrained_weights.json"
	if not FileAccess.file_exists(path):
		status_label.text = "Предобученные веса не найдены — обучите вручную"
		return
	
	status_label.text = "Загрузка предобученных весов..."
	
	var info = nn_text.load_pretrained(path)
	if info.is_empty():
		status_label.text = "Ошибка загрузки весов"
		return
	
	# Restore vocab from pretrained data
	vocab.clear()
	int_to_char.clear()
	var raw_vocab = info["vocab"]
	for key in raw_vocab:
		vocab[key] = int(raw_vocab[key])
	var raw_itc = info["int_to_char"]
	for key in raw_itc:
		int_to_char[int(key)] = raw_itc[key]
	vocab_size = info["vocab_size"]
	current_sequence_length = info["sequence_length"]  # ВАЖНО: обновляем длину последовательности!
	var final_loss = info["final_loss"]
	
	# Switch visualizer to text network
	nn = nn_text
	visualizer.set_network(nn)
	
	var total_ep = info.get("total_epochs", 5000)
	
	# Update stats
	loss_value.text = "%.4f" % final_loss
	epoch_value.text = "%d / %d" % [total_ep, total_ep]
	speed_value.text = "мгновенно"
	time_value.text = "загружено"
	train_progress_bar.value = 100.0
	text_progress_bar.value = 100.0
	
	status_label.text = "Знания загружены ✓ (loss: %.4f) — Готово к генерации!" % final_loss
	update_ui()

func load_knowledge_base():
	var path = "res://knowledge_base.txt"
	if FileAccess.file_exists(path):
		var file = FileAccess.open(path, FileAccess.READ)
		training_text_area.text = file.get_as_text()
	else:
		training_text_area.text = "База знаний не найдена. Создайте файл knowledge_base.txt."

func _on_predict_pressed():
	# Always use the XOR network for prediction
	var in1_text = input1.text.strip_edges()
	var in2_text = input2.text.strip_edges()
	
	# Проверка на пустые значения
	if in1_text.is_empty():
		in1_text = "0"
	if in2_text.is_empty():
		in2_text = "0"
	
	var in1 = float(in1_text)
	var in2 = float(in2_text)
	
	var output = nn_xor.forward_propagate([in1, in2])
	if output.size() > 0:
		result_label.text = "Результат: %.4f" % output[0]
	else:
		result_label.text = "Ошибка: сеть не готова"
	update_ui()

func _on_train_pressed():
	status_label.text = "Оптимизация XOR..."
	train_button.disabled = true
	xor_progress_bar.value = 0
	
	# Re-setup XOR network
	nn_xor.setup([2, 16, 16, 1])
	nn_xor.learning_rate = 0.2
	
	# Show XOR network in visualizer
	nn = nn_xor
	visualizer.set_network(nn)
	
	var total_epochs = 100
	var num_samples = xor_inputs.size()
	
	for epoch in range(total_epochs):
		for j in range(100):
			var idx = randi() % num_samples
			nn_xor.train_packed(xor_inputs[idx], xor_targets[idx])
		
		xor_progress_bar.value = float(epoch + 1) / total_epochs * 100.0
		if epoch % 10 == 0:
			status_label.text = "XOR: %d%%" % int(xor_progress_bar.value)
			visualizer.queue_redraw()
			await get_tree().process_frame
	
	status_label.text = "Математика усвоена (100%)"
	train_button.disabled = false
	update_ui()

func _on_reset_pressed():
	nn_xor.setup([2, 16, 16, 1])
	xor_progress_bar.value = 0
	text_progress_bar.value = 0
	train_progress_bar.value = 0
	_reset_stats()
	nn = nn_xor
	visualizer.set_network(nn)
	status_label.text = "Система сброшена"
	update_ui()

func _reset_stats():
	loss_value.text = "—"
	epoch_value.text = "—"
	speed_value.text = "—"
	time_value.text = "—"

func _format_time(seconds: float) -> String:
	if seconds < 60.0:
		return "%.0fс" % seconds
	elif seconds < 3600.0:
		return "%dм %dс" % [int(seconds / 60.0), int(seconds) % 60]
	else:
		return "%dч %dм" % [int(seconds / 3600.0), int((int(seconds) % 3600) / 60.0)]

func _update_training_stats(epoch: int, total_epochs: int, loss: float):
	var elapsed = float(Time.get_ticks_msec() - _train_start_time) / 1000.0
	var speed = _samples_trained / maxf(elapsed, 0.001)
	var progress = float(epoch) / float(total_epochs)
	
	# ETA calculation — even at very small progress, show estimate
	var eta = 0.0
	if progress > 0.001:
		eta = elapsed / progress * (1.0 - progress)
	
	loss_value.text = "%.4f" % loss
	epoch_value.text = "%d / %d" % [epoch, total_epochs]
	speed_value.text = "%d об/с" % int(speed)
	time_value.text = "%s (≈ %s)" % [_format_time(elapsed), _format_time(eta)]
	
	train_progress_bar.value = progress * 100.0
	text_progress_bar.value = progress * 100.0

func update_ui():
	weights_label.text = nn.get_weights_summary()
	visualizer.queue_redraw()

# --- Text AI ---

func build_vocab(text: String):
	vocab.clear()
	int_to_char.clear()
	var chars = []
	for c in text:
		if not c in chars:
			chars.append(c)
	chars.sort()
	for i in range(chars.size()):
		vocab[chars[i]] = i
		int_to_char[i] = chars[i]
	vocab_size = chars.size()

func encode_one_hot_packed(char_val: String) -> PackedFloat64Array:
	var arr = PackedFloat64Array()
	arr.resize(vocab_size)
	arr.fill(0.0)
	if char_val in vocab:
		arr[vocab[char_val]] = 1.0
	return arr

func decode_with_temp(output: Array, temp: float) -> String:
	var probs = []
	var sum_val = 0.0
	for i in range(output.size()):
		var p = pow(max(output[i], 0.0001), 1.0 / temp)
		probs.append(p)
		sum_val += p
	
	var r = randf() * sum_val
	var cumulative = 0.0
	for i in range(probs.size()):
		cumulative += probs[i]
		if r <= cumulative:
			return int_to_char.get(i, " ")
	return " "

func _on_stop_train_pressed():
	is_training = false

func _compute_epoch_loss(num_check: int = 50) -> float:
	var total_loss = 0.0
	var count = mini(num_check, _text_inputs.size())
	if count == 0:
		return 0.0
	for i in range(count):
		var idx = randi() % _text_inputs.size()
		var output = nn_text.forward_propagate_packed(_text_inputs[idx])
		var target = _text_targets[idx]
		for j in range(output.size()):
			var diff = target[j] - output[j]
			total_loss += diff * diff
	return total_loss / float(count)

func _on_text_train_pressed():
	if is_training: return
	
	var text = training_text_area.text.to_lower()
	if text.length() < 20:
		status_label.text = "Ошибка: Текст базы слишком короткий"
		return
	
	current_sequence_length = clampi(text.length() / 30, 4, 18)
	build_vocab(text)
	
	# Setup text network (separate from XOR) - увеличенная архитектура для лучшего обучения
	nn_text.setup([current_sequence_length * vocab_size, 256, 256, 128, vocab_size])
	nn_text.learning_rate = lr_slider.value
	
	# Switch visualizer to text network
	nn = nn_text
	visualizer.set_network(nn)
	
	status_label.text = "Подготовка данных..."
	is_training = true
	text_train_button.disabled = true
	stop_train_button.visible = true
	text_progress_bar.value = 0
	train_progress_bar.value = 0
	
	# Pre-pack ALL training samples
	_text_inputs.clear()
	_text_targets.clear()
	
	var input_vec_size = current_sequence_length * vocab_size
	for i in range(text.length() - current_sequence_length):
		var input_chars = text.substr(i, current_sequence_length)
		var target_char = text[i + current_sequence_length]
		
		var input_vec = PackedFloat64Array()
		input_vec.resize(input_vec_size)
		input_vec.fill(0.0)
		
		for ci in range(current_sequence_length):
			var c = input_chars[ci]
			if c in vocab:
				input_vec[ci * vocab_size + vocab[c]] = 1.0
		
		_text_inputs.append(input_vec)
		_text_targets.append(encode_one_hot_packed(target_char))
	
	var num_samples = _text_inputs.size()
	status_label.text = "Обучение: %d образцов, %d символов" % [num_samples, vocab_size]
	
	_train_start_time = Time.get_ticks_msec()
	_samples_trained = 0
	
	await get_tree().process_frame
	
	# --- Training loop with metrics ---
	var total_epochs = 3000  # Оптимальный баланс скорости и качества
	var epoch = 0
	var sample_indices: Array[int] = []
	sample_indices.resize(num_samples)
	for i in range(num_samples):
		sample_indices[i] = i
	
	while is_training and epoch < total_epochs:
		# Fisher-Yates shuffle on index array
		for i in range(num_samples - 1, 0, -1):
			var j = randi() % (i + 1)
			var tmp = sample_indices[i]
			sample_indices[i] = sample_indices[j]
			sample_indices[j] = tmp
		
		# Train with frame budget throttling
		var s_idx = 0
		while s_idx < num_samples:
			var frame_start = Time.get_ticks_usec()
			
			while s_idx < num_samples:
				var si = sample_indices[s_idx]
				nn_text.train_packed(_text_inputs[si], _text_targets[si])
				s_idx += 1
				_samples_trained += 1
				
				if s_idx % 8 == 0:
					if Time.get_ticks_usec() - frame_start > FRAME_BUDGET_USEC:
						break
			
			await get_tree().process_frame
		
		epoch += 1
		
		# Обновляем прогресс бар каждые 10 эпох для видимости
		if epoch % 10 == 0:
			var progress = float(epoch) / total_epochs * 100.0
			train_progress_bar.value = progress
			text_progress_bar.value = progress
		
		# Update stats every 25 epochs (чаще обновляем для видимого прогресса)
		if epoch % 25 == 0:
			_current_loss = _compute_epoch_loss(40)
			_update_training_stats(epoch, total_epochs, _current_loss)
			status_label.text = "Обучение базы: %d%% — loss: %.4f" % [
				int(float(epoch) / total_epochs * 100.0), _current_loss]
			visualizer.queue_redraw()
	
	if is_training:
		_current_loss = _compute_epoch_loss(80)
		_update_training_stats(total_epochs, total_epochs, _current_loss)
		status_label.text = "Знания интегрированы ✓ (loss: %.4f)" % _current_loss
	else:
		status_label.text = "Обучение прервано на %d%%" % int(text_progress_bar.value)
	
	is_training = false
	text_train_button.disabled = false
	stop_train_button.visible = false
	update_ui()

func _on_generate_pressed():
	if vocab_size == 0 or is_training:
		status_label.text = "Нейросеть не готова"
		return
	
	if not nn_text._is_setup:
		status_label.text = "Текстовая сеть не обучена"
		return
	
	var text = training_text_area.text.to_lower()
	var seed_text = seed_input.text.to_lower().strip_edges()
	
	# Если промпт пустой или слишком короткий, используем начало базы знаний
	if seed_text.is_empty():
		seed_text = "what is "
	
	# Дополняем промпт до нужной длины пробелами в начале
	while seed_text.length() < current_sequence_length:
		seed_text = " " + seed_text
	
	var current_seq = seed_text.substr(seed_text.length() - current_sequence_length, current_sequence_length)
	var generated = seed_text
	var temp = temp_slider.value
	var input_vec_size = current_sequence_length * vocab_size
	
	for i in range(200):  # Увеличено с 120 до 200 символов
		var input_vec = PackedFloat64Array()
		input_vec.resize(input_vec_size)
		input_vec.fill(0.0)
		
		for ci in range(current_sequence_length):
			var c = current_seq[ci]
			if c in vocab:
				input_vec[ci * vocab_size + vocab[c]] = 1.0
		
		var output = nn_text.forward_propagate(input_vec)
		if output.is_empty():
			break
		var next_char = decode_with_temp(output, temp)
		generated += next_char
		current_seq = generated.substr(generated.length() - current_sequence_length, current_sequence_length)
	
	generated_label.text = "ОТВЕТ: " + generated
