"""
Pre-train the neural network on knowledge_base.txt using numpy.
Saves weights in JSON format for Godot to load.
"""
import numpy as np
import json
import time
import os

# ============================================================
# 1. Load and prepare data (same logic as main.gd)
# ============================================================
script_dir = os.path.dirname(os.path.abspath(__file__))
kb_path = os.path.join(script_dir, "knowledge_base.txt")

with open(kb_path, "r", encoding="utf-8") as f:
    text = f.read().lower()

print(f"Text length: {len(text)} chars")

chars = sorted(set(text))
vocab = {c: i for i, c in enumerate(chars)}
int_to_char = {i: c for c, i in vocab.items()}
vocab_size = len(chars)
print(f"Vocab size: {vocab_size} chars: {''.join(chars[:20])}...")

seq_len = 8
print(f"Sequence length: {seq_len}")

inputs = []
targets = []
for i in range(len(text) - seq_len):
    input_chars = text[i:i + seq_len]
    target_char = text[i + seq_len]
    
    input_vec = np.zeros(seq_len * vocab_size, dtype=np.float64)
    for ci, c in enumerate(input_chars):
        if c in vocab:
            input_vec[ci * vocab_size + vocab[c]] = 1.0
    inputs.append(input_vec)
    
    target_vec = np.zeros(vocab_size, dtype=np.float64)
    target_vec[vocab[target_char]] = 1.0
    targets.append(target_vec)

X = np.array(inputs)
Y = np.array(targets)
num_samples = len(X)
print(f"Training samples: {num_samples}")

# ============================================================
# 2. Initialize network (Increased capacity for smarter AI)
# ============================================================
layer_sizes = [seq_len * vocab_size, 256, 256, vocab_size]
print(f"Architecture: {layer_sizes}")
total_params = sum(layer_sizes[i] * layer_sizes[i+1] + layer_sizes[i+1] for i in range(len(layer_sizes)-1))
print(f"Total parameters: {total_params:,}")

np.random.seed(42)
weights = []
biases = []
for i in range(1, len(layer_sizes)):
    prev_size = layer_sizes[i - 1]
    curr_size = layer_sizes[i]
    limit = np.sqrt(6.0 / (prev_size + curr_size))
    w = np.random.uniform(-limit, limit, size=(prev_size, curr_size))
    b = np.zeros(curr_size)
    weights.append(w)
    biases.append(b)

# Adam Optimizer state
m_w = [np.zeros_like(w) for w in weights]
v_w = [np.zeros_like(w) for w in weights]
m_b = [np.zeros_like(b) for b in biases]
v_b = [np.zeros_like(b) for b in biases]
beta1 = 0.9
beta2 = 0.999
epsilon = 1e-8
t_adam = 0

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))

def forward(x):
    activations = [x]
    for i in range(len(weights)):
        z = activations[-1] @ weights[i] + biases[i]
        a = sigmoid(z)
        activations.append(a)
    return activations

def train_batch(batch_x, batch_y, lr):
    global t_adam
    t_adam += 1
    batch_size = len(batch_x)
    
    # Forward
    activations = forward(batch_x)
    
    # Output delta (Godot uses MSE loss derivative for backprop compatibility)
    output = activations[-1]
    delta = (batch_y - output) * output * (1.0 - output)
    
    # Backprop
    deltas = [None] * len(weights)
    deltas[-1] = delta
    for i in range(len(weights) - 2, -1, -1):
        a = activations[i + 1]
        d_next = deltas[i + 1]
        deltas[i] = (d_next @ weights[i + 1].T) * a * (1.0 - a)
    
    # Update weights with Adam
    for i in range(len(weights)):
        grad_w = activations[i].T @ deltas[i] / batch_size
        grad_b = deltas[i].mean(axis=0)
        
        # We ADD gradient here because delta above was calculated as (target - output)
        # which means it's already pointing in the direction of the minimum.
        
        m_w[i] = beta1 * m_w[i] + (1 - beta1) * grad_w
        v_w[i] = beta2 * v_w[i] + (1 - beta2) * (grad_w ** 2)
        m_w_hat = m_w[i] / (1 - beta1 ** t_adam)
        v_w_hat = v_w[i] / (1 - beta2 ** t_adam)
        weights[i] += lr * m_w_hat / (np.sqrt(v_w_hat) + epsilon)
        
        m_b[i] = beta1 * m_b[i] + (1 - beta1) * grad_b
        v_b[i] = beta2 * v_b[i] + (1 - beta2) * (grad_b ** 2)
        m_b_hat = m_b[i] / (1 - beta1 ** t_adam)
        v_b_hat = v_b[i] / (1 - beta2 ** t_adam)
        biases[i] += lr * m_b_hat / (np.sqrt(v_b_hat) + epsilon)
    
    loss = np.mean((batch_y - output) ** 2)
    return loss

# ============================================================
# 3. Train!
# ============================================================
learning_rate = 0.005 # Adam uses lower LR
total_epochs = 5000
batch_size = min(128, num_samples)

print(f"\n{'='*50}")
print(f"Training: {total_epochs} epochs, batch_size={batch_size}, lr={learning_rate} (ADAM)")
print(f"{'='*50}")

start_time = time.time()
indices = np.arange(num_samples)

for epoch in range(total_epochs):
    np.random.shuffle(indices)
    epoch_loss = 0.0
    num_batches = 0
    
    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        batch_idx = indices[start:end]
        loss = train_batch(X[batch_idx], Y[batch_idx], learning_rate)
        epoch_loss += loss
        num_batches += 1
    
    avg_loss = epoch_loss / num_batches
    
    if epoch % 100 == 0 or epoch == total_epochs - 1:
        elapsed = time.time() - start_time
        speed = (epoch + 1) * num_samples / elapsed
        eta = elapsed / (epoch + 1) * (total_epochs - epoch - 1)
        print(f"  Epoch {epoch+1:4d}/{total_epochs} | Loss: {avg_loss:.6f} | "
              f"Speed: {speed:.0f} s/s | Time: {elapsed:.1f}s | ETA: {eta:.1f}s")

elapsed_total = time.time() - start_time
print(f"\n✓ Training complete in {elapsed_total:.1f}s")

final_activations = forward(X)
final_loss = np.mean((Y - final_activations[-1]) ** 2)
print(f"  Final MSE loss: {final_loss:.6f}")

# ============================================================
# 4. Save weights
# ============================================================
output_data = {
    "layer_sizes": layer_sizes,
    "vocab": vocab,
    "int_to_char": {str(k): v for k, v in int_to_char.items()},
    "vocab_size": vocab_size,
    "sequence_length": seq_len,
    "learning_rate": learning_rate,
    "total_epochs": total_epochs,
    "final_loss": float(final_loss),
    "weights": [],
    "biases": []
}

for i in range(len(weights)):
    output_data["weights"].append(weights[i].flatten().tolist())
    output_data["biases"].append(biases[i].tolist())

output_path = os.path.join(script_dir, "pretrained_weights.json")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False)

print(f"\n✓ Saved: {output_path}")

# Quick inference test
test_seq = text[:seq_len]
test_input = np.zeros(seq_len * vocab_size)
for ci, c in enumerate(test_seq):
    if c in vocab:
        test_input[ci * vocab_size + vocab[c]] = 1.0

test_acts = forward(test_input.reshape(1, -1))
test_output = test_acts[-1][0]
predicted_idx = np.argmax(test_output)
predicted_char = int_to_char[predicted_idx]
print(f"\n  Test: '{test_seq}' → '{predicted_char}' (confidence: {test_output[predicted_idx]:.3f})")
