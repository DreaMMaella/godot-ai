#!/usr/bin/env python3
"""
Быстрое обучение нейросети на Python с NumPy
Экспортирует веса в JSON для загрузки в Godot
"""

import numpy as np
import json
import time
from pathlib import Path

class FastNeuralNetwork:
    def __init__(self, layers, learning_rate=0.15):
        self.layers = layers
        self.learning_rate = learning_rate
        
        # He initialization
        self.weights = []
        self.biases = []
        
        for i in range(len(layers) - 1):
            w = np.random.randn(layers[i], layers[i+1]) * np.sqrt(2.0 / layers[i])
            b = np.zeros((1, layers[i+1]))
            self.weights.append(w)
            self.biases.append(b)
        
        # Adam optimizer state
        self.m_w = [np.zeros_like(w) for w in self.weights]
        self.v_w = [np.zeros_like(w) for w in self.weights]
        self.m_b = [np.zeros_like(b) for b in self.biases]
        self.v_b = [np.zeros_like(b) for b in self.biases]
        self.t = 0
        
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, X):
        self.activations = [X]
        
        for i in range(len(self.weights)):
            z = np.dot(self.activations[-1], self.weights[i]) + self.biases[i]
            a = self.sigmoid(z)
            self.activations.append(a)
        
        return self.activations[-1]
    
    def train_batch(self, X, y):
        batch_size = X.shape[0]
        
        # Forward pass
        output = self.forward(X)
        
        # Backward pass
        deltas = [None] * len(self.weights)
        
        # Output layer
        deltas[-1] = (y - output) * self.sigmoid_derivative(output)
        
        # Hidden layers
        for i in range(len(self.weights) - 2, -1, -1):
            deltas[i] = np.dot(deltas[i+1], self.weights[i+1].T) * self.sigmoid_derivative(self.activations[i+1])
        
        # Adam update
        self.t += 1
        lr_t = self.learning_rate * np.sqrt(1 - self.beta2**self.t) / (1 - self.beta1**self.t)
        
        for i in range(len(self.weights)):
            # Gradients
            dw = np.dot(self.activations[i].T, deltas[i]) / batch_size
            db = np.sum(deltas[i], axis=0, keepdims=True) / batch_size
            
            # Adam moments
            self.m_w[i] = self.beta1 * self.m_w[i] + (1 - self.beta1) * dw
            self.v_w[i] = self.beta2 * self.v_w[i] + (1 - self.beta2) * (dw ** 2)
            
            self.m_b[i] = self.beta1 * self.m_b[i] + (1 - self.beta1) * db
            self.v_b[i] = self.beta2 * self.v_b[i] + (1 - self.beta2) * (db ** 2)
            
            # Update weights
            self.weights[i] += lr_t * self.m_w[i] / (np.sqrt(self.v_w[i]) + self.epsilon)
            self.biases[i] += lr_t * self.m_b[i] / (np.sqrt(self.v_b[i]) + self.epsilon)
    
    def compute_loss(self, X, y):
        output = self.forward(X)
        return np.mean((y - output) ** 2)

def prepare_text_data(text, sequence_length=8):
    """Подготовка данных из текста"""
    text = text.lower()
    
    # Создаем словарь символов
    chars = sorted(list(set(text)))
    vocab = {c: i for i, c in enumerate(chars)}
    vocab_size = len(chars)
    
    print(f"📚 Словарь: {vocab_size} уникальных символов")
    print(f"📏 Длина текста: {len(text)} символов")
    
    # Создаем обучающие примеры
    X_data = []
    y_data = []
    
    for i in range(len(text) - sequence_length):
        # Входная последовательность
        seq = text[i:i+sequence_length]
        # Целевой символ
        target = text[i+sequence_length]
        
        # One-hot encoding
        x = np.zeros(sequence_length * vocab_size)
        for j, c in enumerate(seq):
            if c in vocab:
                x[j * vocab_size + vocab[c]] = 1.0
        
        y = np.zeros(vocab_size)
        if target in vocab:
            y[vocab[target]] = 1.0
        
        X_data.append(x)
        y_data.append(y)
    
    X = np.array(X_data)
    y = np.array(y_data)
    
    print(f"✅ Подготовлено {len(X)} обучающих примеров")
    
    return X, y, vocab, chars

def train_network(text_file='knowledge_base.txt', epochs=3000, batch_size=32):
    """Обучение сети"""
    print("🚀 Быстрое обучение нейросети на Python\n")
    
    # Загрузка текста
    text = Path(text_file).read_text(encoding='utf-8')
    
    # Подготовка данных
    sequence_length = max(4, min(12, len(text) // 100))
    print(f"🔢 Длина последовательности: {sequence_length}\n")
    
    X, y, vocab, chars = prepare_text_data(text, sequence_length)
    
    # Создание сети (уменьшенная для скорости)
    input_size = sequence_length * len(vocab)
    hidden1 = 128  # Уменьшено с 256
    hidden2 = 128  # Уменьшено с 256
    output_size = len(vocab)
    
    print(f"🧠 Архитектура: [{input_size}, {hidden1}, {hidden2}, {output_size}]")
    print(f"📊 Параметров: {input_size*hidden1 + hidden1*hidden2 + hidden2*output_size:,}\n")
    
    nn = FastNeuralNetwork([input_size, hidden1, hidden2, output_size])
    
    # Обучение
    print(f"⏳ Обучение {epochs} эпох...\n")
    start_time = time.time()
    
    num_samples = len(X)
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    for epoch in range(epochs):
        # Shuffle data
        indices = np.random.permutation(num_samples)
        X_shuffled = X[indices]
        y_shuffled = y[indices]
        
        # Train in batches
        for batch in range(num_batches):
            start_idx = batch * batch_size
            end_idx = min(start_idx + batch_size, num_samples)
            
            X_batch = X_shuffled[start_idx:end_idx]
            y_batch = y_shuffled[start_idx:end_idx]
            
            nn.train_batch(X_batch, y_batch)
        
        # Progress update
        if (epoch + 1) % 100 == 0 or epoch == 0:
            loss = nn.compute_loss(X[:1000], y[:1000])  # Sample loss
            elapsed = time.time() - start_time
            progress = (epoch + 1) / epochs * 100
            samples_per_sec = (epoch + 1) * num_samples / elapsed
            eta = elapsed / (epoch + 1) * (epochs - epoch - 1)
            
            print(f"Эпоха {epoch+1:4d}/{epochs} | "
                  f"Loss: {loss:.6f} | "
                  f"Прогресс: {progress:5.1f}% | "
                  f"Скорость: {samples_per_sec:,.0f} об/с | "
                  f"ETA: {eta:.0f}с")
    
    total_time = time.time() - start_time
    final_loss = nn.compute_loss(X, y)
    
    print(f"\n✅ Обучение завершено!")
    print(f"⏱️  Время: {total_time:.1f} секунд")
    print(f"📉 Финальный loss: {final_loss:.6f}")
    
    return nn, vocab, chars, sequence_length, final_loss

def export_weights(nn, vocab, chars, sequence_length, final_loss, output_file='pretrained_weights.json'):
    """Экспорт весов в JSON для Godot"""
    print(f"\n💾 Экспорт весов в {output_file}...")
    
    # Конвертация весов в плоские массивы (как в Godot)
    weights_flat = []
    biases_flat = []
    
    for i in range(len(nn.weights)):
        # Транспонируем и делаем плоским (row-major order как в Godot)
        w_flat = nn.weights[i].T.flatten().tolist()
        b_flat = nn.biases[i].flatten().tolist()
        
        weights_flat.append(w_flat)
        biases_flat.append(b_flat)
    
    # Создаем словари для JSON
    vocab_dict = {c: int(i) for c, i in vocab.items()}
    int_to_char_dict = {str(i): c for c, i in vocab.items()}
    
    data = {
        'layer_sizes': nn.layers,
        'weights': weights_flat,
        'biases': biases_flat,
        'learning_rate': nn.learning_rate,
        'vocab': vocab_dict,
        'int_to_char': int_to_char_dict,
        'vocab_size': len(vocab),
        'sequence_length': sequence_length,
        'total_epochs': 3000,
        'final_loss': float(final_loss)
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Веса экспортированы!")
    print(f"📦 Размер файла: {Path(output_file).stat().st_size / 1024:.1f} KB")

if __name__ == '__main__':
    print("=" * 60)
    print("  🧠 БЫСТРОЕ ОБУЧЕНИЕ НЕЙРОСЕТИ")
    print("=" * 60 + "\n")
    
    # Обучение
    nn, vocab, chars, seq_len, loss = train_network(
        text_file='knowledge_base.txt',
        epochs=1000,  # Уменьшено с 3000 для скорости
        batch_size=128  # Увеличено с 32 для скорости
    )
    
    # Экспорт
    export_weights(nn, vocab, chars, seq_len, loss)
    
    print("\n" + "=" * 60)
    print("  ✨ ГОТОВО! Запустите Godot и загрузите веса")
    print("=" * 60)
