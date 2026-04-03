#!/usr/bin/env python3
"""Быстрое обучение - минимальная версия"""
import numpy as np
import json
from pathlib import Path

# Простая сеть без Adam
class SimpleNN:
    def __init__(self, layers, lr=0.3):
        self.layers = layers
        self.lr = lr
        self.w = [np.random.randn(layers[i], layers[i+1]) * 0.5 for i in range(len(layers)-1)]
        self.b = [np.zeros((1, layers[i+1])) for i in range(len(layers)-1)]
    
    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def forward(self, X):
        self.a = [X]
        for i in range(len(self.w)):
            z = self.a[-1] @ self.w[i] + self.b[i]
            self.a.append(self.sigmoid(z))
        return self.a[-1]
    
    def train(self, X, y):
        out = self.forward(X)
        d = [(y - out) * out * (1 - out)]
        
        for i in range(len(self.w)-1, 0, -1):
            d.insert(0, (d[0] @ self.w[i].T) * self.a[i] * (1 - self.a[i]))
        
        for i in range(len(self.w)):
            self.w[i] += self.lr * (self.a[i].T @ d[i]) / len(X)
            self.b[i] += self.lr * np.sum(d[i], axis=0, keepdims=True) / len(X)

print("🚀 БЫСТРОЕ ОБУЧЕНИЕ\n")

# Загрузка
text = Path('knowledge_base.txt').read_text(encoding='utf-8').lower()
chars = sorted(set(text))
vocab = {c: i for i, c in enumerate(chars)}
seq_len = 8

print(f"📚 {len(chars)} символов, {len(text)} длина")

# Данные
X, y = [], []
for i in range(len(text) - seq_len):
    x = np.zeros(seq_len * len(chars))
    for j, c in enumerate(text[i:i+seq_len]):
        if c in vocab:
            x[j * len(chars) + vocab[c]] = 1
    
    yt = np.zeros(len(chars))
    if text[i+seq_len] in vocab:
        yt[vocab[text[i+seq_len]]] = 1
    
    X.append(x)
    y.append(yt)

X, y = np.array(X), np.array(y)
print(f"✅ {len(X)} примеров\n")

# Сеть
nn = SimpleNN([seq_len * len(chars), 64, 64, len(chars)], lr=0.5)
print(f"🧠 Архитектура: {nn.layers}\n")

# Обучение
epochs = 500
batch = 256

print(f"⏳ Обучение {epochs} эпох...\n")

for e in range(epochs):
    idx = np.random.permutation(len(X))
    for i in range(0, len(X), batch):
        nn.train(X[idx[i:i+batch]], y[idx[i:i+batch]])
    
    if (e+1) % 50 == 0:
        loss = np.mean((nn.forward(X[:1000]) - y[:1000])**2)
        print(f"Эпоха {e+1:3d}/{epochs} | Loss: {loss:.6f}")

print(f"\n✅ Готово!\n")

# Экспорт
weights_flat = [w.T.flatten().tolist() for w in nn.w]
biases_flat = [b.flatten().tolist() for b in nn.b]

data = {
    'layer_sizes': nn.layers,
    'weights': weights_flat,
    'biases': biases_flat,
    'learning_rate': 0.15,
    'vocab': {c: int(i) for c, i in vocab.items()},
    'int_to_char': {str(i): c for c, i in vocab.items()},
    'vocab_size': len(vocab),
    'sequence_length': seq_len,
    'total_epochs': epochs,
    'final_loss': float(np.mean((nn.forward(X) - y)**2))
}

Path('pretrained_weights.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
print("💾 Веса сохранены в pretrained_weights.json")
print(f"📦 Loss: {data['final_loss']:.6f}\n")
