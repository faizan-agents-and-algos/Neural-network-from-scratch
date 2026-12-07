"""
Project 2 (Expert Algorithm): Neural Network from Scratch using only NumPy
- Forward propagation, Backpropagation, Mini-batch Gradient Descent khud implement kiya hai
- Koi TensorFlow / PyTorch use nahi hua
- Dataset: sklearn digits (8x8 handwritten digits, 10 classes)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler  # sirf data scaling ke liye

os.makedirs("results", exist_ok=True)
np.random.seed(42)


class NeuralNetwork:
    """Architecture: Input(64) -> Hidden(ReLU) -> Hidden(ReLU) -> Output(Softmax)"""

    def __init__(self, layer_sizes, lr=0.1):
        self.lr = lr
        self.W, self.b = [], []
        for i in range(len(layer_sizes) - 1):
            # He initialization (ReLU ke sath achha kaam karta hai)
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2 / layer_sizes[i])
            self.W.append(w)
            self.b.append(np.zeros((1, layer_sizes[i + 1])))

    @staticmethod
    def relu(z):
        return np.maximum(0, z)

    @staticmethod
    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)  # numerical stability
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def forward(self, X):
        """Forward propagation: har layer ka output calculate karo"""
        self.A = [X]
        self.Z = []
        for i in range(len(self.W)):
            z = self.A[-1] @ self.W[i] + self.b[i]
            self.Z.append(z)
            a = self.softmax(z) if i == len(self.W) - 1 else self.relu(z)
            self.A.append(a)
        return self.A[-1]

    @staticmethod
    def loss(probs, Y):
        """Cross-entropy loss"""
        return -np.mean(np.sum(Y * np.log(probs + 1e-9), axis=1))

    def backward(self, Y):
        """Backpropagation: chain rule se gradients nikalo aur weights update karo"""
        m = Y.shape[0]
        dZ = (self.A[-1] - Y) / m  # softmax + cross-entropy ka simplified gradient
        for i in reversed(range(len(self.W))):
            dW = self.A[i].T @ dZ
            db = dZ.sum(axis=0, keepdims=True)
            if i > 0:
                dA = dZ @ self.W[i].T
                dZ = dA * (self.Z[i - 1] > 0)  # ReLU ka derivative
            # Gradient descent update
            self.W[i] -= self.lr * dW
            self.b[i] -= self.lr * db

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)

    def fit(self, X, Y, X_val, y_val, epochs=100, batch_size=32):
        history = {"loss": [], "train_acc": [], "val_acc": []}
        n = X.shape[0]
        for ep in range(epochs):
            idx = np.random.permutation(n)
            for s in range(0, n, batch_size):
                b = idx[s:s + batch_size]
                self.forward(X[b])
                self.backward(Y[b])
            probs = self.forward(X)
            history["loss"].append(self.loss(probs, Y))
            history["train_acc"].append(np.mean(np.argmax(probs, 1) == np.argmax(Y, 1)))
            history["val_acc"].append(np.mean(self.predict(X_val) == y_val))
            if (ep + 1) % 10 == 0:
                print(f"Epoch {ep+1:3d} | loss {history['loss'][-1]:.4f} | "
                      f"train acc {history['train_acc'][-1]:.4f} | val acc {history['val_acc'][-1]:.4f}")
        return history


def one_hot(y, k=10):
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y] = 1
    return out


def gradient_check(seed=0):
    """Chhota sa test: hamare backprop gradient ko numerical gradient se compare karta hai"""
    np.random.seed(seed)
    net = NeuralNetwork([4, 5, 3], lr=0.1)
    X = np.random.randn(6, 4)
    Y = one_hot(np.random.randint(0, 3, 6), 3)
    net.forward(X)
    # analytic gradient (backward ka andaruni calculation dobara)
    m = Y.shape[0]
    dZ = (net.A[-1] - Y) / m
    dW1 = net.A[1].T @ dZ
    dA = dZ @ net.W[1].T
    dZ0 = dA * (net.Z[0] > 0)
    dW0 = X.T @ dZ0
    # numerical gradient
    eps, num = 1e-5, np.zeros_like(net.W[0])
    for i in range(num.shape[0]):
        for j in range(num.shape[1]):
            old = net.W[0][i, j]
            net.W[0][i, j] = old + eps; lp = net.loss(net.forward(X), Y)
            net.W[0][i, j] = old - eps; lm = net.loss(net.forward(X), Y)
            net.W[0][i, j] = old
            num[i, j] = (lp - lm) / (2 * eps)
    diff = np.max(np.abs(num - dW0))
    print(f"Gradient check max difference: {diff:.2e} ({'PASS' if diff < 1e-6 else 'FAIL'})")


if __name__ == "__main__":
    gradient_check()

    digits = load_digits()
    X, y = digits.data, digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    net = NeuralNetwork([64, 64, 32, 10], lr=0.1)
    hist = net.fit(X_train, one_hot(y_train), X_test, y_test, epochs=100, batch_size=32)

    pred = net.predict(X_test)
    acc = np.mean(pred == y_test)
    print(f"\nFinal Test Accuracy: {acc:.4f}")

    # Plot 1: loss & accuracy curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["loss"]); ax[0].set_title("Training Loss"); ax[0].set_xlabel("Epoch")
    ax[1].plot(hist["train_acc"], label="train"); ax[1].plot(hist["val_acc"], label="test")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    plt.tight_layout(); plt.savefig("results/training_curves.png", dpi=150); plt.close()

    # Plot 2: confusion matrix
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(y_test, pred):
        cm[t, p] += 1
    plt.figure(figsize=(6, 5)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
    plt.title(f"Confusion Matrix (Acc {acc:.3f})")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    for i in range(10):
        for j in range(10):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=150); plt.close()

    # Plot 3: sample predictions
    raw = scaler.inverse_transform(X_test)
    fig, axes = plt.subplots(2, 8, figsize=(12, 3.5))
    for k, a in enumerate(axes.ravel()):
        a.imshow(raw[k].reshape(8, 8), cmap="gray_r"); a.axis("off")
        a.set_title(f"P:{pred[k]} A:{y_test[k]}", color="green" if pred[k] == y_test[k] else "red", fontsize=9)
    plt.tight_layout(); plt.savefig("results/sample_predictions.png", dpi=150); plt.close()
    print("Charts 'results' folder me save ho gaye.")
