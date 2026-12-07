# Neural Network from Scratch (NumPy only)

A fully connected neural network implemented **without TensorFlow or PyTorch**. Forward propagation, backpropagation and mini-batch gradient descent are all written manually with NumPy.

## Dataset
`sklearn` digits dataset: 1,797 handwritten digit images (8x8 pixels, 10 classes).

## Architecture
`Input (64) -> Dense (64, ReLU) -> Dense (32, ReLU) -> Output (10, Softmax)`

## Implemented From Scratch
- He weight initialization
- ReLU activation and its derivative
- Numerically stable Softmax
- Cross-entropy loss
- Backpropagation using the chain rule
- Mini-batch gradient descent
- Gradient checking (compares backprop gradients with numerical gradients)

## Results
- **Test accuracy: about 98%**
- Gradient check: PASS (difference around 1e-9)

Charts (loss curve, confusion matrix, sample predictions) are in `results/`.

## How to Run
```bash
pip install -r requirements.txt
python neural_network_from_scratch.py
```

## Tech Stack
Python, NumPy, Matplotlib (scikit-learn only for loading data and scaling)
