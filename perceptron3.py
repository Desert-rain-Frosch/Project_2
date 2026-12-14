"""perceptron3.py

requires pytorch, to install call:
conda install pytorch torchvision -c pytorch

Perceptron (1-parameter linear model) trained with PyTorch.

Learning goals
--------------
1) See the *minimal* ingredients of gradient-based learning:
   forward -> loss -> backward -> parameter update
2) Understand what autograd is doing for you (tracking gradients).
3) Practice reading training logs (loss, gradients) and relating them to learning rate.

This script fits a simple relationship y = 2x using one learnable weight w.
It's intentionally tiny so you can focus on the mechanics.

Try this in class
-----------------
- Change the learning rate `lr` (e.g., 0.1, 0.001). What happens to convergence?
- Add a bias term `b` (start at 0.0) so the model becomes y = w*x + b.
- Change the training data so it's *not* perfectly linear and see how the best-fit w changes.
- Swap the loss from MSE to L1 (absolute error) and compare learning dynamics.
"""

import torch

# ---------------------------
# 1) Data: y = 2x
# ---------------------------
# Training inputs and targets (a tiny dataset).
x_data = torch.tensor([1.0, 2.0, 3.0])
y_data = torch.tensor([2.0, 4.0, 6.0])

test_x = torch.tensor(4.0)  # a value we will predict before/after training

# ---------------------------
# 2) Hyperparameters
# ---------------------------
lr = 0.01          # learning rate (step size)
epochs = 20        # how many passes through the dataset

# ---------------------------
# 3) Parameters (the “brain”)
# ---------------------------
# w is a learnable parameter. requires_grad=True tells PyTorch to track computations
# involving w so we can compute d(loss)/d(w).
w = torch.tensor(1.0, requires_grad=True)

# Optional extension (exercise): add a bias
# b = torch.tensor([0.0], requires_grad=True)

# ---------------------------
# 4) Model (forward pass)
# ---------------------------
def forward(x: torch.Tensor) -> torch.Tensor:
    """Compute the model output for input x."""
    return w * x
    # Exercise: return w * x + b

# ---------------------------
# 5) Loss function
# ---------------------------
# Mean Squared Error: (y_hat - y)^2. With reduction='sum' we sum across items.
loss_fn = torch.nn.MSELoss(reduction='sum')

# ---------------------------
# 6) Optimizer
# ---------------------------
# Stochastic Gradient Descent updates parameters in the negative gradient direction:
#   w = w - lr * d(loss)/d(w)
optimizer = torch.optim.SGD([w], lr=lr)
# Exercise (if you add bias): optimizer = torch.optim.SGD([w, b], lr=lr)

print(f"Predict before training: x={test_x.item():.1f} -> y_hat={forward(test_x).item():.3f}")

# ---------------------------
# 7) Training loop
# ---------------------------
for epoch in range(epochs):
    for x, y in zip(x_data, y_data):
        # (a) Forward: compute prediction
        y_hat = forward(x)

        # (b) Loss: measure mismatch
        loss = loss_fn(y_hat, y)

        # (c) Backward: compute gradients
        # This populates w.grad with d(loss)/d(w).
        loss.backward()

        # (d) Step: update parameters based on gradients
        optimizer.step()

        # (e) IMPORTANT: clear gradients (they accumulate by default!)
        optimizer.zero_grad()

    # Log once per epoch
    with torch.no_grad():
        preds = forward(x_data)
        epoch_loss = loss_fn(preds, y_data).item()
        print(f"Epoch {epoch+1:02d}/{epochs} | w={w.item():.4f} | loss={epoch_loss:.6f}")

print(f"Predict after training:  x={test_x.item():.1f} -> y_hat={forward(test_x).item():.3f}")
