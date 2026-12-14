"""perceptron4.py
Multi-Layer Perceptron (MLP) with PyTorch: fully-connected layers.

Learning goals
--------------
1) See how PyTorch organizes models with nn.Module and nn.Sequential.
2) Understand batch dimensions and tensor shapes in a classic feed-forward network.
3) Practice modifying architecture depth/width and observing training behaviour.

Important note
--------------
This script uses *random* inputs and *random* targets. That means the model has no
true pattern to learn — loss may decrease a bit, but the task is essentially noise.

Try this in class
-----------------
- Replace random targets with something learnable:
- Add / remove hidden layers and compare learning speed.
- Switch the activation (ReLU -> Tanh) and see effect on gradients.
"""

import torch
import matplotlib.pyplot as plt

# ---------------------------
# 1) Device (CPU vs GPU)
# ---------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------------------
# 2) Dimensions
# ---------------------------
# N: batch size (how many samples processed at once)
# D_in: input dimension
# H1, H2: hidden layer widths
# D_out: output dimension
N = 64
D_in = 1000
H1 = 1000
H2 = 1000
D_out = 10

# ---------------------------
# 3) Artificial random data
# ---------------------------
# x_data shape: (N, D_in)
# y_data shape: (N, D_out)
x_data = torch.randn(N, D_in, device=device)
y_data = torch.randn(N, D_out, device=device)

# ---------------------------
# 4) Hyperparameters
# ---------------------------
lr = 1e-3
epochs = 100

# ---------------------------
# 5) Model definition
# ---------------------------
class Model(torch.nn.Module):
    """A simple Multi-Layer Perceptron:
    Linear -> ReLU -> Linear -> ReLU -> Linear."""

    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            # This is where you define your neural network
            torch.nn.Linear(D_in, H1),
            torch.nn.ReLU(),
            torch.nn.Linear(H1, H2),
            torch.nn.ReLU(),
            # EXERCISE: add another hidden layer here
            # torch.nn.Linear(H2, H3),
            # torch.nn.ReLU(),
            torch.nn.Linear(H2, D_out),
        ).to(device)

    def forward(self, x):
        return self.net(x)

model = Model()

# ---------------------------
# 6) Loss + optimizer
# ---------------------------
# Mean squared error (regression-style loss)
loss_fn = torch.nn.MSELoss(reduction='sum')

# SGD: simple gradient descent with momentum (try momentum=0.9)
optimizer = torch.optim.SGD(model.parameters(), lr=lr)

# ---------------------------
# 7) Training
# ---------------------------
losses = []
for epoch in range(epochs):
    # Forward
    y_hat = model(x_data)

    # Loss
    loss = loss_fn(y_hat, y_data)

    # Backward + update
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1:03d}/{epochs} | loss={loss.item():.2f}")

# ---------------------------
# 8) Plot loss curve
# ---------------------------
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Training loss")
plt.title("Multi-Layer Perceptron training loss (artificial random data)")
plt.show()
