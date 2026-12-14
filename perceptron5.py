"""perceptron5.py
Convolutional Neural Network (CNN) on MNIST with PyTorch (training only).

Learning goals
--------------
1) Understand the data pipeline: dataset -> transforms -> DataLoader -> batches.
2) Understand a simple CNN architecture and why pooling reduces spatial size.
3) Learn the standard training step: zero_grad -> forward -> loss -> backward -> step.
4) Visualize loss across iterations.

Architecture overview (MNIST: 1x28x28 images)
---------------------------------------------
conv1: 1 channel -> 10 channels, kernel 5 (28 -> 24)
maxpool: downsample by 2  (24 -> 12)
conv2: 10 -> 20 channels, kernel 5 (12 -> 8)
maxpool: downsample by 2  (8 -> 4)
flatten: 20 * 4 * 4 = 320
fc1: 320 -> 50
fc2: 50 -> 10 classes (digits 0-9)
log_softmax: outputs log-probabilities for NLLLoss

Shape note
----------
The exact flattened size depends on convolution math:
- After conv1 (kernel=5, no padding): 28 -> 24, then pool -> 12
- After conv2 (kernel=5): 12 -> 8, then pool -> 4
So: 20 channels * 4 * 4 = 320.

Try this in class
-----------------
- Increase/decrease epochs and see when loss plateaus.
- Change batch_size (32, 256) and observe speed/noise in loss.
- Add rotation/translation in the transforms.
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from tqdm import tqdm

# ---------------------------
# 1) Reproducibility (optional)
# ---------------------------
torch.manual_seed(0)

# ---------------------------
# 2) Device
# ---------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------------------
# 3) Model definition
# ---------------------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, 5)   # (C_in=1, C_out=10, kernel=5)
        self.conv2 = nn.Conv2d(10, 20, 5)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 10)

    def forward(self, x):
        # x: (batch, 1, 28, 28)
        x = F.relu(F.max_pool2d(self.conv1(x), 2))  # -> (batch, 10, 12, 12)
        x = F.relu(F.max_pool2d(self.conv2(x), 2))  # -> (batch, 20, 4, 4)
        x = x.view(x.size(0), -1)                   # -> (batch, 320)
        x = F.relu(self.fc1(x))                     # -> (batch, 50)
        x = self.fc2(x)                             # -> (batch, 10)
        return F.log_softmax(x, dim=1)              # log-probabilities

model = Net().to(device)

# ---------------------------
# 4) Data: MNIST + transforms
# ---------------------------
batch_size = 128

# Convert PIL image -> torch tensor, and normalize with MNIST mean/std
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = datasets.MNIST(root='data', train=True, download=True, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

# ---------------------------
# 5) Optimizer + loss
# ---------------------------
# Using negative log-likelihood loss because model returns log_softmax
optimizer = optim.SGD(model.parameters(), lr=1e-2, momentum=0.5)

def train_one_epoch(model, loader, optimizer, device):
    """Train for one epoch and return a list of batch losses."""
    model.train()
    batch_losses = []

    for data, target in tqdm(loader, desc="Training", leave=False):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()        # clear old gradients
        output = model(data)         # forward
        loss = F.nll_loss(output, target)  # compute loss
        loss.backward()              # backprop: compute gradients
        optimizer.step()             # update parameters

        batch_losses.append(loss.item())

    return batch_losses

# ---------------------------
# 6) Run training
# ---------------------------
epochs = 2
losses = []
for epoch in range(1, epochs + 1):
    epoch_losses = train_one_epoch(model, train_loader, optimizer, device)
    mean_loss = float(np.mean(epoch_losses))
    print(f"Epoch {epoch}/{epochs} | mean train loss = {mean_loss:.4f}")
    losses.extend(epoch_losses)

# ---------------------------
# 7) Plot loss vs iteration
# ---------------------------
plt.plot(losses)
plt.xlabel("Iteration (batch)")
plt.ylabel("Train loss")
plt.title("CNN on MNIST: training loss")
plt.show()
