"""perceptron7.py
Shared CNN for Latin (MNIST) and Arabic (MADBase) handwritten digits.

Two heads:
  - digit head:  10 classes (0-9), shared meaning across scripts
  - script head:  2 classes (0 = Latin, 1 = Arabic)

Training uses both scripts mixed together. Testing also mixes both
test sets randomly, then reports:
  - number accuracy overall and per script
  - script (numeral system) accuracy overall and per script
"""

import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from datasets import load_dataset
from tqdm import tqdm

torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCRIPT_NAMES = {0: "Latin", 1: "Arabic"}


# ---------------------------
# 1) Model: shared trunk + two heads
# ---------------------------
class TwoHeadNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, 5)
        self.conv2 = nn.Conv2d(10, 20, 5)
        self.fc1 = nn.Linear(320, 50)
        self.digit_head = nn.Linear(50, 10)
        self.script_head = nn.Linear(50, 2)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))

        digit_logprob = F.log_softmax(self.digit_head(x), dim=1)
        script_logprob = F.log_softmax(self.script_head(x), dim=1)
        return digit_logprob, script_logprob


# ---------------------------
# 2) Data: Latin + Arabic, tagged with script labels
# ---------------------------
batch_size = 128
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

# If Arabic digits appear black-on-white instead of white-on-black,
# set this to True. Inspect a few images first.
INVERT_ARABIC = False
arabic_transform = transform
if INVERT_ARABIC:
    arabic_transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: 1 - x),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])


class LatinDigits(torch.utils.data.Dataset):
    """MNIST wrapper returning (image, digit, script=0)."""

    def __init__(self, root, train, transform):
        self.ds = datasets.MNIST(root=root, train=train, download=True, transform=transform)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        image, digit = self.ds[i]
        return image, int(digit), 0


class ArabicDigits(torch.utils.data.Dataset):
    """MADBase wrapper returning (image, digit, script=1)."""

    def __init__(self, hf_split, transform):
        self.ds = hf_split
        self.tf = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        image = self.tf(item["image"])
        digit = int(item["label"])
        return image, digit, 1


latin_train = LatinDigits("data", train=True, transform=transform)
latin_test = LatinDigits("data", train=False, transform=transform)

hf_arabic = load_dataset("MagedSaeed/MADBase")
arabic_train = ArabicDigits(hf_arabic["train"], arabic_transform)
arabic_test = ArabicDigits(hf_arabic["test"], arabic_transform)

train_dataset = torch.utils.data.ConcatDataset([latin_train, arabic_train])
test_dataset = torch.utils.data.ConcatDataset([latin_test, arabic_test])

train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True
)
# shuffle=True makes the mixed test order random; metrics are unaffected.
test_loader = torch.utils.data.DataLoader(
    test_dataset, batch_size=batch_size, shuffle=True
)

print(f"Train samples: {len(train_dataset)}")
print(f"Test samples:  {len(test_dataset)}")
print(f"  Latin test:  {len(latin_test)}")
print(f"  Arabic test: {len(arabic_test)}")

# ---------------------------
# 3) Optimizer
# ---------------------------
model = TwoHeadNet().to(device)
optimizer = optim.SGD(model.parameters(), lr=1e-2, momentum=0.5)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, digits, scripts in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        digits = digits.to(device)
        scripts = scripts.to(device)

        optimizer.zero_grad()
        digit_logprob, script_logprob = model(images)

        loss = F.nll_loss(digit_logprob, digits) + F.nll_loss(script_logprob, scripts)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(1, n_batches)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    digit_correct = 0
    script_correct = 0
    total = 0

    per_script = {
        0: {"total": 0, "digit_correct": 0, "script_correct": 0},
        1: {"total": 0, "digit_correct": 0, "script_correct": 0},
    }

    for images, digits, scripts in tqdm(loader, desc="Test", leave=False):
        images = images.to(device)
        digits = digits.to(device)
        scripts = scripts.to(device)

        digit_logprob, script_logprob = model(images)
        digit_pred = digit_logprob.argmax(dim=1)
        script_pred = script_logprob.argmax(dim=1)

        batch_total = digits.numel()
        total += batch_total

        digit_ok = (digit_pred == digits)
        script_ok = (script_pred == scripts)

        digit_correct += digit_ok.sum().item()
        script_correct += script_ok.sum().item()

        for script_id in (0, 1):
            mask = scripts == script_id
            n = mask.sum().item()
            if n == 0:
                continue
            per_script[script_id]["total"] += n
            per_script[script_id]["digit_correct"] += (digit_ok & mask).sum().item()
            per_script[script_id]["script_correct"] += (script_ok & mask).sum().item()

    results = {
        "total": total,
        "digit_acc": 100.0 * digit_correct / total,
        "script_acc": 100.0 * script_correct / total,
        "per_script": {},
    }

    for script_id in (0, 1):
        s = per_script[script_id]
        if s["total"] == 0:
            continue
        results["per_script"][script_id] = {
            "total": s["total"],
            "digit_acc": 100.0 * s["digit_correct"] / s["total"],
            "script_acc": 100.0 * s["script_correct"] / s["total"],
        }

    return results


def print_results(results):
    print("\n--- Mixed test results ---")
    print(f"Overall number accuracy (digits 0-9): {results['digit_acc']:.2f}%")
    print(f"Overall system accuracy (Latin/Arabic): {results['script_acc']:.2f}%")

    print("\nNumber accuracy per system:")
    for script_id, name in SCRIPT_NAMES.items():
        if script_id not in results["per_script"]:
            continue
        s = results["per_script"][script_id]
        print(f"  {name:6s}: {s['digit_acc']:.2f}%  (n={s['total']})")

    print("\nSystem accuracy per system:")
    for script_id, name in SCRIPT_NAMES.items():
        if script_id not in results["per_script"]:
            continue
        s = results["per_script"][script_id]
        print(f"  {name:6s}: {s['script_acc']:.2f}%  (n={s['total']})")


# ---------------------------
# 4) Train and evaluate
# ---------------------------
epochs = 3

for epoch in range(1, epochs + 1):
    mean_loss = train_one_epoch(model, train_loader, optimizer, device)
    results = evaluate(model, test_loader, device)

    print(
        f"Epoch {epoch}/{epochs} | train loss={mean_loss:.4f} | "
        f"digit acc={results['digit_acc']:.2f}% | "
        f"system acc={results['script_acc']:.2f}%"
    )

print_results(results)