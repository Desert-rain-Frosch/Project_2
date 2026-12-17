"""perceptron6.py
CNN on MNIST with PyTorch (training + evaluation + error inspection).

Learning goals
--------------
1) Add a *test loop* (evaluation) to a training script.
2) Compute accuracy correctly and interpret what it means.
3) Inspect mistakes: collect misclassified images and visualize them.

Try this in class
-----------------
- Print the most confusing digits (e.g., how often 4 is predicted as 9).
- Add a confusion matrix (sklearn) to summarize errors.
- Add data augmentation to see if robustness improves (rotation/blur/noise).
"""

import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from tqdm import tqdm



torch.manual_seed(0)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ------------------------------
#East Arabic dataset
from datasets import load_dataset

#east_arabic = load_dataset("MagedSaeed/MADBase")
#print(east_arabic)
#img = east_arabic["train"][0]["image"]
#label = east_arabic["train"][0]["label"]
# ------------------------------

# ---------------------------
# 1) Model (same as perceptron5)
# ---------------------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, 5)
        self.conv2 = nn.Conv2d(10, 20, 5)
        self.fc1 = nn.Linear(320, 50)
        self.fc2 = nn.Linear(50, 20) #20 to accomodate 0-9 digits in both systems

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)

model = Net().to(device)

# ---------------------------
# 2) Data pipeline
# ---------------------------
batch_size = 128

#------ Noise overlay
class AddGaussianNoise:
    def __init__(self, mean=0.0, std=0.2):
        self.mean = mean
        self.std = std

    def __call__(self, image):
        noise = torch.randn_like(image) * self.std + self.mean
        noisy_image = image + noise

        return torch.clamp(noisy_image, 0.0, 1.0)
#------ Scotoma-like circle overlay
class AddBlackCircle:
    def __init__(self, radius=5):
        self.radius = radius

    def __call__(self, image):
        image = image.clone()

        height, width = image.shape[-2:]

        center_x = (width - 1) / 2
        center_y = (height - 1) / 2

        y, x = torch.meshgrid(
            torch.arange(height, device=image.device),
            torch.arange(width, device=image.device),
            indexing="ij"
        )

        mask = (
            (x - center_x)**2 +
            (y - center_y)**2
            <= self.radius**2
        )

        image[:, mask] = 0.0 # Every pixel that sfalls inside the occlusion circle is set to black

        return image
#------------------ Hemianopsia
class AddHemianopsia:
    def __init__(self, coverage=0.5, side="left"):
        self.coverage = coverage
        self.side = side

        if not 0 <= coverage <= 1:
            raise ValueError("Coverage must be between 0 and 1")

        if side not in ("left", "right"):
            raise ValueError("Side must be left or right")

    def __call__(self, image):
        image = image.clone()

        height, width = image.shape[-2:]

        covered_pixels = round(width * self.coverage)

        if self.side == "left":
            image[:, :, :covered_pixels] = 0.0

        elif self.side == "right":
            image[:, :, width-covered_pixels:] = 0.0

        return image
#----------------
#----- Separating 'trasnforms' into _train and _test to test on noisy data without training on it
noise_level = 0.2

transform_train = transforms.Compose([
    transforms.Grayscale(num_output_channels=1), #for the east arabic dataset
    transforms.Resize((28, 28)),  #for the east arabic dataset
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

transform_test = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    AddGaussianNoise(mean=0.0, std=noise_level),
    transforms.Normalize((0.1307,), (0.3081,))
])
#----------------
circle_radius = 5

transform_circle = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    AddBlackCircle(radius=circle_radius),
    transforms.Normalize((0.1307,), (0.3081,))
])
#----------------
transform_hemianopsia = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    AddHemianopsia(coverage=0.5, side="left"),
    transforms.Normalize((0.1307,), (0.3081,))
])

#train_dataset = datasets.MNIST(root='data', train=True, download=True, transform=transform)
#test_dataset  = datasets.MNIST(root='data', train=False, download=True, transform=transform)

#west_arabic = load_dataset("datasets.MNIST")
#train_dataset_west = datasets.MNIST(root='data', train=True, download=True, transform=transform)
#test_dataset_west  = datasets.MNIST(root='data', train=False, download=True, transform=transform)

east_arabic = load_dataset("MagedSaeed/MADBase")

# Dataset check ----------------
fig, axes = plt.subplots(2, 5, figsize=(10, 4))

for i, ax in enumerate(axes.flat):
    sample = east_arabic["train"][i]
    ax.imshow(sample["image"], cmap="gray")
    ax.set_title(f'Label: {sample["label"]}')
    ax.axis("off")

plt.show()
#--------------------------------

class EastArabicDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        image = self.transform(sample["image"])
        label = int(sample["label"]) + 10
        return image, label


#-------------------
# Western Arabic dataset (MNIST)

west_arabic_train = datasets.MNIST(
    root='data',
    train=True,
    download=True,
    transform=transform_train
)

west_arabic_test = datasets.MNIST(
    root='data',
    train=False,
    download=True,
    transform=transform_test
)

# Eastern Arabic dataset (MADBase)

east_arabic_train = EastArabicDataset(
    east_arabic["train"], transform_train
)

east_arabic_test = EastArabicDataset(
    east_arabic["test"], transform_test
)

# Combine both training datasets

train_dataset = torch.utils.data.ConcatDataset([
    west_arabic_train,
    east_arabic_train
])

# Combine both testing datasets

test_dataset = torch.utils.data.ConcatDataset([
    west_arabic_test,
    east_arabic_test
])

# Create combined DataLoaders

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)

#--------------- For comparing effects of distortion the two systems
test_loader_west = torch.utils.data.DataLoader(
    west_arabic_test,
    batch_size=batch_size,
    shuffle=False
)

test_loader_east = torch.utils.data.DataLoader(
    east_arabic_test,
    batch_size=batch_size,
    shuffle=False
)
#-------------------

#train_loader_west = torch.utils.data.DataLoader(train_dataset_west, batch_size=batch_size, shuffle=True)
#test_loader_west = torch.utils.data.DataLoader(test_dataset_west, batch_size=batch_size, shuffle=False)
#train_loader_east_arabic = torch.utils.data.DataLoader(east_arabic_train, batch_size=batch_size, shuffle=True)
#test_loader_east_arabic = torch.utils.data.DataLoader(east_arabic_test, batch_size=batch_size, shuffle=False)

# ---------------------------
# 3) Optimizer
# ---------------------------
optimizer = optim.SGD(model.parameters(), lr=1e-2, momentum=0.5)

def train_one_epoch(model, loader, optimizer, device):
    model.train()
    losses = []
    for data, target in tqdm(loader, desc="Train", leave=False):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses

@torch.no_grad()
def evaluate(model, loader, device, max_mistakes_to_store=32):
    """Evaluate accuracy and optionally store a few mistakes for visualization."""
    model.eval()
    correct = 0
    total = 0
    mistakes = []  # list of (image_tensor, true_label, pred_label)

    for data, target in tqdm(loader, desc="Test", leave=False):
        data, target = data.to(device), target.to(device)
        output = model(data)                   # (batch, 10) log-probabilities
        pred = output.argmax(dim=1)            # predicted class indices

        correct += (pred == target).sum().item()
        total += target.numel()

        # Store a few mistakes for later inspection
        if len(mistakes) < max_mistakes_to_store:
            wrong_mask = pred != target
            wrong_idx = wrong_mask.nonzero(as_tuple=False).squeeze(1).tolist()
            for idx in wrong_idx:
                if len(mistakes) >= max_mistakes_to_store:
                    break
                # Move image to CPU for plotting
                img = data[idx].detach().cpu().squeeze(0)
                mistakes.append((img, int(target[idx].cpu().item()), int(pred[idx].cpu().item())))

    accuracy = 100.0 * correct / total
    return accuracy, mistakes

# ---------------------------
# 4) Run training + testing
# ---------------------------
epochs = 3
all_losses = []

for epoch in range(1, epochs + 1):
    epoch_losses = train_one_epoch(model, train_loader, optimizer, device)
    all_losses.extend(epoch_losses)

    acc, _ = evaluate(model, test_loader, device, max_mistakes_to_store=0)
    print(f"Epoch {epoch}/{epochs} | mean train loss={np.mean(epoch_losses):.4f} | test acc={acc:.2f}%")

# ---------------------------
# 5) Plot loss curve
# ---------------------------
plt.plot(all_losses)
plt.xlabel("Iteration (batch)")
plt.ylabel("Train loss")
plt.title("CNN on EastArabic: training loss") #Originally "CNN on MNIST: training loss"
plt.show()

# ---------------------------
# 6) Visualize a few mistakes
# ---------------------------
acc, mistakes = evaluate(model, test_loader, device, max_mistakes_to_store=9)
print(f"Final test accuracy: {acc:.2f}%")

if len(mistakes) > 0:
    # Plot up to 9 mistakes in a 3x3 grid
    n = min(9, len(mistakes))
    fig, axes = plt.subplots(3, 3, figsize=(6, 6))
    axes = axes.flatten()
    for i in range(9):
        axes[i].axis('off')
    for i in range(n):
        img, y_true, y_pred = mistakes[i]
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"true={y_true}, pred={y_pred}")
        axes[i].axis('off')
    plt.tight_layout()
    plt.show()
else:
    print("No mistakes stored. Try fewer epochs or store more mistakes.")

#------------- Examples
def visualize_impairments(n_examples=3):

    print("Starting visualisation...")

    # Convert original images into tensors
    base_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

    # Define the different impairment conditions
    impairments = [
        ("Original", lambda x: x),
        ("Gaussian noise", AddGaussianNoise(mean=0.0, std=0.3)),
        ("Central occlusion", AddBlackCircle(radius=6)),
        ("Left obscured", AddHemianopsia(coverage=0.5, side="left")),
        ("Right obscured", AddHemianopsia(coverage=0.5, side="right"))
    ]

    # Create figure
    fig, axes = plt.subplots(
        len(impairments),
        n_examples * 2,
        figsize=(n_examples * 4, len(impairments) * 2),
        squeeze=False
    )

    for i in range(n_examples):

        # Get original Western Arabic image
        west_image = west_arabic_test.data[i]
        west_label = int(west_arabic_test.targets[i])

        west_image = west_image.unsqueeze(0).float() / 255.0

        # Get original Eastern Arabic image
        east_sample = east_arabic_test.dataset[i]
        east_image = base_transform(east_sample["image"])
        east_label = int(east_sample["label"])

        # Apply every impairment
        for j, (name, impairment) in enumerate(impairments):

            west_impaired = impairment(west_image.clone())
            east_impaired = impairment(east_image.clone())

            # Display Western Arabic
            axes[j, i].imshow(
                west_impaired.squeeze().cpu().numpy(),
                cmap="gray",
                vmin=0,
                vmax=1
            )

            # Display Eastern Arabic
            axes[j, i + n_examples].imshow(
                east_impaired.squeeze().cpu().numpy(),
                cmap="gray",
                vmin=0,
                vmax=1
            )

            # Remove axis ticks
            axes[j, i].set_xticks([])
            axes[j, i].set_yticks([])

            axes[j, i + n_examples].set_xticks([])
            axes[j, i + n_examples].set_yticks([])

            # Column titles
            if j == 0:
                axes[j, i].set_title(
                    f"Western: {west_label}"
                )

                axes[j, i + n_examples].set_title(
                    f"Eastern: {east_label}"
                )

            # Row labels
            if i == 0:
                axes[j, i].set_ylabel(name)

    fig.suptitle(
        "Comparison of visual impairments",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        "visual_impairment_examples.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("Figure created and saved.")

    plt.show(block=True)

    print("Visualization finished.")

# ---------------------------

print("Calling visualization function...")

visualize_impairments(n_examples=3)

print("Starting interactive drawing window...")

# 7) Interactive digit recognition (optional demo)
# ---------------------------
# Draw a digit with the mouse and watch the trained CNN classify it.
# Run this AFTER training, so that model and device already exist.

from matplotlib.widgets import Button

def draw_digits(model, device):
    model.eval()
    class_names = list("0123456789") + list("٠١٢٣٤٥٦٧٨٩")
    image = np.zeros((28, 28), dtype=np.float32)
    last_point = None
    drawing = False

    fig, (ax_draw, ax_pred) = plt.subplots(1, 2, figsize=(11, 8))
    fig.subplots_adjust(bottom=0.20, wspace=0.4)
    fig.suptitle('Try your own handwriting!')

    # Left panel: the same 28 x 28 pixels that the CNN receives.
    canvas = ax_draw.imshow(image, cmap='gray', vmin=0, vmax=1,
                            interpolation='nearest')
    ax_draw.set_title('Draw a digit')
    ax_draw.set_xticks([])
    ax_draw.set_yticks([])
    ax_draw.set_xlabel('Draw large and near the centre')

    # Right panel: one probability bar for each possible digit.
    #bars = ax_pred.barh(range(10), np.zeros(10), color='steelblue')
    bars = ax_pred.barh(range(20), np.zeros(20), color='steelblue')
    #ax_pred.set_yticks(range(10))
    #arabic_digits = "٠١٢٣٤٥٦٧٨٩"
    #ax_pred.set_yticks(range(10))
    ax_pred.set_yticks(range(20))
    ax_pred.set_yticklabels(class_names)
    ax_pred.axhline(9.5, color='gray', linestyle='--')
    #ax_pred.set_yticklabels(list(arabic_digits))
    ax_pred.invert_yaxis()
    ax_pred.set_xlim(0, 120)
    ax_pred.set_xticks([0, 25, 50, 75, 100])
    ax_pred.set_xlabel('Predicted probability (%)')
    ax_pred.set_title('Waiting for a digit...')
    labels = [ax_pred.text(103, i, '', va='center') for i in range(20)]

    @torch.no_grad()
    def update_prediction():
        canvas.set_data(image)

        if image.max() == 0:
            # A blank canvas is not a digit: show no prediction.
            probabilities = np.zeros(20) #20 to accomodate both writing systems
            winner = None
        else:
            # Same input shape and normalisation as during MNIST training.
            x = torch.from_numpy(image).reshape(1, 1, 28, 28)
            x = ((x - 0.1307) / 0.3081).to(device)

            # The model returns log-probabilities; exp converts them back.
            probabilities = model(x).exp().cpu().numpy()[0] * 100
            winner = int(probabilities.argmax())

        for i, bar in enumerate(bars):
            bar.set_width(probabilities[i])
            bar.set_color('seagreen' if i == winner else 'steelblue')
            labels[i].set_text(f'{probabilities[i]:.1f}%' if winner is not None else '')

        #ax_pred.set_title('Waiting for a digit...' if winner is None
        #                  else f'Prediction: {winner}')
        if winner is None:
            ax_pred.set_title('Waiting for a digit...')

        else:
            digit = winner % 10

            if winner < 10:
                writing_system = "Western Arabic"
            else:
                writing_system = "Eastern Arabic"

            ax_pred.set_title(
                f"Prediction: {class_names[winner]} ({digit})\n"
                f"Writing system: {writing_system}"
            )

        prob_west = probabilities[:10].sum()
        prob_east = probabilities[10:].sum()

        ax_draw.set_xlabel(
            f"Western Arabic: {prob_west:.1f}%\n"
            f"Eastern Arabic: {prob_east:.1f}%"
        )

        fig.canvas.draw_idle()

    # Mouse handling: paint a small, soft brush on the pixel grid.
    yy, xx = np.mgrid[0:28, 0:28]

    def paint(event):
        nonlocal last_point
        if event.inaxes != ax_draw or event.xdata is None or event.ydata is None:
            last_point = None
            return

        point = np.array([event.xdata, event.ydata])
        start = point if last_point is None else last_point
        # Interpolate between mouse events to keep fast strokes connected.
        steps = max(2, int(np.ceil(np.linalg.norm(point - start) * 2)) + 1)
        for px, py in np.linspace(start, point, steps):
            brush = np.exp(-((xx - px)**2 + (yy - py)**2) / 2)
            image[:] = np.maximum(image, brush)
        last_point = point
        update_prediction()

    def press(event):
        nonlocal drawing, last_point
        if event.inaxes == ax_draw and event.button == 1:
            drawing = True
            last_point = None
            paint(event)

    def move(event):
        if drawing:
            paint(event)

    def release(event):
        nonlocal drawing, last_point
        drawing = False
        last_point = None

    def clear(event):
        nonlocal drawing, last_point
        image.fill(0)
        drawing = False
        last_point = None
        update_prediction()

    fig.canvas.mpl_connect('button_press_event', press)
    fig.canvas.mpl_connect('motion_notify_event', move)
    fig.canvas.mpl_connect('button_release_event', release)
    clear_button = Button(fig.add_axes([0.19, 0.06, 0.18, 0.08]), 'Clear')
    clear_button.on_clicked(clear)
    # Keep the widget alive even in a non-blocking plotting environment.
    fig.clear_button = clear_button
    plt.figure()
    plt.show(block=True)


draw_digits(model, device)

#---------------------- Noise level testing
noise_levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
accuracies_west = []
accuracies_east = []

for level in noise_levels:

    # Create transformation with current noise level
    noisy_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        AddGaussianNoise(mean=0.0, std=level),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Apply transformation to both test datasets
    west_arabic_test.transform = noisy_transform
    east_arabic_test.transform = noisy_transform

    # Evaluate Western Arabic
    torch.manual_seed(42)

    acc_west, _ = evaluate(
        model, test_loader_west, device,
        max_mistakes_to_store=0
    )

    # Evaluate Eastern Arabic
    torch.manual_seed(42)

    acc_east, _ = evaluate(
        model, test_loader_east, device,
        max_mistakes_to_store=0
    )

    # Store results separately
    accuracies_west.append(acc_west)
    accuracies_east.append(acc_east)

    print(
        f"Noise: {level:.2f} | "
        f"Western accuracy: {acc_west:.2f}% | "
        f"Eastern accuracy: {acc_east:.2f}%"
    )

#---------- Scotoma accuracy testing
circle_radii = [0, 2, 4, 6, 8, 10, 12, 14]

circle_accuracies_west = []
circle_accuracies_east = []

for radius in circle_radii:

    # Create transformation with current circle radius
    circle_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        AddBlackCircle(radius=radius),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Apply circle to both test datasets
    west_arabic_test.transform = circle_transform
    east_arabic_test.transform = circle_transform

    # Evaluate Western Arabic
    acc_west, _ = evaluate(
        model, test_loader_west, device,
        max_mistakes_to_store=0
    )

    # Evaluate Eastern Arabic
    acc_east, _ = evaluate(
        model, test_loader_east, device,
        max_mistakes_to_store=0
    )

    # Store results
    circle_accuracies_west.append(acc_west)
    circle_accuracies_east.append(acc_east)

    print(
        f"Radius: {radius} px | "
        f"Western accuracy: {acc_west:.2f}% | "
        f"Eastern accuracy: {acc_east:.2f}%"
    )

#---------- Hemianopsia accuracy testing
coverage_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

hemianopsia_west_left = []
hemianopsia_west_right = []

hemianopsia_east_left = []
hemianopsia_east_right = []

for coverage in coverage_levels:

    for side in ["left", "right"]:

        # Create transformation
        hemianopsia_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            AddHemianopsia(
                coverage=coverage,
                side=side
            ),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

        # Apply transformation to both test datasets
        west_arabic_test.transform = hemianopsia_transform
        east_arabic_test.transform = hemianopsia_transform

        # Evaluate Western Arabic
        acc_west, _ = evaluate(
            model, test_loader_west, device,
            max_mistakes_to_store=0
        )

        # Evaluate Eastern Arabic
        acc_east, _ = evaluate(
            model, test_loader_east, device,
            max_mistakes_to_store=0
        )

        # Store results depending on obscured side
        if side == "left":
            hemianopsia_west_left.append(acc_west)
            hemianopsia_east_left.append(acc_east)

        else:
            hemianopsia_west_right.append(acc_west)
            hemianopsia_east_right.append(acc_east)

        print(
            f"Coverage: {coverage * 100:.0f}% | "
            f"Side: {side} | "
            f"Western accuracy: {acc_west:.2f}% | "
            f"Eastern accuracy: {acc_east:.2f}%"
        )

#    # Evaluate the already trained model
#    acc, _ = evaluate(
#        model, test_loader, device,
#        max_mistakes_to_store=0
#    )

#    accuracies.append(acc)

#    print(f"Noise: {level:.2f} | Accuracy: {acc:.2f}%")

# Plot the results
#plt.plot(noise_levels, accuracies, marker='o')
#plt.xlabel("Noise level (standard deviation)")
#plt.ylabel("Test accuracy (%)")
#plt.title("Effect of Gaussian noise on CNN accuracy")
#plt.ylim(0, 100)
#plt.grid(True)
#plt.show()
#------------- Examples
def visualize_impairments(n_examples=5):

    print("Starting visualisation...")

    # Convert original images into tensors
    base_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

    # Define the different impairment conditions
    impairments = [
        ("Original", lambda x: x),
        ("Gaussian noise", AddGaussianNoise(mean=0.0, std=0.3)),
        ("Central occlusion", AddBlackCircle(radius=6)),
        ("Left obscured", AddHemianopsia(coverage=0.5, side="left")),
        ("Right obscured", AddHemianopsia(coverage=0.5, side="right"))
    ]

    # Create figure
    fig, axes = plt.subplots(
        n_examples * 2,
        len(impairments),
        figsize=(12, n_examples * 3)
    )

    for i in range(n_examples):

        # Get original Western Arabic image
        west_image = west_arabic_test.data[i]
        west_label = int(west_arabic_test.targets[i])

        west_image = west_image.unsqueeze(0).float() / 255.0

        # Get original Eastern Arabic image
        east_sample = east_arabic_test.dataset[i]
        east_image = base_transform(east_sample["image"])
        east_label = int(east_sample["label"])

        # Apply every impairment
        for j, (name, impairment) in enumerate(impairments):

            west_impaired = impairment(west_image.clone())
            east_impaired = impairment(east_image.clone())

            # Display Western Arabic
            axes[i, j].imshow(
                west_impaired.squeeze().cpu().numpy(),
                cmap="gray",
                vmin=0,
                vmax=1
            )

            # Display Eastern Arabic
            axes[i + n_examples, j].imshow(
                east_impaired.squeeze().cpu().numpy(),
                cmap="gray",
                vmin=0,
                vmax=1
            )

            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

            axes[i + n_examples, j].set_xticks([])
            axes[i + n_examples, j].set_yticks([])

            # Column titles
            if i == 0:
                axes[i, j].set_title(name)

            # Row labels
            if j == 0:
                axes[i, j].set_ylabel(
                    f"Western: {west_label}"
                )

                axes[i + n_examples, j].set_ylabel(
                    f"Eastern: {east_label}"
                )

    fig.suptitle(
        "Comparison of visual impairments",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        "visual_impairment_examples.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("Figure created and saved.")

    plt.show(block=True)

    print("Visualization finished.")

# ---------------------------

print("Calling visualization function...")

visualize_impairments(n_examples=3)

print("Starting interactive drawing window...")


#---------------------- Loss calculations
loss_west = [
    accuracies_west[0] - acc
    for acc in accuracies_west
]

loss_east = [
    accuracies_east[0] - acc
    for acc in accuracies_east
]
#---------------------- Noise plot
plt.figure(figsize=(10, 6))

plt.plot(
    noise_levels, accuracies_west,
    marker='o',
    color='#ff5858', #'blue'
    label='Western Arabic'
)

plt.plot(
    noise_levels, accuracies_east,
    marker='s',
    color='#a5cf27',
    label='Eastern Arabic'
)

plt.xlabel("Noise level")
plt.ylabel("Accuracy rate (percentage points)")
plt.title("Effect of noise on digit recognition")
plt.legend()
plt.grid(True)
plt.show()

#----------------------------- Scotoma plot
plt.figure(figsize=(10, 6))

plt.plot(
    circle_radii,
    circle_accuracies_west,
    marker='o',
    color='#ff5858',
    label='Western Arabic'
)

plt.plot(
    circle_radii,
    circle_accuracies_east,
    marker='s',
    color='#a5cf27',
    label='Eastern Arabic'
)

plt.xlabel("Occlusion radius (pixels)")
plt.ylabel("Accuracy rate (percentage points)")
plt.title("Effect of central occlusion on digit recognition")

plt.ylim(0, 100)
plt.xticks(circle_radii)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

#----------------------------- Hemianopsia plot
plt.figure(figsize=(10, 6))

coverage_percent = [
    round(c * 28) / 28 * 100
    for c in coverage_levels
]

plt.plot(
    coverage_percent,
    hemianopsia_west_left,
    marker='o',
    color='#ff5858',
    linestyle='-',
    label='Western Arabic - Left obscured'
)

plt.plot(
    coverage_percent,
    hemianopsia_west_right,
    marker='o',
    color='#ff5858',
    linestyle='--',
    label='Western Arabic - Right obscured'
)

plt.plot(
    coverage_percent,
    hemianopsia_east_left,
    marker='s',
    color='#a5cf27',
    linestyle='-',
    label='Eastern Arabic - Left obscured'
)

plt.plot(
    coverage_percent,
    hemianopsia_east_right,
    marker='s',
    color='#a5cf27',
    linestyle='--',
    label='Eastern Arabic - Right obscured'
)

plt.xlabel("Share of image obscured (%)")
plt.ylabel("Accuracy rate (percentage points)")
plt.title("Effect of visual field loss on digit recognition")

plt.ylim(0, 100)
plt.xticks(coverage_percent, [
    f"{c:.1f}" for c in coverage_percent
])
plt.axvline(50, color='gray', linestyle=':')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

