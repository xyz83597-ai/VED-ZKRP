import torch
import torch.nn as nn
import numpy as np

from torchvision import datasets, transforms
from torchvision.models import resnet18
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = "cifar10_resnet18.pth"

BATCH_SIZE = 128

EPSILON = 0.0015

MAX_PLOT_VALUES = 300_000
SAMPLE_PER_HOOK = 5000

RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

print("Device:", DEVICE)

model = resnet18(weights=None)

# CIFAR-10 stem
model.conv1 = nn.Conv2d(
    3,
    64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

# No ImageNet maxpool
model.maxpool = nn.Identity()

# CIFAR-10 classifier
model.fc = nn.Linear(
    512,
    10
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu"
)

if isinstance(checkpoint, dict):

    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    elif "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

# Remove DataParallel prefix if present
checkpoint = {
    k.replace("module.", ""): v
    for k, v in checkpoint.items()
}

model.load_state_dict(checkpoint)

model = model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

transform = transforms.Compose([
    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )
])

test_dataset = datasets.CIFAR10(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

print(
    "Number of CIFAR-10 test samples:",
    len(test_dataset)
)

stage_names = [
    "conv1",
    "layer1",
    "layer2",
    "layer3",
    "layer4"
]

total_count = {
    name: 0
    for name in stage_names
}

near_zero_count = {
    name: 0
    for name in stage_names
}

plot_samples = {
    name: []
    for name in stage_names
}

def record_values(stage_name, z):

    z = z.detach()

    abs_z = torch.abs(z)

    total_count[stage_name] += abs_z.numel()

    near_zero_count[stage_name] += (
        abs_z <= EPSILON
    ).sum().item()

    values = (
        abs_z
        .flatten()
        .cpu()
        .numpy()
    )

    sample_size = min(
        SAMPLE_PER_HOOK,
        len(values)
    )

    if sample_size > 0:

        idx = rng.choice(
            len(values),
            size=sample_size,
            replace=False
        )

        plot_samples[
            stage_name
        ].append(
            values[idx]
        )

def stem_bn_hook(module, inputs, output):

    record_values(
        "conv1",
        output
    )

handles = [
    model.bn1.register_forward_hook(
        stem_bn_hook
    )
]

def make_relu_pre_hook(stage_name):

    def hook(module, inputs):

        z = inputs[0]

        record_values(
            stage_name,
            z
        )

    return hook

for stage_name in [
    "layer1",
    "layer2",
    "layer3",
    "layer4"
]:

    stage = getattr(
        model,
        stage_name
    )

    for block_idx, block in enumerate(stage):

        print(
            f"Hooking {stage_name}.{block_idx}.relu"
        )

        handles.append(
            block.relu.register_forward_pre_hook(
                make_relu_pre_hook(stage_name)
            )
        )

correct = 0
num_seen = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        outputs = model(images)

        predictions = outputs.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        num_seen += labels.size(0)

# Remove hooks
for handle in handles:
    handle.remove()

accuracy = (
    100.0
    * correct
    / num_seen
)

print("\n===================================")
print("Inference completed")
print("===================================")

print(
    f"Samples processed : {num_seen}"
)

print(
    f"Model accuracy    : {accuracy:.2f}%"
)

print("\n===================================")
print(
    f"Fraction satisfying |z| <= {EPSILON}"
)
print("===================================")

for name in stage_names:

    percentage = (
        100.0
        * near_zero_count[name]
        / total_count[name]
    )

    print(
        f"{name:10s}: "
        f"{percentage:.4f}%"
    )

all_total = sum(
    total_count.values()
)

all_near = sum(
    near_zero_count.values()
)

overall_percentage = (
    100.0
    * all_near
    / all_total
)

print(
    f"{'all_layers':10s}: "
    f"{overall_percentage:.4f}%"
)

final_samples = {}

for name in stage_names:

    if len(plot_samples[name]) == 0:
        continue

    values = np.concatenate(
        plot_samples[name]
    )

    if len(values) > MAX_PLOT_VALUES:

        idx = rng.choice(
            len(values),
            size=MAX_PLOT_VALUES,
            replace=False
        )

        values = values[idx]

    final_samples[name] = values

np.savez_compressed(
    "cifar10_resnet18_preactivation_samples.npz",
    **final_samples
)

print("\nSaved plotting samples to:")
print(
    "cifar10_resnet18_preactivation_samples.npz"
)

thresholds = [
    0.0015,
    0.005,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2
]

print("\n===================================")
print("CDF at different thresholds")
print("===================================")

for name in stage_names:

    values = final_samples[name]

    print(f"\n{name}")

    for eps in thresholds:

        percentage = (
            100.0
            * np.mean(values <= eps)
        )

        print(
            f"  |z| <= {eps:<7}: "
            f"{percentage:7.3f}%"
        )

print("\n===================================")
print("Pre-activation quantiles")
print("===================================")

for name in stage_names:

    values = final_samples[name]

    print(f"\n{name}")

    for q in [
        0.25,
        0.50,
        0.60,
        0.65,
        0.70,
        0.75
    ]:

        value = np.quantile(
            values,
            q
        )

        print(
            f"  {int(q * 100):2d}th percentile: "
            f"{value:.6f}"
        )

def empirical_cdf(values):

    x = np.sort(values)

    y = (
        np.arange(
            1,
            len(x) + 1
        )
        / len(x)
    )

    return x, y

plt.figure(
    figsize=(8, 5)
)

for name in stage_names:

    x, y = empirical_cdf(
        final_samples[name]
    )

    plt.plot(
        x,
        y,
        linewidth=2,
        label=name
    )

plt.axvline(
    EPSILON,
    linestyle=":",
    linewidth=2,
    label=rf"$\epsilon={EPSILON}$"
)

plt.xlabel(
    r"Absolute Pre-Activation $|z|$",
    fontsize=14
)

plt.ylabel(
    "Empirical CDF",
    fontsize=14
)

plt.title(
    "Pre-Activation Distribution — CIFAR-10 ResNet-18",
    fontsize=15
)

plt.legend(
    fontsize=10
)

plt.grid(
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    "cifar10_resnet18_preactivation_cdf.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

plt.figure(
    figsize=(8, 5)
)

for name in stage_names:

    x, y = empirical_cdf(
        final_samples[name]
    )

    plt.plot(
        x,
        y,
        linewidth=2,
        label=name
    )

plt.axvline(
    EPSILON,
    linestyle=":",
    linewidth=2,
    label=rf"$\epsilon={EPSILON}$"
)

plt.xlabel(
    r"Absolute Pre-Activation $|z|$",
    fontsize=14
)

plt.ylabel(
    "Empirical CDF",
    fontsize=14
)

plt.title(
    "Pre-Activation Distribution — Zoomed Near ReLU Boundary",
    fontsize=15
)

plt.xlim(
    0,
    0.03
)

plt.ylim(
    0,
    1
)

plt.legend(
    fontsize=10
)

plt.grid(
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    "cifar10_resnet18_preactivation_cdf_zoom.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nSaved figures:")
print(
    "cifar10_resnet18_preactivation_cdf.png"
)
print(
    "cifar10_resnet18_preactivation_cdf_zoom.png"
)
