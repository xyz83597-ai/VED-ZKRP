import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import numpy as np
import matplotlib.pyplot as plt

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

MODEL_PATH = "mnist_cnn.pth"

BATCH_SIZE = 128

EPSILON = 0.1

MAX_SAMPLES = None

print("Device:", DEVICE)

model = nn.Sequential(

    nn.Conv2d(
        in_channels=1,
        out_channels=32,
        kernel_size=3,
        stride=1
    ),

    nn.ReLU(),

    nn.Conv2d(
        in_channels=32,
        out_channels=64,
        kernel_size=3,
        stride=1
    ),

    nn.ReLU(),

    nn.MaxPool2d(
        kernel_size=2
    ),

    nn.Dropout(
        p=0.25
    ),

    nn.Flatten(),

    nn.Linear(
        9216,
        128
    ),

    nn.ReLU(),

    nn.Dropout(
        p=0.5
    ),

    nn.Linear(
        128,
        10
    )

).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

if (
    isinstance(checkpoint, dict)
    and "model_state_dict" in checkpoint
):
    checkpoint = checkpoint[
        "model_state_dict"
    ]

model.load_state_dict(
    checkpoint
)

model.eval()

print("Model loaded successfully.")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.1307,),
        (0.3081,)
    )
])

test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

print(
    "Number of MNIST test samples:",
    len(test_dataset)
)

preacts = {
    "conv1": [],
    "conv2": [],
    "fc1": []
}

def make_hook(layer_name):

    def hook(module, inputs, output):

        z = (
            output
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        preacts[layer_name].append(z)

    return hook

handles = []

handles.append(
    model[0].register_forward_hook(
        make_hook("conv1")
    )
)

handles.append(
    model[2].register_forward_hook(
        make_hook("conv2")
    )
)

handles.append(
    model[7].register_forward_hook(
        make_hook("fc1")
    )
)

num_seen = 0
correct = 0

with torch.no_grad():

    for images, labels in test_loader:

        # Optional sample limit
        if MAX_SAMPLES is not None:

            remaining = (
                MAX_SAMPLES
                - num_seen
            )

            if remaining <= 0:
                break

            images = images[
                :remaining
            ]

            labels = labels[
                :remaining
            ]

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        logits = model(images)

        predictions = logits.argmax(
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        num_seen += images.size(0)

# Remove hooks after collection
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

for layer_name in preacts:

    preacts[layer_name] = (
        np.concatenate(
            preacts[layer_name]
        )
    )

print("\n===================================")
print("Collected pre-activations")
print("===================================")

for layer_name, z in preacts.items():

    print(
        f"{layer_name:10s}: "
        f"{len(z):,} values"
    )

print("\n===================================")
print(
    f"Fraction satisfying |z| <= {EPSILON}"
)
print("===================================")

layer_percentages = {}

for layer_name, z in preacts.items():

    abs_z = np.abs(z)

    fraction = np.mean(
        abs_z <= EPSILON
    )

    percentage = (
        100.0
        * fraction
    )

    layer_percentages[
        layer_name
    ] = percentage

    print(
        f"{layer_name:10s}: "
        f"{percentage:.4f}%"
    )

all_z = np.concatenate([
    preacts["conv1"],
    preacts["conv2"],
    preacts["fc1"]
])

aggregate_fraction = np.mean(
    np.abs(all_z) <= EPSILON
)

aggregate_percentage = (
    100.0
    * aggregate_fraction
)

print(
    f"{'all_layers':10s}: "
    f"{aggregate_percentage:.4f}%"
)

print("\n===================================")
print("Pre-activation statistics")
print("===================================")

for layer_name, z in preacts.items():

    abs_z = np.abs(z)

    print(
        f"\n{layer_name}"
    )

    print(
        f"  mean |z|   : "
        f"{np.mean(abs_z):.6f}"
    )

    print(
        f"  median |z| : "
        f"{np.median(abs_z):.6f}"
    )

    print(
        f"  std |z|    : "
        f"{np.std(abs_z):.6f}"
    )

    print(
        f"  min |z|    : "
        f"{np.min(abs_z):.6f}"
    )

    print(
        f"  max |z|    : "
        f"{np.max(abs_z):.6f}"
    )

np.savez_compressed(

    "mnist_preactivations.npz",

    conv1=preacts[
        "conv1"
    ],

    conv2=preacts[
        "conv2"
    ],

    fc1=preacts[
        "fc1"
    ],

    all_layers=all_z

)

print(
    "\nSaved raw pre-activations to:"
)

print(
    "mnist_preactivations.npz"
)

def empirical_cdf(values):

    x = np.sort(
        np.abs(values)
    )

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

plot_data = {

    "conv1":
        preacts["conv1"],

    "conv2":
        preacts["conv2"],

    "fc1":
        preacts["fc1"],

    "all_layers":
        all_z
}

for layer_name, values in plot_data.items():

    x, y = empirical_cdf(
        values
    )

    plt.plot(
        x,
        y,
        linewidth=2,
        label=layer_name
    )

plt.axvline(

    EPSILON,

    linestyle="--",

    linewidth=2,

    label=rf"$\epsilon={EPSILON}$"
)

plt.xlabel(
    r"$|z|$ (distance to ReLU threshold)",
    fontsize=13
)

plt.ylabel(
    "Empirical CDF",
    fontsize=13
)

plt.title(
    "Pre-activation CDF — MNIST CNN",
    fontsize=15
)

plt.xlim(
    0,
    0.5
)

plt.ylim(
    0,
    1
)

plt.grid(
    alpha=0.2
)

plt.legend(
    fontsize=10
)

plt.tight_layout()

plt.savefig(
    "foolbox_cnn_eps01_zoom_cdf.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
