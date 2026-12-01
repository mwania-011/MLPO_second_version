
import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("archive", type=Path)
args = parser.parse_args()

# Load original experimental reconstruction grid.
with zipfile.ZipFile(args.archive) as archive:
    matches = [
        n for n in archive.namelist()
        if n.replace("\\", "/").split("/")[-1]
        == "reconstruction_grid.png"
    ]

    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one reconstruction grid."
        )

    image = Image.open(
        io.BytesIO(archive.read(matches[0]))
    ).convert("RGB")

pixels = np.asarray(image)

# Confirm the dimensions of the audited source grid.
if image.size != (2698, 2360):
    raise ValueError(
        f"Unexpected grid dimensions: {image.size}"
    )

# Extract original panels using verified pixel boundaries.
columns = [
    (20, 326),
    (356, 662),
    (692, 998),
    (1028, 1334),
    (1365, 1670),
    (1701, 2006),
    (2037, 2343),
    (2373, 2679),
]

rows = [
    (20, 326),
    (356, 661),
    (691, 997),
    (1027, 1333),
    (1363, 1669),
    (1699, 2004),
    (2034, 2340),
]

labels = [
    "Original",
    "Unprotected",
    "Unmasked\nmodular",
    "Keyed public\n(MLPO)",
    "Key-compromised",
    "Receiver-logit\noracle",
    "Pixel-mean prior",
]

# Journal typography.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
})

fig, axes = plt.subplots(
    7, 8,
    figsize=(7.16, 5.55),
    squeeze=False
)

fig.subplots_adjust(
    left=0.19,
    right=0.99,
    top=0.96,
    bottom=0.015,
    wspace=0.045,
    hspace=0.06
)

for r, (y0, y1) in enumerate(rows):
    for c, (x0, x1) in enumerate(columns):

        panel = pixels[y0:y1, x0:x1]
        ax = axes[r, c]

        ax.imshow(panel, interpolation="nearest")
        ax.set_axis_off()

        if r == 0:
            ax.set_title(
                f"Sample {c + 1}",
                fontsize=7,
                pad=4
            )

        if c == 0:
            ax.text(
                -0.12, 0.5,
                labels[r],
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=8,
                fontweight="bold" if r == 3 else "normal"
            )

# Export publication files.
output = Path("mlpo_figures")
output.mkdir(parents=True, exist_ok=True)

for extension in ("pdf", "svg", "png"):
    destination = (
        output / f"MLPO_qualitative_reconstruction.{extension}"
    )

    fig.savefig(
        destination,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04
    )

    print(f"Saved: {destination.resolve()}")

plt.close(fig)

print("COMPLETE: All 56 original image panels preserved.")
