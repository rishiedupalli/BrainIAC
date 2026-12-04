
"""Compare spatial pooling strategies for frozen BrainIAC features."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from load_brainiac import load_brainiac
from finetune_simclr import (
    TRAIN_IMAGES,
    TRAIN_LABELS,
    TEST_IMAGES,
    TEST_LABELS,
    VOLUME_SIZE,
    load_labeled_array,
    stratified_split,
    assert_splits_disjoint,
    prepare_slice,
    resize_full,
    channels_to_volume,
)


POOLING_METHODS = ("first", "mean", "max", "mean_max")


class PooledBrainIAC(nn.Module):

    def __init__(self, checkpoint):
        super().__init__()

        self.model = load_brainiac(
            str(checkpoint),
            device="cpu"
        )

        self.model.requires_grad_(False)
        self.model.eval()

    def forward(self, x):
        tokens = self.model.backbone(x)[0]

        if tokens.ndim != 3 or tokens.shape[1:] != (216, 768):
            raise RuntimeError(
                f"Unexpected token shape: {tokens.shape}"
            )

        first = tokens[:, 0]
        mean = tokens.mean(dim=1)
        maximum = tokens.max(dim=1).values

        return {
            "first": first,
            "mean": mean,
            "max": maximum,
            "mean_max": torch.cat(
                [mean, maximum], dim=1
            ),
        }


@torch.inference_mode()
def embed_split(model, images, indices, batch_size, device):

    collected = {
        method: [] for method in POOLING_METHODS
    }

    for start in range(0, len(indices), batch_size):

        rows = indices[start:start + batch_size]
        volumes = []

        for row in rows:

            image = torch.from_numpy(
                np.array(
                    images[int(row)],
                    dtype=np.float32,
                    copy=True
                )
            )

            image = prepare_slice(image)
            image = resize_full(image, VOLUME_SIZE)
            volume = channels_to_volume(image)

            volumes.append(volume)

        batch = torch.stack(volumes).to(device)

        outputs = model(batch)

        for method, features in outputs.items():
            collected[method].append(
                features.cpu().numpy()
            )

    return {
        method: np.concatenate(parts, axis=0)
        for method, parts in collected.items()
    }


def main():

    parser = argparse.ArgumentParser(
        description="Compare BrainIAC pooling strategies"
    )

    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")

    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir)

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    output_dir.mkdir(parents=True, exist_ok=True)

    for method in POOLING_METHODS:
        if (output_dir / f"{method}.npz").exists():
            raise FileExistsError(
                f"Existing features in {output_dir}"
            )

    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    train_images, train_labels = load_labeled_array(
        TRAIN_IMAGES, TRAIN_LABELS
    )

    test_images, test_labels = load_labeled_array(
        TEST_IMAGES, TEST_LABELS
    )

    train_idx, val_idx = stratified_split(
        train_labels,
        args.val_fraction,
        args.seed
    )

    assert_splits_disjoint(
        train_images,
        train_idx,
        val_idx,
        test_images
    )

    test_idx = np.arange(
        len(test_labels),
        dtype=np.int64
    )

    model = PooledBrainIAC(checkpoint).to(device)
    model.eval()

    print("Checkpoint:", checkpoint)
    print("Device:", device)
    print("Pooling methods:", POOLING_METHODS)

    print("Extracting training features...")
    train_features = embed_split(
        model, train_images, train_idx,
        args.batch_size, device
    )

    print("Extracting validation features...")
    val_features = embed_split(
        model, train_images, val_idx,
        args.batch_size, device
    )

    print("Extracting test features...")
    test_features = embed_split(
        model, test_images, test_idx,
        args.batch_size, device
    )

    for method in POOLING_METHODS:

        output = output_dir / f"{method}.npz"

        for features in (
            train_features[method],
            val_features[method],
            test_features[method],
        ):
            if not np.isfinite(features).all():
                raise RuntimeError(
                    f"Non-finite features: {method}"
                )

        np.savez(
            output,
            train_features=train_features[method],
            train_labels=train_labels[train_idx],
            val_features=val_features[method],
            val_labels=train_labels[val_idx],
            test_features=test_features[method],
            test_labels=test_labels[test_idx],
            train_idx=train_idx,
            val_idx=val_idx,
        )

        print(
            f"Saved {output}: "
            f"train={train_features[method].shape}, "
            f"val={val_features[method].shape}, "
            f"test={test_features[method].shape}"
        )


if __name__ == "__main__":
    main()

