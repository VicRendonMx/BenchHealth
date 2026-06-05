#!/usr/bin/env python3
"""Create PCA and UMAP visualizations for generated embedding matrices."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from umap import UMAP


DEFAULT_EMBEDDINGS_DIR = Path("embedding_models/generated_embeddings")
DEFAULT_OUTPUT_DIR = Path("embedding_models/visualizations")
SOURCE_COLORS = {
    "HealthBench": "#1f77b4",
    "MedDialog": "#ff7f0e",
}


def load_index(index_path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    with index_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object on line {line_number} of {index_path}")
            rows.append(row)

    return rows


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    if not isinstance(manifest, dict):
        raise ValueError(f"Expected manifest object in {manifest_path}")

    return manifest


def plot_projection(
    *,
    coords: np.ndarray,
    index_rows: list[dict[str, Any]],
    title: str,
    output_path: Path,
    x_label: str,
    y_label: str,
) -> None:
    plt.figure(figsize=(9, 7))

    sources = sorted({str(row.get("data_source", "unknown")) for row in index_rows})
    for source in sources:
        mask = np.array([row.get("data_source") == source for row in index_rows])
        plt.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=12,
            alpha=0.72,
            label=f"{source} (n={int(mask.sum())})",
            c=SOURCE_COLORS.get(source, None),
            edgecolors="none",
        )

    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def write_coordinates(
    *,
    coords: np.ndarray,
    index_rows: list[dict[str, Any]],
    output_path: Path,
    x_name: str,
    y_name: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "row_index",
                "case_id",
                "data_source",
                "source_subset",
                x_name,
                y_name,
            ],
        )
        writer.writeheader()

        for row, coord in zip(index_rows, coords, strict=True):
            writer.writerow(
                {
                    "row_index": row.get("row_index"),
                    "case_id": row.get("case_id"),
                    "data_source": row.get("data_source"),
                    "source_subset": row.get("source_subset"),
                    x_name: coord[0],
                    y_name: coord[1],
                }
            )


def run_pca(embeddings: np.ndarray) -> tuple[np.ndarray, list[float]]:
    scaled = StandardScaler().fit_transform(embeddings)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled)
    explained_variance = pca.explained_variance_ratio_.tolist()
    return coords, explained_variance


def run_umap(embeddings: np.ndarray) -> np.ndarray:
    reducer = UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.1,
        metric="cosine",
        random_state=42,
    )
    return reducer.fit_transform(embeddings)


def visualize_embeddings(embeddings_dir: Path, output_dir: Path) -> dict[str, Any]:
    manifest = load_manifest(embeddings_dir / "manifest.json")
    index_rows = load_index(embeddings_dir / "embedding_index.jsonl")

    summary: dict[str, Any] = {
        "record_count": len(index_rows),
        "source_counts": {},
        "plots": [],
    }

    for row in index_rows:
        source = str(row.get("data_source", "unknown"))
        summary["source_counts"][source] = summary["source_counts"].get(source, 0) + 1

    for model_key, model_info in manifest["models"].items():
        for field_name, field_info in model_info["fields"].items():
            embedding_path = Path(field_info["path"])
            embeddings = np.load(embedding_path)

            pca_coords, explained_variance = run_pca(embeddings)
            pca_base = output_dir / model_key / field_name / "pca"
            plot_projection(
                coords=pca_coords,
                index_rows=index_rows,
                title=f"PCA: {model_key} / {field_name}",
                output_path=pca_base.with_suffix(".png"),
                x_label=f"PC1 ({explained_variance[0] * 100:.1f}% var.)",
                y_label=f"PC2 ({explained_variance[1] * 100:.1f}% var.)",
            )
            write_coordinates(
                coords=pca_coords,
                index_rows=index_rows,
                output_path=pca_base.with_suffix(".csv"),
                x_name="pca_1",
                y_name="pca_2",
            )

            umap_coords = run_umap(embeddings)
            umap_base = output_dir / model_key / field_name / "umap"
            plot_projection(
                coords=umap_coords,
                index_rows=index_rows,
                title=f"UMAP: {model_key} / {field_name}",
                output_path=umap_base.with_suffix(".png"),
                x_label="UMAP 1",
                y_label="UMAP 2",
            )
            write_coordinates(
                coords=umap_coords,
                index_rows=index_rows,
                output_path=umap_base.with_suffix(".csv"),
                x_name="umap_1",
                y_name="umap_2",
            )

            summary["plots"].append(
                {
                    "model_key": model_key,
                    "model_name": model_info["model_name"],
                    "field_name": field_name,
                    "pca_png": str(pca_base.with_suffix(".png")),
                    "pca_csv": str(pca_base.with_suffix(".csv")),
                    "pca_explained_variance_ratio": explained_variance,
                    "umap_png": str(umap_base.with_suffix(".png")),
                    "umap_csv": str(umap_base.with_suffix(".csv")),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "visualization_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create PCA and UMAP plots for generated embedding matrices."
    )
    parser.add_argument("--embeddings-dir", type=Path, default=DEFAULT_EMBEDDINGS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = visualize_embeddings(args.embeddings_dir, args.output_dir)
    print(f"Created {len(summary['plots']) * 2} plots in {args.output_dir}")


if __name__ == "__main__":
    main()
