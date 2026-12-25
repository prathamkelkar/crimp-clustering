#!/usr/bin/env python3
"""
Dr Singh / Arjas clustering check — CLIP, SigLIP, DINOv2

File tree this script expects:
    crimp-clustering/
      cluster.py          <- this script, run from here
      nasa-crops/
        images/           <- 35 cropped pictures
        labels.csv
      results/            <- created by this script

What it does
-----------
1. Loads only the cropped pictures in images/ that are marked
   include_in_clustering=yes in labels.csv (the two *_intro.png
   collages are excluded — they have no label).
   The pictures contain no label text; labels are joined in from
   labels.csv ONLY after clustering, to score it.
2. Embeds every picture with each pre-trained model, no fine-tuning:
     - CLIP:    openai/clip-vit-base-patch32        (512-dim)
     - SigLIP:  google/siglip-base-patch16-224     (768-dim)
     - DINOv2:  facebook/dinov2-base               (768-dim, vision-only)
   Embeddings are L2-normalised, so cosine similarity = dot product.
3. Per model:
     - PCA (2D) and t-SNE (2D) plots, coloured by the TRUE label
       (correct / faulty), marker shape = k-means cluster.
       The plots are for looking only — clustering is NOT done on
       the 2D coordinates.
     - k-means with k=2 on the FULL embeddings, scored against the
       true labels. k-means does not know which cluster is which,
       so both label permutations are tried and the better one is
       reported, plus the adjusted Rand index (ARI).
     - Cosine-similarity matrix (saved as CSV + heatmap), with mean
       within-class vs between-class similarity.
4. Text matching (CLIP + SigLIP only — DINOv2 has no text encoder):
   each picture is scored against
       "a complete conductor crimp"
       "an unacceptable, incomplete conductor crimp"
   and the winning prompt is compared with the true label.

Resilience (learned the hard way on Python 3.14 / new transformers):
- Image embedding uses AutoImageProcessor only — no tokenizer, so
  it does NOT need SentencePiece or protobuf.
- Text matching DOES need the tokenizer, and SigLIP's tokenizer
  needs BOTH sentencepiece AND protobuf. If either is missing, or
  text matching fails for any other reason, that model's text step
  is skipped with a clear message — it does NOT crash the run, and
  the next model (e.g. DINOv2) still runs. Likewise, if a whole
  model fails to load, it is skipped and the others still run, and
  results.csv is still written for the models that succeeded.
- Model/tokenizer classes are loaded via AutoModel / AutoProcessor /
  AutoImageProcessor, so renamed classes in newer transformers
  (e.g. Dinov2ImageProcessor) do not break the import.
- Newer transformers return a model-output object, not a plain
  tensor, from get_image_features / get_text_features — see
  _tensor_from_output().

Install (once, in this order — torch FIRST, with the CUDA index):
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    pip install transformers scikit-learn matplotlib pandas numpy pillow sentencepiece protobuf
    # If you only want image clustering and want to skip text matching
    # entirely, use:  python cluster.py --no-text
    # (then sentencepiece / protobuf are not needed at all.)

Run:
    python cluster.py
    python cluster.py --models clip dinov2 --no-text
    python cluster.py --out results --models clip siglip dinov2

Outputs (in --out, default ./results):
    results.csv          one row per model: accuracy, ARI, within/between similarity
    per_image.csv        one row per image per model: true label, cluster, text winner
    <model>_pca.png      PCA plot coloured by true label
    <model>_tsne.png     t-SNE plot coloured by true label
    <model>_cosine.png   cosine-similarity heatmap (rows/cols ordered by true label)
    <model>_cosine.csv   the similarity matrix itself
    <model>_text.csv     text-matching results (CLIP / SigLIP only)
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

# --- matplotlib without a display (servers / SSH) ---
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score

PROMPTS = [
    "a complete conductor crimp",
    "an unacceptable, incomplete conductor crimp",
]
FAULT_PROMPTS = {
    "off_centre": "a conductor crimp that is off-centre on the barrel",
    "strands_outside": "a crimp with wire strands left outside the barrel",
    "insulation_in_crimp": "a crimp with insulation pushed into the crimp area",
    "terminal_too_large": "a crimp with a terminal one size too large for the wire",
}

# model name -> Hugging Face id (AutoModel / AutoProcessor resolve the classes)
MODEL_SPECS = {
    "clip": "openai/clip-vit-base-patch32",
    "siglip": "google/siglip-base-patch16-224",
    "dinov2": "facebook/dinov2-base",
}


def load_dataset(images_dir: str, labels_csv: str):
    """Return (filenames, PIL images, labels) in labels.csv order, clustered only."""
    labels = pd.read_csv(labels_csv)
    labels = labels[labels["include_in_clustering"] == "yes"]
    files, imgs, ys = [], [], []
    for _, row in labels.iterrows():
        path = os.path.join(images_dir, row["file"])
        if not os.path.exists(path):
            print(f"WARNING: missing {path}, skipping", file=sys.stderr)
            continue
        files.append(row["file"])
        imgs.append(Image.open(path).convert("RGB"))
        ys.append(row["label"])
    print(f"Loaded {len(imgs)} images "
          f"({ys.count('correct')} correct, {ys.count('faulty')} faulty)")
    return files, imgs, np.array(ys)


def best_permutation_accuracy(y_true: np.ndarray, clusters: np.ndarray) -> float:
    """Accuracy after the best mapping of cluster ids -> true labels."""
    uniq = sorted(set(y_true))
    best = 0.0
    for perm in itertools.permutations(uniq):
        mapped = np.array([perm[c] for c in clusters])
        best = max(best, float((mapped == y_true).mean()))
    return best


def _tensor_from_output(out):
    """Extract the embedding tensor from a transformers output.

    Newer transformers versions return a model-output object instead
    of a plain tensor from get_image_features / get_text_features,
    e.g. BaseModelOutputWithPooling — which has no .detach().
    """
    import torch
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        if hasattr(out, attr):
            return getattr(out, attr)
    if hasattr(out, "last_hidden_state"):
        return out.last_hidden_state[:, 0, :]
    raise TypeError(f"Cannot extract embedding tensor from {type(out)}: {out!r}")


def embed_images(model_name: str, images, device: str):
    """Embed a list of PIL images. Returns (n, dim) float32, L2-normalised.

    Uses AutoImageProcessor only — deliberately NO tokenizer, so this
    step does not need SentencePiece or protobuf.
    """
    import torch
    from transformers import AutoImageProcessor, AutoModel

    hf_id = MODEL_SPECS[model_name]
    print(f"[{model_name}] loading {hf_id} on {device} ...")
    processor = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id).to(device).eval()

    embs = []
    with torch.no_grad():
        for i in range(0, len(images), 8):
            batch = images[i:i + 8]
            inputs = processor(images=batch, return_tensors="pt").to(device)
            out = model.get_image_features(**inputs) if hasattr(model, "get_image_features") \
                else model(**inputs)
            e = _tensor_from_output(out).detach().cpu().numpy().astype(np.float64)
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            embs.append(e)
    return np.vstack(embs).astype(np.float32)


def embed_texts(model_name: str, texts, device: str):
    """Embed prompt strings with CLIP / SigLIP. Returns (n_text, dim), L2-normalised.

    This DOES need the tokenizer. SigLIP's tokenizer needs both
    sentencepiece and protobuf — if either is missing, transformers
    raises ImportError here, and main() catches it per-model.
    """
    import torch
    from transformers import AutoModel, AutoProcessor

    hf_id = MODEL_SPECS[model_name]
    processor = AutoProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id).to(device).eval()
    with torch.no_grad():
        inputs = processor(text=texts, return_tensors="pt", padding=True).to(device)
        out = model.get_text_features(**inputs)
        e = _tensor_from_output(out).detach().cpu().numpy().astype(np.float64)
        e /= np.linalg.norm(e, axis=1, keepdims=True)
    return e.astype(np.float32)


def plot_2d(coords, y_true, clusters, title, path):
    """Scatter of 2D coords: colour = true label, marker = k-means cluster."""
    colours = {"correct": "#1b7a3d", "faulty": "#c0392b"}
    markers = {0: "o", 1: "s"}
    fig, ax = plt.subplots(figsize=(7, 6))
    for label in ("correct", "faulty"):
        for c in (0, 1):
            m = (y_true == label) & (clusters == c)
            if m.any():
                ax.scatter(coords[m, 0], coords[m, 1], c=colours[label],
                           marker=markers[c], s=70, alpha=0.85,
                           label=f"{label} / cluster {c}", edgecolors="white", linewidths=0.5)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def analyse_model(model_name, embs, y_true, files, outdir):
    """PCA / t-SNE / k-means / cosine similarity for one model. Returns a summary dict."""
    n = len(y_true)
    km = KMeans(n_clusters=2, n_init=20, random_state=42)
    clusters = km.fit_predict(embs)
    acc = best_permutation_accuracy(y_true, clusters)
    ari = float(adjusted_rand_score(y_true, clusters))

    sim = embs @ embs.T
    order = np.argsort(y_true)
    np.savetxt(os.path.join(outdir, f"{model_name}_cosine.csv"), sim, delimiter=",")
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sim[np.ix_(order, order)], vmin=-0.2, vmax=1.0, cmap="viridis")
    ax.set_title(f"{model_name}: cosine similarity (ordered by true label)")
    fig.colorbar(im, ax=ax, label="cosine similarity")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{model_name}_cosine.png"), dpi=200)
    plt.close(fig)
    within, between = [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            (within if y_true[i] == y_true[j] else between).append(sim[i, j])
    summary = {
        "model": model_name,
        "dim": int(embs.shape[1]),
        "n": n,
        "kmeans_accuracy_best_perm": round(acc, 3),
        "adjusted_rand_index": round(ari, 3),
        "mean_within_class_cosine": round(float(np.mean(within)), 3),
        "mean_between_class_cosine": round(float(np.mean(between)), 3),
    }
    print(f"[{model_name}] k-means accuracy (best perm) = {acc:.3f}, "
          f"ARI = {ari:.3f}, within = {summary['mean_within_class_cosine']:.3f}, "
          f"between = {summary['mean_between_class_cosine']:.3f}")

    pca = PCA(n_components=2, random_state=42).fit_transform(embs)
    plot_2d(pca, y_true, clusters,
            f"{model_name} — PCA (k-means acc {acc:.2f}, ARI {ari:.2f})",
            os.path.join(outdir, f"{model_name}_pca.png"))
    perplexity = min(10, n - 1)
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42,
                init="pca", learning_rate="auto").fit_transform(embs)
    plot_2d(tsne, y_true, clusters,
            f"{model_name} — t-SNE, perplexity {perplexity} (for looking only)",
            os.path.join(outdir, f"{model_name}_tsne.png"))
    return summary, clusters, sim


def run_text_matching(name, embs, y_true, files, outdir, device, fault_prompts):
    """Text matching for one model. Returns a list of per-image rows to merge, or []."""
    text_embs = embed_texts(name, PROMPTS, device)
    scores = embs @ text_embs.T
    winners = np.argmax(scores, axis=1)
    pred = np.array(["correct" if w == 0 else "faulty" for w in winners])
    acc = float((pred == y_true).mean())
    print(f"[{name}] text matching accuracy = {acc:.3f} "
          f"({PROMPTS[0]!r} vs {PROMPTS[1]!r})")
    rows = pd.DataFrame({
        "model": name, "file": files, "true_label": y_true,
        "score_complete": scores[:, 0], "score_unacceptable": scores[:, 1],
        "winner_prompt": [PROMPTS[w] for w in winners],
        "text_prediction": pred,
        "text_correct": pred == y_true,
    })
    rows.to_csv(os.path.join(outdir, f"{name}_text.csv"), index=False)
    if fault_prompts:
        f_embs = embed_texts(name, list(FAULT_PROMPTS.values()), device)
        f_scores = embs @ f_embs.T
        pd.DataFrame(f_scores, columns=list(FAULT_PROMPTS)).assign(
            file=files, true_label=y_true).to_csv(
            os.path.join(outdir, f"{name}_fault_prompts.csv"), index=False)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="nasa-crops/images", help="folder of cropped pictures")
    ap.add_argument("--labels", default="nasa-crops/labels.csv", help="labels.csv (labels joined in only to score)")
    ap.add_argument("--out", default="results", help="output folder for plots and tables")
    ap.add_argument("--models", nargs="+", default=["clip", "siglip", "dinov2"],
                    choices=list(MODEL_SPECS), help="which models to run")
    ap.add_argument("--no-text", action="store_true", help="skip the text-matching step")
    ap.add_argument("--fault-prompts", action="store_true",
                    help="also score the per-fault prompts (CLIP/SigLIP only)")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    args = ap.parse_args()

    if not os.path.isdir(args.images) and os.path.isdir("images"):
        args.images = "images"
    if not os.path.isfile(args.labels) and os.path.isfile("labels.csv"):
        args.labels = "labels.csv"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for attr, cand in (("images", os.path.join(script_dir, "nasa-crops", "images")),
                       ("labels", os.path.join(script_dir, "nasa-crops", "labels.csv"))):
        if not os.path.exists(getattr(args, attr)) and os.path.exists(cand):
            setattr(args, attr, cand)
    if not os.path.isdir(args.images):
        sys.exit(f"Images folder not found: {args.images}\n"
                 f"Run this from the crimp-clustering folder, next to nasa-crops/")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    files, images, y_true = load_dataset(args.images, args.labels)
    if len(images) < 4:
        sys.exit("Need at least 4 labelled images to cluster.")

    summaries, per_image_rows = [], []
    for name in args.models:
        # --- one model failing must NOT kill the whole run ---
        try:
            embs = embed_images(name, images, device)
            summary, clusters, _ = analyse_model(name, embs, y_true, files, args.out)
        except Exception as e:
            print(f"[{name}] FAILED, skipping this model: {type(e).__name__}: {e}",
                  file=sys.stderr)
            continue
        summaries.append(summary)
        for f, y, c in zip(files, y_true, clusters):
            per_image_rows.append({"model": name, "file": f, "true_label": y,
                                   "cluster": int(c)})

        # --- text matching: failure here must NOT lose the clustering above ---
        if name in ("clip", "siglip") and not args.no_text:
            try:
                rows = run_text_matching(name, embs, y_true, files, args.out,
                                         device, args.fault_prompts)
            except Exception as e:
                print(f"[{name}] text matching failed, skipping text for this model "
                      f"(clustering results above are kept): {type(e).__name__}: {e}",
                      file=sys.stderr)
                print(f"[{name}] If it mentions SentencePiece or protobuf, run:\n"
                      f"    pip install sentencepiece protobuf\n"
                      f"  Or skip text entirely with:  python cluster.py --no-text",
                      file=sys.stderr)
                continue
            for r in rows.itertuples():
                for row in per_image_rows:
                    if row["model"] == name and row["file"] == r.file:
                        row["text_prediction"] = r.text_prediction

    if summaries:
        pd.DataFrame(summaries).to_csv(os.path.join(args.out, "results.csv"), index=False)
        pd.DataFrame(per_image_rows).to_csv(os.path.join(args.out, "per_image.csv"), index=False)
        print(f"\nDone. Results in {args.out}/ — see results.csv for the headline numbers.")
    else:
        print("\nNo model completed successfully — see the FAILED messages above.",
              file=sys.stderr)
    print("Remember: the headline is k-means accuracy / ARI per model, not the plots.")
    print("And flag the arrow caveat in the email: red arrows are mostly on faulty")
    print("figures, green mostly on correct ones, so a model could use arrow colour")
    print("as a shortcut.")


if __name__ == "__main__":
    main()
