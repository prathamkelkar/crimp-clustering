# Crimp clustering check

Whether off-the-shelf image encoders (CLIP, SigLIP, DINOv2) can separate correct from faulty conductor crimps in labelled NASA Workmanship Standards figures, without fine-tuning.

## Layout
- `cluster.py` — embedding, k-means (k=2), PCA/t-SNE, cosine similarity and text matching
- `nasa-crops/` — 35 cropped figures and `labels.csv` (33 labelled for clustering)
- `illustrations-only/` — labels for the illustrations-only subset; its images are the same files as in `nasa-crops/images/`, so they are not duplicated here
- `results/`, `results-illustrations/` — outputs from the runs

## Run
Install torch first, then the rest, as documented at the top of `cluster.py`, then:

    python cluster.py

Source figures: NASA Workmanship Standards, Book 2, NASA-STD-8739.4.
