# Split sets — photos vs illustrations

Built 2026-12-07 from `nasa-crops/` (33 labelled images).

- **illustrations-only/** — 27 images: 8 correct, 19 faulty
  - Excludes the 6 real photographs (listed below).
  - Note: Crimp Barrel Cracks (201_p3_r2_c1.png) is counted as an
    illustration here — on close inspection it is a photorealistic
    render (drawn crack, repeating braid pattern, white background),
    not a blue-background photograph.
- **photos-only/** — 6 images: 3 correct, 3 faulty
  - 201_p3_r1_c1.png Charred Heat Shrink (faulty)
  - 201_p4_r2_c1.png Excessive Conductor Length (faulty)
  - 201_p2_r2_c2.png Heat Shrink Installation (correct)
  - 201_p5_r2_c2.png Opaque Heat Shrink (faulty)
  - 205_p1_r2_c2.png Dual Crimp Insulated (correct)
  - 205_p1_r3_c1.png Uninsulated (correct)

The illustration images are the same files as in `../nasa-crops/images/`, so they are not duplicated here. Run from the repo root:

```
python cluster.py --images nasa-crops/images --labels illustrations-only/labels.csv --out results-illustrations
```

## What the cosine check already showed (from the full run's saved matrices)

Within illustrations only, correct-vs-correct similarity is still
the same as correct-vs-faulty: CLIP 0.840 vs 0.849, SigLIP 0.855 vs
0.851, DINOv2 0.593 vs 0.606. So a k-means rerun is expected to
show the same no-separation result — this split set is to confirm
that formally.
