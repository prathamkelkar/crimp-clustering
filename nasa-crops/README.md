# NASA crimp figures — cropped, labelled (labels kept out of the images)

Source: NASA Workmanship Standards, Book 2, Sections 2.01 (201.pdf, 6 printed pages) and 2.05 (205.pdf, 1 printed page + 1 blank page), NASA-STD-8739.4, released 30.03.2001. PDFs retrieved from the Wayback Machine, 9 Sep 2024 / 6 Sep 2024 captures.

## What is in here
- `images/` — 35 cropped pictures, PNG, 300 dpi renders, ~629x284 px (intro collages ~629x584 px)
- `labels.csv` — one row per image, with the label, figure title, NASA clause, and arrow/symbol notes

## Decision: flat folder + labels.csv, NOT acceptable/unacceptable folders
All pictures live in one flat `images/` folder with neutral names like `201_p3_r1_c1.png` (section, printed page, row, column). No label word appears in any filename, folder name, or in the image pixels.

Why: the clustering check only works if CLIP / SigLIP / DINOv2 cannot see the answer. A folder named `unacceptable/` is the answer, one step removed — it leaks through the path if images are loaded, zipped, or listed. A separate CSV also holds more than a binary label: the figure title, NASA clause, and whether the picture carries red/green arrows, a prohibition symbol, dimension arrows, or A/B/C markers. The clustering script should load only `images/`, embed them, and join `labels.csv` afterwards, only to score k-means (k=2) and the text-matching prompts.

## Counts
- 35 figures extracted in total
- 33 labelled for clustering: 11 correct, 22 faulty
- 2 excluded from clustering (intro collages, no accept/reject label): `201_p1_intro.png`, `205_p1_intro.png`

Labels were recorded from NASA's caption (ACCEPTABLE / UNACCEPTABLE / PREFERRED, or the requirement/prohibition wording) BEFORE cropping the caption off. The crops contain only the picture box, exactly as NASA drew it — no caption text, no ACCEPTABLE/UNACCEPTABLE word, no clause.

## Important caveat — arrows and symbols are still in the pictures
NASA drew red and green arrows, dimension arrows, a red prohibition symbol, and A/B/C markers *inside* the picture boxes, so they could not be cropped out without cutting the crimp itself. They are recorded per image in `labels.csv` (`annotations_arrows_symbols`). This matters for the Dr Singh email: a model could in principle use arrow colour as a shortcut — red arrows appear mostly on faulty figures, green arrows mostly on correct ones. Flag this in the results, and consider a sensitivity check (e.g. report results with the arrow-heavy figures noted).

Figures with no explicit ACCEPTABLE/UNACCEPTABLE/PREFERRED word were labelled from what NASA's caption describes:
- correct: CRIMP LOCATIONS, MAXIMUM / MINIMUM INSULATION CLEARANCE, WIRE ENDS VISIBLE, WIRE STRANDS VISIBLE
- faulty: SOLDER-TINNED STRANDED WIRE / SOLID WIRE — captioned "prohibited"

## How to use for the clustering check
1. Load `images/` only (exclude the two `*_intro.png` files, `include_in_clustering=no` in labels.csv).
2. Embed each with pre-trained CLIP, SigLIP and DINOv2, no fine-tuning.
3. Per model: PCA/t-SNE plot, k-means k=2 scored against `label` in labels.csv, cosine-similarity matrix.
4. Text matching (CLIP + SigLIP): "a complete conductor crimp" vs "an unacceptable, incomplete conductor crimp".

