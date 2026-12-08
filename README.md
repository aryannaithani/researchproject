# Automated Football Tactical Analysis Using Dynamic Graph Neural Networks

An end-to-end, modular, and reproducible Python research pipeline for unsupervised open-play football tactical analysis. The system ingests real-world player-tracking trajectories, converts every timestamp into a dynamic player-interaction graph snapshot $G_t = (V_t, E_t)$, learns clip-level spatiotemporal representations via self-supervised contrastive learning (NT-Xent), discovers recurring tactical patterns through unsupervised clustering, and renders both geometric cluster diagnostics and animated pitch GIFs of representative sequences.

---

## Table of Contents

1. [Research Context & Scope](#1-research-context--scope)
2. [How the Pipeline Works (End-to-End Methodology)](#2-how-the-pipeline-works-end-to-end-methodology)
   - [2.1 Real-World Data Acquisition (`download_real_data.py`)](#21-real-world-data-acquisition-download_real_datapy)
   - [2.2 Data Loading, Validation & Kinematics (`src/data/`)](#22-data-loading-validation--kinematics-srcdata)
   - [2.3 Dynamic Graph Construction (`src/graph/`)](#23-dynamic-graph-construction-srcgraph)
   - [2.4 Spatiotemporal Graph Neural Network (`src/models/`)](#24-spatiotemporal-graph-neural-network-srcmodels)
   - [2.5 Self-Supervised Contrastive Learning (`src/training/`)](#25-self-supervised-contrastive-learning-srctraining)
   - [2.6 Unsupervised Clustering, Explainability & Animation (`src/clustering/`, `src/evaluation/`)](#26-unsupervised-clustering-explainability--animation-srcclustering-srcevaluation)
3. [Experimental Results on Metrica Sports Open Data](#3-experimental-results-on-metrica-sports-open-data)
4. [Repository Structure](#4-repository-structure)
5. [Installation & Configuration](#5-installation--configuration)
6. [Usage & Reproducibility](#6-usage--reproducibility)
7. [Unit Tests](#7-unit-tests)
8. [Design Choices, Assumptions & Current Limitations](#8-design-choices-assumptions--current-limitations)

---

## 1. Research Context & Scope

Open-play football involves continuously shifting spatial relationships among 22 players and the ball. Related research directions in tactical modelling include:

- **TacticAI**: Graph-based modelling for structured corner-kick situations.
- **Tactiformer**: Transformer-based spatial and temporal attention for player dynamics.
- **StratGaze**: Segment-level reasoning and motif discovery for recurring tactical patterns.

This project provides an experimental framework to investigate whether **explicitly modelling time-varying player-to-player interaction graphs** ($G_1, G_2, \dots, G_T$) combined with **temporal sequence encoding** and **self-supervised contrastive learning** produces meaningful clip-level representations for unsupervised tactical grouping. Rather than assuming semantic labels (e.g., "high press" or "low block") or claiming superiority over existing approaches, the pipeline emphasizes clean engineering, zero match-leakage evaluation, geometric explainability, and visual inspection via animated representative clips.

---

## 2. How the Pipeline Works (End-to-End Methodology)

```text
Metrica Sports Open Tracking (25 Hz Home + Away CSVs)
        │  [scripts/download_real_data.py]
        ▼
Standardized Tracking CSV  (data/raw/real_metrica_tracking.csv)
  • 2 matches, 120 clips (10s @ 2.0 Hz), 55,440 player observations
        │  [scripts/preprocess.py  ->  src/data/loader.py, src/data/preprocessing.py]
        ▼
Cleaned Kinematic Sequences (data/processed/processed_tracking.csv)
  • Chronological sorting, finite-diff velocity (vx, vy, speed) & acceleration
  • Binary team encoding, ball distance, validation & preprocessing report
        │  [scripts/build_graphs.py  ->  src/graph/graph_builder.py, graph_utils.py]
        ▼
Dynamic Graph Sequences     (data/processed/graphs/graph_dataset.pt)
  • Per-timestamp PyG Data snapshots G_t = (V_t, E_t)
  • Node features X_t ∈ R^{N×7}, k-NN edges (k=5, no self-loops)
  • Edge features E_t ∈ R^{E×6}, Gaussian proximity edge weights
        │  [scripts/train.py  ->  src/models/stgnn.py, src/training/trainer.py]
        ▼
Trained ST-GNN Encoder      (outputs/checkpoints/best_model.pt)
  • Match-based split (prevents intra-match data leakage)
  • TacticalGraphAugmentor (2 stochastic views) + NT-Xent loss
  • GATv2 -> Attention Graph Pooling -> Stacked GRU + Temporal Attention -> MLP Head
        │  [scripts/cluster.py  ->  src/clustering/embedding_extractor.py, clusterer.py]
        ▼
Embeddings & Clusters       (outputs/embeddings/, outputs/clusters/)
  • 128-D clip embeddings (z_clip) clustered with K-Means (k=4) or DBSCAN
  • Centroid distances, cosine similarities & top-5 representative clips/cluster
        │  [scripts/evaluate.py & scripts/animate_clusters.py  ->  src/evaluation/]
        ▼
Metrics, Explainability, Plots & Animated GIFs (outputs/reports/, outputs/plots/)
  • Silhouette, Davies-Bouldin, Calinski-Harabasz
  • Spatial spread, speed & opponent proximity report
  • Loss curve, PCA/t-SNE projections, pitch snapshots & looping cluster GIFs
```

### 2.1 Real-World Data Acquisition (`download_real_data.py`)

We eliminated all synthetic data generation and grounded the pipeline directly in real professional match tracking from the **Metrica Sports Open Data** repository (`Sample_Game_1` and `Sample_Game_2`):

1. **Multi-header Parsing (`parse_metrica_csv`)**: Metrica raw tracking files use a 3-row hierarchical header (`Team`, `Jersey Number`, `Coordinate Type`) and wide column pairs `(x, y)` sampled at 25 Hz. The parser reconstructs standardized `{Team}_{Jersey}_x/y` and `Ball_x/y` columns.
2. **Stream Alignment (`download_metrica_game`)**: Home and Away CSV streams (up to 60,000 frames per game via `--nrows`) are inner-joined on `["Period", "Frame", "Time [s]"]` with duplicate ball columns removed.
3. **Active-Play Filtering & Clip Segmentation (`convert_metrica_to_long_clips`)**:
   - Clips are strided evenly across each match timeline (`max_clips=60` per match, `clip_duration_sec=10.0`, `sampling_fps=2.0`, yielding 21 snapshots at 0.5s intervals per clip).
   - Dead-ball or stoppage windows where fewer than 14 players have $>70\%$ valid coordinate coverage are discarded.
   - Wide rows are melted into long-format records with `match_id`, `clip_id`, relative `timestamp`, `player_id`, `team_id`, `x`, `y`, `player_role` (heuristic GK detection on jerseys `11`/`25`), `jersey_number`, `ball_x`, and `ball_y`.

### 2.2 Data Loading, Validation & Kinematics (`src/data/`)

- **Schema-Agnostic Loading (`TrackingDataLoader`)**: Supports both `.csv` and `.json` (list or `{"records": [...]}`), remapping arbitrary column names to the internal schema via `dataset.column_mapping` in `configs/config.yaml` and enforcing the 7 required fields (`match_id`, `clip_id`, `timestamp`, `player_id`, `team_id`, `x`, `y`).
- **Cleaning & Chronological Ordering (`TrackingPreprocessor`)**:
  - Coerces numeric fields, drops rows with missing required values or negative timestamps, and sorts records by `(match_id, clip_id, player_id, timestamp)` so player identities remain aligned across consecutive frames.
  - Supports unit normalization (`[0, 1]`) when raw coordinates are in pitch meters; for Metrica data (already normalized to `[0, 1]`), `normalize_to_unit: false` preserves native coordinates.
- **Kinematic Derivatives**:
  - Computes finite-difference velocities $v_x = \Delta x / \Delta t$ and $v_y = \Delta y / \Delta t$ strictly where $10^{-4} < \Delta t \le 2.0\text{ s}$ (avoiding spurious derivatives across long missing tracking intervals), plus scalar speed $\sqrt{v_x^2 + v_y^2}$ clipped at `max_velocity_threshold`.
  - Optionally computes accelerations $(a_x, a_y, \|\mathbf{a}\|)$.
  - Encodes `team_id` into binary `team_encoded` $\in \{0, 1\}$ and calculates Euclidean `dist_to_ball` from normalized player and ball coordinates (defaulting to `0.0` when ball coordinates are missing).
  - Filters out clips with fewer than `min_clip_frames` unique timestamps and exports `preprocessing_report.{txt,json}`.

### 2.3 Dynamic Graph Construction (`src/graph/`)

Independent of the neural model, `DynamicGraphBuilder` transforms each frame of a clip into a PyTorch Geometric `Data` snapshot $G_t = (V_t, E_t)$:

- **Nodes ($V_t$)**: Each detected player at timestamp $t$ is a node with a 7-dimensional feature vector $X_t \in \mathbb{R}^{N \times 7}$:
  $$[\text{norm\_x},\ \text{norm\_y},\ v_x,\ v_y,\ \text{speed},\ \text{team\_encoded},\ \text{dist\_to\_ball}]$$
  (`dist_to_ball` is omitted if `include_ball_features: false`).
- **Edges ($E_t$)**: Constructed dynamically at every timestamp without self-loops:
  - **k-NN (`construction_method: "knn"`, default $k=5$)**: Connects each player to their $k$ spatially closest players ($\text{effective\_k} = \min(k, N - 1)$).
  - **Distance Threshold (`construction_method: "distance"`)**: Connects pairs within Euclidean distance $\le$ `distance_threshold`.
- **Edge Features & Weights**:
  - 6-dimensional edge attributes for directed edge $(u \to v)$:
    $$[\|\mathbf{p}_v - \mathbf{p}_u\|,\ (x_v - x_u),\ (y_v - y_u),\ (v_{x,v} - v_{x,u}),\ (v_{y,v} - v_{y,u}),\ \mathbb{I}(\text{team}_u = \text{team}_v)]$$
  - Spatial proximity edge weights: Gaussian kernel $\exp\!\left(-d^2 / (2\sigma^2 + 10^{-6})\right)$ with $\sigma = 0.15$ (or inverse distance $1 / (1 + d)$).
- **Sequence Output**: Clips are stored as ordered lists `[Data_1, ..., Data_T]` in `data/processed/graphs/graph_dataset.pt`.

### 2.4 Spatiotemporal Graph Neural Network (`src/models/`)

`SpatioTemporalGNN` processes variable-length sequences of variable-node dynamic graphs through four stages:

1. **Stage 1 — Spatial Graph Encoder (`SpatialGraphEncoder`)**:
   - Default **`GAT`** mode: 2 stacked `GATv2Conv` layers (`hidden_dim=64`, `heads=4`, `edge_dim=6`, `concat=True`, `dropout=0.1`), each followed by `LayerNorm`, `ELU`, and dropout. Edge attributes directly modulate attention coefficients between interacting players.
   - Optional **`GraphSAGE`** mode: 2 stacked `SAGEConv` layers with `LayerNorm`, `ReLU`, and dropout.
2. **Stage 2 — Graph-Level Pooling (`GraphPooling`)**:
   - Aggregates node embeddings $H_t \in \mathbb{R}^{N \times 64}$ into a fixed-size frame embedding $z_t \in \mathbb{R}^{64}$ regardless of player count $N$.
   - Default **`attention`** pooling learns soft node attention weights via a `Linear(64, 32) -> Tanh -> Linear(32, 1)` scoring MLP + `softmax`; **`mean`** pooling is also supported.
3. **Stage 3 — Temporal Sequence Encoder (`TemporalGRUEncoder`)**:
   - Stacks snapshot vectors into $[1, T, 64]$ and passes them through a 2-layer GRU (`hidden_dim=128`, `dropout=0.1`, configurable `bidirectional`).
   - Aggregates all temporal hidden states via a learned temporal self-attention mechanism (`Linear -> Tanh -> Linear` + `softmax` over $T$) to produce the clip representation $z_{\text{clip}} \in \mathbb{R}^{128}$.
4. **Stage 4 — Contrastive Projection Head (`ProjectionHead`)**:
   - A 2-layer MLP (`Linear(128, 128) -> LayerNorm -> ReLU -> Linear(128, 64)`) followed by $\ell_2$ normalization onto the unit hypersphere (`z_proj` $\in \mathbb{R}^{64}$) for contrastive optimization.

### 2.5 Self-Supervised Contrastive Learning (`src/training/`)

- **Leakage-Free Match Split (`split_by_match`)**: Clips are partitioned strictly by `match_id` (`train_ratio=0.8`, ensuring at least 1 match is held out for validation when $\ge 2$ matches exist). In the 2-match Metrica dataset, `metrica_game1` (60 clips) and `metrica_game2` (60 clips) are separated into disjoint train and validation sets so the encoder cannot memorize match-specific artifacts.
- **Tactical-Preserving Augmentations (`TacticalGraphAugmentor`)**: Generates two stochastic views $(V_1, V_2)$ per clip while preserving player identities, team encodings, and edge connectivity:
  - Gaussian coordinate perturbation on `(x, y)` ($\sigma = 0.015$, clamped to $[0, 1]$) and proportional perturbation on edge displacement/distance attributes.
  - Random masking of kinematic columns `(vx, vy, speed)` ($p = 0.10$).
  - Contiguous temporal cropping retaining at least `85%` of frames, plus random individual timestamp dropout ($p = 0.05$).
- **Objective & Optimization (`STGNNTrainer`, `NTXentLoss`)**:
  - Minimizes **NT-Xent** cross-entropy loss ($\tau = 0.1$) across the $2B$ projected view vectors in each batch (`batch_size=16`).
  - Trained with `AdamW` (`lr=0.001`, `weight_decay=1e-4`), gradient norm clipping (`1.0`), and early stopping (`patience=10`), saving `best_model.pt` (lowest validation loss), `last_model.pt`, and `training_history.json`.

### 2.6 Unsupervised Clustering, Explainability & Animation (`src/clustering/`, `src/evaluation/`)

- **Embedding Extraction (`EmbeddingExtractor`)**: Runs inference over all clips using the best checkpoint and saves the 128-dimensional `z_clip` vectors to `outputs/embeddings/clip_embeddings.npy` alongside `clip_metadata.csv`.
- **Clustering (`TacticalClusterer`)**:
  - Supports **K-Means** (`num_clusters=4`, `n_init=10`) and **DBSCAN** (`dbscan_eps=0.6`, `dbscan_min_samples=3`).
  - Computes cluster sizes, percentages, mean Euclidean distance to centroid, mean within-cluster cosine similarity, and ranks the top-5 clips closest to each centroid (`cluster_assignments.csv`, `cluster_analysis.json`, `cluster_summary.txt`).
  - Deliberately avoids assigning automatic semantic labels to clusters.
- **Metrics & Spatial Explainability (`metrics.py`, `TacticalExplainer`)**:
  - Computes intrinsic clustering quality: **Silhouette Score**, **Davies-Bouldin Index**, and **Calinski-Harabasz Index**.
  - Compares clusters across kinematic/geometric indicators: mean speed, nearest-opponent proximity, team longitudinal (`X`) and lateral (`Y`) spreads, and inter-team centroid separation (`tactical_explainability_report.{txt,json}`).
- **Visualisations & Cluster Animations (`visualisation.py`, `scripts/animate_clusters.py`)**:
  - Generates training/validation loss curves, cluster distribution bars, PCA and t-SNE 2D projections, and middle-frame representative pitch snapshots (`representative_pitch_cluster_*.png`).
  - `scripts/animate_clusters.py` renders every timestamp snapshot (`21` frames per clip) of each cluster's top representative clip—displaying Team A (blue), Team B (red), dynamic k-NN interaction edges weighted by proximity, velocity arrows, timestamp, and progress bar—and stitches them via Pillow into continuously looping GIFs (`outputs/plots/cluster_animation_cluster_*.gif`).

---

## 3. Experimental Results on Metrica Sports Open Data

All figures below come from the unified pipeline run saved in `outputs/` on the downloaded Metrica dataset (`data/raw/real_metrica_tracking.csv`).

### Dataset & Graph Summary
| Metric | Observed Value | Source |
|---|---|---|
| Matches / Clips | **2 matches**, **120 clips** (60 per match) | `outputs/reports/preprocessing_report.json` |
| Player Observations | **55,440 valid records** (0 invalid removed, 0 clips dropped) | `outputs/reports/preprocessing_report.json` |
| Unique Players / Timestamps | **23 unique player IDs**, **21 timestamps/clip** (0.0s–10.0s @ 2 Hz) | `outputs/reports/preprocessing_report.json` |
| Dynamic Graph Dataset | **120 clips**, **2,520 snapshots** (22 nodes, 110 edges/snapshot) | `data/processed/graphs/graph_dataset.pt` |
| Extracted Embeddings | Shape `(120, 128)` (`z_clip` representation) | `outputs/embeddings/clip_embeddings.npy` |

> Note: In `preprocessing_report.json`, `ball_x` / `ball_y` have `21,450` missing entries during out-of-play/untracked frames; these are handled by setting `dist_to_ball` to `0.0` where missing without dropping player tracking frames.

### Contrastive Training Summary
- **Epochs executed**: 23 epochs (early stopping triggered with `patience=10` after Epoch 13).
- **Initial loss (Epoch 1)**: Train `2.4716` | Val `1.7053`
- **Best checkpoint (`outputs/checkpoints/best_model.pt`)**: **Epoch 13** — Val Loss **`0.7343`**, Train Loss `0.6168`
- **Final epoch (Epoch 23)**: Train Loss `0.3496` | Val Loss `1.0416`

### Clustering Quality & Cluster Breakdown (K-Means, $k = 4$)
- **Silhouette Score**: **`0.3118`**
- **Davies-Bouldin Index**: **`1.0176`**
- **Calinski-Harabasz Index**: **`71.2988`**

| Cluster | Clips (%) | Cosine Sim | Mean Centroid Dist | Top Representative Clip | Mean Speed (coord/s) | Opp Dist | Team A Spread (X / Y) | Inter-Team Dist |
|---|---|---|---|---|---|---|---|---|
| `cluster_0` | 26 (21.7%) | 0.8962 | 1.1526 | `metrica_game1_clip_023` | 0.018 | 0.090 | 0.54 / 0.67 | 0.125 |
| `cluster_1` | 31 (25.8%) | 0.8808 | 0.9992 | `metrica_game2_clip_052` | 0.023 | 0.104 | 0.62 / 0.76 | 0.135 |
| `cluster_2` | 29 (24.2%) | 0.9152 | 0.9338 | `metrica_game1_clip_001` | 0.027 | 0.100 | 0.60 / 0.76 | 0.128 |
| `cluster_3` | 34 (28.3%) | 0.8710 | 1.1204 | `metrica_game2_clip_059` | 0.013 | 0.100 | 0.54 / 0.62 | 0.134 |

*(Values above are recorded in `outputs/clusters/cluster_summary.txt`, `outputs/reports/clustering_evaluation_metrics.json`, and `outputs/reports/tactical_explainability_report.json`. Because Metrica tracking coordinates are normalized to `[0, 1]`, speeds and distances reported by `TacticalExplainer` are in normalized pitch units rather than meters.)*

---

## 4. Repository Structure

```text
researchproject/
├── configs/
│   └── config.yaml                         # Master pipeline & hyperparameter config
├── cv_pipeline/                            # Broadcast/tactical video -> Metrica CSV extraction pipeline
│   ├── tracking/                           # Pass 1: player/ball/pitch trackers & SigLIP team assigner
│   ├── geometry/                           # Homography, camera motion, ball interpolation & smoothing
│   ├── analytics/                          # Metric possession & speed/distance estimation
│   ├── io/                                 # Stub cache & 25-column Metrica-style CSV exporter
│   ├── visualization/                      # Annotated video renderer & pitch occupancy heatmaps
│   ├── notebooks/                          # Reference Colab notebook (football_ai.ipynb)
│   ├── tests/                              # Pass-2 & CSV pipeline tests
│   ├── config.py                           # Environment-configurable CV pipeline settings
│   ├── pipeline.py                         # Two-pass orchestration & CLI parser
│   ├── main.py                             # Standalone CLI entrypoint
│   └── README.md                           # CV pipeline documentation
├── data/
│   ├── raw/
│   │   └── real_metrica_tracking.csv       # Standardized Metrica tracking dataset
│   └── processed/
│       ├── processed_tracking.csv          # Cleaned data with kinematics
│       └── graphs/
│           └── graph_dataset.pt            # Serialized PyG dynamic graph sequences
├── outputs/
│   ├── checkpoints/                        # best_model.pt, last_model.pt, training_history.json
│   ├── embeddings/                         # clip_embeddings.npy, clip_metadata.csv
│   ├── clusters/                           # cluster_assignments.csv, cluster_analysis.json, cluster_summary.txt
│   ├── plots/                              # loss_curve.png, PCA/t-SNE, cluster_distribution.png,
│   │                                       # representative_pitch_cluster_*.png, cluster_animation_cluster_*.gif
│   └── reports/                            # preprocessing_report.*, clustering_evaluation_metrics.json,
│                                           # tactical_explainability_report.*
├── scripts/
│   ├── download_real_data.py               # Download & segment Metrica Sports open matches
│   ├── inspect_dataset.py                  # Verify CSV/JSON schema against column_mapping
│   ├── preprocess.py                       # Step 1: cleaning, normalization, kinematics
│   ├── build_graphs.py                     # Step 2: construct PyG dynamic graph sequences
│   ├── train.py                            # Step 3: self-supervised ST-GNN contrastive training
│   ├── cluster.py                          # Step 4: embedding extraction & clustering
│   ├── evaluate.py                         # Step 5: cluster metrics, explainability, static pitch plots
│   └── animate_clusters.py                 # Step 6: render looping GIFs of representative clips
├── src/
│   ├── clustering/
│   │   ├── clusterer.py                    # K-Means & DBSCAN clustering + centroid analysis
│   │   └── embedding_extractor.py          # Batched/clip embedding extraction
│   ├── data/
│   │   ├── dataset.py                      # PyTorch Dataset, collate fn, match-based splitting
│   │   ├── loader.py                       # Configurable CSV/JSON tracking loader
│   │   └── preprocessing.py                # Validation, kinematics & preprocessing reporting
│   ├── evaluation/
│   │   ├── metrics.py                      # Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI/NMI
│   │   ├── tactical_explainability.py      # Cluster-wise spatial & kinematic comparison
│   │   └── visualisation.py                # Loss curves, distributions, PCA/t-SNE, pitch graphs
│   ├── graph/
│   │   ├── graph_builder.py                # DynamicGraphBuilder (snapshots & sequences)
│   │   └── graph_utils.py                  # Pairwise distances, k-NN/radius edges, edge attrs & weights
│   ├── models/
│   │   ├── spatial_encoder.py              # GATv2 / GraphSAGE spatial message passing
│   │   ├── temporal_encoder.py             # Attention/Mean GraphPooling & TemporalGRUEncoder
│   │   ├── projection_head.py              # L2-normalized 2-layer MLP projection head
│   │   └── stgnn.py                        # End-to-end SpatioTemporalGNN
│   ├── training/
│   │   ├── augmentations.py                # Tactical-preserving graph & sequence augmentations
│   │   ├── contrastive_loss.py             # NT-Xent contrastive loss
│   │   └── trainer.py                      # Contrastive training loop, early stopping, checkpoints
│   └── utils/
│       ├── config.py                       # YAML loader with dot-attribute access
│       ├── logger.py                       # Structured console logger
│       └── seed.py                         # Deterministic seeding across Python, NumPy, PyTorch
├── tests/
│   ├── test_preprocessing.py               # Loader, validation & kinematic tests
│   ├── test_graph_builder.py               # k-NN, distance edges & snapshot sequence tests
│   ├── test_models.py                      # Spatial encoder, pooling, GRU & ST-GNN shape tests
│   └── test_clustering_metrics.py          # Clustering & unsupervised metric tests
├── main.py                                 # Unified CLI entry point (download -> evaluate)
└── requirements.txt                        # Core Python dependencies
```

---

## 5. Installation & Configuration

### Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch (CPU wheel shown; swap URL for CUDA if using a GPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install requests pillow
```

*(Note: `requests` is used by `scripts/download_real_data.py`, and `Pillow` is used by `scripts/animate_clusters.py` alongside `matplotlib`.)*

### Using Custom Tracking Datasets (CSV or JSON)

1. Point `dataset.file_path` and `dataset.file_format` (`csv` or `json`) in `configs/config.yaml` to your dataset, and map your schema under `dataset.column_mapping`:
   ```yaml
   dataset:
     file_format: "csv"
     file_path: "data/raw/my_tracking.csv"
     column_mapping:
       match_id: "GameId"
       clip_id: "SequenceId"
       timestamp: "Time"
       player_id: "PlayerTrackingId"
       team_id: "Team"
       x: "X_Pos"
       y: "Y_Pos"
   ```
2. If your dataset uses pitch meters (e.g., `[0, 105]` $\times$ `[0, 68]` or `[-52.5, 52.5]` $\times$ `[-34, 34]`), set `dataset.pitch.normalize_to_unit: true` and update `x_min`, `x_max`, `y_min`, `y_max` accordingly. For pre-normalized `[0, 1]` datasets like Metrica, keep `normalize_to_unit: false`.
3. Validate the schema before processing:
   ```bash
   .venv/bin/python scripts/inspect_dataset.py --config configs/config.yaml
   ```

---

## 6. Usage & Reproducibility

### Option A: Unified CLI (`main.py`)

```bash
# Download Metrica tracking data (if not already present)
.venv/bin/python main.py --config configs/config.yaml --step download

# Run preprocessing -> graph building -> training -> clustering -> evaluation
.venv/bin/python main.py --config configs/config.yaml --step all

# Generate looping animated GIFs for each cluster's top representative clip
.venv/bin/python scripts/animate_clusters.py --config configs/config.yaml --fps 4 --dpi 120
```

Available `--step` options in `main.py`: `all`, `inspect`, `download`, `preprocess`, `build_graphs`, `train`, `cluster`, `evaluate`.

### Option B: Stage-by-Stage Execution

```bash
# 0. (Optional) Re-download and segment real Metrica Sports matches
.venv/bin/python scripts/download_real_data.py --matches 2 --clips_per_match 60 --duration 10.0 --fps 2.0

# 1. Preprocess raw tracking data & compute kinematics
.venv/bin/python scripts/preprocess.py --config configs/config.yaml

# 2. Construct dynamic PyTorch Geometric graph sequences
.venv/bin/python scripts/build_graphs.py --config configs/config.yaml

# 3. Train ST-GNN with self-supervised NT-Xent contrastive learning
.venv/bin/python scripts/train.py --config configs/config.yaml

# 4. Extract clip embeddings and run unsupervised clustering
.venv/bin/python scripts/cluster.py --config configs/config.yaml

# 5. Compute evaluation metrics, spatial explainability & static pitch snapshots
.venv/bin/python scripts/evaluate.py --config configs/config.yaml

# 6. Render animated GIFs of representative clips (tune --fps and --dpi as needed)
.venv/bin/python scripts/animate_clusters.py --config configs/config.yaml --fps 4 --dpi 120
```

---

## 7. Unit Tests

Run the test suite covering preprocessing, graph construction, neural modules, and clustering metrics:

```bash
.venv/bin/pytest tests/ -v
```

Latest verification status: **13 passed** across `tests/test_preprocessing.py`, `tests/test_graph_builder.py`, `tests/test_models.py`, and `tests/test_clustering_metrics.py`.

---

## 8. Design Choices, Assumptions & Current Limitations

1. **Normalized vs. Metric Units**: Because Metrica coordinates lie in `[0, 1]`, velocities in `processed_tracking.csv` and spatial metrics in `TacticalExplainer` are expressed in normalized pitch units/second unless raw metric coordinates are provided. Similarly, `max_velocity_threshold: 12.5` is tuned for meter-scale datasets and acts as a loose upper bound on normalized data.
2. **Player-Only Homogeneous Graphs**: Each snapshot $G_t$ contains player nodes (`V_t`), while ball proximity enters as a scalar node feature (`dist_to_ball`). Extending `DynamicGraphBuilder` to store an explicit ball node (heterogeneous graph) or attaching `ball_pos` to `Data` snapshots (so `animate_clusters.py` also renders the ball marker) is a straightforward future extension.
3. **Finite-Difference Kinematics**: Velocities and accelerations are computed via backward finite differences over consecutive valid observations ($\Delta t \le 2.0\text{ s}$) without interpolation across long gaps or smoothing filters.
4. **Sequential Clip Encoding**: `SpatioTemporalGNN.encode_clip` encodes each clip's snapshot sequence iteratively to cleanly support variable player counts and variable sequence lengths across clips.
5. **No Automatic Tactical Labelling**: Clusters capture spatiotemporal structural similarity in the learned latent space; tactical meaning should be assigned only after inspecting the representative clips (e.g., via `outputs/plots/cluster_animation_cluster_*.gif`).
