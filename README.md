# Automated Football Tactical Analysis Using Dynamic Graph Neural Networks

An end-to-end, modular, and reproducible research pipeline for open-play football tactical analysis. The system processes raw tracking data, constructs spatial dynamic graph snapshots at each timestamp, learns spatiotemporal representations via self-supervised contrastive learning, and performs unsupervised tactical clustering to discover recurring football tactical behaviours.

---

## 1. Research Context & Architecture

This repository investigates dynamic graph representation learning for open-play football situations, extending concepts from graph modelling (TacticAI), spatiotemporal transformers (Tactiformer), and segment-level motif discovery (StratGaze).

### End-to-End Information Flow

```
Raw Tracking Data (CSV / JSON)
            │
            ▼
┌────────────────────────────────────────┐
│  Data Preprocessing & Kinematics       │
│  - Coordinate Normalisation [0, 1]     │
│  - Velocity (vx, vy) & Speed           │
│  - Acceleration (ax, ay) & Ball Dist   │
│  - Chronological Sorting & Validation  │
└────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────┐
│  Dynamic Graph Construction            │
│  - Snapshots G_t = (V_t, E_t)          │
│  - Node Features X_t: 7 dimensions     │
│  - Edges: k-NN (k=5) or Distance-based │
│  - Spatial Proximity Weights (Gaussian)│
└────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────┐
│  Spatiotemporal GNN (ST-GNN)           │
│  - Stage 1: Spatial GNN (GATv2 / SAGE) │
│  - Stage 2: Attention Graph Pooling    │
│  - Stage 3: Temporal GRU Sequence Model│
│  - Stage 4: Projection Head (MLP)      │
└────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────┐
│  Self-Supervised Contrastive Training  │
│  - Domain-Aware Tactical Augmentations │
│  - NT-Xent Multi-View Contrastive Loss │
│  - Match-based Data Splitting (No Leak)│
└────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────┐
│  Unsupervised Tactical Clustering      │
│  - K-Means & DBSCAN Clustering         │
│  - Centroid Analysis & Nearest Clips   │
│  - Silhouette, Davies-Bouldin, CH-Idx  │
│  - Pitch Visualisations & Explainers   │
└────────────────────────────────────────┘
```

---

## 2. Project Directory Structure

```
football-tactical-analysis/
│
├── configs/
│   └── config.yaml               # Master experiment configuration & hyperparameters
│
├── data/
│   ├── raw/                      # Target directory for custom user tracking data
│   └── processed/                # Normalized tracking data and kinematics
│       └── graphs/               # Serialized PyTorch Geometric graph sequences
│
├── src/
│   ├── data/
│   │   ├── loader.py             # Configurable CSV/JSON tracking data loader
│   │   ├── preprocessing.py      # Normalization, validation, velocity, report
│   │   └── dataset.py            # PyTorch Dataset and match-based splitting
│   │
│   ├── graph/
│   │   ├── graph_utils.py        # Pairwise distance, k-NN, edge features
│   │   └── graph_builder.py      # Dynamic snapshot & sequence builder
│   │
│   ├── models/
│   │   ├── spatial_encoder.py    # GATv2 and GraphSAGE message passing
│   │   ├── temporal_encoder.py   # Attention pooling & GRU temporal model
│   │   ├── projection_head.py    # L2-normalized MLP projection head
│   │   └── stgnn.py              # Unified SpatioTemporalGNN model
│   │
│   ├── training/
│   │   ├── augmentations.py      # Coordinate noise, masking, temporal cropping
│   │   ├── contrastive_loss.py   # NT-Xent contrastive loss function
│   │   └── trainer.py            # Training loop, early stopping, checkpointing
│   │
│   ├── clustering/
│   │   ├── embedding_extractor.py # Inference and clip representation extractor
│   │   └── clusterer.py          # K-Means, DBSCAN, centroids, representative clips
│   │
│   ├── evaluation/
│   │   ├── metrics.py            # Silhouette, Davies-Bouldin, Calinski-Harabasz
│   │   ├── visualisation.py      # Loss curves, t-SNE/PCA, pitch snapshot plots
│   │   └── tactical_explainability.py # Spatial metrics across clusters
│   │
│   └── utils/
│       ├── config.py             # Config loader with attribute dot-access
│       ├── seed.py               # Deterministic random seed controller
│       └── logger.py             # Formatted logging utility
│
├── scripts/
│   ├── download_real_data.py     # Download & format real-world tracking matches
│   ├── inspect_dataset.py        # Inspect schema & verify column mappings
│   ├── preprocess.py             # Run data cleaning and kinematics extraction
│   ├── build_graphs.py           # Build and serialize dynamic graph snapshots
│   ├── train.py                  # Train ST-GNN with contrastive learning
│   ├── cluster.py                # Extract embeddings and run clustering
│   └── evaluate.py               # Compute metrics and generate explainability reports
│
├── outputs/
│   ├── checkpoints/              # Best and last model weights (.pt)
│   ├── embeddings/               # Extracted clip representations (.npy)
│   ├── clusters/                 # Cluster assignments and summary reports
│   ├── plots/                    # Loss curves, PCA/t-SNE, pitch graphs
│   └── reports/                  # Preprocessing and explainability reports
│
├── tests/
│   ├── test_preprocessing.py     # Unit tests for loading and kinematics
│   ├── test_graph_builder.py     # Unit tests for k-NN and snapshot construction
│   ├── test_models.py            # Unit tests for GNN, pooling, and ST-GNN
│   └── test_clustering_metrics.py# Unit tests for clustering and validation
│
├── requirements.txt              # Environment dependencies
├── README.md                     # Documentation and execution guide
└── main.py                       # Unified command-line entry point
```

---

## 3. Installation & Setup

### Prerequisites
- Python 3.10+
- Linux (x86_64) or macOS

### Virtual Environment Setup
```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install CPU PyTorch and scientific dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric pandas scikit-learn matplotlib seaborn pyyaml scipy pytest tqdm
```
*(If running on a CUDA GPU machine, replace the PyTorch installation with standard CUDA-enabled PyTorch).*

---

## 4. Real-World Tracking Data & Placement

### Available Open Datasets
The pipeline is compatible with leading real-world football tracking datasets:
1. **Metrica Sports Open Tracking Data**:
   - High-resolution (25 fps) optical tracking for full 90-minute professional matches (Sample Game 1, Sample Game 2, Sample Game 3).
   - Tracks all 22 outfield players, goalkeepers, and ball position in normalized pitch coordinates.
2. **SkillCorner Open Data**:
   - Broadcast camera tracking data across European leagues (10 fps extrapolated format with match intelligence and tactical phases of play).
3. **SoccerNet Tracking / DFL Open Data**:
   - Multi-object tracking benchmarks and broadcast tracking feeds.

### Automated Real-World Data Downloader
We provide an automated script to fetch and format real matches directly from Metrica Sports:
```bash
python3 scripts/download_real_data.py --matches 2 --clips_per_match 15 --duration 10.0 --fps 2.0
```
This fetches Game 1 and Game 2, aligns home/away player trajectories and ball tracking, and segments the match into standard clips saved at `data/raw/real_metrica_tracking.csv`.

To run the pipeline on this real-world data:
```bash
python3 main.py --config configs/config_real_metrica.yaml --step all
```

### Minimum Required Fields
Every record must represent a single player detected at a single timestamp:
- `match_id`: Unique match identifier (used for non-leaking train/val splitting).
- `clip_id`: Identifier for the tactical sequence.
- `timestamp`: Float seconds (or integer `frame_id`).
- `player_id`: Player tracking identifier.
- `team_id`: Team identifier (string or integer).
- `x`: Longitudinal coordinate on pitch.
- `y`: Lateral coordinate on pitch.

Optional fields:
- `player_role` (`GK`, `DF`, `MF`, `FW`)
- `jersey_number`
- `ball_x`, `ball_y`
- `possession_team`

### Modifying Column Mappings
Open `configs/config.yaml` and update the `dataset.column_mapping` dictionary to match your dataset:
```yaml
dataset:
  file_path: "data/raw/my_match_tracking.csv"
  file_format: "csv"
  is_synthetic: false
  column_mapping:
    match_id: "GameId"
    clip_id: "SequenceId"
    timestamp: "Time"
    player_id: "PlayerTrackingId"
    team_id: "Team"
    x: "X_Pos"
    y: "Y_Pos"
```

Verify your file anytime before running the pipeline:
```bash
python3 scripts/inspect_dataset.py --file data/raw/my_match_tracking.csv
```

---

## 5. Execution Commands

### Complete End-to-End Run
Run the full pipeline (from preprocessing to evaluation) in a single command:
```bash
python3 main.py --step all
```

### Stage-by-Stage Execution

#### Step 1: Preprocess Tracking Data
Loads raw data, validates timestamps, computes velocity ($v_x, v_y, \text{speed}$) and acceleration, scales coordinates, and generates `outputs/reports/preprocessing_report.txt`.
```bash
python3 scripts/preprocess.py
```

#### Step 2: Construct Dynamic Graph Snapshots
Converts every frame into a graph snapshot $G_t = (V_t, E_t)$ using $k$-NN ($k=5$) or distance thresholding, computes edge features, and serializes the dynamic sequence to `data/processed/graphs/graph_dataset.pt`.
```bash
python3 scripts/build_graphs.py
```

#### Step 3: Train Spatiotemporal GNN
Trains the ST-GNN with self-supervised contrastive learning (NT-Xent loss) using domain-preserving tactical augmentations. Splits clips by `match_id` to strictly prevent data leakage.
```bash
python3 scripts/train.py
```

#### Step 4: Extract Tactical Embeddings & Cluster
Extracts fixed-dimensional clip embeddings and performs unsupervised clustering (K-Means or DBSCAN).
```bash
python3 scripts/cluster.py
```

#### Step 5: Evaluate & Explain Clusters
Calculates unsupervised metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz), outputs geometric explainability comparisons across clusters, and renders pitch dynamic graphs for representative clips.
```bash
python3 scripts/evaluate.py
```

---

## 6. Running Unit Tests
Execute the full test suite covering data preprocessing, kinematics, graph construction, neural architectures, and clustering:
```bash
pytest tests/ -v
```

---

## 7. Model Architecture & Data Flow

1. **Spatial Graph Encoder**:
   Each snapshot $G_t$ has node feature matrix $X_t \in \mathbb{R}^{N \times 7}$ containing $[x_{norm}, y_{norm}, v_x, v_y, \text{speed}, \text{team}, d_{ball}]$.
   Graph Attention Network (GATv2) layers compute anisotropic attention weights over neighbouring players informed by relative displacement and distance edge features.
2. **Graph-Level Pooling**:
   A parameterized self-attention pooling network computes a weighted combination of node embeddings, producing a fixed-size snapshot representation $z_t \in \mathbb{R}^{D_{gnn}}$ invariant to the number of players present.
3. **Temporal GRU Encoder**:
   A stacked Gated Recurrent Unit (GRU) processes the sequence $[z_1, \dots, z_T]$, capturing the progression of spatial structures over time. A temporal attention layer aggregates hidden states into a single clip representation $z_{clip} \in \mathbb{R}^{D_{temporal}}$.
4. **Projection Head & Contrastive Learning**:
   An MLP projects $z_{clip}$ into an $\ell_2$-normalized hypersphere. The NT-Xent loss optimizes alignment between two stochastically augmented views of the same clip while contrasting against all other clips in the batch.

---

## 8. Limitations and Research Assumptions

1. **Kinematic Derivative Assumptions**: Player velocities and accelerations are calculated via finite numerical differences. If raw tracking data has irregular frame intervals ($\Delta t$), smoothing filters (e.g. Savitzky-Golay) may be beneficial on noisy optical tracking systems.
2. **Pitch Normalisation**: Pitch coordinate ranges assume standard 105m $\times$ 68m dimensions. For non-standard stadium dimensions, adjust `pitch.x_max` and `pitch.y_max` in `configs/config.yaml`.
3. **Graph Homogeneity**: The current graph snapshots represent players as nodes. When high-resolution 3D ball coordinates are available, modelling the ball as a dedicated heterogeneous node or hyperedge can provide richer contextual conditioning.
4. **Unsupervised Semantic Interpretation**: The clusters discovered reflect spatial-temporal geometric similarities. Semantic labels (e.g. "counter-press", "low block") should only be assigned following visual review of the representative clips identified by the system.
