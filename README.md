# NORAN · inductive relation prediction

[Download NORAN.zip](https://github.com/DEEP-PolyU/NORAN/releases/download/project-v1/NORAN.zip) · [Project tutorial](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-learning.html#method-noran) · [Data guide](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-datasets.html#noran) · [Paper](https://doi.org/10.1145/3637528.3671911)

**Task.** Given a head and a tail, rank the relation types that could connect them, including when either entity was absent from training. This is a reconstructed baseline for Zhang et al., [Logical Reasoning with Relation Network for Inductive Knowledge Graph Completion](https://arxiv.org/abs/2406.01140), KDD 2024. The paper's tables report the authors' original results. This package has its own sampling protocol and does not claim exact reproduction.

## Quick start

Open the extracted NORAN directory in a terminal.

All six packages can share one Python 3.14 environment. If you installed the [shared requirements](https://www4.comp.polyu.edu.hk/~xiaohuang/codes/requirements.txt), activate that environment and run `python smoke_test.py` here. To install this package alone, follow the steps below.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
python main.py --help
```

On Windows use `.venv\Scripts\activate` in Command Prompt. The synthetic checks use no external data. To use an NVIDIA GPU, install the matching [PyTorch CUDA wheel](https://pytorch.org/get-started/locally/) and add `--cuda`. CPU is the default.

**Results.** Each line from `main.py` is JSON. The last line reports `best_epoch` and test results for `count`, `MRR`, `Hits@1`, `Hits@3` and `Hits@10`. Higher is better for all four ranking metrics. Training and evaluation use local files only.

## Inputs

Supply `train.txt`, `valid.txt` and `test.txt` in one folder. Each UTF-8 line has **head, relation, tail** separated by tabs, without a header. Identifiers are strings (including leading zeros). The loader builds IDs from file order and accepts previously unseen entities. Relations in validation and test must also occur in the training file. Use the same input files for checkpoint evaluation.

- **WN18RR.** Use the three files linked in the [data guide](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-datasets.html#noran). Save them in `data/wn18rr/`.
- **FB15K-237.** Extract the [Microsoft benchmark](https://www4.comp.polyu.edu.hk/~xiaohuang/codes/datasets/FB15K-237.2.zip) and supply its `Release/` directory, for example `--data-dir data/Release`. The two text co-occurrence files are not needed.
- **NELL-995.** Use the [PathCon copy of the NORAN split](https://github.com/hwwang55/PathCon/tree/55cbf5a11298504018e0cf2c10b3447583773121/data/NELL995). All five SHA-256 checksums match the archived NORAN file records in the [download index](https://www4.comp.polyu.edu.hk/~xiaohuang/codes/manifest.json) under `datasets.nell995-noran`. The split contains 137,465 training, 5,000 validation and 5,000 test facts. The 154,213-fact KBAT benchmark is a different split. The dictionaries are supplied by the authors for reference and are optional for this loader.

  - [train.txt](https://raw.githubusercontent.com/hwwang55/PathCon/55cbf5a11298504018e0cf2c10b3447583773121/data/NELL995/train.txt) — training
  - [valid.txt](https://raw.githubusercontent.com/hwwang55/PathCon/55cbf5a11298504018e0cf2c10b3447583773121/data/NELL995/valid.txt) — validation
  - [test.txt](https://raw.githubusercontent.com/hwwang55/PathCon/55cbf5a11298504018e0cf2c10b3447583773121/data/NELL995/test.txt) — test
  - [entities.dict](https://raw.githubusercontent.com/hwwang55/PathCon/55cbf5a11298504018e0cf2c10b3447583773121/data/NELL995/entities.dict) — optional entity IDs
  - [relations.dict](https://raw.githubusercontent.com/hwwang55/PathCon/55cbf5a11298504018e0cf2c10b3447583773121/data/NELL995/relations.dict) — optional relation IDs

  Example download for NELL-995:

```sh
(
set -e
mkdir -p data/NELL995
base=https://raw.githubusercontent.com/hwwang55/PathCon/55cbf5a11298504018e0cf2c10b3447583773121/data/NELL995
for file in train.txt valid.txt test.txt; do
    curl -fsSL --retry 2 "$base/$file" -o "data/NELL995/$file"
done
python - <<'PYTHON'
from pathlib import Path
from hashlib import sha256
expected = {
    "train.txt": "126968459aeeae42fb60de1e7bab927e80317695f503b04b07f626063e5e4c27",
    "valid.txt": "4a5beb7dadd93b1fcac4259d6c6fc6d7ca70fcb696e4d42b06708ce1e27ebe67",
    "test.txt": "8c407a00ac57f82d3d88a0686cfe83b262517e65abf5414f647298f68642a714",
}
for name, digest in expected.items():
    if sha256((Path("data/NELL995") / name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Checksum mismatch for {name}")
print("Verified the three NELL-995 splits.")
PYTHON
)
```

## Train and evaluate

```sh
python main.py --dataset wn18rr --pretrain-epochs 10 --epoch 5 --seed 42 --checkpoint runs/wn18rr.pt
python main.py --dataset wn18rr --seed 42 --evaluate runs/wn18rr.pt
```

To switch datasets, use `--dataset NELL995` or `--data-dir /path/to/split`. Training saves the model, epoch and settings whenever validation MRR improves. Use a new filename for each run.

Load only trusted checkpoints. Keep the seed, backbone, dimension, holdout and sampling settings unchanged for evaluation. New checkpoints verify entity names as well as relations and encoded triples. Older checkpoints load with a warning because they cannot check entity names.

**Inductive protocol.** Following [§5.1.3](https://arxiv.org/pdf/2406.01140#page=7), sample a fraction of unique test entities and remove incident training facts during optimization. The default `--holdout 0.1` is a reconstruction choice. If removal eliminates a relation, retain the endpoints of its first training fact. Report the resulting holdout and split sizes. Restore removed training edges for validation and test context. Use the full validation file for model selection and score only test facts incident to held-out entities. Set `--holdout 0` to benchmark the supplied splits without further entity removal.

**Filtered ranking.** Score every relation candidate for each ordered pair. Exclude all other known true answers from the candidate ranking. Validation filtering uses the original train and validation files. Test filtering also uses test truths. Mean reciprocal rank averages `1 / rank` over all queries. Hits@k averages the indicator that rank is at most k. Ties receive their average rank. Sampling excludes every fact with the query's ordered pair from its own neighborhood at every hop. Neither validation nor test facts enter the context graph.

**Configuration.** `--backbone GAT` selects graph attention by default. Also available are `GIN` and `GraphSAGE`. The defaults use 100-dimensional embeddings, Adam at 0.005, two hops and three sampled neighbors per endpoint. The default trains with LEIM for ten epochs, freezes the encoders and fits a logistic probe for five epochs. Use `--pretrain-epochs 0` for joint training, or `--pretrain-epochs 0 --mi-weight 0` for the supervised-only ablation. Sampling cost can grow exponentially with depth. To save memory, decrease `--batch-size`, `--neighbor-samples` or `--candidate-chunk`. To reduce CPU overhead for small batches, try `--threads 1`. Record the seed and settings for each run. Identical results across hardware are not guaranteed.

## Optional OGB conversion

The [Stanford OGB](https://ogb.stanford.edu/docs/linkprop/) ZIPs contain positive facts and large arrays of negative candidate entities for a different ranking task. Use the [dataset index](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-datasets.html#noran) to download `biokg.zip` (963,312,546 bytes) or `wikikg-v2.zip` (4,436,357,891 bytes). The site’s checksum list covers locally hosted archives only. Run only on trusted, unmodified OGB archives. Choose a new output directory.

```sh
python export_ogb.py /path/to/biokg.zip data/biokg
python main.py --dataset biokg --batch-size 32 --candidate-chunk 4
python export_ogb.py /path/to/wikikg-v2.zip data/wikikg2
python main.py --dataset wikikg2 --batch-size 32 --candidate-chunk 4
```

The converter reads official BioKG random and WikiKG2 time splits. It namespaces BioKG node identifiers by entity type and exports positive triples only. NORAN's filtered relation metrics are not comparable to the OGB entity-ranking leaderboard. The converter reads each split into CPU memory, including negative arrays, and uses temporary disk space. WikiKG2 contains a split larger than 5 GB before loading. Plan for tens of GB of available RAM, sufficient free disk space, and substantial training time. Start with WN18RR. The offline tests cover both archive layouts. The full Stanford BioKG archive also passed conversion and loading with 4,762,678 training triples, 162,886 validation triples and 162,870 test triples, covering 93,773 entities and 51 relations. WikiKG2 was checked with synthetic data only. Full OGB training has not been run.

## What was reconstructed

This [project edition](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-learning.html#method-noran) draws on the original NORAN implementation (commit `61f3019`) and the [KDD paper](https://arxiv.org/pdf/2406.01140). The upstream root script concerns anomaly detection. Its `src/` training entry uses a context classifier, and its separate information-maximization block is not connected to that training path. This release reconstructs a single training path from those components and the published method.

- `data_loader.py` replaces global loader state with indexed incident triples. It samples a separate bidirectional relation network around each query. A node represents a triple. Links join triples sharing an entity. All relation candidates for one query use the same graph.
- `model.py` encodes ordered triples with a bidirectional LSTM over frozen random entity vectors and trainable relation vectors. Two independent graph encoders implement the inference and logic-evidence roles of sections 4.2–4.3. The edge discriminator scores concatenated edge endpoints and the center embedding. It contrasts matched and shuffled centers with edge-wise Jensen–Shannon terms, following the public discriminator branch. The inference head assigns a logistic score to each candidate triple.
- `train.py` uses Algorithm 1 to learn triple representations through information maximization. It then fits a logistic classifier using observed facts and sampled relation corruptions. The optional joint objective, bounded ego sampling, holdout fraction and split safeguards are explicit implementation choices. Examples with no sampled edges and singleton batches still contribute to the supervised objective. All final partial batches are included. Filtered metrics no longer apply the public evaluator's extra factor of one half.
- This edition uses native PyTorch operations without legacy DGL, hardcoded GPU selection or cached graph features. The original paper's exact random splits, final training configuration and checkpoints are unavailable in the public snapshot.

## Release checks

The offline suite ran on macOS ARM64, CPython 3.14, PyTorch 2.15.0 and NumPy 2.5.5 using CPU. A reduced end-to-end run used the [WN18RR inputs](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-datasets.html#noran):

```sh
python main.py --dataset wn18rr --seed 42 --dim 16 --neighbor-samples 2 --batch-size 256 --candidate-chunk 6 --pretrain-epochs 1 --epoch 1 --threads 1
```

With this input the split holds out 533 entities. Each stage processes 82,921 training facts, validation covers 3,034 facts and relation ranking covers 558 inductive test queries. These counts check the new pipeline only. No full benchmark sweep or CUDA validation is claimed.

## Citation

Qinggang Zhang, Keyu Duan, Junnan Dong, Pai Zheng and Xiao Huang. *Logical Reasoning with Relation Network for Inductive Knowledge Graph Completion*. KDD 2024. Please cite the paper and identify this reconstructed baseline when reporting new results. Dataset terms and attribution requirements follow their individual sources.

