"""Read the public NORAN text splits and sample bounded k-hop relation networks."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import random

import numpy as np
import torch


@dataclass
class Dataset:
    train: np.ndarray
    support: np.ndarray
    valid: np.ndarray
    test: np.ndarray
    n_entities: int
    relations: list[str]
    held_out: np.ndarray
    fingerprint: str
    entity_fingerprint: str


def read_triples(path, entities, relations):
    def rows():
        with path.open(encoding="utf-8-sig") as file:
            for i, line in enumerate(file, 1):
                if not line.strip():
                    continue
                row = line.rstrip("\r\n").split("\t")
                if len(row) != 3 or not all(row):
                    raise ValueError(f"{path}:{i}: expected tab-separated head, relation, tail")
                h, r, t = row
                yield (entities.setdefault(h, len(entities)),
                       relations.setdefault(r, len(relations)),
                       entities.setdefault(t, len(entities)))
    data = np.fromiter(rows(), dtype=np.dtype((np.int32, 3)))
    if not len(data):
        raise ValueError(f"{path} contains no triples")
    return data


def load_data(directory: Path, holdout: float, seed: int) -> Dataset:
    """Map all names in file order. Only training edges enter the evidence graph."""
    entities, relations = {}, {}
    train, valid, test = [
        read_triples(directory / f"{split}.txt", entities, relations)
        for split in ("train", "valid", "test")
    ]
    n_entities = len(entities)
    # The encoded triples alone cannot detect relabelled entities. Hash
    # names in ID order, using the input row delimiter between names.
    names = hashlib.sha256()
    for entity in entities:
        names.update(entity.encode("utf-8"))
        names.update(b"\n")
    del entities
    if len(relations) < 2:
        raise ValueError("Relation ranking requires at least two relation types")
    if len(np.unique(train[:, 1])) != len(relations):
        raise ValueError("Validation/test contains a relation unseen in the training file")
    fingerprint = hashlib.sha256()
    for rows in (train, valid, test):
        fingerprint.update(len(rows).to_bytes(8, "little"))
        fingerprint.update(rows)
    support = train
    held_out = np.empty(0, dtype=np.int32)
    if holdout:
        # Section 5.1.3. Test labels do not enter the sampling decision.
        pool = np.unique(test[:, [0, 2]])
        held_out = np.sort(np.random.default_rng(seed).choice(
            pool, size=math.ceil(holdout * len(pool)), replace=False))
        mask = np.zeros(n_entities, dtype=bool)
        mask[held_out] = True
        keep = ~(mask[train[:, 0]] | mask[train[:, 2]])
        # A rare relation can disappear entirely after random entity removal.
        # Release endpoints of one supporting triple per missing relation.
        missing = np.flatnonzero(np.bincount(train[keep, 1], minlength=len(relations)) == 0)
        if len(missing):
            _, first = np.unique(train[:, 1], return_index=True)
            required = train[first[missing]]
            mask[required[:, [0, 2]]] = False
            held_out = held_out[mask[held_out]]
            if not len(held_out):
                raise ValueError("No inductive holdout left. Change --seed or set --holdout 0.")
            keep = ~(mask[train[:, 0]] | mask[train[:, 2]])
        train = train[keep]
        test = test[mask[test[:, 0]] | mask[test[:, 2]]]
        if len(train) < 2:
            raise ValueError("Too few training edges left. Reduce --holdout.")
    return Dataset(train, support, valid, test, n_entities, list(relations), held_out,
                   fingerprint.hexdigest(), names.hexdigest())


class KnownRelations:
    """Compact map (head, tail) -> known true relations. No dense entity-pair matrix."""
    def __init__(self, size, *splits):
        self.size = size
        keys = np.concatenate([self.keys(split) for split in splits])
        order = np.argsort(keys)
        self.index = keys[order]
        self.labels = np.concatenate([split[:, 1] for split in splits])[order]

    def keys(self, rows):
        return rows[:, 0].astype(np.int64) * self.size + rows[:, 2]

    def mask(self, rows, n_relations):
        keys = self.keys(rows)
        start = np.searchsorted(self.index, keys)
        end = np.searchsorted(self.index, keys, side="right")
        mask = np.zeros((len(rows), n_relations), dtype=bool)
        for i, (a, b) in enumerate(zip(start, end)):
            mask[i, self.labels[a:b]] = True
        return mask


@dataclass
class Batch:
    # First B nodes are query slots. The remaining nodes refer to known triples.
    pairs: torch.Tensor
    context: torch.Tensor
    context_index: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    owner: torch.Tensor


class RelationNetwork:
    """Index entities to incident triples instead of materializing a dense line graph."""
    def __init__(self, triples, n_entities):
        self.triples = triples
        # A self-loop has only one distinct incident entity. Keep the head
        # occurrence and map the original interleaved positions back to edge IDs.
        endpoints = triples[:, [0, 2]].reshape(-1)
        keep = np.ones(len(endpoints), dtype=bool)
        keep[1::2] = triples[:, 0] != triples[:, 2]
        edge_ids = (np.flatnonzero(keep) // 2).astype(np.int32)
        endpoints = endpoints[keep]
        self.incident = edge_ids[np.argsort(endpoints, kind="stable")]
        counts = np.bincount(endpoints, minlength=n_entities)
        self.ptr = np.r_[0, counts.cumsum()]

    def sample(self, pairs, hops, fanout, rng: random.Random, device):
        """One disjoint ego graph per pair, shared across every candidate relation."""
        edge_ids, src, dst, owner = [], [], [], []
        batch_size = len(pairs)
        for i, (head, tail) in enumerate(pairs.tolist()):
            nodes = {}
            links = set()
            frontier = [(i, head, tail)]
            for _ in range(hops):
                new_frontier = []
                for node, h, t in frontier:
                    for ent in ((h, t) if h != t else (h,)):
                        start, end = self.ptr[ent:ent+2]
                        available = self.incident[start:end]
                        # Randomize before exclusions, drawing extra candidates for
                        # self and query-pair edges. The cap bounds costs at hubs.
                        positions = range(len(available))
                        if len(available) > fanout:
                            positions = rng.sample(positions, min(len(available), fanout + 2))
                        count = 0
                        for pos in positions:
                            eid = int(available[pos])
                            a, _, b = self.triples[eid].tolist()
                            if a == head and b == tail:
                                continue  # never expose any answer for this query
                            other = nodes.get(eid)
                            if other is None:
                                other = batch_size + len(edge_ids)
                                nodes[eid] = other
                                edge_ids.append(eid)
                                new_frontier.append((other, a, b))
                            if other == node:
                                continue
                            link = (min(node, other), max(node, other))
                            if link in links:
                                continue
                            links.add(link)
                            src.extend((node, other))
                            dst.extend((other, node))
                            owner.extend((i, i))
                            count += 1
                            if count == fanout:
                                break
                frontier = new_frontier
                if not frontier:
                    break
        # Reuse the BiLSTM output for identical facts in different ego graphs.
        ids, inverse = np.unique(np.asarray(edge_ids, dtype=np.int64), return_inverse=True)

        def index(values):
            return torch.as_tensor(values, dtype=torch.long, device=device)

        return Batch(index(pairs), index(self.triples[ids]), index(inverse),
                     index(src), index(dst), index(owner))

