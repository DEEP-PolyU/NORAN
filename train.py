"""Mini-batch training and filtered relation prediction."""
import json
from pathlib import Path
import random
import warnings

import numpy as np
import torch
from torch.nn import functional as F

from data_loader import KnownRelations, RelationNetwork, load_data
from model import NORAN


def batches(rows, batch_size):
    for start in range(0, len(rows), batch_size):
        yield rows[start:start + batch_size]


def filtered_ranks(scores, targets, known):
    """Use average rank for ties. Never modify the caller's scores or mask."""
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite candidate score")
    target_score = scores.gather(1, targets[:, None])
    mask = known.scatter(1, targets[:, None], False)
    remaining = scores.masked_fill(mask, -torch.inf)
    better = (remaining > target_score).sum(1)
    tied = (remaining == target_score).sum(1)
    return 1.0 + better + (tied - 1) / 2.0


def metrics(ranks):
    ranks = np.asarray(ranks, dtype=np.float64)
    if not len(ranks):
        raise ValueError("No triples to evaluate")
    return {"count": len(ranks), "MRR": float(np.mean(1.0 / ranks)),
            **{f"Hits@{k}": float(np.mean(ranks <= k)) for k in (1, 3, 10)}}


@torch.inference_mode()
def evaluate(model, rows, graph, known, args):
    model.eval()
    rng = random.Random(args.seed + 1)
    n = model.relation.num_embeddings
    device = model.relation.weight.device
    rank_batches = []
    for batch in batches(rows, args.batch_size):
        # The sampler sees the pair only. The same evidence is used for
        # all candidates, independent of the order and scoring chunk size.
        ego = graph.sample(batch[:, [0, 2]], args.context_hops, args.neighbor_samples,
                           rng, device)
        context = model.context_features(ego)
        scores = []
        for start in range(0, n, args.candidate_chunk):
            candidates = torch.arange(start, min(start + args.candidate_chunk, n),
                                      device=device).expand(len(batch), -1)
            scores.append(model(ego, candidates, context))
        targets = torch.as_tensor(batch[:, 1], dtype=torch.long, device=device)
        mask = torch.as_tensor(known.mask(batch, n), device=device)
        ranks = filtered_ranks(torch.cat(scores, 1), targets, mask)
        rank_batches.append(ranks.cpu().numpy())
    return metrics(np.concatenate(rank_batches))


def sampled_relations(rows, known, n, count, rng):
    """Index 0 is the target. False negatives among training facts are excluded."""
    forbidden = known.mask(rows, n)
    k = min(n - 1, count)
    scores = rng.random(forbidden.shape)
    scores[forbidden] = np.inf
    negatives = np.argpartition(scores, k - 1, axis=1)[:, :k]
    valid = ~np.take_along_axis(forbidden, negatives, axis=1)
    return np.column_stack((rows[:, 1], negatives)), valid


def pretrain(model, train, graph, rng, sample_rng, args):
    """Algorithm 1 learns Gamma and Psi without any relation corruptions."""
    device = model.relation.weight.device
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
    model.train()
    for epoch in range(1, args.pretrain_epochs + 1):
        order = rng.permutation(len(train))
        total, count = 0.0, 0
        start = 0
        while start < len(order):
            end = min(start + args.batch_size, len(order))
            if end == len(order) - 1:
                end += 1  # fold the singleton into the last contrastive batch
            batch = train[order[start:end]]
            start = end
            ego = graph.sample(batch[:, [0, 2]], args.context_hops,
                               args.neighbor_samples, sample_rng, device)
            if not ego.owner.numel():
                continue  # no edges available for an edge-wise JSD term
            optimizer.zero_grad(set_to_none=True)
            labels = torch.as_tensor(batch[:, 1:2], dtype=torch.long, device=device)
            _, loss = model(ego, labels, model.context_features(ego), with_evidence=True)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite LEIM loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total += loss.item() * len(batch)
            count += len(batch)
        if not count:
            raise ValueError("No edges for LEIM. Try --pretrain-epochs 0 --mi-weight 0.")
        report(pretrain_epoch=epoch, train_count=len(train), evidence_batch_rows=count,
               leim=total / count)
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    model.classifier.requires_grad_(True)


def fit_epoch(model, optimizer, train, graph, known, rng, sample_rng, args):
    model.train()
    device = model.relation.weight.device
    loss_sum = 0.0
    count = 0
    for ids in batches(rng.permutation(len(train)), args.batch_size):
        batch = train[ids]
        ego = graph.sample(batch[:, [0, 2]], args.context_hops,
                           args.neighbor_samples, sample_rng, device)
        candidates, valid = sampled_relations(batch, known, model.relation.num_embeddings,
                                              args.negatives, rng)
        candidates = torch.as_tensor(candidates, dtype=torch.long, device=device)
        valid = torch.as_tensor(valid, device=device)
        optimizer.zero_grad(set_to_none=True)
        context = model.context_features(ego)
        if not args.pretrain_epochs and args.mi_weight:
            logits, mi_loss = model(ego, candidates, context, with_evidence=True)
        else:
            logits = model(ego, candidates, context)
            mi_loss = 0.0
        # Binary logistic classifier, with equal weight on positive facts and
        # the mean of their sampled negatives. Joint mode adds the LEIM term.
        positive = F.softplus(-logits[:, 0])
        negative = (F.softplus(logits[:, 1:]) * valid).sum(1) / valid.sum(1).clamp_min(1)
        loss = (positive + negative).mean() + args.mi_weight * mi_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss. Try a smaller learning rate.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        loss_sum += loss.item() * len(batch)
        count += len(batch)
    return loss_sum / count, count


def report(**values):
    print(json.dumps(values, allow_nan=False), flush=True)


def run(args):
    directory = args.data_dir or Path(__file__).parent / "data" / args.dataset
    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Omit --cuda to run on CPU.")
    device = torch.device("cuda" if args.cuda else "cpu")
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    sample_rng = random.Random(args.seed)
    data = load_data(directory, args.holdout, args.seed)
    report(data=str(directory), device=str(device), entities=data.n_entities,
           relations=len(data.relations), held_out_entities=len(data.held_out),
           train=len(data.train), eval_support=len(data.support),
           valid=len(data.valid), test=len(data.test), seed=args.seed)
    model = NORAN(data.n_entities, len(data.relations), args.dim,
                  args.neighbor_agg, args.context_hops).to(device)
    graph = RelationNetwork(data.support, data.n_entities)
    # Evaluation restores removed training edges. Validation and test triples
    # never enter the evidence graph. Filter test positives at test time only.
    valid_known = KnownRelations(data.n_entities, data.support, data.valid)
    if args.evaluate:
        state = torch.load(args.evaluate, map_location=device, weights_only=True)
        expected = config(args, data)
        if "entity_names_sha256" not in state["config"]:
            warnings.warn("Legacy checkpoint cannot verify entity names. Use the original splits.")
            del expected["entity_names_sha256"]
        if state["config"] != expected:
            raise ValueError("Checkpoint does not match model, vocabulary, seed or holdout settings")
        model.load_state_dict(state["model"])
        epoch = state["epoch"]
    else:
        train_graph = graph if data.train is data.support else RelationNetwork(
            data.train, data.n_entities)
        train_known = KnownRelations(data.n_entities, data.train)
        if args.pretrain_epochs:
            pretrain(model, data.train, train_graph, rng, sample_rng, args)
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                     lr=args.lr, weight_decay=args.l2)
        best = -1.0
        best_state = None
        for epoch in range(1, args.epoch + 1):
            loss, count = fit_epoch(model, optimizer, data.train, train_graph,
                                    train_known, rng, sample_rng, args)
            val = evaluate(model, data.valid, graph, valid_known, args)
            report(epoch=epoch, train_count=count, loss=loss, valid=val)
            if val["MRR"] > best:
                best = val["MRR"]
                best_epoch = epoch
                best_state = {k: v.detach().to("cpu", copy=True)
                              for k, v in model.state_dict().items()}
                if args.checkpoint:
                    args.checkpoint.parent.mkdir(exist_ok=True, parents=True)
                    torch.save({"config": config(args, data), "model": best_state,
                                "epoch": epoch}, args.checkpoint)
        del train_known, train_graph, optimizer
        model.load_state_dict(best_state)
        epoch = best_epoch
    del valid_known
    test_known = KnownRelations(data.n_entities, data.support, data.valid, data.test)
    result = evaluate(model, data.test, graph, test_known, args)
    report(best_epoch=epoch, test=result)
    return result


def config(args, data):
    return {"input_sha256": data.fingerprint, "entity_names_sha256": data.entity_fingerprint,
            "dim": args.dim, "backbone": args.neighbor_agg, "hops": args.context_hops,
            "fanout": args.neighbor_samples, "n_entities": data.n_entities,
            "relations": data.relations, "seed": args.seed, "holdout": args.holdout}

