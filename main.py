"""Train or evaluate NORAN on a directory of tab-separated knowledge graph splits."""
import argparse
from pathlib import Path

from train import run


def parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", default="wn18rr", help="folder under data/")
    p.add_argument("--data-dir", type=Path, help="override data/<dataset> with an explicit directory")
    p.add_argument("--pretrain-epochs", type=int, default=10,
                   help="LEIM epochs before freezing the encoder. Set to 0 for joint training")
    p.add_argument("--epoch", "--epochs", type=int, default=5, help="classifier or joint epochs")
    p.add_argument("--batch_size", "--batch-size", type=int, default=64, help="triples per batch")
    p.add_argument("--dim", type=int, default=100, help="even hidden dimension")
    p.add_argument("--l2", type=float, default=1e-7, help="Adam weight decay")
    p.add_argument("--lr", type=float, default=0.005, help="Adam learning rate")
    p.add_argument("--context_hops", "--context-hops", type=int, default=2,
                   help="number of graph message passing layers")
    p.add_argument("--neighbor_samples", "--neighbor-samples", type=int, default=3,
                   help="maximum sampled neighbors per endpoint at each hop")
    p.add_argument("--neighbor_agg", "--backbone", default="GAT",
                   choices=["GAT", "GIN", "GraphSAGE", "GraphSage"], help="graph backbone")
    p.add_argument("--holdout", type=float, default=0.1,
                   help="fraction of test entities to remove from training (0 uses supplied splits)")
    p.add_argument("--negatives", type=int, default=3, help="relation corruptions per positive")
    p.add_argument("--mi-weight", type=float, default=1.0, help="joint-mode LEIM coefficient. Set to 0 for ablation")
    p.add_argument("--candidate-chunk", type=int, default=8, help="relations scored together")
    p.add_argument("--seed", type=int, default=42, help="split, model and neighbor seed")
    p.add_argument("--cuda", action="store_true", help="run model on CUDA instead of CPU")
    p.add_argument("--threads", type=int, default=0, help="CPU threads, 0 retains PyTorch setting")
    files = p.add_mutually_exclusive_group()
    files.add_argument("--checkpoint", type=Path, help="save best validation model to this file")
    files.add_argument("--evaluate", type=Path, help="evaluate an existing checkpoint, no fitting")
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.neighbor_agg == "GraphSage":
        args.neighbor_agg = "GraphSAGE"
    if min(args.epoch, args.batch_size, args.dim, args.context_hops, args.neighbor_samples,
           args.negatives, args.candidate_chunk) < 1:
        p.error("epoch, batch size, dim, context hops, neighbors, negatives and chunk must be positive")
    if args.pretrain_epochs < 0:
        p.error("--pretrain-epochs must be nonnegative")
    if args.pretrain_epochs and args.batch_size < 2 and not args.evaluate:
        p.error("LEIM pretraining needs at least two triples per batch")
    if args.dim % 2:
        p.error("--dim must be even for a bidirectional LSTM")
    if not 0 <= args.holdout <= 1 or args.seed < 0 or args.threads < 0:
        p.error("expected --holdout between 0 and 1 and nonnegative --seed and --threads")
    if args.lr <= 0 or min(args.l2, args.mi_weight) < 0:
        p.error("expected positive learning rate and nonnegative loss weights")
    try:
        run(args)
    except (ValueError, FileNotFoundError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()

