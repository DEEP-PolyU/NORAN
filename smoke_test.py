"""Offline checks for training, induction, ranking and checkpoint restoration."""
import contextlib
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
import torch

from data_loader import KnownRelations, RelationNetwork, load_data
from export_ogb import convert
from main import parser
from model import NORAN
from train import batches, filtered_ranks, metrics, run, sampled_relations


def toy_graph(folder):
    # Unique training triples and multiple answers for one ordered entity pair.
    train = [(f"u{i}", r, f"u{(i + j) % 8}") for i in range(8)
             for j, r in enumerate(("a", "b", "c"), 1)]
    valid = [("u0", "b", "u1"), ("u3", "a", "u5"), ("u2", "a", "u7")]
    test = [("u0", "c", "u1"), ("u1", "c", "u3"), ("u5", "a", "u4"),
            ("u6", "a", "u3"), ("u7", "b", "u3")]
    for name, split in zip(("train", "valid", "test"), (train, valid, test)):
        (folder / f"{name}.txt").write_text(
            "".join("\t".join(row) + "\n" for row in split), encoding="utf-8")


class Checks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        toy_graph(self.root)

    def test_ranking(self):
        scores = torch.tensor([[2., 3., 1.], [1., 1., 3.], [5., 4., 1.]])
        targets = torch.tensor([0, 0, 2])
        known = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.bool)
        ranks = filtered_ranks(scores, targets, known).tolist()
        self.assertEqual(ranks, [1., 2.5, 3.])
        self.assertAlmostEqual(metrics(ranks)["MRR"], (1 + 1/2.5 + 1/3) / 3)
        self.assertEqual(metrics([1, 1])["MRR"], 1.)
        self.assertEqual(metrics(ranks)["Hits@3"], 1.)
        self.assertEqual([len(x) for x in batches(np.arange(5), 2)], [2, 2, 1])

    def test_induction_and_masking(self):
        data = load_data(self.root, 0.25, 7)
        self.assertLess(len(data.train), len(data.support))
        self.assertFalse(np.isin(data.train[:, [0, 2]], data.held_out).any())
        self.assertTrue(np.isin(data.test[:, [0, 2]], data.held_out).any(1).all())
        graph = RelationNetwork(data.support, data.n_entities)
        pair = data.support[:1, [0, 2]]
        ego = graph.sample(pair, 2, 10, random.Random(7), "cpu")
        self.assertFalse((ego.context[:, [0, 2]].numpy() == pair).all(1).any())
        facts = KnownRelations(data.n_entities, data.support, data.valid)
        _, valid = sampled_relations(data.support[:1], facts, 3, 2, np.random.default_rng(7))
        self.assertEqual(valid.sum(), 1)

    def test_distinct_incident_facts(self):
        rows = np.array([[0, 1, 0], [0, 2, 1], [0, 0, 2]], dtype=np.int32)
        graph = RelationNetwork(rows, 4)
        self.assertEqual(graph.incident[:graph.ptr[1]].tolist(), [0, 1, 2])
        ego = graph.sample(np.array([[0, 3]]), 1, 3, random.Random(0), "cpu")
        self.assertEqual(ego.context.tolist(), rows.tolist())
        self.assertEqual(ego.src.numel(), 6)

        # A reverse edge is incident to both endpoints of the query. A link
        # already added via the first endpoint must not use the second's slot.
        reverse = RelationNetwork(rows[1:], 3)
        ego = reverse.sample(np.array([[1, 0]]), 1, 1, random.Random(1), "cpu")
        self.assertEqual(ego.context.tolist(), rows[1:].tolist())
        self.assertEqual(ego.src.numel(), 4)

    def test_backbones(self):
        data = load_data(self.root, 0, 7)
        graph = RelationNetwork(data.train, data.n_entities)
        ego = graph.sample(data.train[:3, [0, 2]], 2, 2, random.Random(7), "cpu")
        candidates = torch.tensor([[0, 1], [1, 0], [2, 1]])
        for kind in ("GAT", "GIN", "GraphSAGE"):
            model = NORAN(data.n_entities, 3, 8, kind, 2)
            logits, mi = model(ego, candidates, model.context_features(ego), True)
            (logits.sum() + mi).backward()
            self.assertTrue(torch.isfinite(logits).all())
            self.assertIsNone(model.entity.weight.grad)
            for module in (model.psi, model.omega, model.local, model.discriminator):
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                    for p in module.parameters()))

    def test_ogb_layouts(self):
        for prefix, legacy, typed in (("biokg/split/random", True, True),
                                       ("wikikg-v2/split/time", False, False)):
            data = {field: np.array([3, 5], dtype=np.int64)
                    for field in ("head", "relation", "tail")}
            if typed:
                data.update(head_type=["gene", "drug"], tail_type=["drug", "gene"])
            buffer = io.BytesIO()
            torch.save(data, buffer, _use_new_zipfile_serialization=not legacy)
            archive = self.root / "ogb.zip"
            with ZipFile(archive, "w") as file:
                for split in ("train", "valid", "test"):
                    file.writestr(f"{prefix}/{split}.pt", buffer.getvalue())
            target = self.root / prefix.split("/")[0]
            with contextlib.redirect_stdout(io.StringIO()):
                convert(archive, target)
            expected = "gene:3\t3\tdrug:3" if typed else "3\t3\t3"
            self.assertEqual((target / "test.txt").read_text().splitlines()[0], expected)

    def test_joint_objectives(self):
        for weight in ("1", "0"):
            opts = ["--data-dir", str(self.root), "--epoch", "1", "--batch-size", "8",
                    "--dim", "8", "--pretrain-epochs", "0", "--mi-weight", weight]
            with contextlib.redirect_stdout(io.StringIO()):
                result = run(parser().parse_args(opts))
            self.assertTrue(0 < result["MRR"] <= 1)

    def test_partial_batches_and_checkpoint(self):
        checkpoint = self.root / "best.pt"
        opts = ["--data-dir", str(self.root), "--epoch", "1", "--batch-size", "23",
                "--pretrain-epochs", "1",
                "--dim", "8", "--holdout", "0", "--threads", "1", "--candidate-chunk", "2"]
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            test = run(parser().parse_args(opts + ["--checkpoint", str(checkpoint)]))
            restored = run(parser().parse_args(opts + ["--evaluate", str(checkpoint)]))
        pretrain = json.loads(output.getvalue().splitlines()[1])
        self.assertEqual(pretrain["evidence_batch_rows"], 24)
        stats = json.loads(output.getvalue().splitlines()[2])
        self.assertEqual(stats["train_count"], 24)
        self.assertEqual(stats["valid"]["count"], 3)
        self.assertEqual(test["count"], 5)
        self.assertEqual(test, restored)
        self.assertGreater(test["MRR"], 0)
        evaluate = parser().parse_args(opts + ["--evaluate", str(checkpoint)])
        with contextlib.redirect_stdout(io.StringIO()):
            # Renaming only the entities leaves all integer triples unchanged.
            for split in self.root.glob("*.txt"):
                split.write_text(split.read_text(encoding="utf-8").replace("u", "v"),
                                 encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                run(evaluate)
            toy_graph(self.root)
            legacy = torch.load(checkpoint, map_location="cpu", weights_only=True)
            del legacy["config"]["entity_names_sha256"]
            torch.save(legacy, checkpoint)
            with self.assertWarnsRegex(UserWarning, "Legacy checkpoint"):
                self.assertEqual(test, run(evaluate))


if __name__ == "__main__":
    unittest.main(verbosity=2)

