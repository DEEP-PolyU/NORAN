"""NORAN reconstruction. Shapes are [nodes, relation candidates, hidden features]."""
import torch
from torch import nn
from torch.nn import functional as F


class GraphLayer(nn.Module):
    """Dependency-free PyTorch implementation of the three NORAN backbones."""
    def __init__(self, dim, kind):
        super().__init__()
        self.kind = kind
        if kind == "GAT":
            self.projection = nn.Linear(dim, dim, bias=False)
            self.attention = nn.Linear(dim, 2, bias=False)
        elif kind == "GIN":
            self.epsilon = nn.Parameter(torch.zeros(()))
            self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        elif kind == "GraphSAGE":
            self.projection = nn.Linear(dim * 2, dim)
        else:
            raise ValueError(f"Unknown backbone: {kind}")

    def forward(self, x, src, dst):
        if self.kind == "GAT":
            # Include a self-loop to handle both isolated and connected triples.
            loops = torch.arange(len(x), device=x.device)
            src, dst = torch.cat((src, loops)), torch.cat((dst, loops))
            h = self.projection(x)
            left, right = self.attention(h).unbind(-1)
            logits = F.leaky_relu(left[src] + right[dst], 0.2)
            maxima = x.new_full(x.shape[:2], -torch.inf)
            maxima.scatter_reduce_(0, dst[:, None].expand_as(logits), logits.detach(), "amax")
            weights = (logits - maxima[dst]).exp()
            total = torch.zeros_like(maxima).index_add_(0, dst, weights)
            messages = h[src] * (weights / total[dst]).unsqueeze(-1)
            return F.elu(torch.zeros_like(x).index_add_(0, dst, messages))

        neighbors = torch.zeros_like(x).index_add_(0, dst, x[src])
        if self.kind == "GIN":
            return F.relu(self.mlp((1 + self.epsilon) * x + neighbors))
        degree = torch.bincount(dst, minlength=len(x)).clamp_min(1)
        means = neighbors / degree[:, None, None]
        return F.relu(self.projection(torch.cat((x, means), dim=-1)))


class Encoder(nn.Module):
    def __init__(self, dim, kind, depth):
        super().__init__()
        self.layers = nn.ModuleList(GraphLayer(dim, kind) for _ in range(depth))

    def forward(self, features, graph):
        for layer in self.layers:
            features = layer(features, graph.src, graph.dst)
        return features


class NORAN(nn.Module):
    def __init__(self, n_entities, n_relations, dim=100, kind="GAT", hops=2):
        super().__init__()
        self.entity = nn.Embedding(n_entities, dim)
        self.entity.weight.requires_grad_(False)
        self.relation = nn.Embedding(n_relations, dim)
        self.local = nn.LSTM(dim, dim // 2, batch_first=True, bidirectional=True)
        self.combine = nn.Linear(3 * dim, dim)
        self.psi = Encoder(dim, kind, hops)
        self.omega = Encoder(dim, kind, hops)
        self.discriminator = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.classifier = nn.Linear(dim, 1)
        for name, parameter in self.named_parameters():
            if parameter.ndim >= 2:
                nn.init.xavier_uniform_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)

    def triples(self, rows):
        """Gamma, Eq. 2. Concatenate all three bidirectional states and project."""
        if len(rows) == 0:
            return self.entity.weight.new_empty((0, self.entity.embedding_dim))
        h, r, t = rows.unbind(dim=1)
        sequence = torch.stack((self.entity(h), self.relation(r), self.entity(t)), dim=1)
        output, _ = self.local(sequence)
        return self.combine(output.flatten(1))

    def context_features(self, graph):
        return self.triples(graph.context)[graph.context_index]

    def forward(self, graph, candidates, context, with_evidence=False):
        """Insert one hypothetical relation at a time, independently for each pair."""
        b, c = candidates.shape
        heads, tails = graph.pairs.unbind(1)
        triples = torch.stack((heads[:, None].expand(b, c), candidates,
                               tails[:, None].expand(b, c)), dim=2)
        roots = self.triples(triples.reshape(-1, 3)).reshape(b, c, -1)
        features = torch.cat((roots, context[:, None].expand(-1, c, -1)))
        center = self.psi(features, graph)[:b]
        scores = self.classifier(center).squeeze(-1)
        if not with_evidence:
            return scores
        # The first column holds positive training facts. Omega is discarded
        # at inference, so it never observes test labels.
        evidence = self.omega(features[:, :1], graph).squeeze(1)
        return scores, self.leim(graph, evidence, center[:, 0])

    def leim(self, graph, evidence, center):
        """JSD on matching and mismatched edge/center pairs (Eqs. 5–6)."""
        if len(center) < 2 or not graph.owner.numel():
            # A singleton batch still contributes the link-prediction loss.
            return center.new_zeros(())
        # Rolling by a nonzero offset guarantees no fixed points.
        offset = torch.randint(1, len(center), (), device=center.device)
        wrong = (graph.owner + offset) % len(center)
        edges = torch.cat((evidence[graph.src], evidence[graph.dst]), dim=1)

        def score(ids):
            return self.discriminator(torch.cat((edges, center[ids]), dim=1)).squeeze(-1)

        positive, negative = score(graph.owner), score(wrong)
        # As in the public IRENe branch, average the edge-wise JSD terms.
        # Constant -2*log(2) is omitted because it has zero gradient.
        return (F.softplus(-positive) + F.softplus(negative)).mean()

