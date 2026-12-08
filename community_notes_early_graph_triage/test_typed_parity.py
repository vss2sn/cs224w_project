import pytest
import torch
from torch_geometric.data import HeteroData
from torch_geometric.nn import MessagePassing

from community_notes_early_graph_triage.config import RELATIONS
from community_notes_early_graph_triage.data.graph import forward_degrees
from community_notes_early_graph_triage.models.encoder import TypedEncoder


def _graph(edges, n_raters, n_notes, features):
    graph = HeteroData()
    graph["rater"].num_nodes = n_raters
    graph["note"].num_nodes = n_notes
    graph["note"].x = features
    for relation, edge in zip(RELATIONS, edges):
        graph["rater", relation, "note"].edge_index = edge
        graph["note", f"rev_{relation}", "rater"].edge_index = edge.flip(0)
    graph["rater"].fit_degree, graph["note"].degree = forward_degrees(graph)
    graph["rater"].loss_degree = graph["rater"].fit_degree.clone()
    return graph


def _previous_forward(model, graph, n_features):
    """Reference arithmetic from c530ede, before the PyG convolution move."""
    features = graph["note"].x
    fit = graph["rater"].fit_degree
    loss = graph["rater"].loss_degree
    degree = graph["note"].degree
    aggregate = features.new_zeros(features.shape[0], model.rater.embedding_dim)
    for i, relation in enumerate(RELATIONS):
        rater, note = graph["rater", relation, "note"].edge_index
        keep = (fit[rater] > 0) & (degree[note] > 0) & (loss[rater] > 0)
        if not bool(keep.any()):
            continue
        coeff = model.alpha[i] / torch.sqrt(fit[rater][keep] * degree[note][keep])
        aggregate.index_add_(0, note[keep], coeff[:, None] * model.rater(rater[keep]))
    x = model.beta * aggregate
    if n_features:
        x = torch.cat((x, features), dim=-1)
    return torch.sigmoid(model.mlp(x).squeeze(-1))


def test_typed_encoder_keeps_addition_order_across_relations():
    graph = _graph(
        [torch.tensor([[0], [0]]), torch.tensor([[1, 2], [0, 0]]), torch.tensor([[3], [0]])],
        4, 1, torch.zeros(1, 2),
    )
    model = TypedEncoder(4, n_features=0)
    assert isinstance(model.conv, MessagePassing)
    with torch.no_grad():
        model.rater.weight.zero_()
        model.rater.weight[:, 0] = torch.tensor([2**26, -(2**26), 2, 0])
        model.alpha.fill_(1)
        model.beta.fill_(1)
        for layer in (model.mlp[0], model.mlp[2]):
            layer.weight.zero_()
            layer.weight[0, 0] = 1
            layer.bias.zero_()
        assert torch.equal(model(graph), torch.sigmoid(torch.ones(1)))


@pytest.mark.parametrize("n_features", [0, 2])
def test_typed_encoder_matches_previous_scores_and_gradients(n_features):
    generator = torch.Generator().manual_seed(7)
    n_raters, n_notes = 23, 71
    features = torch.rand(n_notes, 2, generator=generator)
    pairs = torch.randperm(n_raters * n_notes, generator=generator)[:500]
    graph = _graph(
        [torch.stack((part // n_notes, part % n_notes)) for part in pairs.split([190, 160, 150])],
        n_raters, n_notes, features,
    )
    graph["rater"].loss_degree[0] = 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = TypedEncoder(n_raters, n_features=n_features)
        previous = TypedEncoder(n_raters, n_features=n_features)
    previous.load_state_dict(model.state_dict(), strict=True)
    expected, actual = _previous_forward(previous, graph, n_features), model(graph)
    assert torch.equal(actual, expected)
    expected.sum().backward()
    actual.sum().backward()
    for (name, value), old in zip(model.named_parameters(), previous.parameters()):
        assert torch.equal(value.grad, old.grad), name
