"""Defect regressions and the relational contract. Synthetic data only."""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData

from community_notes_early_graph_triage.models.matrix_factorization import hold_out_edges
from community_notes_early_graph_triage.metrics import draw_tie_keys, evaluate_scores, positives_and_hours_at_k
from community_notes_early_graph_triage.data.stream_ratings import clock_gate_decision, dedup_later


def test_two_seeds_hold_out_different_edges():
    ratings = pd.DataFrame(
        {
            "note_id": [str(i) for i in range(20)],
            "rater_id": ["u"] * 20,
            "helpfulness": ["HELPFUL"] * 20,
        }
    )
    a_train, _a_held = hold_out_edges(ratings, 0.1, seed=0)
    b_train, _b_held = hold_out_edges(ratings, 0.1, seed=1)
    assert set(a_train["note_id"]) != set(b_train["note_id"])


def test_missing_primary_hour_does_not_blank_the_median():
    y = np.array([1, 1, 0])
    hours = np.array([10.0, np.nan, np.nan])
    scores = np.array([2.0, 1.0, 0.0])
    count, median, detail = positives_and_hours_at_k(y, hours, scores, k=2)
    assert count == 2
    assert median == 10.0
    assert detail["n_captured_missing_hours"] == 1
    report = evaluate_scores(
        y,
        y,
        scores,
        hours,
        fractions=(2 / 3,),
        note_ids=np.array(["a", "b", "c"]),
    )
    assert report["at_frac"]["0.67"]["median_hours_among_captured"] == 10.0


def test_tie_keys_follow_the_note_id_not_the_row():
    forward = draw_tie_keys(np.array(["a", "b"]))
    backward = draw_tie_keys(np.array(["b", "a"]))
    assert forward[0, 0] == backward[0, 1]


def test_clock_gate_counts_an_invalid_timestamp_toward_the_allowance():
    assert clock_gate_decision(999, 0, 0, 1) == "proceed"
    assert clock_gate_decision(989, 0, 0, 11) == "stop_not_later"


def test_cutoff_local_dedup_keeps_the_rating_visible_at_that_cutoff():
    rows = pd.DataFrame(
        {
            "note_id": ["n", "n"],
            "rater_id": ["u", "u"],
            "rating_ms": [10, 20],
            "helpfulness": ["NOT_HELPFUL", "HELPFUL"],
        }
    )
    early = dedup_later(rows.loc[rows["rating_ms"] <= 12])
    late = dedup_later(rows.loc[rows["rating_ms"] <= 48])
    assert int(early["rating_ms"].iloc[0]) == 10
    assert int(late["rating_ms"].iloc[0]) == 20


def test_aligned_column_sign_follows_active_raters():
    from community_notes_early_graph_triage.models.factors import align_factors

    raw = np.array([[-2.0], [-1.0], [0.1]])
    counts = np.array([10, 10, 1])
    aligned = align_factors(raw, counts)
    assert aligned[:2, 0].sum() > 0


def test_count_inside_a_matched_group_matches_the_random_tie():
    from community_notes_early_graph_triage.report.matched import tie_statistics

    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    stats = tie_statistics(y)
    assert stats["k"] == 1
    assert abs(stats["recall"] - 0.1) < 1e-12
    assert abs(stats["precision"] - 0.2) < 1e-12


def test_cutoff_filter_drops_a_rating_from_the_later_hour():
    from community_notes_early_graph_triage.data.cutoffs import ratings_at_cutoff

    notes = pd.DataFrame({"note_id": ["n"], "created_ms": [0]})
    ratings = pd.DataFrame(
        {
            "note_id": ["n", "n"],
            "rater_id": ["u", "u"],
            "rating_ms": [6 * 60 * 60 * 1000 - 1, 20 * 60 * 60 * 1000],
            "helpfulness": ["NOT_HELPFUL", "HELPFUL"],
        }
    )
    early = ratings_at_cutoff(ratings, notes, 12)
    late = ratings_at_cutoff(ratings, notes, 48)
    assert int(early["rating_ms"].iloc[0]) == 6 * 60 * 60 * 1000 - 1
    assert late["helpfulness"].tolist() == ["HELPFUL"]


def test_deterministic_scores_stay_out_of_the_milestone_tree(tmp_path):
    from community_notes_early_graph_triage.study.study import score_deterministic

    pool = pd.DataFrame(
        {
            "note_id": ["a", "b"],
            "outcome": ["positive", "negative"],
            "hours_to_resolution": [10.0, None],
        }
    )
    ratings = pd.DataFrame({"note_id": ["a"], "helpfulness": ["HELPFUL"]})
    score_deterministic(pool, ratings, tmp_path)
    assert (tmp_path / "count" / "scores.parquet").exists()
    try:
        score_deterministic(pool, ratings, tmp_path / "project" / "milestone")
    except SystemExit:
        return
    raise AssertionError("milestone path was accepted")


def test_inconsistent_status_raises_with_the_raw_value():
    from community_notes_early_graph_triage.data.labels import check_status_rows

    ok = pd.DataFrame(
        {
            "currentStatus": ["NEEDS_MORE_RATINGS", "CURRENTLY_RATED_HELPFUL"],
            "timestampMillisOfFirstNonNMRStatus": [pd.NA, 10],
        }
    )
    assert check_status_rows(ok)["currentStatus"] == ["CURRENTLY_RATED_HELPFUL", "NEEDS_MORE_RATINGS"]
    bad = pd.DataFrame(
        {
            "currentStatus": ["CURRENTLY_RATED_HELPFUL"],
            "timestampMillisOfFirstNonNMRStatus": [pd.NA],
        }
    )
    try:
        check_status_rows(bad)
    except ValueError as exc:
        assert "CURRENTLY_RATED_HELPFUL" in str(exc)
        return
    raise AssertionError("inconsistent status was accepted")


def test_legacy_mains_do_not_write_the_milestone_tree():
    import community_notes_early_graph_triage.models.encoder as encoder
    import community_notes_early_graph_triage.data.graph as graph
    import community_notes_early_graph_triage.data.note_tables as note_tables

    for entry in (encoder.main, graph.main, note_tables.main):
        try:
            entry()
        except SystemExit as exc:
            assert "milestone" in str(exc)
            continue
        raise AssertionError(f"{entry} wrote without an output directory")


def test_rank1_update_matches_the_existing_two_by_two_solver():
    from community_notes_early_graph_triage.models.matrix_factorization import fit_rater_terms
    from community_notes_early_graph_triage.models.rankk import fit_factors

    rng = np.random.default_rng(0)
    rater = [f"{i:02d}" for i in rng.integers(0, 6, 50)]
    note = [f"{i:02d}" for i in rng.integers(0, 5, 50)]
    helpful = rng.choice(["HELPFUL", "SOMEWHAT_HELPFUL", "NOT_HELPFUL"], 50)
    frame = pd.DataFrame({"rater_id": rater, "note_id": note, "helpfulness": helpful})
    old = fit_rater_terms(frame, seed=0, max_epochs=5, stop=False)
    new = fit_factors(frame, n_factors=1, seed=0, max_epochs=5, stop=False)
    assert new["epochs"] == 5
    for rater_id, value in old["i_u"].items():
        assert abs(value - new["i_u"][new["rater_ids"].index(rater_id)]) < 1e-8


def test_rank2_and_rank3_aligned_columns_have_positive_norm():
    from community_notes_early_graph_triage.models.factors import align_factors
    from community_notes_early_graph_triage.models.rankk import fit_factors

    rng = np.random.default_rng(1)
    rows = []
    for rater in range(8):
        for note in range(6):
            base = 0.2 * rater + 0.15 * note + (0.4 if rater % 2 == 0 else 0.0) + (0.25 if note % 2 == 0 else 0.0)
            rows.append((f"{rater:02d}", f"{note:02d}", "HELPFUL" if base > 1.2 else "NOT_HELPFUL"))
    frame = pd.DataFrame(rows, columns=["rater_id", "note_id", "helpfulness"])
    for k in (2, 3):
        fit = fit_factors(frame, n_factors=k, seed=0, max_epochs=12, stop=False)
        aligned = align_factors(fit["f_u"], fit["n_train"])
        assert aligned.shape[1] == k
        assert np.all(np.linalg.norm(aligned, axis=0) > 1e-6)


def test_absent_rater_qsmf_beta_moves_and_unrated_note_stays_zero():
    from community_notes_early_graph_triage.models.qsmf import solve_notes

    fit = {
        "mu": 0.0,
        "alpha": np.array([0.2]),
        "rho": np.array([1.5]),
        "gamma": np.array([0.3]),
        "n_edges": 10,
        "n_notes": 4,
    }
    high = solve_notes(np.array([0, 1]), np.array([-1, 0]), np.array([1.0, 1.0]), fit, 3)
    low = solve_notes(np.array([0, 1]), np.array([-1, 0]), np.array([0.0, 1.0]), fit, 3)
    assert np.isfinite(high[0]) and high[0] != low[0]
    assert high[2] == 0.0
    penalty = 0.02 * 10 / 4
    expected = 1.0 / (1.0 + penalty)
    assert abs(high[0] - expected) < 1e-8
    # The fitted rater contributes its stored rho, which is not the absent-rater prior of 1.
    assert abs(high[1] - high[0]) > 1e-3


def test_constant_scores_match_the_random_tie_inside_a_group():
    from community_notes_early_graph_triage.report.matched import method_group_stats, tie_statistics

    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    stats = method_group_stats(y, np.ones(len(y)))
    random = tie_statistics(y)
    assert abs(stats["recall"] - random["recall"]) < 1e-12
    assert abs(stats["precision"] - random["precision"]) < 1e-12


def test_ordinal_gradient_matches_a_finite_difference():
    from community_notes_early_graph_triage.models.ordinal_model import _loss_and_grad, initial_theta

    rank1 = {
        "i_u": np.array([0.1, -0.2]),
        "f_u": np.array([[0.3], [-0.1]]),
        "i_n": np.array([0.05, 0.0]),
        "f_n": np.array([[0.2], [-0.2]]),
    }
    u = np.array([0, 1, 0, 1])
    n = np.array([0, 0, 1, 1])
    y = np.array([2, 0, 1, 2])
    theta = initial_theta(rank1, u, n, y)
    _scaled, grad, _raw, _inf = _loss_and_grad(theta, u, n, y, 2, 2)
    numeric = np.zeros_like(grad)
    for i in (0, 3, -1):
        step = 1e-6
        plus = theta.copy()
        minus = theta.copy()
        plus[i] += step
        minus[i] -= step
        high, _, _, _ = _loss_and_grad(plus, u, n, y, 2, 2)
        low, _, _, _ = _loss_and_grad(minus, u, n, y, 2, 2)
        numeric[i] = (high - low) / (2 * step)
        assert abs(numeric[i] - grad[i]) < 1e-4


def test_ftol_success_is_a_valid_ordinal_stop():
    from community_notes_early_graph_triage.models.ordinal_model import termination_class

    assert termination_class(True, "CONVERGENCE: REL_REDUCTION_OF_F_<=_FACTR*EPSMCH") == "ftol"
    assert termination_class(True, "CONVERGENCE: NORM_OF_PROJECTED_GRADIENT_<=_PGTOL") == "gtol"
    assert termination_class(False, "STOP: TOTAL NO. of ITERATIONS REACHED LIMIT") == "maxiter"


def test_untyped_alpha_is_one_shared_positive_scalar():
    from community_notes_early_graph_triage.models.relational import RelationalEncoder

    model = RelationalEncoder(4, width=4, hops=1, shared_positive_alpha=True)
    alpha = model.alpha().detach()
    assert alpha.shape == (3,)
    assert torch.allclose(alpha, torch.ones(3), atol=1e-5)


def test_camp_labels_and_coverage_follow_the_polarized_quadrant_rules():
    from community_notes_early_graph_triage.report.camps import _grid
    from community_notes_early_graph_triage.models.factors import camp_labels, coverage_values

    aligned_f1 = np.array([1.0, 1.0, -1.0, 0.01])
    n_train = np.array([10, 10, 10, 10])
    labels = camp_labels(aligned_f1, n_train, [np.array([0, 2]), np.array([0, 1]), np.array([0]), np.array([3])])
    assert labels == ["mixed", "one_camp", "unassigned", "unassigned"]
    aligned = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    minima, defined = coverage_values(aligned, n_train, [np.array([0, 1]), np.array([0])], [np.array([1.0, 0.0]), np.array([1.0])])
    assert defined.tolist() == [1.0, 0.0]
    assert minima.tolist() == [0.0, 0.0]
    grid = _grid([[0.2, 0.1], [0.3, 0.4]])
    assert grid["diagonal"]["values"] == [0.2, 0.4]
    assert grid["range_across_partitions_at_fixed_seed"][0]["min"] == 0.1
    assert grid["range_across_seeds_at_fixed_partition"][1]["max"] == 0.4


def test_package_does_not_import_the_legacy_status_script():
    root = Path(__file__).resolve().parent
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any("cn_status_check" in name for name in names), path.name


def _contract_graph(train_relation: str) -> HeteroData:
    """One training note, one rater, one held-out note. Holdout relation stays not_helpful."""
    data = HeteroData()
    data["rater"].num_nodes = 2
    data["note"].num_nodes = 2
    data["rater"].fit_degree = torch.tensor([1.0, 0.0])
    data["rater"].loss_degree = torch.tensor([1.0, 0.0])
    data["note"].degree = torch.tensor([1.0, 1.0])
    data["note"].x = torch.zeros(2, 2)
    pairs = {
        train_relation: [(0, 0)],
        "not_helpful": [(0, 1)],
    }
    if train_relation == "not_helpful":
        pairs = {"not_helpful": [(0, 0), (0, 1)]}
    for relation in ("helpful", "somewhat_helpful", "not_helpful"):
        edges = pairs.get(relation, [])
        if edges:
            src = torch.tensor([edge[0] for edge in edges], dtype=torch.long)
            dst = torch.tensor([edge[1] for edge in edges], dtype=torch.long)
            forward = torch.stack([src, dst])
            backward = torch.stack([dst, src])
        else:
            forward = torch.zeros(2, 0, dtype=torch.long)
            backward = torch.zeros(2, 0, dtype=torch.long)
        data["rater", relation, "note"].edge_index = forward
        data["note", f"rev_{relation}", "rater"].edge_index = backward
    return data


@pytest.mark.relational_contract
def test_held_out_note_layer_tracks_the_training_relation():
    from community_notes_early_graph_triage.models.relational import RelationalEncoder

    torch.manual_seed(0)
    model = RelationalEncoder(n_raters=2, width=4, hops=2, n_features=2)
    with torch.no_grad():
        model.alpha_raw.copy_(torch.tensor([2.0, 0.25, -0.5]))
        model.rater.weight.copy_(torch.ones_like(model.rater.weight))
    first = model.note_layers(_contract_graph("helpful"), *model.frozen_raters(_contract_graph("helpful")))[1]
    second = model.note_layers(_contract_graph("somewhat_helpful"), *model.frozen_raters(_contract_graph("somewhat_helpful")))[1]
    assert not torch.allclose(first[1], second[1])


def _pass_through(model) -> None:
    """Make the head copy the first embedding coordinate, so a message change stays visible."""
    width = model.rater.embedding_dim
    with torch.no_grad():
        first, _relu, second = model.mlp
        first.weight.copy_(torch.eye(width))
        first.bias.zero_()
        second.weight.zero_()
        second.weight[0, 0] = 1
        second.bias.zero_()


def _one_rater_graph(n_notes: int, edges: list[tuple[str, int]]) -> HeteroData:
    data = HeteroData()
    data["rater"].num_nodes = 1
    data["note"].num_nodes = n_notes
    data["rater"].fit_degree = torch.tensor([1.0])
    data["rater"].loss_degree = torch.tensor([1.0])
    degree = torch.zeros(n_notes)
    buckets = {name: [] for name in ("helpful", "somewhat_helpful", "not_helpful")}
    for relation, note in edges:
        buckets[relation].append(note)
        degree[note] += 1
    data["note"].degree = degree
    data["note"].x = torch.zeros(n_notes, 2)
    for relation, notes in buckets.items():
        if notes:
            src = torch.zeros(len(notes), dtype=torch.long)
            dst = torch.tensor(notes, dtype=torch.long)
            forward = torch.stack([src, dst])
            backward = torch.stack([dst, src])
        else:
            forward = torch.zeros(2, 0, dtype=torch.long)
            backward = torch.zeros(2, 0, dtype=torch.long)
        data["rater", relation, "note"].edge_index = forward
        data["note", f"rev_{relation}", "rater"].edge_index = backward
    return data


def test_hop2_loss_reaches_rater_embeddings_through_layer_2():
    from community_notes_early_graph_triage.models.relational import RelationalEncoder

    model = RelationalEncoder(1, width=4, hops=2, n_features=0)
    _pass_through(model)
    with torch.no_grad():
        model.beta.copy_(torch.tensor([0.0, 1.0]))
        model.alpha_raw.copy_(torch.tensor([1.0, 0.5, -0.5]))
        model.rater.weight.fill_(0.2)
    graph = _one_rater_graph(1, [("helpful", 0)])
    target = torch.ones(1)
    loss = torch.nn.functional.binary_cross_entropy(model(graph).clamp(1e-6, 1 - 1e-6), target)
    loss.backward()
    assert model.rater.weight.grad is not None
    assert float(model.rater.weight.grad.abs().sum()) > 0


def test_hop2_score_does_not_use_other_holdout_notes():
    from community_notes_early_graph_triage.models.relational import RelationalEncoder

    model = RelationalEncoder(1, width=4, hops=2, n_features=0)
    model.eval()
    _pass_through(model)
    with torch.no_grad():
        model.beta.copy_(torch.tensor([0.0, 1.0]))
        model.alpha_raw.copy_(torch.tensor([1.0, 0.0, 1.0]))
        model.rater.weight.fill_(0.2)
    train = _one_rater_graph(1, [("helpful", 0)])
    both = _one_rater_graph(2, [("helpful", 0), ("not_helpful", 1)])
    alone = _one_rater_graph(2, [("not_helpful", 1)])
    model.bind_training_graph(train)
    with torch.no_grad():
        together = model(both)
        single = model(alone)
    assert torch.allclose(together[1], single[1])


def test_hop2_bound_graph_keeps_training_notes_outside_the_batch():
    from community_notes_early_graph_triage.models.relational import RelationalEncoder

    model = RelationalEncoder(1, width=4, hops=2, n_features=0)
    model.eval()
    _pass_through(model)
    with torch.no_grad():
        model.beta.copy_(torch.tensor([0.0, 1.0]))
        model.alpha_raw.copy_(torch.tensor([1.0, 0.0, 1.0]))
        model.rater.weight.fill_(0.2)
    full = _one_rater_graph(2, [("helpful", 0), ("not_helpful", 1)])
    batch = _one_rater_graph(2, [("not_helpful", 1)])
    model.bind_training_graph(full)
    with torch.no_grad():
        from_training_graph = model(batch)
    model.bind_training_graph(batch)
    with torch.no_grad():
        from_batch_only = model(batch)
    assert not torch.allclose(from_training_graph[1], from_batch_only[1])


def test_rankk_reverts_an_epoch_that_raises_the_objective(monkeypatch):
    from community_notes_early_graph_triage.models import rankk

    frame = pd.DataFrame(
        {
            "rater_id": ["u", "u", "v", "v"],
            "note_id": ["a", "b", "a", "b"],
            "helpfulness": ["HELPFUL", "NOT_HELPFUL", "NOT_HELPFUL", "HELPFUL"],
        }
    )
    one = rankk.fit_factors(frame, n_factors=1, seed=0, max_epochs=1, stop=False)
    produced = iter((5.0, 6.0))
    monkeypatch.setattr(rankk, "objective", lambda *args, **kwargs: next(produced))
    reverted = rankk.fit_factors(frame, n_factors=1, seed=0, max_epochs=4, stop=True)
    assert reverted["epochs"] == 1
    assert reverted["objective"] == 5.0
    assert reverted["objective_history"] == [5.0]
    np.testing.assert_allclose(reverted["i_u"], one["i_u"])
    np.testing.assert_allclose(reverted["f_u"], one["f_u"])


def test_rater_lookup_accepts_a_july_index_above_the_fitted_maximum():
    from community_notes_early_graph_triage.study.feature_heads import _rater_of

    out = _rater_of(6, np.array([0, 2]), np.array([5, 2, -1]))
    assert out.tolist() == [-1, 1, -1]


def test_stratum_metrics_use_the_same_note_id_draws():
    from community_notes_early_graph_triage.metrics import evaluate_by_stratum

    y = np.array([1, 0, 1, 0], dtype=np.int8)
    scores = np.array([1.0, 1.0, 0.0, 0.0])
    hours = np.zeros(4)
    strata = np.array(["1", "1", "1", "1"])
    note_ids = np.array(["a", "b", "c", "d"])
    binned = evaluate_by_stratum(y, y, scores, hours, strata, fractions=(0.5,), note_ids=note_ids)
    direct = evaluate_scores(y, y, scores, hours, fractions=(0.5,), note_ids=note_ids)
    assert binned["1"]["at_frac"]["0.50"]["ndcg"] == direct["at_frac"]["0.50"]["ndcg"]


def test_october_remap_finishes_a_pending_swap(tmp_path):
    from community_notes_early_graph_triage.study.run_queue import _finish_october_remap, _october_remap_decision

    assert _october_remap_decision({"remap_status": "pending"}, False) == "finish"
    assert _october_remap_decision({"july_august_rater_fraction": 0.8}, True) == "done"
    assert _october_remap_decision(None, False) == "build"
    oct = tmp_path / "cutoff_12"
    oct.mkdir()
    (oct / "hetero_graph.remapping.pt").write_bytes(b"graph")
    pd.DataFrame({"rater_id": ["a", "__sentinel__"]}).to_parquet(oct / "rater_id_map.remapping.parquet")
    marker = tmp_path / "rater_coverage.json"
    done = _finish_october_remap(oct, marker, {"july_august_rater_fraction": 0.8, "remap_status": "pending"})
    assert done["remap_status"] == "complete"
    assert (oct / "hetero_graph.pt").read_bytes() == b"graph"
    assert not (oct / "hetero_graph.remapping.pt").exists()
    assert pd.read_parquet(oct / "rater_id_map.parquet")["rater_id"].tolist()[-1] == "__sentinel__"
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "hetero_graph.pt").write_bytes(b"kept")
    pd.DataFrame({"rater_id": ["b", "__sentinel__"]}).to_parquet(partial / "rater_id_map.remapping.parquet")
    resumed = _finish_october_remap(partial, tmp_path / "partial.json", {"remap_status": "pending"})
    assert resumed["remap_status"] == "complete"
    assert (partial / "hetero_graph.pt").read_bytes() == b"kept"
    assert pd.read_parquet(partial / "rater_id_map.parquet")["rater_id"].tolist()[0] == "b"


def _with_edge_times(data: HeteroData) -> HeteroData:
    data["note"].created_ms = torch.zeros(data["note"].num_nodes, dtype=torch.long)
    for store in data.edge_stores:
        store.rating_ms = torch.zeros(store.edge_index.shape[1], dtype=torch.long)
    return data


def test_batch_probe_binds_the_full_training_graph(monkeypatch):
    from community_notes_early_graph_triage.study import fit as fit_module
    from community_notes_early_graph_triage.models.relational import RelationalEncoder

    seen = []
    real_bind = fit_module.bind_training_graph

    def spy(model, graph):
        seen.append(int(graph["note"].num_nodes))
        real_bind(model, graph)

    monkeypatch.setattr(fit_module, "bind_training_graph", spy)
    calls = {"n": 0}
    real_forward = RelationalEncoder.forward

    def forward(self, data):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("CUDA out of memory")
        return real_forward(self, data)

    monkeypatch.setattr(RelationalEncoder, "forward", forward)
    graph = _with_edge_times(_one_rater_graph(4, [("helpful", 0), ("not_helpful", 1)]))
    size = fit_module.choose_batch_size(
        lambda: RelationalEncoder(1, width=4, hops=2, n_features=2),
        graph,
        torch.ones(4, dtype=torch.bool),
        torch.tensor([2.0]),
        torch.tensor([2.0]),
        torch.tensor([0, 1]),
        torch.tensor([1.0, 0.0]),
        torch.device("cpu"),
    )
    assert size == 2
    assert seen == [4, 4]


def test_archive_window_drops_inconsistent_status(tmp_path, monkeypatch):
    from community_notes_early_graph_triage.data import archive
    from community_notes_early_graph_triage.data import build_windows

    created = pd.Timestamp("2026-07-02", tz="UTC")
    frame = pd.DataFrame(
        {
            "noteId": ["ok", "bad"],
            "createdAtMillis": [int(created.value // 10**6), int(created.value // 10**6)],
            "created": [created, created],
            "currentStatus": ["NEEDS_MORE_RATINGS", "CURRENTLY_RATED_HELPFUL"],
            "timestampMillisOfFirstNonNMRStatus": [pd.NA, pd.NA],
        }
    )
    monkeypatch.setattr(archive, "load_status", lambda path: frame)
    monkeypatch.setattr(build_windows, "results_root", lambda: tmp_path)
    notes = archive.window_48h(tmp_path / "unused.zip")
    assert notes["note_id"].tolist() == ["ok"]
    assert pd.read_parquet(tmp_path / "status_inconsistent.parquet")["noteId"].tolist() == ["bad"]


def test_archive_writes_the_clock_gate_report(tmp_path, monkeypatch):
    import json

    from community_notes_early_graph_triage.data import archive

    status = tmp_path / "communitynotes" / "2026-12-05"
    status.mkdir(parents=True)
    (status / "noteStatusHistory-00000.zip").write_bytes(b"zip")
    monkeypatch.setattr(archive, "data_root", lambda: tmp_path)
    monkeypatch.setattr(archive, "results_root", lambda: tmp_path / "results")
    monkeypatch.setattr(
        archive,
        "window_48h",
        lambda path: pd.DataFrame({"note_id": ["a"], "created_ms": [1], "cutoff_ms": [2]}),
    )
    monkeypatch.setattr(
        archive,
        "stream_ratings",
        lambda *args, **kwargs: {
            "clock_gate": "proceed",
            "rows": 3,
            "strictly_later": 3,
            "equal": 0,
            "earlier": 0,
            "invalid": 0,
        },
    )
    archive.main()
    report = json.loads((tmp_path / "results" / "ratings_stream.json").read_text())
    assert report["clock_gate"] == "proceed"
    assert report["invalid"] == 0


def test_provenance_records_the_run_and_the_status_hash(tmp_path, monkeypatch):
    import json

    from community_notes_early_graph_triage import config
    from community_notes_early_graph_triage.metrics import code_provenance

    (tmp_path / "snapshot.json").write_text(json.dumps({"sha256": "abc"}))
    (tmp_path / "shards.json").write_text('{"shards": []}\n')
    monkeypatch.setattr(config, "results_root", lambda: tmp_path)
    payload = code_provenance(include_run=True, frozen_steps=780, hops=1, width=16, batch_size=None)
    assert payload["encoder_steps"] == 40
    assert payload["run"]["frozen_steps"] == 780
    assert payload["run"]["batch_size"] is None
    assert payload["inputs"]["status_sha256"] == "abc"
    assert len(payload["inputs"]["shards_manifest_sha256"]) == 64


def test_saved_scores_gain_rating_count_bins_without_a_refit(tmp_path, monkeypatch):
    import json

    from community_notes_early_graph_triage.study.run_queue import fill_saved_score_bins

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    graph = _one_rater_graph(2, [("helpful", 0)])
    graph["note"].x = torch.tensor([[0.0, 0.0], [3.0, 1.0]])
    torch.save({"graph": graph, "note_ids": ["a", "b"]}, data_dir / "hetero_graph.pt")
    pd.DataFrame(
        {
            "note_id": ["a", "b"],
            "split": ["holdout", "holdout"],
            "outcome": ["positive", "negative"],
            "hours_to_resolution": [1.0, np.nan],
        }
    ).to_parquet(data_dir / "pool.parquet")
    out = tmp_path / "results" / "2026-07-01" / "cutoff_12" / "count"
    out.mkdir(parents=True)
    pd.DataFrame({"note_id": ["a", "b"], "score": [1.0, 0.0]}).to_parquet(out / "scores.parquet")
    metrics = out / "metrics.json"
    metrics.write_text(json.dumps({"at_frac": {"0.01": {"recall": 0.25}}, "n_pool": 2}))
    monkeypatch.setattr(
        "community_notes_early_graph_triage.study.run_queue._data",
        lambda window, cutoff: data_dir,
    )
    assert fill_saved_score_bins(tmp_path / "results") == 1
    saved = json.loads(metrics.read_text())
    assert saved["at_frac"]["0.01"]["recall"] == 0.25
    assert set(saved["by_rating_count"]) == {"0", "2-4"}
    assert fill_saved_score_bins(tmp_path / "results") == 0
