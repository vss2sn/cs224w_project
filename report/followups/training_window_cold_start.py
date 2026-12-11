"""Learn a shared rater vector from simulated cold starts, then score a holdout."""

import argparse
from pathlib import Path

import numpy as np
import torch

from community_notes_early_graph_triage.config import CODE_ROOT, RELATIONS
from community_notes_early_graph_triage.data.identity import file_digest, read_record
from community_notes_early_graph_triage.data.labels import POSITIVE
from community_notes_early_graph_triage.metrics import write_json
from community_notes_early_graph_triage.models.encoder import TypedEncoder
from community_notes_early_graph_triage.models.heads import CountMeanHead
from community_notes_early_graph_triage.paths import snapshot_dir
from community_notes_early_graph_triage.study.archive_map import SEEDS
from community_notes_early_graph_triage.study.fit import _bce

from september_followups import check_output
from training_window_transfer import (
    DATES, MONTHS, features_and_operators, graph_score, metrics, operators, read_training, test_inputs,
)


WINDOW = "march_september"
MASK_SEEDS = (1759, 2941, 4199)
MASK_FRACTION = 0.08
PRIOR_STEPS = 250


def graph_without_rater_ids(model, matrices, fit, trained, features, labels):
    """Fit examples in which entire rater identities are masked across all notes."""
    latent, scale, context, outcomes = [], [], [], []
    w = model.rater.weight.detach()
    root_degree = torch.from_numpy(np.sqrt(fit).astype(np.float32))
    for seed in MASK_SEEDS:
        masked = trained & (np.random.default_rng(seed).random(len(trained)) < MASK_FRACTION)
        ids = torch.from_numpy(masked)
        # Undo the rater part of the degree normalization for the shared prior.
        coefficient = sum(model.alpha[i] * torch.sparse.mm(op, (root_degree * ids)[:, None])
                          for i, op in enumerate(matrices))
        known = sum(model.alpha[i] * torch.sparse.mm(op, w * (~ids)[:, None]) for i, op in enumerate(matrices))
        keep = coefficient[:, 0] != 0
        latent.append(known[keep])
        scale.append(coefficient[keep])
        context.append(features[keep])
        outcomes.append(labels[keep])
    return tuple(torch.cat(parts) for parts in (latent, scale, context, outcomes))


def learn_prior(model, matrices, fit, trained, features, labels):
    model.requires_grad_(False)
    known, scale, context, outcomes = graph_without_rater_ids(model, matrices, fit, trained, features, labels)
    vector = torch.zeros(model.rater.embedding_dim, requires_grad=True)
    optimizer = torch.optim.Adam([vector], lr=0.01)

    def objective():
        inputs = torch.cat((model.beta * (known + scale * vector), context), dim=1)
        return _bce(model.mlp(inputs).squeeze(-1).sigmoid(), outcomes)

    starting_loss = objective().item()
    for _ in range(PRIOR_STEPS):
        optimizer.zero_grad()
        loss = objective()
        loss.backward()
        optimizer.step()
    ending_loss = objective().item()
    if not np.isfinite(ending_loss) or ending_loss > starting_loss:
        raise ValueError("learning the masked-rater prior failed to improve its training loss")
    return vector.detach(), {"starting_loss": starting_loss, "ending_loss": ending_loss, "masked_note_rows": len(outcomes)}


def run(month, ratings_path):
    final = Path(__file__).parent
    comparison = read_record(final / "training_window_october.json")
    checkpoint_dir = CODE_ROOT.parent / "data" / "training_window_followup" / comparison["checkpoint_run_signature"]
    notes, edges, vocabulary, degrees, sources = read_training()
    if sources != comparison["source_graphs"]:
        raise ValueError("training data differ from the completed window comparison")
    fx, labels, training_ops, fit, trained = features_and_operators(notes, edges, vocabulary, degrees[WINDOW], DATES[WINDOW])
    p, x, raters, note, relation, count, target_72, observable = test_inputs(month, ratings_path)
    known = degrees[WINDOW].reindex(raters, fill_value=0).to_numpy() > 0
    row = vocabulary.get_indexer(raters)
    row[row < 0] = len(vocabulary)
    fit_padded, trained_padded = np.append(fit, 0), np.append(trained, False)
    test_ops = operators(row, note, relation, count, fit_padded, trained_padded)
    missing = np.column_stack([np.bincount(note[(relation == i) & ~known], minlength=len(p)) for i in range(len(RELATIONS))])
    missing = torch.from_numpy(missing.astype(np.float32)) / torch.from_numpy(np.sqrt(np.maximum(count, 1)).astype(np.float32))[:, None]
    positive = p["outcome"].eq(POSITIVE).to_numpy()
    all_rows = np.ones(len(p), dtype=bool)
    any_unseen = missing.sum(dim=1).numpy() > 0
    all_unseen = any_unseen & (np.bincount(note[known], minlength=len(p)) == 0)
    unsupported = (count > 0) & (np.bincount(note[trained_padded[row]], minlength=len(p)) == 0)
    scores = {name: [] for name in ("G2", "H2", "G2_learned_prior")}
    fits = []
    for seed in SEEDS:
        model = TypedEncoder(len(vocabulary), mlp_depth=2)
        head = CountMeanHead(mlp_depth=2)
        model.load_state_dict(torch.load(checkpoint_dir / f"{WINDOW}_G2_{seed}.pt", weights_only=True)["state_dict"])
        head.load_state_dict(torch.load(checkpoint_dir / f"{WINDOW}_H2_{seed}.pt", weights_only=True)["state_dict"])
        vector, fit_report = learn_prior(model, training_ops, fit, trained, fx, labels)
        padded = TypedEncoder(len(fit_padded), mlp_depth=2)
        state = model.state_dict()
        weight = state["rater.weight"]
        state["rater.weight"] = torch.cat((weight, weight.new_zeros(1, weight.shape[1])), dim=0)
        padded.load_state_dict(state)
        with torch.inference_mode():
            scores["G2"].append(graph_score(padded, x, test_ops).numpy())
            scores["G2_learned_prior"].append(graph_score(padded, x, test_ops, (missing @ padded.alpha)[:, None] * vector).numpy())
            scores["H2"].append(head.mlp(x).squeeze(-1).sigmoid().numpy())
        fits.append({**fit_report, "seed": seed, "vector": vector.tolist()})
        print(f"{month} learned cold-start prior seed {seed}", flush=True)
    return {
        "month": month, "mask_seeds": list(MASK_SEEDS), "mask_fraction": MASK_FRACTION, "prior_steps": PRIOR_STEPS,
        "training_checkpoints": comparison["checkpoint_run_signature"], "ratings_sha256": file_digest(ratings_path),
        "fits": fits, "full_queue": metrics(positive, all_rows, scores),
        "first_helpful_by_hour_72": metrics(target_72, observable, scores),
        "any_unseen_rater": metrics(positive, any_unseen, scores),
        "only_unseen_raters": metrics(positive, all_unseen, scores),
        "no_trained_rater_but_rated": metrics(positive, unsupported, scores),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", choices=MONTHS, default="october")
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    if args.month == "november" and args.ratings is None:
        parser.error("November requires an explicitly prepared ratings archive")
    ratings = args.ratings or snapshot_dir() / "ratings_pre_cutoff_48h.parquet"
    output = Path(__file__).with_name(f"cold_start_{args.month}.json")
    keys = ("month", "fits", "any_unseen_rater")
    check_output(output, keys)
    write_json(output, run(args.month, ratings))
    print(f"Wrote {output}", flush=True)
