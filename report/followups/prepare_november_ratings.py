"""Build the separate November queue inputs from the December release's final shard."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as csv

from community_notes_early_graph_triage.config import CODE_ROOT, DECEMBER_SNAPSHOT, HELPFULNESS_CODE
from community_notes_early_graph_triage.data.cutoffs import pool_at_cutoff, ratings_at_cutoff
from community_notes_early_graph_triage.data.identity import file_digest, read_record, write_record
from community_notes_early_graph_triage.data.labels import inconsistent_status_mask, load_status
from community_notes_early_graph_triage.paths import ms, snapshot_dir

from cutoff_transfer import ANCHOR, RATING_COLUMNS, read_ratings
from september_followups import check_output


SHARD = 8
ARCHIVE_FIELDS = {"noteId": pa.string(), "raterParticipantId": pa.string(),
                  "createdAtMillis": pa.string(), "helpfulnessLevel": pa.string()}


def extract(shard, october, november):
    groups = {"october": pa.array(october), "november": pa.array(november)}
    selected = {name: [] for name in groups}
    first, last = None, None
    scanned = 0
    malformed = 0

    def skip_invalid(_):
        nonlocal malformed
        malformed += 1
        return "skip"

    with ZipFile(shard) as archive:
        with archive.open(f"ratings-{SHARD:05d}.tsv") as stream:
            reader = csv.open_csv(
                stream, read_options=csv.ReadOptions(block_size=32 * 1024**2),
                parse_options=csv.ParseOptions(delimiter="\t", newlines_in_values=True, invalid_row_handler=skip_invalid),
                convert_options=csv.ConvertOptions(include_columns=list(ARCHIVE_FIELDS), column_types=ARCHIVE_FIELDS),
            )
            for batch in reader:
                ids = pc.cast(batch.column(0), pa.int64()).to_numpy()
                if (ids[1:] < ids[:-1]).any() or (last is not None and ids[0] < last):
                    raise ValueError("the last ratings shard is not ordered by note ID")
                first = int(ids[0]) if first is None else first
                last = int(ids[-1])
                scanned += len(ids)
                for name, wanted in groups.items():
                    keep = batch.filter(pc.is_in(batch.column(0), value_set=wanted))
                    if keep.num_rows:
                        selected[name].append(keep)
    if not all(selected.values()):
        raise ValueError("November preparation needs ratings from both months")
    frames = {}
    for name, rows in selected.items():
        frame = pa.Table.from_batches(rows).rename_columns(RATING_COLUMNS).to_pandas()
        frame["rating_ms"] = pd.to_numeric(frame["rating_ms"], errors="coerce")
        frames[name] = frame.loc[frame["rating_ms"].notna() & frame["helpfulness"].isin(HELPFULNESS_CODE)]
    return frames, {"raw_rows_scanned": scanned, "malformed_rows_skipped": malformed,
                    "first_note_id": str(first), "last_note_id": str(last), "ordered_note_ids": True}


def run(shard, output):
    pinned = CODE_ROOT / "report" / "results" / "shards.json"
    source = next(row for row in read_record(pinned)["shards"] if row["shard"] == SHARD)
    digest = file_digest(shard)
    if digest != source["sha256"]:
        raise ValueError("downloaded ratings shard differs from the archived December release")
    snapshot = snapshot_dir()
    status_path = snapshot / "noteStatusHistory-00000.zip"
    status = load_status(status_path)
    status = status.loc[~inconsistent_status_mask(status)]
    month_notes = {}
    for name, (start, end) in {"october": ("2026-10-01", "2026-11-01"), "november": ("2026-11-01", "2026-12-01")}.items():
        selected = status.loc[status["createdAtMillis"].between(ms(start), ms(end), inclusive="left")]
        month_notes[name] = pool_at_cutoff(selected, ANCHOR, start)[["note_id", "created_ms"]]
    del status
    frames, facts = extract(shard, *(month_notes[name]["note_id"] for name in ("october", "november")))
    october = month_notes["october"]
    archive = snapshot / "ratings_pre_cutoff_48h.parquet"
    expected = ratings_at_cutoff(read_ratings(archive, october["note_id"]), october, ANCHOR)
    observed = ratings_at_cutoff(frames.pop("october"), october, ANCHOR)
    sort = ["note_id", "rater_id"]
    pd.testing.assert_frame_equal(
        expected.sort_values(sort).reset_index(drop=True), observed.sort_values(sort).reset_index(drop=True),
        check_dtype=False,
    )
    nov = month_notes["november"]
    low, high = map(int, (facts["first_note_id"], facts["last_note_id"]))
    note_ids = nov["note_id"].astype("int64")
    if int(note_ids.min()) < low or int(note_ids.max()) > high:
        raise ValueError("November queue note IDs extend beyond the final shard's verified range")
    november = ratings_at_cutoff(frames["november"], nov, ANCHOR)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".parquet", delete=False) as handle:
        staged = Path(handle.name)
    try:
        november.to_parquet(staged, index=False)
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)
    return {"status_snapshot": DECEMBER_SNAPSHOT, "source_shard": source, "cutoff_hours": ANCHOR, **facts,
            "october_queue_ratings_matched_exactly": len(expected), "november_queue_notes": len(nov),
            "november_queue_early_ratings": len(november), "output_sha256": file_digest(output)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--output", type=Path, default=CODE_ROOT.parent / "data" / "training_window_followup" / "november_ratings_12h.parquet")
    args = parser.parse_args()
    receipt = Path(__file__).with_name("november_ratings_receipt.json")
    keys = ("source_shard", "october_queue_ratings_matched_exactly", "output_sha256")
    check_output(receipt, keys)
    report = run(args.shard, args.output)
    write_record(receipt, report)
    print(f"Verified {report['october_queue_ratings_matched_exactly']:,} October ratings against the existing archive. "
          f"Prepared {report['november_queue_early_ratings']:,} November ratings.", flush=True)
