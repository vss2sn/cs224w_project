"""Censor public ratings at the cutoff supplied for each note.

The December archive supplies a 48-hour cutoff. Window builders apply
each experiment's cutoff again before keeping the latest rating per pair.

The rating clock is `createdAtMillis`. The public guide describes that column
as the note's creation time, and the file has no second timestamp. The clock
gate uses all ratings joined to window notes and requires 1,000 matches. Shard
00000 starts in 2021, so that shard alone can match nothing in this window.
Tag columns are kept. `helpful` and `notHelpful` are deprecated and are not
the helpfulness value. `suggestion` is not read: a raw newline in it splits rows.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import zipfile
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import requests

from community_notes_early_graph_triage.config import (
    CLOCK_COL,
    CLOCK_GATE_MIN,
    HELPFULNESS_COL,
    HELPFULNESS_CODE,
    NOTE_ID_COL,
    RATER_COL,
    RATINGS_URL,
    TAG_COLUMNS,
    ratings_schema,
)

BROWSER = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"}
READ_COLUMNS = (NOTE_ID_COL, RATER_COL, CLOCK_COL, HELPFULNESS_COL, *TAG_COLUMNS)
ERROR_SCHEMA = pa.schema(
    [
        ("note_id", pa.string()),
        ("rater_id", pa.string()),
        ("rating_ms_raw", pa.string()),
        ("rating_ms", pa.float64()),
        ("created_ms", pa.int64()),
    ]
)
_DISTINCT_BATCH_SIZE = 65_536


def clock_gate_decision(
    later: int,
    equal: int = 0,
    earlier: int = 0,
    invalid: int = 0,
    minimum: int = CLOCK_GATE_MIN,
) -> str:
    """Proceed only when the four-way join has at least `minimum` rows and at most 1% errors.

    The denominator is later + equal + earlier + invalid. Equal, earlier, and
    invalid timestamps are clock errors. A strict majority is not enough.
    """
    matched = int(later) + int(equal) + int(earlier) + int(invalid)
    if matched < minimum:
        return "stop_small_sample"
    if 100 * (int(equal) + int(earlier) + int(invalid)) > matched:
        return "stop_not_later"
    return "proceed"


def censor_joined(joined: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Keep ratings at or before the cutoff and strictly after note creation.

    Rows at or before `created_ms` are clock errors. The returned count is how
    many of those were dropped. Rows after `cutoff_ms` are not yet observed.
    """
    rating_ms = joined["rating_ms"].to_numpy()
    created_ms = joined["created_ms"].to_numpy()
    cutoff_ms = joined["cutoff_ms"].to_numpy()
    clock_error = rating_ms <= created_ms
    keep = (~clock_error) & (rating_ms <= cutoff_ms)
    return joined.loc[keep].copy(), int(clock_error.sum())


def dedup_later(ratings: pd.DataFrame) -> pd.DataFrame:
    """One row per rater and note: the later rating."""
    ordered = ratings.sort_values("rating_ms", kind="mergesort")
    return ordered.drop_duplicates(["note_id", "rater_id"], keep="last").reset_index(drop=True)


def dedup_table(table: pa.Table) -> pa.Table:
    """Same rule as dedup_later, without loading the table into pandas."""
    if table.num_rows == 0:
        return table
    ordered = table.sort_by(
        [
            ("note_id", "ascending"),
            ("rater_id", "ascending"),
            ("rating_ms", "ascending"),
        ]
    )
    note = ordered.column("note_id").to_numpy(zero_copy_only=False)
    rater = ordered.column("rater_id").to_numpy(zero_copy_only=False)
    keep = np.empty(ordered.num_rows, dtype=bool)
    keep[-1] = True
    if ordered.num_rows > 1:
        keep[:-1] = (note[:-1] != note[1:]) | (rater[:-1] != rater[1:])
    return ordered.filter(pa.array(keep))


def _dedup_rating_times(path: Path, shards: list[dict]) -> int:
    """Keep the last source row per exact (note, rater, millisecond) triple.

    Record only keys and row positions in a bounded-cache, disposable disk
    index. Rewrite the candidate only if duplicates exist, keeping surviving
    rows in source order. The latest *time* per pair is chosen after cutting
    this archive down to the requested study window.
    """
    index_path = path.with_name("distinct.sqlite")
    temporary = path.with_name("distinct.parquet")
    with closing(sqlite3.connect(index_path)) as db, pq.ParquetFile(path) as source:
        db.executescript(
            """
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            PRAGMA cache_size = -32768;
            CREATE TABLE last_seen (
                note_id TEXT, rater_id TEXT, rating_ms INTEGER, ordinal INTEGER NOT NULL,
                PRIMARY KEY (note_id, rater_id, rating_ms)
            ) WITHOUT ROWID;
            CREATE TABLE superseded (ordinal INTEGER PRIMARY KEY);
            CREATE TRIGGER remember_duplicate AFTER UPDATE ON last_seen BEGIN
                INSERT INTO superseded VALUES (old.ordinal);
            END;
            """
        )
        columns = ["note_id", "rater_id", "rating_ms"]
        ordinal = 0
        for batch in source.iter_batches(batch_size=_DISTINCT_BATCH_SIZE, columns=columns):
            db.executemany(
                """
                INSERT INTO last_seen VALUES (?, ?, ?, ?)
                ON CONFLICT(note_id, rater_id, rating_ms) DO UPDATE SET ordinal = excluded.ordinal
                """,
                zip(
                    batch.column("note_id").to_pylist(),
                    batch.column("rater_id").to_pylist(),
                    batch.column("rating_ms").cast(pa.int64()).to_pylist(),
                    range(ordinal, ordinal + batch.num_rows),
                    strict=True,
                ),
            )
            ordinal += batch.num_rows
        db.commit()
        n_rows = ordinal
        dropped = (row[0] for row in db.execute("SELECT ordinal FROM superseded ORDER BY ordinal"))
        drop = next(dropped, None)
        if drop is None:
            return n_rows

        # Attribute each retained row to its winning shard.
        ordinal = 0
        for shard in shards:
            end = ordinal + shard["kept_rows"]
            n_dropped, = db.execute(
                "SELECT count(*) FROM superseded WHERE ordinal >= ? AND ordinal < ?", (ordinal, end)
            ).fetchone()
            shard["kept_rows"] -= n_dropped
            n_rows -= n_dropped
            ordinal = end

        ordinal = 0
        with pq.ParquetWriter(temporary, ratings_schema()) as writer:
            for batch in source.iter_batches(batch_size=_DISTINCT_BATCH_SIZE):
                end = ordinal + batch.num_rows
                if drop is not None and drop < end:
                    keep = np.ones(batch.num_rows, dtype=bool)
                    while drop is not None and drop < end:
                        keep[drop - ordinal] = False
                        drop = next(dropped, None)
                    batch = batch.filter(pa.array(keep))
                if batch.num_rows:
                    writer.write_batch(batch)
                ordinal = end
    os.replace(temporary, path)
    return n_rows


def read_rating_chunks(zip_path: Path):
    """Yield string-typed chunks from a local ratings zip. Ids are not inferred as ints.

    `suggestion` is not a selected column. A raw newline in it would split a row,
    so those rows are skipped and counted. A quoted newline stays inside the field.
    """
    skipped = {"n": 0}

    def handle(_row):
        skipped["n"] += 1
        return "skip"

    parse = pacsv.ParseOptions(delimiter="\t", newlines_in_values=True, invalid_row_handler=handle)
    convert = pacsv.ConvertOptions(
        include_columns=list(READ_COLUMNS),
        column_types={name: pa.string() for name in READ_COLUMNS},
    )
    read = pacsv.ReadOptions(block_size=32 * 1024 * 1024)
    with zipfile.ZipFile(zip_path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".tsv")]
        if len(members) != 1:
            raise SystemExit(f"{zip_path} expected one TSV, found {archive.namelist()}")
        with archive.open(members[0]) as raw:
            reader = pacsv.open_csv(raw, read_options=read, parse_options=parse, convert_options=convert)
            for batch in reader:
                if batch.num_rows == 0:
                    continue
                frame = batch.to_pandas()
                for column in READ_COLUMNS:
                    frame[column] = frame[column].astype("string")
                yield frame, skipped["n"]


def prepare_chunk(chunk: pd.DataFrame, window: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Join one chunk to the window and return pre-cutoff rows plus gate counts.

    Gate counts use every joined rating, including those after the cutoff, so
    the column check is not limited to rows the censor keeps.
    """
    frame = chunk.copy()
    frame["note_id"] = frame[NOTE_ID_COL].astype(str)
    frame["rater_id"] = frame[RATER_COL].astype(str)
    # Join on the note id before tag coercion so a bad tag cannot drop a clock row.
    frame = frame.loc[frame["note_id"].isin(set(window["note_id"].astype(str)))].copy()
    frame["rating_ms_raw"] = frame[CLOCK_COL].astype(str)
    frame["rating_ms"] = pd.to_numeric(frame[CLOCK_COL], errors="coerce")
    frame["helpfulness"] = frame[HELPFULNESS_COL].astype(str)
    for column in TAG_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    joined = frame.merge(window, on="note_id", how="inner")
    invalid = joined["rating_ms"].isna()
    comparable = joined.loc[~invalid]
    later_mask = ~invalid & (joined["rating_ms"] > joined["created_ms"])
    equal_mask = ~invalid & (joined["rating_ms"] == joined["created_ms"])
    earlier_mask = ~invalid & (joined["rating_ms"] < joined["created_ms"])
    n_later = int(later_mask.sum())
    n_equal = int(equal_mask.sum())
    n_earlier = int(earlier_mask.sum())
    n_invalid = int(invalid.sum())
    known_helpfulness = joined["helpfulness"].isin(HELPFULNESS_CODE)
    known = joined.loc[later_mask & known_helpfulness]
    kept, _n_clock = censor_joined(known)
    columns = ["note_id", "rater_id", "rating_ms", "helpfulness", *TAG_COLUMNS]
    errors = joined.loc[equal_mask | earlier_mask | invalid, ["note_id", "rater_id", "rating_ms_raw", "rating_ms", "created_ms"]]
    return kept[columns], {
        "matched": n_later + n_equal + n_earlier + n_invalid,
        "later": n_later,
        "equal": n_equal,
        "earlier": n_earlier,
        "invalid": n_invalid,
        "strictly_later": n_later,
        "clock_errors": n_equal + n_earlier + n_invalid,
        "clock_error_rows": errors,
        "unknown_helpfulness_joined": int((~known_helpfulness).sum()),
        "unknown_helpfulness_pre_cutoff": int(
            (later_mask & ~known_helpfulness & (joined["rating_ms"] <= joined["cutoff_ms"])).sum()
        ),
        "comparable_rows": int(len(comparable)),
    }


def _table(frame: pd.DataFrame) -> pa.Table:
    out = frame.copy()
    out["rating_ms"] = pd.to_datetime(out["rating_ms"].astype("int64"), unit="ms", utc=True)
    for column in TAG_COLUMNS:
        out[column] = out[column].astype("Int64")
    return pa.Table.from_pandas(out, schema=ratings_schema(), preserve_index=False)


def should_publish(decision: str, stop_status: int | None) -> bool:
    """Keep a ratings table only after the clock gate and a real end-of-release 404.

    HTTP 403, 429, 500, or running out of the shard cap is a failed download.
    Publishing the rows gathered so far would silently truncate the release.
    """
    return decision == "proceed" and stop_status == 404


def shard_status(url: str) -> int:
    """HTTP status of one ratings zip. A timeout is retried; it is not a 404.

    Some CDNs reject HEAD. A 405 or 501 is checked again with a one-byte GET.
    """
    last_error = None
    status = None
    for attempt in range(3):
        try:
            response = requests.head(url, headers=BROWSER, timeout=90, allow_redirects=True)
            status = int(response.status_code)
            break
        except requests.RequestException as error:
            last_error = error
            print(f"head {url} attempt {attempt + 1} failed: {error}")
    if status is None:
        raise SystemExit(f"head {url} failed after retries: {last_error}")
    if status not in (405, 501):
        return status
    probe = requests.get(url, headers={**BROWSER, "Range": "bytes=0-0"}, stream=True, timeout=(30, 60))
    try:
        code = int(probe.status_code)
    finally:
        probe.close()
    if code in (200, 206):
        return 200
    return code


def download_shard(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=BROWSER, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with dest.open("wb") as handle:
            for piece in response.iter_content(chunk_size=8 * 1024 * 1024):
                if piece:
                    handle.write(piece)


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class ArchivePublication:
    """Stage each artifact on its own filesystem; keep a rollback journal by the ratings."""

    def __init__(self, out_path: Path):
        self.journal = out_path.with_name(f".{out_path.name}.publication.json")
        self.staged: dict[Path, Path] = {}

    def stage(self, target: Path) -> Path:
        target = target.absolute()
        if target not in self.staged:
            target.parent.mkdir(parents=True, exist_ok=True)
            work = Path(mkdtemp(prefix=f".{target.name}.archive-", dir=target.parent))
            self.staged[target] = work / "new"
        return self.staged[target]

    def _finish(self, entries: list[tuple[Path, Path]]) -> None:
        for parent in {target.parent for target, _ in entries}:
            _sync(parent)
        self.journal.unlink()
        _sync(self.journal.parent)
        for _, work in entries:
            shutil.rmtree(work)

    def recover(self) -> None:
        if not self.journal.exists():
            return
        entries = [(Path(target), Path(work)) for target, work in json.loads(self.journal.read_text())]
        for target, work in entries:
            old = work / "old"
            if old.exists() or old.is_symlink():
                # Retain the backup until recovery itself is committed.
                restore = work / "restore"
                restore.unlink(missing_ok=True)
                os.link(old, restore, follow_symlinks=False)
                os.replace(restore, target)
            else:
                target.unlink(missing_ok=True)
        self._finish(entries)

    def commit(self) -> None:
        entries = [(target, staged.parent) for target, staged in self.staged.items()]
        manifest = self.journal.with_suffix(".tmp")
        try:
            for target, work in entries:
                if target.exists() or target.is_symlink():
                    os.link(target, work / "old", follow_symlinks=False)
                staged = self.staged[target]
                if staged.exists():
                    _sync(staged)
                _sync(work)
                _sync(work.parent)
            manifest.write_text(json.dumps([(str(target), str(work)) for target, work in entries]))
            _sync(manifest)
            os.replace(manifest, self.journal)
            _sync(self.journal.parent)
            for target, staged in self.staged.items():
                if staged.exists():
                    os.replace(staged, target)
                else:
                    target.unlink(missing_ok=True)
            self._finish(entries)
        except BaseException:
            self.recover()
            raise
        finally:
            manifest.unlink(missing_ok=True)

    def clean(self) -> None:
        if not self.journal.exists():
            for staged in self.staged.values():
                if staged.parent.exists():
                    shutil.rmtree(staged.parent)


@contextmanager
def archive_publication(out_path: Path):
    """Serialize publishers and roll back any interrupted publication before starting."""
    out_path = out_path.absolute()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out_path.with_name(f".{out_path.name}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publication = ArchivePublication(out_path)
        publication.recover()
        try:
            yield publication
            publication.commit()
        finally:
            publication.clean()


def stream_ratings(
    window: pd.DataFrame,
    out_path: Path,
    tmp_dir: Path,
    dedup: bool = True,
    manifest_path: Path | None = None,
    error_path: Path | None = None,
    ratings_url: str | None = None,
    *,
    _publication: ArchivePublication | None = None,
) -> dict:
    """Download and censor the release, then publish the validated archive."""
    transaction = archive_publication(out_path) if _publication is None else nullcontext(_publication)
    with transaction as publication:
        return _stream_ratings(window, out_path, tmp_dir, dedup, manifest_path, error_path, ratings_url, publication)


def _stream_ratings(
    window: pd.DataFrame,
    out_path: Path,
    tmp_dir: Path,
    dedup: bool,
    manifest_path: Path | None,
    error_path: Path | None,
    ratings_url: str | None,
    publication: ArchivePublication,
) -> dict:
    partial = publication.stage(out_path)
    manifest = publication.stage(manifest_path) if manifest_path is not None else None
    errors = publication.stage(error_path) if error_path is not None else None
    writer = None
    matched = 0
    later = 0
    equal = 0
    earlier = 0
    invalid = 0
    clock_errors = 0
    unknown_helpfulness_joined = 0
    unknown_helpfulness_pre_cutoff = 0
    skipped_lines = 0
    shards = []
    logged_sample = False
    gate_message = ""
    stop_status = None
    error_writer = None
    url_template = RATINGS_URL if ratings_url is None else ratings_url
    tmp_dir.mkdir(parents=True, exist_ok=True)
    download_dir = Path(mkdtemp(prefix=".ratings-download-", dir=tmp_dir))
    with ExitStack() as stack:
        stack.callback(_finish_downloads, download_dir)
        for shard in range(100):
            url = url_template.format(shard=shard)
            status = shard_status(url)
            if status == 404:
                stop_status = 404
                print(f"shard {shard:05d} 404, stop")
                break
            if status != 200:
                stop_status = status
                gate_message = f"{url} returned HTTP {status}"
                break
            zip_path = download_dir / f"ratings-{shard:05d}.zip"
            print(f"downloading {url}")
            download_shard(url, zip_path)
            with zip_path.open("rb") as handle:
                shard_sha = hashlib.file_digest(handle, "sha256").hexdigest()
            shard_bytes = zip_path.stat().st_size
            seen_skip = 0
            shard_rows = 0
            scanned = 0
            for chunk, skip_total in read_rating_chunks(zip_path):
                scanned += len(chunk)
                kept, counts = prepare_chunk(chunk, window)
                skipped_lines += skip_total - seen_skip
                seen_skip = skip_total
                matched += counts["matched"]
                later += counts["later"]
                equal += counts["equal"]
                earlier += counts["earlier"]
                invalid += counts["invalid"]
                if not logged_sample and matched >= CLOCK_GATE_MIN:
                    logged_sample = True
                    sample = clock_gate_decision(later, equal, earlier, invalid)
                    print(
                        f"clock gate sample {matched} later {later} equal {equal} "
                        f"earlier {earlier} invalid {invalid} provisional {sample}"
                    )
                clock_errors += counts["clock_errors"]
                unknown_helpfulness_joined += counts["unknown_helpfulness_joined"]
                unknown_helpfulness_pre_cutoff += counts["unknown_helpfulness_pre_cutoff"]
                error_rows = counts["clock_error_rows"]
                if errors is not None and len(error_rows):
                    error_table = pa.Table.from_pandas(error_rows, schema=ERROR_SCHEMA, preserve_index=False)
                    if error_writer is None:
                        error_writer = stack.enter_context(pq.ParquetWriter(errors, ERROR_SCHEMA))
                    error_writer.write_table(error_table)
                if len(kept):
                    table = _table(kept)
                    if writer is None:
                        writer = stack.enter_context(pq.ParquetWriter(partial, ratings_schema()))
                    writer.write_table(table)
                    shard_rows += len(kept)
                if scanned % 2_000_000 < len(chunk):
                    print(f"shard {shard:05d} scanned {scanned} matched {matched} kept {shard_rows}")
            shards.append(
                {"shard": shard, "url": url, "byte_size": shard_bytes, "sha256": shard_sha, "kept_rows": shard_rows}
            )
            if manifest is not None:
                manifest.write_text(json.dumps({"shards": shards}, indent=2) + "\n")
            zip_path.unlink()
            print(f"shard {shard:05d} kept {shard_rows} sha256 {shard_sha}")
        else:
            gate_message = "stopped after 100 shards without a 404"
    decision = clock_gate_decision(later, equal, earlier, invalid)
    if not should_publish(decision, stop_status) or not partial.exists():
        if stop_status == 404 and error_path is not None and errors is not None and errors.exists():
            # Keep diagnostics from completed rejections without replacing the
            # clock-error file belonging to a previously published archive.
            rejected = error_path
            if out_path.exists() or error_path.exists():
                rejected = error_path.with_name(f"{error_path.stem}.rejected{error_path.suffix}")
            os.replace(errors, rejected)
            print(f"clock errors from rejected release: {rejected}")
        if should_publish(decision, stop_status):
            raise SystemExit("clock gate passed but no pre-cutoff ratings were kept")
        if decision != "proceed" and not gate_message:
            gate_message = (
                f"clock gate {decision}: matched {matched}, later {later}, "
                f"equal {equal}, earlier {earlier}, invalid {invalid}"
            )
        if not gate_message:
            gate_message = f"ratings download stopped at HTTP {stop_status}, not 404"
        raise SystemExit(gate_message)
    if dedup:
        table = dedup_table(pq.read_table(partial))
        temporary = partial.with_name("deduplicated")
        with pq.ParquetWriter(temporary, ratings_schema()) as writer:
            writer.write_table(table)
        os.replace(temporary, partial)
        n_rows = int(table.num_rows)
    else:
        n_rows = _dedup_rating_times(partial, shards)
        if manifest is not None:
            manifest.write_text(json.dumps({"shards": shards}, indent=2) + "\n")
    report = {
        "shards": shards,
        "matched_for_gate": matched,
        "strictly_later": later,
        "equal": equal,
        "earlier": earlier,
        "invalid": invalid,
        "clock_gate": decision,
        "clock_errors_dropped": clock_errors,
        "unknown_helpfulness_joined": unknown_helpfulness_joined,
        "unknown_helpfulness_dropped": unknown_helpfulness_pre_cutoff,
        "malformed_lines_skipped": skipped_lines,
        "rows": n_rows,
    }
    return report


def _finish_downloads(download_dir: Path) -> None:
    if any(download_dir.iterdir()):
        print(f"unprocessed ratings zip retained in {download_dir}")
    else:
        download_dir.rmdir()


def _millis(values: pd.Series) -> pd.Series:
    stamps = pd.to_datetime(values, utc=True)
    millis = stamps.astype("int64")
    if len(millis) and int(millis.max()) > 10**14:
        millis = millis // 10**6
    return millis.astype("int64")


def main() -> None:
    from community_notes_early_graph_triage.config import refuse_legacy_write

    refuse_legacy_write()


if __name__ == "__main__":
    main()
