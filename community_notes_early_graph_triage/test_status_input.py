from zipfile import ZipFile

import pandas as pd

from community_notes_early_graph_triage.data.labels import CRH, NMR, load_status


def test_load_status_reads_the_same_payload_from_tsv_and_zip(tmp_path):
    note_ids = ["18446744073709551616", "18446744073709551617"]
    payload = (
        "noteId\tcreatedAtMillis\ttimestampMillisOfFirstNonNMRStatus\tfirstNonNMRStatus"
        "\tcurrentStatus\ttimestampMillisOfCurrentStatus\tmostRecentNonNMRStatus"
        "\ttimestampMillisOfStatusLock\tunused\n"
        f"{note_ids[0]}\t1704067200000\t1704070800000\t{CRH}\t{CRH}\t1704070800000\t{CRH}\t\tignored\n"
        f"{note_ids[1]}\t1704067200001\t-1\t\t{NMR}\t0\t\t\tignored\n"
    )
    tsv = tmp_path / "noteStatusHistory.tsv"
    tsv.write_text(payload, encoding="utf-8")
    archive_path = tsv.with_suffix(".zip")
    with ZipFile(archive_path, "w") as archive:
        archive.writestr(tsv.name, payload)

    zipped = load_status(archive_path)
    extensionless_zip = archive_path.rename(archive_path.with_suffix(""))
    pd.testing.assert_frame_equal(load_status(extensionless_zip), zipped)
    plain = load_status(tsv)
    pd.testing.assert_frame_equal(plain, zipped)

    assert plain["noteId"].tolist() == note_ids
    assert plain["currentStatus"].tolist() == [CRH, NMR]
    assert plain["latestNonNMRStatus"].tolist() == [CRH, ""]
    assert plain.loc[0, "timestampMillisOfFirstNonNMRStatus"] == 1704070800000
    assert pd.isna(plain.loc[1, "timestampMillisOfFirstNonNMRStatus"])
    assert pd.isna(plain.loc[1, "timestampMillisOfCurrentStatus"])
    assert plain["timestampMillisOfStatusLock"].isna().all()
    assert plain.loc[1, "created"] == pd.Timestamp("2024-01-01T00:00:00.001Z")
    assert plain["month"].tolist() == ["2024-01", "2024-01"]
    assert "unused" not in plain
