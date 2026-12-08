import hashlib

from community_notes_early_graph_triage import metrics


def test_code_provenance_hashes_nested_python_files_by_relative_path(tmp_path, monkeypatch):
    root = tmp_path / "package"
    files = {
        "study/fit.py": b"seed = 1\n",
        "report/internal/fit.py": b"seed = 1\n",
        "metrics.py": b"version = 1\n",
        "report/results.json": b"{}\n",
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (tmp_path / "outside.py").write_bytes(b"version = 2\n")
    monkeypatch.setattr(metrics, "__file__", str(root / "metrics.py"))

    original = b"metrics.py\0version = 1\nreport/internal/fit.py\0seed = 1\nstudy/fit.py\0seed = 1\n"
    assert metrics.code_provenance()["cn_sha256"] == hashlib.sha256(original).hexdigest()

    (root / "report/internal/fit.py").write_bytes(b"seed = 2\n")
    changed = original.replace(b"report/internal/fit.py\0seed = 1\n", b"report/internal/fit.py\0seed = 2\n")
    assert metrics.code_provenance()["cn_sha256"] == hashlib.sha256(changed).hexdigest()
