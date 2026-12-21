from pathlib import Path


def test_package_has_no_private_paths_or_default_local_addresses():
    forbidden = ["localhost", "/Users/", "127.0.0.1", "llmdev", "variable-params", "chu1", "ngrok", "hallucination-cure"]
    root = Path(__file__).resolve().parents[1] / "src"
    findings = [(str(path.relative_to(root)), token) for path in root.rglob("*.py")
                for token in forbidden if token in path.read_text(encoding="utf-8")]
    assert not findings, findings
