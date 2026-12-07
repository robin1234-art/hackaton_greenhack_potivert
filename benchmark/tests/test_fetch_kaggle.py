import zipfile

from benchmark.fetch_kaggle import extract


def make_zip(path, names):
    with zipfile.ZipFile(path, "w") as zipped:
        for name in names:
            zipped.writestr(name, "new")
    return path


def test_extract_keeps_results_and_models_only(tmp_path):
    archive = make_zip(
        tmp_path / "results.zip",
        [
            "benchmark/results/ft_minilm/a_cv_x.json",
            "models/ft_minilm/model.safetensors",
            "benchmark/run.py",
            "models/finetune.py",
            "models/ft_minilm/..",
            "../outside.json",
        ],
    )
    added = extract(archive, tmp_path / "repo")
    assert added == [
        "benchmark/results/ft_minilm/a_cv_x.json",
        "models/ft_minilm/model.safetensors",
    ]
    assert not (tmp_path / "outside.json").exists()


def test_extract_never_overwrites(tmp_path):
    name = "benchmark/results/ft_minilm/a_cv_x.json"
    existing = tmp_path / "repo" / name
    existing.parent.mkdir(parents=True)
    existing.write_text("old")
    assert extract(make_zip(tmp_path / "results.zip", [name]), tmp_path / "repo") == []
    assert existing.read_text() == "old"
