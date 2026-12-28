import hashlib

from click.testing import CliRunner

from fastlca_benchmarks import datasets
from fastlca_benchmarks.cli import main

ONE = "return Matrices(sum_exchanges([1.0], [0], [0], (1, 1)))"


def bench(*arguments: str):
    return CliRunner().invoke(main, arguments)


def test_a_file_with_another_checksum_stops_the_build(add_dataset):
    sha256 = hashlib.sha256(b"the right file").hexdigest()
    folder = add_dataset("1", ONE, files=f'(RawFile("table.txt", "{sha256}"),)')
    assert bench("data", "build", "invented/1").exit_code == 1  # no file yet

    (folder / "raw" / "table.txt").write_bytes(b"another file")
    result = bench("data", "build", "invented/1")
    assert result.exit_code == 1
    assert "is not the file this pipeline was written for" in result.output
    assert not (folder / "output").exists()

    (folder / "raw" / "table.txt").write_bytes(b"the right file")
    assert bench("data", "build", "invented/1").exit_code == 0
    assert datasets.pipelines(("invented/1",))[0].state() == "built"


def test_fetch_checks_a_download_and_names_the_files_to_get_by_hand(add_dataset, tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("content")
    sha256 = hashlib.sha256(b"content").hexdigest()
    files = f'(RawFile("a.txt", "{sha256}", "{source.as_uri()}"), RawFile("b.txt", "0"))'
    folder = add_dataset("1", ONE, files=files)
    result = bench("data", "fetch", "invented/1")
    assert result.exit_code == 0
    assert (folder / "raw" / "a.txt").read_text() == "content"
    assert "https://example.org" in result.output
    assert "b.txt" in result.output

    (folder / "raw" / "a.txt").unlink()
    source.write_text("changed")
    assert bench("data", "fetch", "invented/1").exit_code == 1


def test_a_build_that_fails_leaves_no_dataset(add_dataset):
    folder = add_dataset("1", "return Matrices(sum_exchanges([1.0], [0], [0], (2, 2)))")
    result = bench("data", "build", "invented/1")
    assert "A has no entry in column 1" in result.output
    assert not (folder / "output" / "dataset.json").exists()


def test_a_build_prints_the_size_and_what_it_counted(add_dataset):
    counted = "return Matrices(sum_exchanges([1.0], [0], [0], (1, 1)), counts={'cut off': 3})"
    add_dataset("1", counted)
    said = bench("data", "build", "invented/1").output
    assert "n = 1, 1 nonzeros" in said and "cut off: 3" in said


def test_every_pipeline_of_the_repository_loads():
    for pipeline in datasets.pipelines():
        assert pipeline.dataset.credit
        assert bool(pipeline.dataset.verifies) == hasattr(pipeline.module, "verify")


def test_messages_show_paths_from_the_current_folder(add_dataset, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    add_dataset("1", "return None", files="(RawFile('a.zip', 'x'),)")
    said = bench("data", "fetch", "invented/1").output
    (tmp_path / "data/invented/1/raw/a.zip").touch()
    said += bench("data", "build", "invented/1").output
    assert "data/invented/1/raw" in said and "data/invented/1/raw/a.zip is not" in said
    assert str(tmp_path) not in said
