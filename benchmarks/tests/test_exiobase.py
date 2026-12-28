import sys
from types import SimpleNamespace

import click
import numpy as np
import pytest

from fastlca_benchmarks.formats import exiobase
from fastlca_benchmarks.matrix import Matrices, identity_minus


def test_exiobase_tables(write_zip):
    files = {
        "IOT/satellite/x.txt.old": "",
        "IOT/A.txt": "region\t\tAT\tBE\nsector\t\tRice\tWheat\nregion\tsector\t\t\n"
        "AT\tRice\t0.5\t0\nBE\tWheat\t1e-3\t0.25\n",
        "IOT/x.txt": "region\tsector\tindout\nAT\tRice\t2\nBE\tWheat\t0\n",
    }
    archive = write_zip(files)
    amounts, sectors = exiobase.read_square_table(archive, "A.txt")
    assert sectors == [("AT", "Rice"), ("BE", "Wheat")]
    assert amounts.tolist() == [[0.5, 0], [0.001, 0.25]]
    assert np.array_equal(exiobase.read_output(archive, sectors), [2, 0])


@pytest.mark.parametrize("off", [False, True])
def test_exiobase_one_small_sector_that_is_off_fails_the_build(write_zip, off):
    # the total is right to 1e-9: only the small sector is 1e-5 off
    small = "0.1" if not off else "0.100001"
    archive = write_zip(
        {
            "IOT/Y.txt": "region\t\tAT\ncategory\t\tHouseholds\nregion\tsector\t\n"
            "AT\tRice\t1000000\nBE\tWheat\t0.1\n",
            "IOT/x.txt": f"region\tsector\tindout\nAT\tRice\t1000000\nBE\tWheat\t{small}\n",
        }
    )
    matrices = Matrices(
        identity_minus(np.zeros((2, 2))), products=[("AT", "Rice"), ("BE", "Wheat")]
    )
    if off:
        with pytest.raises(click.ClickException, match="1 sectors with output are more than"):
            exiobase.verify(archive, matrices)
    else:
        assert "none of the 2 sectors" in exiobase.verify(archive, matrices)


def test_exiobase_keeps_no_log_with_the_name_of_the_user(tmp_path, monkeypatch):
    def download(folder, **options):
        (folder / "download_log.json").write_text("the user and the machine")
        (folder / "IOT_2022_pxp.zip").touch()

    monkeypatch.setitem(sys.modules, "pymrio", SimpleNamespace(download_exiobase3=download))
    exiobase.download(tmp_path, doi="none")
    assert [path.name for path in tmp_path.iterdir()] == ["IOT_2022_pxp.zip"]
