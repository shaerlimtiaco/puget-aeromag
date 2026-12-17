"""Tests for the aeromag-qc command, run against small CSV files in a temp folder."""

import pytest

from aeromag_qc.cli import main
from test_crossovers import make_survey


def write_survey(tmp_path, **kwargs):
    df = make_survey(**kwargs)
    df["fiducial"] = range(len(df))
    path = tmp_path / "survey.csv"
    df.to_csv(path, index=False)
    return path


def test_crossovers_command_reports_the_planted_offset(tmp_path, capsys):
    path = write_survey(tmp_path, tie_offset=20.0)
    main(["crossovers", str(path)])
    out = capsys.readouterr().out
    assert "Crossovers: 10" in out
    assert "Median difference: -20.0" in out


def test_crossovers_command_saves_a_csv(tmp_path):
    path = write_survey(tmp_path)
    out_csv = tmp_path / "x.csv"
    main(["crossovers", str(path), "--out", str(out_csv)])
    assert out_csv.exists()


def test_gaps_command(tmp_path, capsys):
    main(["gaps", str(write_survey(tmp_path))])
    assert "Normal spacing" in capsys.readouterr().out


def test_missing_file_gives_a_clear_error(tmp_path):
    with pytest.raises(SystemExit) as err:
        main(["crossovers", str(tmp_path / "nope.csv")])
    assert "file not found" in str(err.value)


def test_missing_column_gives_a_clear_error(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("line_no,lat\n1,47.0\n")
    with pytest.raises(SystemExit) as err:
        main(["crossovers", str(path)])
    assert "missing column" in str(err.value)
