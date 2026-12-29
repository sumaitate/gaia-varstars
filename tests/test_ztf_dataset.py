import numpy as np
import pandas as pd
import pytest

from gaia_variable_stars.ztf_dataset import (
    clean,
    get_photometry,
    label,
)


@pytest.fixture
def observations():
    return pd.DataFrame({
        "source_id": [1, 1, 1, 1, 1],
        "hjd": [
            2450000.5,
            2450001.5,
            2450002.5,
            2450003.5,
            2450000.5,
        ],
        "mag": [15.0, 15.1, 15.2, 15.3, 15.0],
        "magerr": [0.01, 0.01, 0.01, -0.01, 0.01],
        "catflags": [0, 1, 0, 0, 0],
        "filtercode": ["zr", "zr", "zg", "zr", "zr"],
    })


def test_clean(observations):
    result = clean(observations)

    assert len(result) == 1
    assert result["time"].iloc[0] == 50000
    assert result["magnitude"].iloc[0] == 15.0
    assert result["magnitude_error"].iloc[0] == 0.01


@pytest.mark.parametrize(
    "column, value",
    [
        ("hjd", np.nan),
        ("mag", np.inf),
        ("magerr", np.nan),
        ("magerr", 0.0),
        ("magerr", -0.1),
        ("catflags", 1),
        ("filtercode", "zg"),
    ],
)
def test_invalid_observations(observations, column, value):
    data = observations.iloc[[0]].copy()
    data[column] = value

    assert clean(data).empty


def test_duplicate_times_across_sources(observations):
    data = observations.iloc[[0, 4]].copy()
    data["source_id"] = [1, 2]

    result = clean(data)

    assert len(result) == 2
    assert result["source_id"].nunique() == 2


def test_input_preserved(observations):
    original = observations.copy(deep=True)

    clean(observations)

    pd.testing.assert_frame_equal(observations, original)


def test_duplicate_object_mapping():
    sources = pd.DataFrame({
        "source_id": [1, 2],
        "oid": [100, 100],
    })

    photometry = pd.DataFrame({
        "oid": [100],
        "mag": [15.0],
    })

    with pytest.raises(pd.errors.MergeError):
        label(sources, photometry)


def test_missing_cache(tmp_path):
    sources = pd.DataFrame({"oid": [100]})

    with pytest.raises(FileNotFoundError):
        get_photometry(
            sources,
            tmp_path / "missing.csv",
        )


def test_incomplete_cache(tmp_path):
    path = tmp_path / "photometry.csv"

    pd.DataFrame({
        "oid": [100],
        "hjd": [2450000.5],
        "mag": [15.0],
        "magerr": [0.01],
        "catflags": [0],
        "filtercode": ["zr"],
    }).to_csv(path, index=False)

    sources = pd.DataFrame({"oid": [100, 200]})

    with pytest.raises(ValueError, match="lack raw photometry"):
        get_photometry(sources, path)


def test_cached_photometry(tmp_path):
    path = tmp_path / "photometry.csv"

    pd.DataFrame({
        "oid": [100, 100, 200],
        "hjd": [2450000.5, 2450001.5, 2450002.5],
        "mag": [15.0, 15.1, 15.2],
        "magerr": [0.01, 0.01, 0.01],
        "catflags": [0, 0, 0],
        "filtercode": ["zr", "zr", "zr"],
    }).to_csv(path, index=False)

    sources = pd.DataFrame({"oid": [100]})

    result = get_photometry(sources, path)

    assert len(result) == 2
    assert result["oid"].eq(100).all()