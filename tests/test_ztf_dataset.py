import pandas as pd

from gaia_variable_stars.ztf_dataset import clean


def test_clean():
    data = pd.DataFrame({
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

    result = clean(data)

    assert len(result) == 1
    assert result["time"].iloc[0] == 50000
    assert result["magnitude"].iloc[0] == 15.0
    assert result["magnitude_error"].iloc[0] == 0.01