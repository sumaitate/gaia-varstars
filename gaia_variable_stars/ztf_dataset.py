from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from gaia_variable_stars.config import (
    INTERIM_ROOT,
    MIN_POINTS,
    PROJECT_ROOT,
    RAW_ROOT,
    SOURCE_FILE,
)


RELEASE = "ztf_dr24"
RADIUS = 1 / 3600
BATCH_SIZE = 10

API = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"

SPLITS = PROJECT_ROOT / "splits"

ZTF_SOURCES = RAW_ROOT / "ztf_sources.csv"
ZTF_PHOTOMETRY = RAW_ROOT / "ztf_photometry.csv"
ZTF_LABELED = INTERIM_ROOT / "ztf_labeled.csv"
ZTF_CLEAN = INTERIM_ROOT / "ztf_clean.csv"


def get_sources():
    sources = pd.read_csv(
        SOURCE_FILE,
        dtype={"source_id": "int64"},
    )

    splits = pd.concat(
        [
            pd.read_csv(
                SPLITS / f"{name}_source_ids.csv",
                dtype={"source_id": "int64"},
            ).assign(split=name)
            for name in ["train", "validation", "test"]
        ],
        ignore_index=True,
    )

    if not splits["source_id"].isin(sources["source_id"]).all():
        raise ValueError("Split files contain unknown Gaia sources.")

    return sources.merge(
        splits,
        on="source_id",
        validate="one_to_one",
    )


def match(sources, bands=("zr",)):
    from astropy.table import Table
    from astroquery.ipac.irsa import Irsa

    filters = {"zg": 1, "zr": 2}
    fids = ", ".join(str(filters[band]) for band in bands)

    if not fids:
        raise ValueError("At least one ZTF band is required.")

    upload = Table.from_pandas(
        sources[["source_id", "ra", "dec"]]
    )

    query = f"""
    SELECT
        gaia.source_id,
        ztf.oid,
        ztf.fid,
        ztf.ra AS ztf_ra,
        ztf.dec AS ztf_dec,
        ztf.nobs,
        DISTANCE(
            POINT(gaia.ra, gaia.dec),
            POINT(ztf.ra, ztf.dec)
        ) AS separation
    FROM TAP_UPLOAD.sources AS gaia,
         ztf_objects_dr24 AS ztf
    WHERE CONTAINS(
        POINT(ztf.ra, ztf.dec),
        CIRCLE(
            gaia.ra,
            gaia.dec,
            {RADIUS:.12f}
        )
    ) = 1
      AND ztf.fid IN ({fids})
      AND ztf.nobs >= {MIN_POINTS}
    """

    result = Irsa.tap.run_async(
        query,
        uploads={"sources": upload},
    )

    matches = (
        result.to_table()
        .to_pandas()
        .sort_values(
            ["separation", "nobs", "oid"],
            ascending=[True, False, True],
        )
        .drop_duplicates("oid")
        .drop_duplicates(["source_id", "fid"])
    )

    matches["oid"] = matches["oid"].astype("Int64")

    return sources.merge(
        matches,
        on="source_id",
        how="left",
        validate="one_to_many",
    )


def download(objects):
    import requests

    ids = list(dict.fromkeys(int(oid) for oid in objects))

    if not 1 <= len(ids) <= BATCH_SIZE:
        raise ValueError(
            f"Request between 1 and {BATCH_SIZE} objects."
        )

    response = requests.get(
        API,
        params={
            "ID": ids,
            "COLLECTION": RELEASE,
            "FORMAT": "csv",
        },
        timeout=(15, 60),
    )

    response.raise_for_status()

    result = pd.read_csv(
        BytesIO(response.content),
        dtype={"oid": "int64"},
    )

    required = {
        "oid",
        "hjd",
        "mag",
        "magerr",
        "catflags",
        "filtercode",
    }

    missing = required.difference(result.columns)

    if missing:
        raise ValueError(
            f"Missing ZTF columns: {sorted(missing)}"
        )

    received = set(result["oid"])

    if received != set(ids):
        raise ValueError(
            f"Missing objects: {sorted(set(ids) - received)}. "
            f"Unexpected objects: {sorted(received - set(ids))}."
        )

    return result


def get_matches():
    matches = pd.read_csv(
        ZTF_SOURCES,
        dtype={
            "source_id": "int64",
            "oid": "Int64",
        },
    )

    required = {
        "source_id",
        "oid",
        "class_name",
        "n_g_epochs",
        "gaia_period",
    }

    missing = required.difference(matches.columns)

    if missing:
        raise ValueError(
            f"Missing source columns: {sorted(missing)}"
        )

    matches = matches.dropna(subset=["oid"]).copy()

    if "fid" in matches:
        matches = matches.loc[matches["fid"].eq(2)].copy()

    matches = matches.loc[
        matches["n_g_epochs"].ge(MIN_POINTS)
    ].copy()

    matches["oid"] = matches["oid"].astype("int64")

    if matches.empty:
        raise ValueError("No eligible ZTF matches.")

    if not matches["source_id"].is_unique:
        raise ValueError("Multiple r-band objects per Gaia source.")

    if not matches["oid"].is_unique:
        raise ValueError("Multiple Gaia sources per ZTF object.")

    return matches


def get_photometry(sources, output=ZTF_PHOTOMETRY):
    output = Path(output)

    if not output.is_file():
        raise FileNotFoundError(
            f"Local ZTF photometry unavailable: {output}"
        )

    photometry = pd.read_csv(
        output,
        dtype={"oid": "int64"},
    )

    required = {
        "oid",
        "hjd",
        "mag",
        "magerr",
        "catflags",
        "filtercode",
    }

    missing = required.difference(photometry.columns)

    if missing:
        raise ValueError(
            f"Missing photometry columns: {sorted(missing)}"
        )

    ids = sources["oid"].dropna().astype("int64")

    missing_ids = set(ids) - set(photometry["oid"])

    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} matched objects lack raw photometry."
        )

    return photometry.loc[
        photometry["oid"].isin(ids)
    ].copy()


def label(sources, photometry):
    mapping = sources.dropna(subset=["oid"]).copy()

    mapping["oid"] = mapping["oid"].astype("int64")

    return photometry.merge(
        mapping,
        on="oid",
        how="inner",
        suffixes=("_ztf", ""),
        validate="many_to_one",
    )


def clean(data, bands=("zr",)):
    data = data.rename(columns={
        "hjd": "time",
        "mag": "magnitude",
        "magerr": "magnitude_error",
    }).copy()

    for column in [
        "time",
        "magnitude",
        "magnitude_error",
        "catflags",
    ]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    valid = (
        data["catflags"].eq(0)
        & data["filtercode"].isin(bands)
        & np.isfinite(data["time"])
        & np.isfinite(data["magnitude"])
        & np.isfinite(data["magnitude_error"])
        & data["magnitude_error"].gt(0)
    )

    cleaned = data.loc[valid].copy()

    cleaned["time"] -= 2400000.5

    return (
        cleaned
        .sort_values(["source_id", "filtercode", "time"])
        .drop_duplicates(["source_id", "filtercode", "time"])
        .reset_index(drop=True)
    )


def get_data():
    sources = get_matches()
    photometry = get_photometry(sources)

    return sources, photometry


def audit():
    sources, raw = get_data()

    gaia = pd.read_csv(
        SOURCE_FILE,
        dtype={"source_id": "int64"},
    ).set_index("source_id", verify_integrity=True)

    matched = sources.set_index(
        "source_id",
        verify_integrity=True,
    )

    reference = gaia.loc[matched.index]

    if not matched["class_name"].equals(reference["class_name"]):
        raise ValueError("Gaia and ZTF source labels disagree.")

    np.testing.assert_allclose(
        matched["gaia_period"],
        reference["gaia_period"],
        rtol=1e-12,
        atol=0,
        equal_nan=False,
    )

    np.testing.assert_array_equal(
        matched["n_g_epochs"],
        reference["n_g_epochs"],
    )

    data = label(sources, raw)

    data["catflags"] = pd.to_numeric(
        data["catflags"],
        errors="coerce",
    )

    red = data.loc[data["filtercode"].eq("zr")]
    unflagged = red.loc[red["catflags"].eq(0)]
    cleaned = clean(data)

    for name, frame in {
        "raw_epochs": data,
        "red_epochs": red,
        "unflagged_epochs": unflagged,
        "usable_epochs": cleaned,
    }.items():
        sources[name] = (
            sources["oid"]
            .map(frame.groupby("oid").size())
            .fillna(0)
            .astype(int)
        )

    sources["reason"] = np.select(
        [
            sources["raw_epochs"].eq(0),
            sources["red_epochs"].lt(MIN_POINTS),
            sources["unflagged_epochs"].lt(MIN_POINTS),
            sources["usable_epochs"].lt(MIN_POINTS),
        ],
        [
            "No raw data",
            "Insufficient r-band observations",
            "Quality flags",
            "Invalid or duplicate observations",
        ],
        default="Retained",
    )

    print("\nSelection by class\n")

    print(
        pd.crosstab(
            sources["class_name"],
            sources["reason"],
        ).to_string()
    )

    excluded = sources.loc[
        sources["usable_epochs"].lt(MIN_POINTS)
    ]

    columns = [
        "source_id",
        "oid",
        "class_name",
        "raw_epochs",
        "red_epochs",
        "unflagged_epochs",
        "usable_epochs",
        "reason",
    ]

    print("\nExcluded sources\n")

    print(
        excluded[columns]
        .sort_values("raw_epochs", ascending=False)
        .to_string(index=False)
    )

    eligible = sources.loc[
        sources["usable_epochs"].ge(MIN_POINTS),
        "oid",
    ]

    expected = cleaned.loc[
        cleaned["oid"].isin(eligible)
    ]

    saved = pd.read_csv(
        ZTF_CLEAN,
        dtype={
            "source_id": "int64",
            "oid": "int64",
        },
    )

    keys = ["source_id", "oid", "time"]

    fields = keys + [
        "magnitude",
        "magnitude_error",
        "filtercode",
        "catflags",
        "class_name",
        "gaia_period",
    ]

    def ordered(frame):
        return (
            frame[fields]
            .sort_values(keys)
            .reset_index(drop=True)
        )

    left = ordered(expected)
    right = ordered(saved)

    pd.testing.assert_frame_equal(
        left[["source_id", "oid"]],
        right[["source_id", "oid"]],
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        left,
        right,
        check_dtype=False,
        rtol=0,
        atol=1e-9,
    )

    print("\nEligible matches:", len(sources))
    print("Excluded matches:", len(excluded))
    print("Retained sources:", len(eligible))
    print("Clean observations:", len(saved))
    print("Saved photometry matches reconstructed photometry.")


def main():
    audit()


if __name__ == "__main__":
    main()