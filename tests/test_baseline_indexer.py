import json
import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

# Far below any physical difference, in Å for the cell and basis vectors,
# and far above the 1e-14 to 2e-11 that a change in Eigen's arithmetic order
# moves the refined cells by
TOLERANCE = 1e-9


def _assert_equal_to_rounding(actual: object, expected: object, path: str) -> None:
    """
    Compare indexer JSON output against a reference, numbers to TOLERANCE.

    Walks the expected structure, so a missing or extra key, a changed
    length or a changed string fails exactly; only floating-point values
    are allowed to differ, and the failure names the key that did.
    """
    # Containers must match in shape before their contents are compared
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected a dict, got {actual!r}"
        assert actual.keys() == expected.keys(), f"{path}: keys differ"
        for key in expected:
            _assert_equal_to_rounding(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"{path}: expected a list, got {actual!r}"
        assert len(actual) == len(expected), f"{path}: lengths differ"
        for index, (a, e) in enumerate(zip(actual, expected)):
            _assert_equal_to_rounding(a, e, f"{path}[{index}]")

    # Numbers within the tolerance; strings and anything else exactly
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert actual == pytest.approx(expected, abs=TOLERANCE), (
            f"{path}: {actual!r} differs from {expected!r}"
        )
    else:
        assert actual == expected, f"{path}: {actual!r} differs from {expected!r}"


def test_baseline_indexer(tmp_path, dials_data):
    indexer_path: str | Path | None = os.getenv("INDEXER")
    assert indexer_path is not None
    source = dials_data("indexing_test_data") / "ins14_24_strong.refl.gz"
    expts = dials_data("indexing_test_data") / "ins14_24_imported.expt"
    shutil.copy(source, tmp_path / source.name)
    subprocess.run(["gunzip", source.name], cwd=tmp_path)
    subprocess.run(
        [
            indexer_path,
            "-r",
            "ins14_24_strong.refl",
            "-e",
            os.fspath(expts),
            "--max-cell",
            "100",
            "--dmin",
            "1.81",
            "--max-refine",
            "5",
            "--test",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    with open(tmp_path / "candidate_vectors.json", "r") as f:
        candidate_vectors = json.load(f)
    expected_output = {
        "00": [-0.38288460328028456, -16.046345646564774, 2.9586537526204055],
        "01": [-41.00043348644091, 6.374347624571426, 53.04086788840915],
        "02": [-25.233528614044186, -61.114115715026855, 14.959117174148561],
        "03": [-15.894061997532845, 63.236873000860214, 38.00999879837036],
        "04": [-0.45249998569488525, -13.574999570846558, 8.144999742507935],
        "05": [-18.778749406337738, -87.10624724626541, -90.95249712467194],
        "06": [-75.11499762535095, -18.09999942779541, 0.0],
        "07": [-8.144999742507935, -90.04749715328217, -25.339999198913574],
        "08": [-59.72999811172485, -82.35499739646912, -37.33124881982803],
        "09": [0.0, 1.809999942779541, -9.954999685287476],
        "10": [1.809999942779541, 26.244999170303345, 36.19999885559082],
    }
    _assert_equal_to_rounding(
        candidate_vectors, expected_output, "candidate_vectors.json"
    )

    with open(tmp_path / "candidate_crystals.json", "r") as f:
        candidate_crystals = json.load(f)
    expected_crystals_output = {
        "0": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    -0.18117908994595625,
                    2.925111461549418,
                    5.902879986229617,
                ],
                "real_space_b": [
                    0.03559985474892985,
                    -15.049653294418473,
                    9.115834341328076,
                ],
                "real_space_c": [
                    26.479454669416388,
                    -0.3449420589761308,
                    2.371600664503307,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.10682492581602374,
            "indexed_score": 0.6629650127224291,
            "num_indexed": 36.0,
            "rmsd_score": 2.215528871705436,
            "rmsdxy": 3.3695211890197894,
            "score": 2.8784938844278654,
            "volume_score": 0.0,
        },
        "1": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    0.4443984574321844,
                    15.397383011820239,
                    -3.079705244665661,
                ],
                "real_space_b": [
                    -23.66042819859295,
                    2.4592187181357423,
                    3.0708177581369984,
                ],
                "real_space_c": [
                    6.853411238760634,
                    10.337280048759144,
                    43.301900303258584,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.13353115727002968,
            "indexed_score": 0.34103691783506696,
            "num_indexed": 45.0,
            "rmsd_score": 0.8625323606011348,
            "rmsdxy": 1.3190937356198023,
            "score": 3.6703242830691867,
            "volume_score": 2.4667550046329847,
        },
        "2": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    -0.399744954447093,
                    -14.265647820981046,
                    8.384873874644411,
                ],
                "real_space_b": [
                    -22.874710052471034,
                    -6.9702516393986285,
                    -16.911708276797413,
                ],
                "real_space_c": [
                    40.08535684109814,
                    -19.866142817415643,
                    -43.09151513282323,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.08902077151335312,
            "indexed_score": 0.9259994185562226,
            "num_indexed": 30.0,
            "rmsd_score": 0.5272488419827298,
            "rmsdxy": 1.0455510962719914,
            "score": 4.739910689424699,
            "volume_score": 3.2866624288857462,
        },
        "3": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    0.372859967415607,
                    16.236240999293372,
                    -3.004600494559617,
                ],
                "real_space_b": [
                    40.7524423144875,
                    -6.5919223512940786,
                    -52.764033201067846,
                ],
                "real_space_c": [
                    -57.52092890236467,
                    -0.9869785720940496,
                    -52.54616349991282,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.16913946587537093,
            "indexed_score": 0.0,
            "num_indexed": 57.0,
            "rmsd_score": 0.0,
            "rmsdxy": 0.7254835093159192,
            "score": 4.801016438345032,
            "volume_score": 4.801016438345032,
        },
        "4": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    -0.4146840841445518,
                    -13.76082178853724,
                    8.227099747873288,
                ],
                "real_space_b": [
                    -23.215415692936038,
                    -2.827628246114253,
                    -17.40108058662006,
                ],
                "real_space_c": [
                    40.365398813193515,
                    -19.691121358787168,
                    -44.46319960483221,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.0830860534124629,
            "indexed_score": 1.0255350921071376,
            "num_indexed": 28.0,
            "rmsd_score": 0.7329214109209752,
            "rmsdxy": 1.2057544523287198,
            "score": 4.984008054813417,
            "volume_score": 3.225551551785305,
        },
    }
    _assert_equal_to_rounding(
        candidate_crystals, expected_crystals_output, "candidate_crystals.json"
    )

    assert (tmp_path / "indexed.refl").is_file()
    assert (tmp_path / "indexed.expt").is_file()
    with h5py.File(tmp_path / "indexed.refl") as f:
        flags = f["/dials/processing/group_0/flags"]
        assert len(flags) == 703
        n_indexed = np.sum(np.array(flags, dtype=int) == 36)
        n_unindexed = np.sum(np.array(flags, dtype=int) == 32)
        assert n_indexed == 66
        assert n_unindexed == 637


def test_baseline_indexer_c2sum(tmp_path, dials_data):
    indexer_path: str | Path | None = os.getenv("INDEXER")
    assert indexer_path is not None
    source = dials_data("indexing_test_data") / "c2sum_strong.refl.gz"
    expts = dials_data("indexing_test_data") / "c2sum_imported.expt"
    shutil.copy(source, tmp_path / source.name)
    subprocess.run(["gunzip", source.name], cwd=tmp_path)
    subprocess.run(
        [
            indexer_path,
            "-r",
            "c2sum_strong.refl",
            "-e",
            os.fspath(expts),
            "--max-cell",
            "94.4",
            "--dmin",
            "1.84",
            "--max-refine",
            "5",
            "--test",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    with open(tmp_path / "candidate_crystals.json", "r") as f:
        candidate_crystals = json.load(f)

    expected_crystals_output = {
        "0": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    34.176447096760505,
                    -7.465531643878653,
                    20.499295938622296,
                ],
                "real_space_b": [
                    16.64888751489814,
                    8.074816418736624,
                    -36.08659144204466,
                ],
                "real_space_c": [
                    0.9090478079886571,
                    66.87091967510354,
                    18.120212767554534,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.9792395858365287,
            "indexed_score": 0.005009416169085765,
            "num_indexed": 93724.0,
            "rmsd_score": 0.0,
            "rmsdxy": 0.07315120443183766,
            "score": 0.005182646919441678,
            "volume_score": 0.00017323075035591273,
        },
        "1": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    34.18374818595887,
                    -7.467626072535807,
                    20.50445688272627,
                ],
                "real_space_b": [
                    16.651984120326286,
                    8.075824442169399,
                    -36.0946553463258,
                ],
                "real_space_c": [
                    0.9094013984826859,
                    66.88657371273086,
                    18.122855225216053,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.9822172999968656,
            "indexed_score": 0.0006290631941424409,
            "num_indexed": 94009.0,
            "rmsd_score": 0.010656202299126338,
            "rmsdxy": 0.07369352278781341,
            "score": 0.01241374540465898,
            "volume_score": 0.001128479911390201,
        },
        "2": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    34.17418115011727,
                    -7.465041069880407,
                    20.49820586616115,
                ],
                "real_space_b": [
                    16.649635762783628,
                    8.073692168246081,
                    -36.08573563804629,
                ],
                "real_space_c": [
                    0.906030203609859,
                    66.86753410951958,
                    18.12220820844476,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.9758334987618978,
            "indexed_score": 0.010036286971724262,
            "num_indexed": 93398.0,
            "rmsd_score": 0.012428936718313022,
            "rmsdxy": 0.07378413052950243,
            "score": 0.022465223690037284,
            "volume_score": 0.0,
        },
        "3": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    -16.649297842996415,
                    -8.073411866353421,
                    36.08977060680766,
                ],
                "real_space_b": [
                    -34.18079680803847,
                    7.464599378062225,
                    -20.500365994955217,
                ],
                "real_space_c": [
                    -0.9080526533298181,
                    -66.87761365764652,
                    -18.12028932767064,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.9826456729111597,
            "indexed_score": 0.0,
            "num_indexed": 94050.0,
            "rmsd_score": 0.022281575307604662,
            "rmsdxy": 0.0742897511663118,
            "score": 0.022833053593752872,
            "volume_score": 0.0005514782861482104,
        },
        "4": {
            "crystal": {
                "__id__": "crystal",
                "real_space_a": [
                    34.18109717480621,
                    -7.465963862465138,
                    20.50198907592772,
                ],
                "real_space_b": [
                    16.651172874793282,
                    8.075339148851587,
                    -36.09154254059847,
                ],
                "real_space_c": [
                    0.9103783522622728,
                    66.88134152191219,
                    18.11912667236624,
                ],
                "space_group_hall_symbol": "P 1",
            },
            "fraction_indexed": 0.9777141603368474,
            "indexed_score": 0.007258548785185975,
            "num_indexed": 93578.0,
            "rmsd_score": 0.03407197144076202,
            "rmsdxy": 0.07489937031694549,
            "score": 0.04209598568953157,
            "volume_score": 0.0007654654635835811,
        },
    }
    _assert_equal_to_rounding(
        candidate_crystals, expected_crystals_output, "candidate_crystals.json"
    )

    with h5py.File(tmp_path / "indexed.refl") as f:
        flags = f["/dials/processing/group_0/flags"]
        assert len(flags) == 107999
        n_indexed = np.sum(np.array(flags, dtype=int) == 36)
        n_unindexed = np.sum(np.array(flags, dtype=int) == 32)
        assert n_indexed == 107265
        assert n_unindexed == 734
