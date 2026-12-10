import json
import os
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

expected_output_crystals = [
    {
        "__id__": "crystal",
        "real_space_a": [
            -73.29345325440231,
            -0.9028375217137579,
            -28.67075316103809
        ],
        "real_space_b": [
            -1.3859178355488146,
            -78.92624522248903,
            5.233397629107098
        ],
        "real_space_c": [
            -14.52737648901398,
            3.016140888913352,
            33.21908156591643
        ],
        "space_group_hall_symbol": "P 1",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
            -48.11649242208382,
            -39.22137881966029,
            -43.06714766952155
        ],
        "real_space_b": [
            56.44573020121737,
            -54.17712347886188,
            -12.794160014702342
        ],
        "real_space_c": [
            -13.356240545635668,
            -20.378893746049886,
            26.70642296072247
        ],
        "space_group_hall_symbol": "P 1",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
            56.33484638174459,
            -13.160892619177224,
            57.438796088447766
        ],
        "real_space_b": [
            -15.43769018890611,
            70.40373444718311,
            35.05634721176809
        ],
        "real_space_c": [
            -25.711959894076493,
            -16.483102354278472,
            25.664189935238365
        ],
        "space_group_hall_symbol": "P 1",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
            25.82949940211307,
            73.18054426077322,
            15.651331923871345
        ],
        "real_space_b": [
            -12.943753625664684,
            20.652839462959346,
            -75.6633938618708
        ],
        "real_space_c": [
            -35.51940494291703,
            10.667319578652597,
            10.13001881292721
        ],
        "space_group_hall_symbol": "P 1",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
            32.9643694863426,
            -63.13546393034524,
            35.78219781201568
        ],
        "real_space_b": [
            -36.97973592100473,
            17.835625672903596,
            71.98040966556677
        ],
        "real_space_c": [
            -29.715073163128935,
            -21.32431779537069,
            -10.657497913210197
        ],
        "space_group_hall_symbol": "P 1",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
            -57.367668744038966,
            26.957807198349496,
            45.36059199400197
        ],
        "real_space_b": [
            -1.3740261491942949,
            68.25895290706589,
            -37.186292526797764
        ],
        "real_space_c": [
            -26.281135877497803,
            -14.400044331110168,
            -21.214854525473203
        ],
        "space_group_hall_symbol": "P 1",
    },
    {
        "__id__": "crystal",
            "real_space_a": [
                -22.15365138828456,
                9.13331903420456,
                -55.9644950763926
            ],
            "real_space_b": [
                -73.96757946713558,
                -21.086938257367084,
                12.83928698363791
            ],
            "real_space_c": [
                -8.567169538471862,
                36.52072392067199,
                5.2597458415740235
            ],
            "space_group_hall_symbol": "P 1",
        },
]


def make_imported_expt(dials_data, tmp_path):
    data = {"__id__": "ExperimentList"}
    data["experiment"] = [
        {
            "__id__": "Experiment",
            "identifier": f"{i}",
            "beam": 0,
            "detector": 0,
            "goniometer": 0,
            "scan": i,
            "imageset": 0,
        }
        for i in range(0, 20)
    ]
    data["scan"] = [
        {
            "image_range": [i, i],
            "batch_offset": 0,
            "properties": {
                "epochs": [0.0],
                "exposure_time": [0.0],
                "oscillation": [0.0],
                "oscillation_width": [0.0],
            },
            "valid_image_ranges": {},
        }
        for i in range(1, 21)
    ]
    data["imageset"] = [
        {
            "__id__": "ImageSequence",
            "template": str(dials_data("lysozyme_ssx_25keV") / "lysozyme_25keV.nxs"),
            "single_file_indices": list(range(0, 20)),
            "mask": "",
            "gain": "",
            "pedestal": "",
            "dx": "",
            "dy": "",
            "params": {"dynamic_shadowing": "Auto", "multi_panel": False},
        }
    ]
    data["beam"] = [
        {
            "__id__": "monochromatic",
            "direction": [0.0, 0.0, 1.0],
            "wavelength": 0.4959,
            "divergence": 0.0,
            "sigma_divergence": 0.0,
            "polarization_normal": [0.0, 1.0, 0.0],
            "polarization_fraction": 0.999,
            "flux": 0.0,
            "transmission": 1.0,
            "probe": "x-ray",
            "sample_to_source_distance": 0.0,
        }
    ]
    data["detector"] = [
        {
            "panels": [
                {
                    "name": "/entry/instrument/detector/module",
                    "type": "SENSOR_PAD",
                    "fast_axis": [1.0, 0.0, 0.0],
                    "slow_axis": [0.0, -1.0, 0.0],
                    "origin": [-119.625, 126.90, -420.33],
                    "raw_image_offset": [0, 0],
                    "image_size": [3108, 3262],
                    "pixel_size": [0.075, 0.075],
                    "trusted_range": [-1.0, 50649.0],
                    "thickness": 0.75,
                    "material": "CdTe",
                    "mu": 7.285849919020173,
                    "identifier": "",
                    "mask": [],
                    "gain": 1.0,
                    "pedestal": 0.0,
                    "px_mm_strategy": {"type": "ParallaxCorrectedPxMmStrategy"},
                }
            ],
            "hierarchy": {
                "name": "",
                "type": "",
                "fast_axis": [1.0, 0.0, 0.0],
                "slow_axis": [0.0, 1.0, 0.0],
                "origin": [-0.20550000000000068, 0.030750000000011823, 0.0],
                "raw_image_offset": [0, 0],
                "image_size": [0, 0],
                "pixel_size": [0.0, 0.0],
                "trusted_range": [0.0, 0.0],
                "thickness": 0.0,
                "material": "",
                "mu": 0.0,
                "identifier": "",
                "mask": [],
                "gain": 1.0,
                "pedestal": 0.0,
                "px_mm_strategy": {"type": "SimplePxMmStrategy"},
                "children": [{"panel": 0}],
            },
        }
    ]
    data["goniometer"] = [
        {
            "rotation_axis": [1.0, 0.0, 0.0],
            "fixed_rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            "setting_rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    ]
    data["crystal"] = []
    data["profile"] = []
    data["scaling_model"] = []
    with open(tmp_path / "imported.expt", "w") as f:
        json.dump(data, f)


def test_gpu_ssx_index_integrate(dials_data, tmp_path):
    """
    Test the GPU SSX indexing and integration code.

    First runs spotfinding and then ssx_index.py script, then ssx_integrate.
    Skips if ffbidx is not sourced/available.
    """
    try:
        import ffbidx  # noqa: F401
    except ModuleNotFoundError:
        pytest.skip("ffbidx not installed")
    try:
        ffbidx.Indexer()
        ffbidx.runtime_check()
    except RuntimeError:
        pytest.skip("ffbidx installed but not functional on this system")

    # dials.import $(dials.data get -q lysozyme_ssx_25keV)/lysozyme_25keV.nxs \
    #   distance=420.33 fast_slow_beam_centre=1597.74,1692.41 image_range=1,20
    make_imported_expt(dials_data, tmp_path)
    imported_expt = tmp_path / "imported.expt"
    assert imported_expt.exists()

    # First do spotfinding
    spotfinder_path: str | Path | None = os.getenv("SPOTFINDER_32BIT")
    ssx_index = Path(os.getenv("FFS_ROOT_DIR")) / "src" / "ffs" / "ssx_index.py"
    integrator_path: str | Path | None = os.getenv("SSX_INTEGRATOR")

    assert spotfinder_path
    d = dials_data("lysozyme_ssx_25keV")
    proc = subprocess.run(
        [
            spotfinder_path,
            d / "lysozyme_25keV.nxs",
            "--threads",
            "1",
            "--save-h5",
            "--images",
            "20",
            "--algorithm",
            "dispersion_extended",
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr

    # check that the ids are in sorted order, as this is assumed in the indexer
    r = h5py.File(tmp_path / "results_ffs.h5")
    ids = r["dials"]["processing"]["group_0"]["id"]
    is_sorted = np.all(ids[:-1] <= ids[1:])
    assert is_sorted

    # Now run the indexer
    # Note, if you run dials equivalent procesing using dials.find_spots, the z component of
    # xyzobs.px increments with image number, which results in a different orientation matrix
    # and miller indices equivalent by symmetry but in a different indexing choice.
    proc = subprocess.run(
        [
            "python",
            ssx_index,
            "-r",
            "results_ffs.h5",
            "-e",
            "imported.expt",
            "-c",
            "79",
            "79",
            "38",
            "90",
            "90",
            "90",
            "--output-summary",
            "--min-n-indexed",
            "1",
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr
    assert (tmp_path / "indexed.refl").exists()
    assert (tmp_path / "indexed.expt").exists()
    with open(tmp_path / "indexed.expt", "r") as f:
        expts = json.load(f)
        crystals = expts["crystal"]
        for i, (crystal, expected) in enumerate(
            zip(crystals, expected_output_crystals)
        ):
            print(f"Comparing crystal {i + i}")
            assert crystal["real_space_a"] == pytest.approx(
                expected["real_space_a"], abs=1e-9
            )
            assert crystal["real_space_b"] == pytest.approx(
                expected["real_space_b"], abs=1e-9
            )
            assert crystal["real_space_c"] == pytest.approx(
                expected["real_space_c"], abs=1e-9
            )
    assert (tmp_path / "results_summary.json").exists()
    with open(tmp_path / "results_summary.json", "r") as f:
        results_summary = json.load(f)
        assert len(results_summary) == 20

    with h5py.File(tmp_path / "indexed.refl", "r") as file:
        ids = file["/dials/processing/group_0/id"][()]
        xyzcal = file["/dials/processing/group_0/xyzcal.px"]
        xyzobs = file["/dials/processing/group_0/xyzobs.px.value"]
        miller_index = file["/dials/processing/group_0/miller_index"]
        delpsi = file["/dials/processing/group_0/delpsical.rad"]
        assert len(ids) == 42
        assert set(ids) == set(range(0, 7))  # i.e. 7 / 20 images were indexed
        # counts per images:
        # indexed per image = 4,4,4,5,12,9,4
        expected_indexed_per_image = [4, 4, 4, 5, 12, 9, 4]
        for i, n in enumerate(expected_indexed_per_image):
            assert len(ids[ids == i]) == n
        # test values against expected / dials equivalent
        minimum = np.min(xyzcal, axis=0)
        maximum = np.max(xyzcal, axis=0)
        mean = np.mean(xyzcal, axis=0)
        assert minimum.tolist() == pytest.approx([735.04, 833.45, 0.00], abs=5e-3)
        assert maximum.tolist() == pytest.approx([2788.11, 2647.78, 0.00], abs=5e-3)
        assert mean.tolist() == pytest.approx([1684.49, 1724.04, 0.00], abs=5e-3)

        minimum = np.min(xyzobs, axis=0)
        maximum = np.max(xyzobs, axis=0)
        mean = np.mean(xyzobs, axis=0)
        assert minimum.tolist() == pytest.approx([735.07, 833.27, 0.50], abs=5e-3)
        assert maximum.tolist() == pytest.approx([2788.09, 2647.67, 18.50], abs=5e-3)
        assert mean.tolist() == pytest.approx([1684.49, 1724.05, 13.36], abs=5e-3)

        assert np.min(miller_index, axis=0).tolist() == [-18, -30, -14]
        assert np.max(miller_index, axis=0).tolist() == [25, 21, 10]
        assert [int(i) for i in np.mean(miller_index, axis=0).tolist()] == [2, -1, 0]

        assert np.min(delpsi) == pytest.approx(-0.0119864, abs=1e-6)
        assert np.max(delpsi) == pytest.approx(0.0154376, abs=1e-6)
        assert np.mean(delpsi) == pytest.approx(0.000794, abs=1e-6)

    ## Now run gpu integrator
    proc = subprocess.run(
        [
            integrator_path,
            "-r",
            "indexed.refl",
            "-e",
            "indexed.expt",
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr
    assert (tmp_path / "integrated.refl").exists()
    assert (tmp_path / "integrated.expt").exists()

    # Expected n refls are not ground truth values - just use to catch unexpected changes
    # from current state
    expected_n_refls = [1284, 1796]
    expected_mean_intensity = [2.131, 0.784]
    with h5py.File(tmp_path / "integrated.refl", "r") as file:
        ids = file["/dials/processing/group_0/id"][()]
        intensities = file["/dials/processing/group_0/intensity.sum.value"][()]
        assert ids.size == 3080
        assert set(ids) == set(range(0, 2))  # only 2 indexed images are integrated.
        for id_, n_expected, I_expected in zip(
            range(0, 2), expected_n_refls, expected_mean_intensity
        ):
            n_this = ids[ids == id_].size
            assert n_this == n_expected
            intensities_this = intensities[ids == id_]
            assert np.mean(intensities_this) == pytest.approx(I_expected, 1e-2)
