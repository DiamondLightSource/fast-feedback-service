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
        -73.24872097129973,
        -0.5542632381818082,
        -30.005492732760107
      ],
      "real_space_b": [
        -1.447317249053633,
        -78.9873089719874,
        4.992215935698151
      ],
      "real_space_c": [
        -14.532590227800993,
        2.5055821397669162,
        35.43034283704374
      ],
        "space_group_hall_symbol": "P 4 2",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
        -49.416541591287356,
        -38.738709465788,
        -48.297637613359385
      ],
      "real_space_b": [
        56.12603193344304,
        -54.11703681148427,
        -14.0199450462598
      ],
      "real_space_c": [
        -12.575756303717306,
        -20.671435946810007,
        29.44730231308999
      ],
        "space_group_hall_symbol": "P 4 2",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
        54.86504363863829,
        -11.095456580836494,
        55.86992870493484
      ],
      "real_space_b": [
        -16.399757289076856,
        71.21033815669966,
        30.246765185210627
      ],
      "real_space_c": [
        -26.454237842877948,
        -15.79449718261267,
        22.84172873587133
      ],
        "space_group_hall_symbol": "P 4 2",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
        26.360839961427367,
        73.0650388784302,
        15.445415729461676
      ],
      "real_space_b": [
        -15.07404712804696,
        21.248140703273442,
        -74.78799553852018
      ],
      "real_space_c": [
        -35.27983773400037,
        10.589293970231408,
        10.119441488576483
      ],
        "space_group_hall_symbol": "P 4 2",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
        33.49455512289118,
        -63.37084566899105,
        33.73565794469287
      ],
      "real_space_b": [
        -35.94513484827378,
        17.420975607517157,
        68.41272403775857
      ],
      "real_space_c": [
        -29.84227777531246,
        -21.240751370843,
        -10.270751489279235
      ],
        "space_group_hall_symbol": "P 4 2",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
        -56.2608256514356,
        27.08955228419396,
        48.80442589657604
      ],
      "real_space_b": [
        -2.2717488961892314,
        68.12516953046362,
        -40.4326200787428
      ],
      "real_space_c": [
        -26.781631726311918,
        -14.454712449866337,
        -22.850079763556554
      ],
        "space_group_hall_symbol": "P 4 2",
    },
    {
        "__id__": "crystal",
        "real_space_a": [
            -19.371826967421327,
            6.391128385700966,
            -76.35006486938514
        ],
        "real_space_b": [
            -74.39211891925292,
            -20.410005488400014,
            17.166564196855347
        ],
        "real_space_c": [
            -8.896609934259805,
            36.92545128055138,
            5.3482454635190235
        ],
        "space_group_hall_symbol": "P 4 2",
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
    spotfinder_path: str | Path | None = os.getenv("SPOTFINDER")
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
            "-sg", "P422"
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
        assert len(ids) == 56
        assert set(ids) == set(range(0, 7))  # i.e. 7 / 20 images were indexed
        expected_indexed_per_image = [10, 10, 4, 7, 8, 13, 4]
        for i, n in enumerate(expected_indexed_per_image):
            assert len(ids[ids == i]) == n
        # test values against expected / dials equivalent
        minimum = np.min(xyzcal, axis=0)
        maximum = np.max(xyzcal, axis=0)
        mean = np.mean(xyzcal, axis=0)
        assert minimum.tolist() == pytest.approx([832.58, 833.41, 0.00], abs=5e-3)
        assert maximum.tolist() == pytest.approx([2762.36, 2458.48, 0.00], abs=5e-3)
        assert mean.tolist() == pytest.approx([1616.67, 1613.22, 0.00], abs=5e-3)

        minimum = np.min(xyzobs, axis=0)
        maximum = np.max(xyzobs, axis=0)
        mean = np.mean(xyzobs, axis=0)
        assert minimum.tolist() == pytest.approx([834.04, 833.27, 0.50], abs=5e-3)
        assert maximum.tolist() == pytest.approx([2762.68, 2458.79, 18.50], abs=5e-3)
        assert mean.tolist() == pytest.approx([1617.03, 1613.24, 11.36], abs=5e-3)

        assert np.min(miller_index, axis=0).tolist() == [-19, -24, -14]
        assert np.max(miller_index, axis=0).tolist() == [25, 20, 9]
        assert [int(i) for i in np.mean(miller_index, axis=0).tolist()] == [0, 0, 0]

        assert np.min(delpsi) == pytest.approx(-0.0357262, abs=1e-6)
        assert np.max(delpsi) == pytest.approx(0.0272937, abs=1e-6)
        assert np.mean(delpsi) == pytest.approx(-0.0023468, abs=1e-6)

    ## Now run gpu integrator
    proc = subprocess.run(
        [
            integrator_path,
            "-r",
            "indexed.refl",
            "-e",
            "indexed.expt",
            "--min-reflections", "10"
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr
    assert (tmp_path / "integrated.refl").exists()
    assert (tmp_path / "integrated.expt").exists()

    # Expected n refls are not ground truth values - just use to catch unexpected changes
    # from current state
    # None of these solutions are really that great, just monitor for change for now.
    expected_n_refls = [179, 62]
    expected_mean_intensity = [4.853, 17.793]
    with h5py.File(tmp_path / "integrated.refl", "r") as file:
        ids = file["/dials/processing/group_0/id"][()]
        intensities = file["/dials/processing/group_0/intensity.sum.value"][()]
        assert set(ids) == set(range(0, 2))  # only 2 indexed images are integrated.
        for id_, n_expected, I_expected in zip(
            range(0, 2), expected_n_refls, expected_mean_intensity
        ):
            n_this = ids[ids == id_].size
            assert n_this == n_expected
            intensities_this = intensities[ids == id_]
            assert np.mean(intensities_this) == pytest.approx(I_expected, 1e-2)
