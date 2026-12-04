"""
Tests for the fast-feedback spotfinder. Output values are compared to the equivalent
processing from dials v3.dev-1533-g00d80c9dc (dials/dials#3198, which breaks peak
ties toward the centroid), which should be exactly the same as the GPU spotfinder.

Equivalent dials command:
dials.import $(dials.data get -q thaumatin_i03_rotation)/thau_2_1.nxs image_range=1,10
dials.find_spots imported.expt algorithm=dispersion d_min=3.0 disable_parallax_correction=True
"""

import json
import os
import re
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest


def strip_ansi(text: str) -> str:
    # Strip out colour escape sequences from the log output.
    ansi_escape = re.compile(r"\x1b\[[0-9;]*m|\033\[[0-9;]*m")
    return ansi_escape.sub("", text)


pixels_match_regex = r"image\s+(\d+).*?(\d+)\s+strong pixels"
spots_match_regex = r"Calculated\s+(\d+)\s+spots"
min_spot_size_regex = r"Filtered\s+(\d+)\s+spots with size < 3 pixels"
max_separation_regex = r"Filtered\s+(\d+)\s+spots with peak-centroid distance > 2"


def test_dispersion(dials_data, tmp_path):
    spotfinder_path: str | Path | None = os.getenv("SPOTFINDER")
    assert spotfinder_path
    d = dials_data("thaumatin_i03_rotation")
    proc = subprocess.run(
        [
            spotfinder_path,
            d / "thau_2_1.nxs",
            "--images",
            "10",
            "--threads",
            "10",
            "--save-h5",
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr
    log = proc.stdout
    loglines = strip_ansi(log.decode()).split("\n")

    ## First check that the expected number of strong pixels per image have been found
    found_strong_pixels = {}
    n_spots_found = None
    n_spots_expected = 2505  # before filtering.
    n_filtered_min_size = None
    n_filtered_min_size_expected = 1468  # number removed by filtering.
    n_filtered_max_sep = None
    n_filtered_max_sep_expected = 31  # number removed by filtering.
    expected_strong_pixels = {
        0: 1399,
        1: 1372,
        2: 1343,
        3: 1296,
        4: 1191,
        5: 1250,
        6: 1211,
        7: 1189,
        8: 1250,
        9: 1246,
    }

    for line in loglines:
        if "strong pixels" in line:
            match = re.search(pixels_match_regex, line)
            if match:
                found_strong_pixels[int(match.group(1))] = int(match.group(2))
        elif "Calculated" in line:
            match = re.search(spots_match_regex, line)
            if match:
                n_spots_found = int(match.group(1))
        elif "Filtered" in line:
            match = re.search(min_spot_size_regex, line)
            if match:
                n_filtered_min_size = int(match.group(1))
            match = re.search(max_separation_regex, line)
            if match:
                n_filtered_max_sep = int(match.group(1))

    assert found_strong_pixels == expected_strong_pixels

    ## Check that the 3DCC analysis finds the expected number of strong spots
    assert n_spots_found == n_spots_expected
    assert n_filtered_min_size == n_filtered_min_size_expected
    assert n_filtered_max_sep == n_filtered_max_sep_expected

    ## Now load the file and evaluate the calculated centroids....
    with h5py.File(tmp_path / "results_ffs.h5", "r") as file:
        data = file["/dials/processing/group_0/xyzobs.px.value"]
        minimum = np.min(data, axis=0)
        maximum = np.max(data, axis=0)
        mean = np.mean(data, axis=0)
        assert minimum.tolist() == pytest.approx([388.14, 208.50, 0.50], abs=5e-3)
        assert maximum.tolist() == pytest.approx([4071.50, 4297.79, 9.50], abs=5e-3)
        assert mean.tolist() == pytest.approx([2074.41, 2117.33, 4.79], abs=5e-3)
        ## Test that the spot variance quantities are output.
        spot_extent = file["/dials/processing/group_0/spot_extent_z"]
        assert np.min(spot_extent) == 1.0
        assert np.max(spot_extent) == 10.0
        sigma_b_variance = file["/dials/processing/group_0/sigma_b_variance"]
        sigma_m_variance = file["/dials/processing/group_0/sigma_m_variance"]
        assert np.mean(sigma_b_variance) == pytest.approx(4.10969e-8, rel=1e-4)
        assert np.mean(sigma_m_variance) == pytest.approx(8.59877e-7, rel=1e-4)


def test_dispersion_dmin(dials_data, tmp_path):
    spotfinder_path: str | Path | None = os.getenv("SPOTFINDER")
    assert spotfinder_path
    d = dials_data("thaumatin_i03_rotation")
    proc = subprocess.run(
        [
            spotfinder_path,
            d / "thau_2_1.nxs",
            "--images",
            "10",
            "--threads",
            "10",
            "--dmin",
            "3.0",
            "--save-h5",
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr
    log = proc.stdout
    loglines = strip_ansi(log.decode()).split("\n")

    ## First check that the expected number of strong pixels per image have been found
    found_strong_pixels = {}
    n_spots_found = None
    n_spots_expected = 994  # before filtering.
    n_filtered_min_size = None
    n_filtered_min_size_expected = 504  # number removed by filtering.
    n_filtered_max_sep = None
    n_filtered_max_sep_expected = 14  # number removed by filtering.
    expected_strong_pixels = {
        0: 755,
        1: 743,
        2: 725,
        3: 709,
        4: 624,
        5: 660,
        6: 678,
        7: 666,
        8: 705,
        9: 741,
    }

    for line in loglines:
        if "strong pixels" in line:
            match = re.search(pixels_match_regex, line)
            if match:
                found_strong_pixels[int(match.group(1))] = int(match.group(2))
        elif "Calculated" in line:
            match = re.search(spots_match_regex, line)
            if match:
                n_spots_found = int(match.group(1))
        elif "Filtered" in line:
            match = re.search(min_spot_size_regex, line)
            if match:
                n_filtered_min_size = int(match.group(1))
            match = re.search(max_separation_regex, line)
            if match:
                n_filtered_max_sep = int(match.group(1))

    assert found_strong_pixels == expected_strong_pixels

    ## Check that the 3DCC analysis finds the expected number of strong spots
    assert n_spots_found == n_spots_expected
    assert n_filtered_min_size == n_filtered_min_size_expected
    assert n_filtered_max_sep == n_filtered_max_sep_expected

    ## Now load the file and evaluate the calculated centroids....
    with h5py.File(tmp_path / "results_ffs.h5", "r") as file:
        data = file["/dials/processing/group_0/xyzobs.px.value"]
        minimum = np.min(data, axis=0)
        maximum = np.max(data, axis=0)
        mean = np.mean(data, axis=0)
        assert minimum.tolist() == pytest.approx([1191.80, 1336.02, 0.50], abs=5e-3)
        assert maximum.tolist() == pytest.approx([2853.02, 3077.50, 9.50], abs=5e-3)
        assert mean.tolist() == pytest.approx([2043.29, 2214.73, 4.84], abs=5e-3)


def test_dispersion_extended(dials_data, tmp_path):
    spotfinder_path: str | Path | None = os.getenv("SPOTFINDER")
    assert spotfinder_path
    d = dials_data("thaumatin_i03_rotation")
    proc = subprocess.run(
        [
            spotfinder_path,
            d / "thau_2_1.nxs",
            "--images",
            "10",
            "--threads",
            "10",
            "--algorithm",
            "dispersion_extended",
            "--save-h5",
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr
    log = proc.stdout
    loglines = strip_ansi(log.decode()).split("\n")

    ## First check that the expected number of strong pixels per image have been found
    found_strong_pixels = {}
    n_spots_found = None
    n_spots_expected = 1669  # before filtering.
    n_filtered_min_size = None
    n_filtered_min_size_expected = 526  # number removed by filtering.
    n_filtered_max_sep = None
    n_filtered_max_sep_expected = 32  # number removed by filtering.
    expected_strong_pixels = {
        0: 2753,
        1: 2650,
        2: 2686,
        3: 2440,
        4: 2355,
        5: 2350,
        6: 2353,
        7: 2412,
        8: 2519,
        9: 2457,
    }

    for line in loglines:
        if "strong pixels" in line:
            match = re.search(pixels_match_regex, line)
            if match:
                found_strong_pixels[int(match.group(1))] = int(match.group(2))
        elif "Calculated" in line:
            match = re.search(spots_match_regex, line)
            if match:
                n_spots_found = int(match.group(1))
        elif "Filtered" in line:
            match = re.search(min_spot_size_regex, line)
            if match:
                n_filtered_min_size = int(match.group(1))
            match = re.search(max_separation_regex, line)
            if match:
                n_filtered_max_sep = int(match.group(1))

    assert found_strong_pixels == expected_strong_pixels

    ## Check that the 3DCC analysis finds the expected number of strong spots
    assert n_spots_found == n_spots_expected
    assert n_filtered_min_size == n_filtered_min_size_expected
    assert n_filtered_max_sep == n_filtered_max_sep_expected

    ## Now load the file and evaluate the calculated centroids....
    with h5py.File(tmp_path / "results_ffs.h5", "r") as file:
        data = file["/dials/processing/group_0/xyzobs.px.value"]
        minimum = np.min(data, axis=0)
        maximum = np.max(data, axis=0)
        mean = np.mean(data, axis=0)
        assert minimum.tolist() == pytest.approx([388.26, 147.63, 0.50], abs=5e-3)
        assert maximum.tolist() == pytest.approx([4071.50, 4296.19, 9.50], abs=5e-3)
        assert mean.tolist() == pytest.approx([2080.74, 2128.71, 4.80], abs=5e-3)


def test_dispersion_extended_dmin(dials_data, tmp_path):
    spotfinder_path: str | Path | None = os.getenv("SPOTFINDER")
    assert spotfinder_path
    d = dials_data("thaumatin_i03_rotation")
    proc = subprocess.run(
        [
            spotfinder_path,
            d / "thau_2_1.nxs",
            "--images",
            "10",
            "--threads",
            "10",
            "--algorithm",
            "dispersion_extended",
            "--dmin",
            "3.0",
            "--save-h5",
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr
    log = proc.stdout
    loglines = strip_ansi(log.decode()).split("\n")

    ## First check that the expected number of strong pixels per image have been found
    found_strong_pixels = {}
    n_spots_found = None
    n_spots_expected = 758  # before filtering.
    n_filtered_min_size = None
    n_filtered_min_size_expected = 242  # number removed by filtering.
    n_filtered_max_sep = None
    n_filtered_max_sep_expected = 14  # number removed by filtering.
    expected_strong_pixels = {
        0: 1493,
        1: 1451,
        2: 1405,
        3: 1315,
        4: 1242,
        5: 1252,
        6: 1308,
        7: 1320,
        8: 1390,
        9: 1442,
    }

    for line in loglines:
        if "strong pixels" in line:
            match = re.search(pixels_match_regex, line)
            if match:
                found_strong_pixels[int(match.group(1))] = int(match.group(2))
        elif "Calculated" in line:
            match = re.search(spots_match_regex, line)
            if match:
                n_spots_found = int(match.group(1))
        elif "Filtered" in line:
            match = re.search(min_spot_size_regex, line)
            if match:
                n_filtered_min_size = int(match.group(1))
            match = re.search(max_separation_regex, line)
            if match:
                n_filtered_max_sep = int(match.group(1))

    assert found_strong_pixels == expected_strong_pixels

    ## Check that the 3DCC analysis finds the expected number of strong spots
    assert n_spots_found == n_spots_expected
    assert n_filtered_min_size == n_filtered_min_size_expected
    assert n_filtered_max_sep == n_filtered_max_sep_expected

    ## Now load the file and evaluate the calculated centroids....
    with h5py.File(tmp_path / "results_ffs.h5", "r") as file:
        data = file["/dials/processing/group_0/xyzobs.px.value"]
        minimum = np.min(data, axis=0)
        maximum = np.max(data, axis=0)
        mean = np.mean(data, axis=0)
        assert minimum.tolist() == pytest.approx([1192.19, 1335.99, 0.50], abs=5e-3)
        assert maximum.tolist() == pytest.approx([2920.70, 3077.46, 9.50], abs=5e-3)
        assert mean.tolist() == pytest.approx([2047.54, 2216.19, 4.86], abs=5e-3)


def test_dispersion_gridscan(dials_data, tmp_path):
    """
    An extended test to test the 2d connected components analysis only.

    Runs the spotfinder on 420 images, and doesn't apply any filtering,
    so just tests that the 2D strong pixel maps have the same number
    of strong pixels to dials.
    """
    spotfinder_path: str | Path | None = os.getenv("SPOTFINDER")
    assert spotfinder_path
    d = dials_data("thaumatin_i03_grid_scans")
    proc = subprocess.run(
        [
            spotfinder_path,
            d / "thau_3_113.nxs",
            "--threads",
            "10",
            "--save-h5",
            "--min-spot-size",
            "1",  # i.e. don't filter on spot size
            "--max-peak-centroid-separation",
            "20",  # i.e. don't filter on peak-centroid separation
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr
    log = proc.stdout
    loglines = strip_ansi(log.decode()).split("\n")

    ## First check that the expected number of strong pixels per image have been found
    found_strong_pixels = {}
    n_spots_found = None
    n_spots_expected = 154824

    expected_strong_pixels = {}
    root_dir = Path(os.getenv("FFS_ROOT_DIR"))
    assert root_dir
    dials_output_regex = r"Found\s+(\d+)\s+strong pixels on image\s+(\d+)\s+"
    ## This file is the output of dials.find_spots with the options
    ## disable_parallax_correction=True max_separation=20 min_spot_size=1
    with open(root_dir / "tests/dials_2d_spotfinding_output.txt", "r") as f:
        for line in f.readlines():
            match = re.search(dials_output_regex, line)
            if match:
                expected_strong_pixels[int(match.group(2)) - 1] = int(match.group(1))

    spots_match_regex_2d = r"Successfully wrote\s+(\d+)\s+2D reflections to HDF5 file"

    for line in loglines:
        if "strong pixels" in line:
            match = re.search(pixels_match_regex, line)
            if match:
                found_strong_pixels[int(match.group(1))] = int(match.group(2))
        elif "Successfully" in line:
            match = re.search(spots_match_regex_2d, line)
            if match:
                n_spots_found = int(match.group(1))

    assert n_spots_found == n_spots_expected
    assert found_strong_pixels == expected_strong_pixels

    ## Now load the file and evaluate the calculated centroids....
    with h5py.File(tmp_path / "results_ffs.h5", "r") as file:
        data = file["/dials/processing/group_0/xyzobs.px.value"]
        assert data.shape == (n_spots_expected, 3)
        minimum = np.min(data, axis=0)
        maximum = np.max(data, axis=0)
        mean = np.mean(data, axis=0)
        assert minimum.tolist() == pytest.approx([0.50, 0.50, 0.50], abs=5e-3)
        assert maximum.tolist() == pytest.approx([4147.50, 4361.50, 419.50], abs=5e-3)
        assert mean.tolist() == pytest.approx([2070.02, 2141.43, 225.801439], abs=5e-3)


def test_dispersion_extended_32bit(dials_data, tmp_path):
    """
    An extended test to test the spotfinder on 32bit image data.
    """
    spotfinder_path: str | Path | None = os.getenv("SPOTFINDER")
    assert spotfinder_path
    d = dials_data("lysozyme_ssx_25keV")
    proc = subprocess.run(
        [
            spotfinder_path,
            d / "lysozyme_25keV.nxs",
            "--threads",
            "10",
            "--save-h5",
            "--images",
            "100",
            "--algorithm",
            "dispersion_extended",
        ],
        capture_output=True,
        cwd=tmp_path,
    )
    assert not proc.stderr
    log = proc.stdout
    loglines = strip_ansi(log.decode()).split("\n")

    ## First check that the expected number of strong pixels per image have been found
    found_strong_pixels = {}
    n_spots_found = None
    n_spots_expected = 5013

    expected_strong_pixels = {}
    root_dir = Path(os.getenv("FFS_ROOT_DIR"))
    assert root_dir
    dials_output_regex = r"Found\s+(\d+)\s+strong pixels on image\s+(\d+)\s+"
    ## This file is the output of dials.find_spots with the options
    ## disable_parallax_correction=True max_separation=20 min_spot_size=1
    with open(root_dir / "tests/dials_32bit_spotfinding_output.txt", "r") as f:
        for line in f.readlines():
            match = re.search(dials_output_regex, line)
            if match:
                expected_strong_pixels[int(match.group(2)) - 1] = int(match.group(1))

    spots_match_regex_2d = r"Successfully wrote\s+(\d+)\s+2D reflections to HDF5 file"

    for line in loglines:
        if "strong pixels" in line:
            match = re.search(pixels_match_regex, line)
            if match:
                found_strong_pixels[int(match.group(1))] = int(match.group(2))
        elif "Successfully" in line:
            match = re.search(spots_match_regex_2d, line)
            if match:
                n_spots_found = int(match.group(1))

    assert n_spots_found == n_spots_expected
    assert found_strong_pixels == expected_strong_pixels

    ## Now load the file and evaluate the calculated centroids....
    with h5py.File(tmp_path / "results_ffs.h5", "r") as file:
        data = file["/dials/processing/group_0/xyzobs.px.value"]
        assert data.shape == (n_spots_expected, 3)
        minimum = np.min(data, axis=0)
        maximum = np.max(data, axis=0)
        mean = np.mean(data, axis=0)
        assert minimum.tolist() == pytest.approx([46.67, 344.61, 0.50], abs=5e-3)
        assert maximum.tolist() == pytest.approx([2788.09, 3005.04, 99.50], abs=5e-3)
        assert mean.tolist() == pytest.approx([1596.73, 1710.75, 55.223718], abs=5e-3)


# Strong pixels per image for the first five cunir_serial CBF images
# (PILATUS3 6M stills), from:
#   dials.import merlin0047_1700[0-4].cbf
#   dials.find_spots imported.expt min_spot_size=1 max_separation=1000
CBF_STRONG_PIXELS_DISPERSION_EXTENDED = [636, 466, 1452, 330, 326]


def _run_spotfinder_pipe(args: list, cwd: Path) -> list[dict]:
    """Run the spotfinder, returning the per-image JSON output"""
    spotfinder_path = os.getenv("SPOTFINDER")
    assert spotfinder_path
    read_fd, write_fd = os.pipe()
    proc = subprocess.run(
        [spotfinder_path, *args, "--pipe_fd", str(write_fd)],
        capture_output=True,
        cwd=cwd,
        pass_fds=[write_fd],
    )
    os.close(write_fd)
    with os.fdopen(read_fd) as f:
        output = [json.loads(line) for line in f if line.strip()]
    assert proc.returncode == 0, proc.stdout.decode() + proc.stderr.decode()
    return output


@pytest.mark.parametrize("image", range(5))
def test_cbf_single_file(dials_data, tmp_path, image):
    d = dials_data("cunir_serial")
    output = _run_spotfinder_pipe(
        [
            d / f"merlin0047_1700{image}.cbf",
            "--algorithm",
            "dispersion_extended",
            "--threads",
            "4",
        ],
        tmp_path,
    )
    assert len(output) == 1
    assert output[0]["file-number"] == 0
    assert (
        output[0]["num_strong_pixels"] == CBF_STRONG_PIXELS_DISPERSION_EXTENDED[image]
    )


def test_cbf_template(dials_data, tmp_path):
    d = dials_data("cunir_serial")
    output = _run_spotfinder_pipe(
        [
            d / "merlin0047_17###.cbf",
            "--images",
            "4",
            "--start-index",
            "1",
            "--algorithm",
            "dispersion_extended",
            "--threads",
            "4",
        ],
        tmp_path,
    )
    strong = {x["file-number"]: x["num_strong_pixels"] for x in output}
    assert strong == dict(enumerate(CBF_STRONG_PIXELS_DISPERSION_EXTENDED[1:]))


def _write_shm_stream(nexus: Path, stream: Path, num_images: int) -> None:
    """
    Write the first images of a NeXus file as a shared memory stream directory

    The layout is the one the detector stream is dumped in: `start_1` is the JSON
    header, `start_5` the pixel mask as raw 32-bit integers, and `image_NNNNNN_2`
    each frame's compressed chunk exactly as the file stores it. The spotfinder
    only checks that `start_4` exists.
    """
    stream.mkdir()
    with h5py.File(nexus, "r") as f:
        detector = f["/entry/instrument/detector"]
        frames = f["/entry/data/data_000001"]
        omega = f["/entry/sample/sample_omega/omega"]
        header = {
            "nimages": num_images,
            "ntrigger": 1,
            "y_pixels_in_detector": frames.shape[1],
            "x_pixels_in_detector": frames.shape[2],
            "bit_depth_image": frames.dtype.itemsize * 8,
            "countrate_correction_count_cutoff": int(detector["saturation_value"][()]),
            "wavelength": float(f["/entry/instrument/beam/incident_wavelength"][()]),
            # The stream gives the distance in millimetres; NeXus in metres
            "detector_distance": float(detector["distance"][()]) * 1000,
            "x_pixel_size": float(detector["x_pixel_size"][()]),
            "y_pixel_size": float(detector["y_pixel_size"][()]),
            "beam_center_x": float(detector["beam_center_x"][()]),
            "beam_center_y": float(detector["beam_center_y"][()]),
            "omega_start": float(omega[0]),
            "omega_increment": float(omega[1] - omega[0]),
        }
        (stream / "start_1").write_text(json.dumps(header))
        (stream / "start_4").touch()
        detector["pixel_mask"][()].astype("<i4").tofile(stream / "start_5")
        for image in range(num_images):
            _filter_mask, chunk = frames.id.read_direct_chunk((image, 0, 0))
            (stream / f"image_{image:06d}_2").write_bytes(chunk)


def test_a_shared_memory_stream_gives_the_same_spots_as_its_nexus_file(
    dials_data, tmp_path
):
    """
    The shared memory reader has no captured stream to test against, so one is
    written from a NeXus file's own chunks and metadata. The same frames read
    either way must find the same strong pixels and spots, which pins the stream
    reader's header parsing, mask and decompression to the NeXus reader's.
    """
    num_images = 5
    nexus = dials_data("thaumatin_i03_rotation") / "thau_2_1.nxs"
    stream = tmp_path / "stream"
    _write_shm_stream(nexus, stream, num_images)

    args = ["--images", str(num_images), "--threads", "4", "--dmin", "4"]
    from_nexus = _run_spotfinder_pipe([nexus, *args], tmp_path)
    from_stream = _run_spotfinder_pipe([stream, *args], tmp_path)

    def per_image(output: list[dict]) -> dict[int, tuple[int, int]]:
        return {
            x["file-number"]: (x["num_strong_pixels"], x["n_spots_total"])
            for x in output
        }

    assert len(from_stream) == num_images, "The stream run did not report every image"
    assert per_image(from_stream) == per_image(from_nexus), (
        "Strong pixels and spot counts differ between the stream and its NeXus file"
    )
    assert all(strong > 0 for strong, _spots in per_image(from_nexus).values()), (
        "The NeXus run found no strong pixels, so the comparison shows nothing"
    )
