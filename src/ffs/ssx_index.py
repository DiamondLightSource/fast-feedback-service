"""
A program to run standalone indexing of strong spots from still shot images.

Usage: ./build/bin/ssx_index -r results_ffs.h5 -e imported.expt -c 79 79 38 90 90 90
"""
# ruff: noqa: C901

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import gemmi
import h5py
import numpy as np
import tabulate
from pydantic import BaseModel, NonNegativeInt

import ffs.index
from ffs._common import setup_rich_logging

# Root attributes DIALS (>= 3.31) requires before it will read a reflection
# file; the same values dx2 writes (dials/util/table_as_hdf5_file.py).
DIALS_FILE_TYPE = "dials_processed_data"
DIALS_FILE_VERSION = 1

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class InputArrays:
    id_value: int
    xyz: np.ndarray
    intensity: np.ndarray
    covariance: np.ndarray
    bbox: np.ndarray
    mobs: np.ndarray
    xyz_var: np.ndarray


class IndexedLatticeResult(BaseModel):
    unit_cell: tuple[float, float, float, float, float, float]
    A_matrix: tuple[float, float, float, float, float, float, float, float, float]
    space_group: str
    n_indexed: NonNegativeInt
    miller_indices: list[int] | None = None
    xyzobs_px: list[float] | None = None
    xyzobs_mm: list[float] | None = None
    xyzcal_px: list[float] | None = None
    s1: list[float] | None = None
    delpsi: list[float] | None = None
    rmsds: tuple[float, float, float]
    selection_for_input: list[bool] | None = None


class IndexingResult(BaseModel):
    lattices: list[IndexedLatticeResult]
    n_unindexed: NonNegativeInt


class GPUIndexer:
    def __init__(
        self,
        min_spots=10,
        min_n_indexed=8,
        outlier_algorithm=ffs.index.OutlierAlgorithm.SauterPoon,
    ):
        import ffbidx  # Delay import to here, so that the fast
        # feedback service does not need this available to run.

        self._indexer = ffbidx.Indexer(
            max_output_cells=32,
            max_spots=300,
            num_candidate_vectors=32,
            redundant_computations=True,
        )
        ## We won't be able to set these until we get a PIA request.
        self._panel = None
        self._cell = None
        self._wavelength = None
        self._s0 = None
        self.min_spots = min_spots
        self.min_n_indexed = min_n_indexed
        self.outlier_algorithm = outlier_algorithm
        self.space_group = "P1"

    @property
    def cell(self):
        return self._cell

    @cell.setter
    def cell(self, new_cell):
        self._cell = new_cell

    @property
    def panel(self):
        return self._panel

    @panel.setter
    def panel(self, new_panel):
        self._panel = new_panel

    @property
    def wavelength(self):
        return self._wavelength

    @wavelength.setter
    def wavelength(self, new_wavelength):
        self._wavelength = new_wavelength
        self._s0 = np.asarray([0.0, 0.0, -1.0 / self._wavelength], dtype=np.float64)

    @property
    def s0(self):
        return self._s0

    def index(self, xyzobs_px: np.array) -> IndexingResult:
        n_initial = int(xyzobs_px.size / 3)
        if xyzobs_px.size < (self.min_spots * 3):
            indexing_result = IndexingResult(
                lattices=[],
                n_unindexed=n_initial,
            )
            return indexing_result

        rlp_ = ffs.index.ssx_xyz_to_rlp(xyzobs_px, self.wavelength, self.panel)
        rlp = np.array(rlp_, dtype="float32").reshape(-1, 3)
        rlp = rlp.transpose().copy()

        output_cells, scores = self._indexer.run(
            rlp,
            self.cell,
            dist1=0.3,
            dist3=0.15,
            num_halfsphere_points=32768,
            max_dist=0.00075,
            min_spots=max(6, self.min_spots - 2),  # dials default
            n_output_cells=32,
            method="ifssr",
            triml=0.001,
            trimh=0.3,
            delta=0.1,
        )
        cell_indices = self._indexer.crystals(
            output_cells,
            rlp,
            scores,
            threshold=0.00075,
            min_spots=max(6, self.min_spots - 2),  # dials default
            method="ifssr",
        )
        if cell_indices is None:
            indexing_result = IndexingResult(
                lattices=[],
                n_unindexed=n_initial,
            )
        else:
            cells = np.array([], dtype="float64")
            for index in cell_indices:
                j = 3 * index
                real_a = output_cells[:, j]
                real_b = output_cells[:, j + 1]
                real_c = output_cells[:, j + 2]
                cells = np.concatenate((cells, real_a, real_b, real_c), axis=None)

            ssx_index_result = ffs.index.index_from_ssx_cells(
                cells,
                rlp_,
                xyzobs_px,
                self.s0,
                self.panel,
                self.min_n_indexed,
                self.space_group,
                self.outlier_algorithm,
            )
            if not ssx_index_result:
                indexing_result = IndexingResult(
                    lattices=[],
                    n_unindexed=n_initial,
                )
                return indexing_result
            n_indexed = len(ssx_index_result.delpsi)

            n_unindexed = n_initial - n_indexed
            indexing_result = IndexingResult(
                lattices=[
                    IndexedLatticeResult(
                        unit_cell=tuple(ssx_index_result.cell_parameters),
                        space_group=self.space_group,
                        n_indexed=n_indexed,
                        A_matrix=ssx_index_result.A_matrix.flatten(),
                        miller_indices=ssx_index_result.miller_indices,
                        xyzobs_px=ssx_index_result.xyzobs_px,
                        xyzobs_mm=ssx_index_result.xyzobs_mm,
                        xyzcal_px=ssx_index_result.xyzcal_px,
                        s1=ssx_index_result.s1,
                        delpsi=ssx_index_result.delpsi,
                        rmsds=ssx_index_result.rmsds,
                        selection_for_input=ssx_index_result.selection_for_input,
                    )
                ],
                n_unindexed=n_unindexed,
            )
        return indexing_result


class OutputAggregator:
    """
    Helper class to aggregate per-image indexing to output as as reflection table and
    an experiment list.
    """

    def __init__(self, identifiers_map):
        # Lists of numpy data arrays to be concatenated.
        self.miller_indices_output = []
        self.xyzobs_output = []
        self.xyzobs_mm_output = []
        self.xyzcal_px_output = []
        self.delpsical_output = []
        self.ids_output = []
        self.s1_output = []
        self.image_nos_output = []
        # crystal data to output.
        self.output_id = 0
        self.new_id_to_old_id = {}
        self.output_crystals_list = []
        self.output_crystals_id_nos = []
        self.identifiers_map = identifiers_map
        self.output_experiment_ids = None
        self.output_experiment_identifiers = None
        self.intensities = []
        self.covariances = []
        self.bboxes = []
        self.mobs = []
        self.xyzobs_px_variance = []

    def set_output_identifiers(self):
        self.output_experiment_ids = sorted(
            list(set(np.uint(i) for i in self.new_id_to_old_id.keys()))
        )
        self.output_experiment_identifiers = [
            self.identifiers_map[self.new_id_to_old_id[i]]
            for i in self.output_experiment_ids
        ]

    def add_result(self, lattice: IndexedLatticeResult, data_arrays: InputArrays):
        A = np.reshape(np.array(lattice.A_matrix, dtype="float64"), (3, 3))
        A_inv = np.linalg.inv(A)
        self.output_crystals_list.append(
            {
                "__id__": "crystal",
                "real_space_a": [A_inv[0, 0], A_inv[0, 1], A_inv[0, 2]],
                "real_space_b": [A_inv[1, 0], A_inv[1, 1], A_inv[1, 2]],
                "real_space_c": [A_inv[2, 0], A_inv[2, 1], A_inv[2, 2]],
                "space_group_hall_symbol": gemmi.SpaceGroup(lattice.space_group).hall,
            }
        )
        self.output_crystals_id_nos.append(data_arrays.id_value)
        midx = np.array(lattice.miller_indices, dtype=int).reshape(-1, 3)
        xyzobs = np.array(lattice.xyzobs_px).reshape(-1, 3)
        xyzobs_mm = np.array(lattice.xyzobs_mm).reshape(-1, 3)
        xyzcal = np.array(lattice.xyzcal_px).reshape(-1, 3)
        s1_reshape = np.array(lattice.s1).reshape(-1, 3)
        delpsi = np.array(lattice.delpsi)
        rmsdx, rmsdy, rmsd_psi = lattice.rmsds

        n = xyzcal.shape[0]

        # now save for output
        self.miller_indices_output.append(midx)
        self.xyzobs_output.append(xyzobs)
        self.xyzobs_mm_output.append(xyzobs_mm)
        self.xyzcal_px_output.append(xyzcal)
        self.intensities.append(data_arrays.intensity[lattice.selection_for_input])
        self.covariances.append(data_arrays.covariance[lattice.selection_for_input])
        self.bboxes.append(data_arrays.bbox[lattice.selection_for_input])
        self.mobs.append(data_arrays.mobs[lattice.selection_for_input])
        self.xyzobs_px_variance.append(data_arrays.xyz_var[lattice.selection_for_input])
        self.delpsical_output.append(np.array(delpsi))
        self.s1_output.append(s1_reshape)
        self.ids_output.append(np.full(n, self.output_id, dtype=np.int32))
        self.image_nos_output.append(np.full(n, data_arrays.id_value, dtype=np.int32))
        self.new_id_to_old_id[self.output_id] = data_arrays.id_value
        self.output_id += 1

    def write_table(self, filename, px_to_mm_factor):
        with h5py.File(Path.cwd() / filename, "w") as output_refl:
            output_refl.attrs["file_type"] = DIALS_FILE_TYPE
            output_refl.attrs["file_version"] = DIALS_FILE_VERSION
            group = output_refl.create_group("dials/processing/group_0")
            ids_array = np.concatenate(self.ids_output)
            group["id"] = ids_array
            group["image"] = np.concatenate(self.image_nos_output)
            group["xyzobs.px.value"] = np.concatenate(self.xyzobs_output)
            group["xyzobs.px.variance"] = np.concatenate(self.xyzobs_px_variance)
            group["xyzobs.mm.value"] = np.concatenate(self.xyzobs_mm_output)
            if px_to_mm_factor:
                xyzobs_mm_var = (
                    group["xyzobs.px.variance"][:] * px_to_mm_factor * px_to_mm_factor
                )
                xyzobs_mm_var[:, 2] = 0
                group["xyzobs.mm.variance"] = xyzobs_mm_var
            group["xyzcal.px"] = np.concatenate(self.xyzcal_px_output)
            group["s1"] = np.concatenate(self.s1_output)
            group["delpsical.rad"] = np.concatenate(self.delpsical_output)
            group["miller_index"] = np.concatenate(
                self.miller_indices_output, dtype=np.int32
            )
            if not self.output_experiment_identifiers:
                self.set_output_identifiers()
            group.attrs["experiment_ids"] = self.output_experiment_ids
            group.attrs["identifiers"] = self.output_experiment_identifiers
            group["panel"] = np.zeros_like(ids_array, dtype=np.uint)
            group["flags"] = np.array(
                np.full(ids_array.size, 45, dtype=np.uint)
            )  # strong && predicted && indexed && used_in_refinement
            ## extra potential data to output to enable further processing:
            ## rlp, xyzobs.mm.value
            group["intensity.sum.value"] = np.concatenate(self.intensities)
            group["bbox"] = np.concatenate(self.bboxes)
            group["spot_covariance_2d_packed"] = np.concatenate(self.covariances)
            group["spot_mobs_2d"] = np.concatenate(self.mobs)
            logger.info(f"Saved {ids_array.shape[0]} reflections to {filename}")


def run(args=None):
    st = time.time()
    parser = argparse.ArgumentParser(
        prog="index",
        description="Runs standalone indexing of serial data using the GPU fast-feedback-indexer",
        epilog="Text at the bottom of help",
    )
    parser.add_argument("-r", "--reflections", help="Path to the strong spots h5 file")
    parser.add_argument("-e", "--experiments", help="Path to the imported.expt json")
    parser.add_argument(
        "-c",
        "--cell",
        type=float,
        nargs=6,
        metavar=("a", "b", "c", "alpha", "beta", "gamma"),
        help="Unit cell parameters: a b c alpha beta gamma",
    )
    parser.add_argument(
        "--min-spots", type=int, default=10, help="Only attempt indexing on"
    )
    parser.add_argument(
        "--space-group",
        "-sg",
        type=str,
        default="P1",
        help="Space group lattice constraints to apply.",
    )
    parser.add_argument(
        "--min-n-indexed",
        type=int,
        default=8,
        help="Only accept solutions with this number of indexed reflections.",
    )
    parser.add_argument(
        "--outlier-algorithm",
        choices=[
            "max-separation",
            "sauter-poon",
        ],
        default="sauter-poon",
    )
    parser.add_argument(
        "--output-summary",
        action="store_true",
        help="Save a json summary output to results_summary.json",
    )

    parsed = parser.parse_args(args)
    setup_rich_logging(filename="ffs.ssx_index.log")

    min_spots = parsed.min_spots
    min_n_indexed = parsed.min_n_indexed
    outlier_algorithm = {
        "max-separation": ffs.index.OutlierAlgorithm.MaxSeparation,
        "sauter-poon": ffs.index.OutlierAlgorithm.SauterPoon,
    }[parsed.outlier_algorithm]
    space_group = parsed.space_group
    output_summary = parsed.output_summary
    if not parsed.experiments:
        logger.info("No imported experiment list provided.")
        return
    with open(parsed.experiments, "r") as f:
        expts = json.load(f)
    wavelength = expts["beam"][0]["wavelength"]
    detector_dict = expts["detector"][0]["hierarchy"]
    # only single panel detectors for now.
    panel_dict = expts["detector"][0]["panels"][0]
    detector = {
        "distance": -1.0 * (detector_dict["origin"][2] + panel_dict["origin"][2]),
        "beam_center_x": -1.0
        * (detector_dict["origin"][0] + panel_dict["origin"][0])
        / panel_dict["pixel_size"][0],
        "beam_center_y": (detector_dict["origin"][1] + panel_dict["origin"][1])
        / panel_dict["pixel_size"][1],
        "pixel_size_x": panel_dict["pixel_size"][0],
        "pixel_size_y": panel_dict["pixel_size"][1],
        "image_size_x": panel_dict["image_size"][0],
        "image_size_y": panel_dict["image_size"][1],
        "thickness": panel_dict["thickness"],
        "mu": panel_dict["mu"],
    }

    cell = gemmi.UnitCell(*parsed.cell)
    input_cell = np.reshape(
        np.array(cell.orth.mat, dtype="float32"), (3, 3)
    )  ## As an orthogonalisation matrix.

    if not parsed.reflections:
        logger.info("No strong reflections h5 file provided.")
        return
    try:
        with h5py.File(parsed.reflections, "r") as refls:
            processing_group = refls["dials"]["processing"]["group_0"]
            xyzs = processing_group["xyzobs.px.value"][:]
            ids = processing_group["id"][:]
            experiment_ids = processing_group.attrs["experiment_ids"]
            identifiers = processing_group.attrs["identifiers"]
            identifiers_map = dict(zip(experiment_ids, identifiers))
            # if "intensity.sum.value" in processing_group:
            intensities = processing_group["intensity.sum.value"][:]
            # if "spot_covariance_2d_packed" in processing_group:
            covariances = processing_group["spot_covariance_2d_packed"][:]
            # if "bbox" in processing_group:
            bboxes = processing_group["bbox"][:]
            spot_mobs = processing_group["spot_mobs_2d"][:]
            xyzobs_px_var = processing_group["xyzobs.px.variance"][:]
    except Exception as e:
        logger.info(
            f"Unable to interpret the reflection file - please check input.\n Error: {e}"
        )
        return

    try:
        panel = ffs.index.make_panel(
            detector["distance"],
            detector["beam_center_x"],
            detector["beam_center_y"],
            detector["pixel_size_x"],
            detector["pixel_size_y"],
            detector["image_size_x"],
            detector["image_size_y"],
            detector["thickness"],
            detector["mu"],
        )
    except Exception as e:
        logger.info(
            f"Unable to compose a detector panel model from the detector json.\n Error: {e}"
        )
        return
    results_summary = {}
    if output_summary:
        results_summary = {
            i: [
                {
                    "Image": i + 1,
                    "n_indexed": 0,
                    "n_strong": 0,
                }
            ]
            for i in range(len(expts["experiment"]))
        }  # create to give results in order
        # each entry is a list as dials allows multi-lattice indexing

    output_aggregator = OutputAggregator(identifiers_map)
    input_data_arrays: list[InputArrays] = []

    ## Note this assumes ids are in ascending order, which is the
    ## expected form of the output from spotfinding.
    unique_ids, start_indices = np.unique(ids, return_index=True)
    end_indices = np.append(start_indices[1:], len(ids))
    for id_, start, end in zip(unique_ids, start_indices, end_indices):
        xyzs_this = xyzs[start:end]
        if xyzs_this.any():
            input_data_arrays.append(
                InputArrays(
                    id_value=id_,
                    xyz=xyzs_this,
                    intensity=intensities[start:end],
                    covariance=covariances[start:end],
                    bbox=bboxes[start:end],
                    mobs=spot_mobs[start:end],
                    xyz_var=xyzobs_px_var[start:end],
                )
            )

    ## Initialise the GPU indexer.
    try:
        indexer = GPUIndexer(
            min_n_indexed=min_n_indexed, outlier_algorithm=outlier_algorithm
        )
    except ModuleNotFoundError as e:  # if ffbidx not sourced
        logger.info(f"ModuleNotFoundError: {e}")
        logger.info(
            "ffbidx not found, has the fast-feedback-indexer module been built and sourced?"
        )
        return
    except ImportError as e:
        logger.info(f"ImportError: {e}")
        logger.info(
            "Potential source of this error: has the CUDA Runtime Library been loaded?"
        )
        return
    indexer.panel = panel
    indexer.cell = input_cell
    indexer.wavelength = wavelength
    indexer.space_group = space_group

    # Quantities to log for log output
    n_indexed_images = 0
    n_total = len(input_data_arrays)
    n_considered = 0

    t1 = time.time()

    for data_arrays in input_data_arrays:
        n_spots = data_arrays.xyz.shape[0]
        if output_summary:
            summary_this = results_summary[data_arrays.id_value][0]
            summary_this["n_strong"] = n_spots
        if n_spots < min_spots:
            continue
        n_considered += 1
        xyz_data = data_arrays.xyz.flatten()
        result = indexer.index(xyz_data)
        if result.lattices:
            n_indexed_images += 1
            lattice = result.lattices[0]
            # now save stuff for output
            output_aggregator.add_result(lattice, data_arrays)
            # print number of spots indexed and rmsds
            rmsdx, rmsdy, rmsd_psi = lattice.rmsds
            cell_str = ", ".join(f"{i:.3f}" for i in lattice.unit_cell)
            logger.info(
                f"Indexed {(lattice.n_indexed)}/{int(n_spots)} spots on image {data_arrays.id_value + 1},"
                + f" cell: {cell_str}"
            )
            if output_summary:
                summary_this["n_indexed"] = lattice.n_indexed
                summary_this["RMSD_X"] = rmsdx
                summary_this["RMSD_Y"] = rmsdy
                summary_this["RMSD_dPsi"] = rmsd_psi
        else:
            logger.info(f"No indexing solution for image {data_arrays.id_value + 1}")

    # ideally would generate an indexed.expt type file...
    # ok say we have in imported.expt, need to add crystals to indexed images
    expts["crystal"] = output_aggregator.output_crystals_list
    for i, id_ in enumerate(output_aggregator.output_crystals_id_nos):
        expts["experiment"][id_]["crystal"] = i
    expts_to_remove = []
    for i, expt in enumerate(expts["experiment"]):
        if "crystal" not in expt:
            expts_to_remove.append(i)
    for i in expts_to_remove[::-1]:
        del expts["experiment"][i]
    # now set the identifiers correctly - we need to match things up as the imported experimentlist
    # from dials and spotfinding from ffs will not have matching identifiers.
    output_aggregator.set_output_identifiers()
    for i, identifier in enumerate(output_aggregator.output_experiment_identifiers):
        expts["experiment"][i]["identifier"] = identifier
    with open("indexed.expt", "w") as f:
        json.dump(expts, f, indent=2)

    if output_summary:
        with open("results_summary.json", "w") as f:
            json.dump(results_summary, f, indent=2)
        rows = []
        header = ["Image", "N-strong", "N-indexed", "RMSD_X", "RMSD_Y", "RMSD_dPsi"]
        for i, v in results_summary.items():
            data = v[0]
            # Only report on successfully indexed images
            if "RMSD_X" in data:
                row = [f"{i}", f"{data['n_strong']}"]
                row.extend(
                    [
                        f"{data['n_indexed']}",
                        f"{data['RMSD_X']:.3f}",
                        f"{data['RMSD_Y']:.3f}",
                        f"{data['RMSD_dPsi']:.5f}",
                    ]
                )
                rows.append(row)
        logger.info("\n" + tabulate.tabulate(rows, headers=header))

    t2 = time.time()
    logger.info(
        f"Indexing attempted on {n_considered} images with >= {min_spots} spots across {n_total} total images"
    )
    logger.info(f"Indexed {n_indexed_images}/{n_total} images in {t2 - t1:.3f}s")

    # output in standard dials format so that can be understood by dials.
    if not output_aggregator.ids_output:
        logger.info(
            "No images successfully indexed, no reflection output will be written."
        )
    else:
        px_to_mm_factor = None
        if detector["pixel_size_x"] == detector["pixel_size_y"]:
            px_to_mm_factor = detector["pixel_size_x"]
        output_aggregator.write_table("indexed.refl", px_to_mm_factor)
    t3 = time.time()
    logger.info(
        f"Setup time: {t1 - st:.3f}s, index time {t2 - t1:.3f}s, write time {t3 - t2:.3f}s"
    )


if __name__ == "__main__":
    run(sys.argv[1:])
