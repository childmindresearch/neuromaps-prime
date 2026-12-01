r"""Derive the reverse of one-way surface-to-surface transforms.

A surface transform from A to B is a sphere carrying A's mesh, placed on B's
sphere: resampling A's data onto B uses it as the current sphere and B's own
sphere as the new one. The reverse, from B to A, needs B's mesh placed on A's
sphere. Both come from the same registration: project B's sphere onto the
forward sphere and unproject it from A's sphere
(``wb_command -surface-sphere-project-unproject``). neuromaps uses each of its
registration spheres in both directions the same way, by swapping which sphere
is current and which is new.

For each one-way edge, the script writes one reverse sphere per hemisphere and
per density at which B has a sphere. It names and arranges them like the
transforms in the project's OSF storage (``transforms/``), where CIVET is
written in lowercase as in neuromaps::

    src-{B}_to-{A}/src-{B}_to-{A}_den-{density}_hemi-{L|R}_sphere.surf.gii

It derives each one from the forward transform at A's highest density, in a
temporary directory, and moves it into ``OUTPUT_DIR`` only once it passes
every check, so a sphere that fails one is never left where it could be
uploaded:

* it has as many vertices as B's sphere at that density;
* every vertex lies on the sphere;
* no triangle is flipped (an inward-pointing normal would mean the mesh folded
  over itself);
* sending A's sphere through the forward and then the reverse transform
  returns it to within ``--max-round-trip`` degrees (median over vertices).

Run with:

    uv run scripts/invert_surface_transforms.py OUTPUT_DIR \
        [--species human] [--edge SOURCE TARGET] [--runner docker]

By default, it inverts every surface edge between two spaces of ``--species``
that has no edge in the opposite direction. ``--edge`` picks edges by name
instead; it can be repeated.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import nibabel as nib
import numpy as np

from neuromaps_prime.graph import NeuromapsGraph
from neuromaps_prime.transforms.surface import surface_sphere_project_unproject
from neuromaps_prime.transforms.utils import _get_density_key

if TYPE_CHECKING:
    from neuromaps_prime.graph.models import SurfaceTransform

logger = logging.getLogger(__name__)

Hemisphere = Literal["left", "right"]
HEMI_TAG: dict[Hemisphere, str] = {"left": "L", "right": "R"}
# Space names as they appear in file and folder names, where they differ.
FILE_TAG = {"CIVET": "civet"}
RADIUS_TOLERANCE = 1e-3


@dataclass(frozen=True)
class Reverse:
    """One reverse sphere: ``target``'s mesh at ``density`` on ``source``'s sphere.

    Attributes:
        forward: The transform being inverted (``source`` to ``target``).
        density: Density of ``target``'s mesh in the reverse sphere.
        path: Where the reverse sphere was written.
        round_trip_deg: Median angle, in degrees, between ``source``'s sphere
            and the same sphere sent through the forward and reverse
            transforms.
        round_trip_max_deg: Largest such angle.
    """

    forward: SurfaceTransform
    density: str
    path: Path
    round_trip_deg: float
    round_trip_max_deg: float


def load_sphere(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertex coordinates and triangles of a GIFTI sphere."""
    image = nib.load(path)
    coords = np.asarray(image.darrays[0].data, dtype=np.float64)
    faces = np.asarray(image.darrays[1].data, dtype=np.int64)
    return coords, faces


def flipped_triangles(coords: np.ndarray, faces: np.ndarray) -> int:
    """Count triangles whose normal points into the sphere."""
    a, b, c = (coords[faces[:, i]] for i in range(3))
    normals = np.cross(b - a, c - a)
    return int(np.sum(np.einsum("ij,ij->i", normals, a + b + c) < 0))


def angles_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle, in degrees, between matching vertices of two spheres."""
    unit_a = a / np.linalg.norm(a, axis=1, keepdims=True)
    unit_b = b / np.linalg.norm(b, axis=1, keepdims=True)
    cosine = np.clip(np.einsum("ij,ij->i", unit_a, unit_b), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def one_way_edges(graph: NeuromapsGraph, species: str) -> list[tuple[str, str]]:
    """Surface edges between two ``species`` spaces with no opposite edge."""
    key = graph.surface_to_surface_key
    edges = {
        (source, target)
        for source, target, edge_key in graph.edges(keys=True)
        if edge_key == key
        and graph.get_node_data(source).species == species
        and graph.get_node_data(target).species == species
    }
    return sorted(edge for edge in edges if edge[::-1] not in edges)


def forward_transform(
    graph: NeuromapsGraph, source: str, target: str, hemisphere: Hemisphere
) -> SurfaceTransform:
    """The ``source`` to ``target`` sphere transform at ``source``'s finest mesh.

    Only densities at which ``source`` also has a sphere are usable: the
    reverse unprojects from it.

    Raises:
        ValueError: If no such transform exists.
    """
    candidates = [
        transform
        for transform in graph.search_surface_transforms(
            source_space=source,
            target_space=target,
            hemisphere=hemisphere,
            resource_type="sphere",
        )
        if graph.fetch_surface_atlas(source, transform.density, hemisphere, "sphere")
    ]
    if not candidates:
        raise ValueError(
            f"No {source} -> {target} sphere transform ({hemisphere}) at a density "
            f"where {source} has a sphere."
        )
    return max(candidates, key=lambda transform: _get_density_key(transform.density))


def invert(
    graph: NeuromapsGraph,
    forward: SurfaceTransform,
    density: str,
    output_dir: Path,
    max_round_trip: float,
) -> Reverse:
    """Derive, check, and write the reverse of ``forward`` at ``density``.

    The reverse sphere carries ``forward.target_space``'s mesh at ``density``,
    placed on ``forward.source_space``'s sphere. It is derived and checked in a
    temporary directory and moved into ``output_dir`` only if every check
    passes.

    Raises:
        ValueError: If the derived sphere fails a check; nothing is written.
    """
    source, target = forward.source_space, forward.target_space
    hemisphere = forward.hemisphere
    source_sphere = graph.fetch_surface_atlas(
        source, forward.density, hemisphere, "sphere"
    ).fetch()
    target_sphere = graph.fetch_surface_atlas(
        target, density, hemisphere, "sphere"
    ).fetch()
    forward_sphere = forward.fetch()

    folder = f"src-{FILE_TAG.get(target, target)}_to-{FILE_TAG.get(source, source)}"
    name = f"{folder}_den-{density}_hemi-{HEMI_TAG[hemisphere]}_sphere.surf.gii"

    with tempfile.TemporaryDirectory() as scratch:
        candidate = Path(scratch) / name
        # B's mesh on B's sphere -> located on A's mesh in B's space -> A's space.
        surface_sphere_project_unproject(
            sphere_in=target_sphere,
            sphere_project_to=forward_sphere,
            sphere_unproject_from=source_sphere,
            sphere_out=candidate,
        )

        coords, faces = load_sphere(candidate)
        expected, _ = load_sphere(target_sphere)
        if len(coords) != len(expected):
            raise ValueError(
                f"{name}: {len(coords)} vertices, expected {len(expected)}."
            )

        radius = np.linalg.norm(coords, axis=1)
        spread = np.ptp(radius) / np.median(radius)
        if spread > RADIUS_TOLERANCE:
            raise ValueError(
                f"{name}: vertices are off the sphere (spread {spread:.2g})."
            )

        flipped = flipped_triangles(coords, faces)
        if flipped:
            raise ValueError(f"{name}: {flipped} flipped triangles.")

        # A's sphere -> B's space (forward) -> back to A's space (reverse).
        round_trip = Path(scratch) / "round_trip.surf.gii"
        surface_sphere_project_unproject(
            sphere_in=forward_sphere,
            sphere_project_to=target_sphere,
            sphere_unproject_from=candidate,
            sphere_out=round_trip,
        )
        error = angles_deg(load_sphere(round_trip)[0], load_sphere(source_sphere)[0])
        if np.median(error) > max_round_trip:
            raise ValueError(
                f"{name}: round trip moves vertices a median "
                f"{np.median(error):.3f} deg (limit {max_round_trip} deg)."
            )

        path = output_dir / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(candidate, path)

    return Reverse(
        forward=forward,
        density=density,
        path=path,
        round_trip_deg=float(np.median(error)),
        round_trip_max_deg=float(error.max()),
    )


def main() -> None:
    """Derive the reverse spheres and log a summary."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("output_dir", type=Path, help="Directory to write into.")
    parser.add_argument(
        "--species",
        default="human",
        help="Invert one-way edges between spaces of this species.",
    )
    parser.add_argument(
        "--edge",
        nargs=2,
        action="append",
        metavar=("SOURCE", "TARGET"),
        help="Invert this edge instead (repeatable).",
    )
    parser.add_argument(
        "--max-round-trip",
        type=float,
        default=0.5,
        help="Largest median round-trip error allowed, in degrees.",
    )
    parser.add_argument("--runner", default="auto", help="Workbench runner.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    graph = NeuromapsGraph(runner=args.runner)

    edges = [tuple(edge) for edge in args.edge or one_way_edges(graph, args.species)]
    logger.info("Inverting %s", ", ".join(f"{s} -> {t}" for s, t in edges))

    for source, target in edges:
        for hemisphere in HEMI_TAG:
            forward = forward_transform(graph, source, target, hemisphere)
            densities = sorted(
                {
                    atlas.density
                    for atlas in graph.search_surface_atlases(
                        space=target, hemisphere=hemisphere, resource_type="sphere"
                    )
                },
                key=_get_density_key,
            )
            for density in densities:
                reverse = invert(
                    graph, forward, density, args.output_dir, args.max_round_trip
                )
                logger.info(
                    "%s  (from %s -> %s at %s)  round trip: median %.3f deg, "
                    "max %.3f deg",
                    reverse.path.name,
                    source,
                    target,
                    forward.density,
                    reverse.round_trip_deg,
                    reverse.round_trip_max_deg,
                )


if __name__ == "__main__":
    main()
