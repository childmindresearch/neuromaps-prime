"""Surface-to-surface transformation operations for NeuromapsGraph.

Handles single-hop, multi-hop, and resampling (metric/label) surface
transformations. All resource lookups go through GraphCache directly.
"""

from __future__ import annotations

import logging
from itertools import pairwise
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from niwrap import workbench
from pydantic import BaseModel, PrivateAttr

from neuromaps_prime.graph.cache import GraphCache  # noqa: TC001 (pydantic req'd)
from neuromaps_prime.graph.metadata import format_reference
from neuromaps_prime.graph.models import (
    Edge,
    HopMetadataDict,
    SurfaceTransform,
    TransformMetadata,
    TransformResult,
)
from neuromaps_prime.graph.utils import GraphUtils  # noqa: TC001 (pydantic req'd)
from neuromaps_prime.transforms.surface import (
    label_resample,
    metric_resample,
    surface_sphere_project_unproject,
)
from neuromaps_prime.transforms.utils import (
    estimate_surface_density,
    relocate_output,
    validate_surface_file,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

_logger = logging.getLogger(__name__)

# Experimental transformations that should throw a warning; only need to list one way
EXPERIMENTAL_XFMS: list[tuple[list[str], str | None]] = [
    (["CIVETNMT", "D99"], "RheMAPSurf"),
    (["CIVETNMT", "NMT2Sym"], "RheMAPSurf"),
    (["CIVETNMT", "NMT2Asym"], "RheMAPSurf"),
    (["CIVETNMT", "Yerkes19"], "RheMAPSurf"),
    (["MEBRAINS", "D99"], "RheMAPSurf"),
    (["NMT2Asym", "D99"], "RheMAPSurf"),
    (["Yerkes19", "D99"], "RheMAPSurf"),
    (["CIVETNMT", "MEBRAINS"], "RheMAPSurf"),
    (["MEBRAINS", "NMT2Asym"], "RheMAPSurf"),
    (["MEBRAINS", "Yerkes19"], "RheMAPSurf"),
    (["NMT2Sym", "D99"], "RheMAPSurf"),
    (["NMT2Sym", "MEBRAINS"], "RheMAPSurf"),
    (["NMT2Sym", "NMT2Asym"], "RheMAPSurf"),
    (["NMT2Sym", "Yerkes19"], "RheMAPSurf"),
    (["NMT2Asym", "MEBRAINS"], "RheMAPSurf"),
    (["NMT2Asym", "Yerkes19"], "RheMAPSurf"),
    (["Yerkes19", "F99"], "RheMAPSurf"),
    (["CIVETNMT", "D99"], "CIVET"),
    (["CIVETNMT", "MEBRAINS"], "CIVET"),
    (["CIVETNMT", "NMT2Sym"], "CIVET"),
    (["CIVETNMT", "Yerkes19"], "CIVET"),
    (["D99", "MEBRAINS"], "CIVET"),
    (["D99", "NMT2Sym"], "CIVET"),
    (["D99", "Yerkes19"], "CIVET"),
    (["MEBRAINS", "NMT2Sym"], "CIVET"),
    (["MEBRAINS", "Yerkes19"], "CIVET"),
    (["NMT2Sym", "Yerkes19"], "CIVET"),
    (["NMT2Sym", "MBM"], "NeuromapsPRIME"),
    (["BMA2019", "BMA2"], "MarMAP"),
    (["BMA2", "MBM"], "MarMAP"),
    (["BMA2", "NenckiMonash"], "MarMAP"),
    (["MBM", "NenckiMonash"], "MarMAP"),
    (["NenckiMonash", "Paxinos"], "MarMAP"),
    (["Yerkes19", "Yerkes29"], "cortical_geometry"),
    (["fsLR", "Yerkes29"], "cortical_geometry"),
    (["fsLR", "Yerkes19"], "cortical_geometry"),
]


class SurfaceTransformOps(BaseModel):
    """Surface-to-surface transformation operations.

    Orchestrates single-hop fetches, multi-hop composition, and
    metric/label resampling. Writes composed transforms back into the
    cache and graph via the injected helpers.

    Attributes:
        cache: The :class:`GraphCache` instance — used for all resource lookups
            and receives newly composed transforms.
        utils: The :class:`GraphUtils` instance for path-finding and density
            helpers.
        surface_to_surface_key: Edge key used for surface-to-surface edges in
            the graph.
    """

    model_config = {"arbitrary_types_allowed": True}

    cache: GraphCache
    utils: GraphUtils
    surface_to_surface_key: str = "surface_to_surface"
    experimental_xfms: list[tuple[list[str], str | None]] | None = EXPERIMENTAL_XFMS
    _logger: logging.Logger = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:  # noqa: ANN401
        """Post initialization steps.

        Lazily grab logger from Graph initialization.
        """
        self._logger = logging.getLogger("neuromaps-PRIME")

    # ------------------------------------------------------------------ #
    # Surface-to-surface                                                 #
    # ------------------------------------------------------------------ #

    def transform_surface(
        self,
        transformer_type: Literal["metric", "label"],
        input_file: Path,
        source_space: str,
        target_space: str,
        hemisphere: Literal["left", "right"],
        output_file_path: str,
        source_density: str | None = None,
        target_density: str | None = None,
        area_resource: str = "midthickness",
        *,
        resampling_method: Literal["ADAP_BARY_AREA", "BARYCENTRIC"] = "ADAP_BARY_AREA",
        add_edge: bool = True,
        provider: str | None = None,
    ) -> TransformResult:
        """Resample a metric or label GIFTI from source_space to target_space.

        Two-stage process:
          1. Resolve/compose the sphere-to-sphere transform.
          2. Resample the data file using area-corrected interpolation.

        Args:
            transformer_type: ``'metric'`` or ``'label'``.
            input_file: Input GIFTI file to resample.
            source_space: Source brain template space.
            target_space: Target brain template space.
            hemisphere: ``'left'`` or ``'right'``.
            output_file_path: Path for the resampled output file.
            source_density: Source mesh density. Estimated from input_file
                when ``None``.
            target_density: Target mesh density. Highest available used when
                ``None``.
            area_resource: Surface type used for area correction
                (default ``'midthickness'``).
            resampling_method: Method used for metric or label resampling.
                Defaults to ``'ADAP_BARY_AREA'``.
            add_edge: Whether to cache and register composed multi-hop
                transforms as new graph edges.
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.

        Returns:
            :class:`TransformResult` containing the output path and
            accumulated references/notes from the transform pipeline.

        Raises:
            ValueError: If transformer_type is invalid, or required surface
                resources are missing.
            FileNotFoundError: If input_file does not exist.
        """
        if transformer_type not in ("metric", "label"):
            raise ValueError(
                f"Invalid transformer_type: '{transformer_type}'. "
                "Must be 'metric' or 'label'."
            )
        validate_surface_file(input_file)
        self.utils.validate_spaces(source_space, target_space)

        source_density = source_density or estimate_surface_density(input_file)

        # Find path once — reused for transform resolution and space metadata
        space_path = self.utils.find_path(
            source=source_space,
            target=target_space,
            edge_type=self.surface_to_surface_key,
        )
        if len(space_path) < 2:
            raise ValueError(
                f"No valid surface path from '{source_space}' to '{target_space}'"
            )

        sphere_transform = self._resolve_sphere_transform(
            source=source_space,
            target=target_space,
            density=source_density,
            hemisphere=hemisphere,
            output_file_path=output_file_path,
            space_path=space_path,
            add_edge=add_edge,
            provider=provider,
        )
        if sphere_transform is None:
            return TransformResult()

        target_density = target_density or self.utils.find_highest_density(
            space=target_space
        )

        new_sphere = self.cache.require_surface_atlas(
            space=target_space,
            density=target_density,
            hemisphere=hemisphere,
            resource_type="sphere",
        ).fetch()

        current_area = self.cache.require_surface_atlas(
            space=source_space,
            density=source_density,
            hemisphere=hemisphere,
            resource_type=area_resource,
        ).fetch()

        new_area = self.cache.require_surface_atlas(
            space=target_space,
            density=target_density,
            hemisphere=hemisphere,
            resource_type=area_resource,
        ).fetch()

        match transformer_type:
            case "label":
                output_path = label_resample(
                    input_file_path=input_file,
                    current_sphere=sphere_transform.fetch(),
                    new_sphere=new_sphere,
                    method=resampling_method,
                    area_surfs={"current-area": current_area, "new-area": new_area},
                    output_file_path=output_file_path,
                ).label_out
            case "metric":
                output_path = metric_resample(
                    input_file_path=input_file,
                    current_sphere=sphere_transform.fetch(),
                    new_sphere=new_sphere,
                    method=resampling_method,
                    area_surfs={"current-area": current_area, "new-area": new_area},
                    output_file_path=output_file_path,
                ).metric_out

        # Collect per-hop metadata from the resolved transform
        hop_refs = [
            format_reference(raw) for raw in (sphere_transform.references or ())
        ]
        hop_notes = list(sphere_transform.notes) if sphere_transform.notes else []
        hop_meta: HopMetadataDict = {
            "source_space": sphere_transform.source_space,
            "target_space": sphere_transform.target_space,
            "provider": sphere_transform.provider,
            "references": hop_refs,
            "notes": hop_notes,
        }

        # Collect node-level metadata for all spaces in the path
        space_meta = self.utils.collect_space_metadata(space_path)

        return TransformResult(
            output_path=output_path,
            metadata=TransformMetadata(transforms=[hop_meta], spaces=space_meta),
        )

    def transform_surface_to_volume(
        self,
        transformer_type: Literal["metric", "label"],
        input_file: Path,
        ref_volume: Path,
        source_space: str,
        target_space: str,
        hemisphere: Literal["left", "right"],
        output_file_path: str,
        source_density: str | None = None,
        target_density: str | None = None,
        area_resource: str = "midthickness",
        *,
        resampling_method: Literal["ADAP_BARY_AREA", "BARYCENTRIC"] = "ADAP_BARY_AREA",
        add_edge: bool = True,
        provider: str | None = None,
        mapping_method: Literal["auto", "ribbon", "nearest_vertex"] = "auto",
        distance_mm: float | None = None,
    ) -> TransformResult:
        """Map a metric or label to a volume in target_space.

        For different spaces, first resample the data onto the target surface.
        For the same space and density, use the input GIFTI directly. Both
        paths then map the data from the target surface into ref_volume.

        Args:
            transformer_type: ``'metric'`` or ``'label'``.
            input_file: Input GIFTI file to resample.
            ref_volume: NIfTI defining the output voxel grid in target_space.
            source_space: Source brain template space.
            target_space: Target brain template space.
            hemisphere: ``'left'`` or ``'right'``.
            output_file_path: Path for the resampled output file.
            source_density: Source mesh density. Estimated from input_file
                when ``None``.
            target_density: Defaults to source density in the same space or
                the highest available density in a different space.
            area_resource: Surface type used for area correction
                (default ``'midthickness'``).
            resampling_method: Method used for metric or label resampling.
                Defaults to ``'ADAP_BARY_AREA'``.
            add_edge: Whether to cache and register composed multi-hop
                transforms as new graph edges.
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.
            mapping_method: Select ribbon or nearest-vertex mapping.
                Auto uses ribbon when both boundary surfaces are registered
                and nearest-vertex mapping otherwise.
            distance_mm: Finite positive distance in mm, required for
                nearest-vertex mapping.

        Returns:
            :class:`TransformResult` containing the output path and
            accumulated references/notes from the transform pipeline.

        Raises:
            ValueError: If the input is not a GIFTI, the transform or mapping
                method is invalid, same-space densities differ, a required
                transform or ribbon boundary is missing, or the nearest-vertex
                distance is missing, nonfinite, or nonpositive.
            FileNotFoundError: If the input, resampled surface data, or target
                midthickness surface is unavailable.
        """
        if transformer_type not in ("metric", "label"):
            raise ValueError(f"Invalid transformer_type: {transformer_type!r}")
        if mapping_method not in ("auto", "ribbon", "nearest_vertex"):
            raise ValueError(
                f"Invalid surface-to-volume mapping method: {mapping_method!r}"
            )

        if source_space == target_space:
            self.utils.validate_spaces(source_space, target_space)
            validate_surface_file(input_file)
            source_density = source_density or estimate_surface_density(input_file)
            if target_density not in (None, source_density):
                raise ValueError(
                    "Same-space mapping requires matching surface densities."
                )
            output_path = self._map_target_surface_to_volume(
                transformer_type,
                input_file,
                ref_volume,
                target_space,
                source_density,
                hemisphere,
                output_file_path,
                mapping_method,
                distance_mm,
            )
            return TransformResult(
                output_path=output_path,
                metadata=TransformMetadata(
                    transforms=[],
                    spaces=self.utils.collect_space_metadata([source_space]),
                ),
            )

        out_surface_fname = (
            "out.label.gii" if transformer_type == "label" else "out.shape.gii"
        )
        surface_result = self.transform_surface(
            transformer_type=transformer_type,
            input_file=input_file,
            source_space=source_space,
            target_space=target_space,
            hemisphere=hemisphere,
            output_file_path=out_surface_fname,
            resampling_method=resampling_method,
            source_density=source_density,
            target_density=target_density,
            area_resource=area_resource,
            add_edge=add_edge,
            provider=provider,
        )
        if surface_result.path is None:
            raise FileNotFoundError("Unable to perform transformation to target space.")

        target_density = target_density or self.utils.find_highest_density(
            space=target_space
        )
        output_path = self._map_target_surface_to_volume(
            transformer_type,
            surface_result.path,
            ref_volume,
            target_space,
            target_density,
            hemisphere,
            output_file_path,
            mapping_method,
            distance_mm,
        )
        return TransformResult(
            output_path=output_path, metadata=surface_result.metadata
        )

    def _map_target_surface_to_volume(
        self,
        transformer_type: Literal["metric", "label"],
        surface_data: Path,
        ref_volume: Path,
        target_space: str,
        target_density: str,
        hemisphere: Literal["left", "right"],
        output_file_path: str,
        mapping_method: Literal["auto", "ribbon", "nearest_vertex"],
        distance_mm: float | None,
    ) -> Path:
        """Map data already on the target mesh into its reference volume."""
        target_surface = self.cache.get_surface_atlas(
            space=target_space,
            density=target_density,
            hemisphere=hemisphere,
            resource_type="midthickness",
        )
        if target_surface is None:
            raise FileNotFoundError(
                f"Unable to find target surface (midthickness) for "
                f"{target_space!r} ({target_density}, {hemisphere})."
            )

        ribbon, nearest_distance = self._volume_mapping_options(
            target_space, target_density, hemisphere, mapping_method, distance_mm
        )

        final_volume = Path(output_file_path)

        match transformer_type:
            case "label":
                label_ribbon = (
                    workbench.label_to_volume_mapping_ribbon_constrained(
                        inner_surf=ribbon["white"], outer_surf=ribbon["pial"]
                    )
                    if ribbon is not None
                    else None
                )
                output_path = workbench.label_to_volume_mapping(
                    label=surface_data,
                    surface=target_surface.fetch(),
                    volume_space=ref_volume,
                    volume_out=final_volume.name,
                    ribbon_constrained=label_ribbon,
                    distance=nearest_distance,
                ).volume_out
            case "metric":
                metric_ribbon = (
                    workbench.metric_to_volume_mapping_ribbon_constrained(
                        inner_surf=ribbon["white"], outer_surf=ribbon["pial"]
                    )
                    if ribbon is not None
                    else None
                )
                output_path = workbench.metric_to_volume_mapping(
                    metric=surface_data,
                    surface=target_surface.fetch(),
                    volume_space=ref_volume,
                    volume_out=final_volume.name,
                    ribbon_constrained=metric_ribbon,
                    distance=nearest_distance,
                ).volume_out

        if final_volume.is_absolute():
            return relocate_output(output_path, final_volume)
        return output_path

    def _volume_mapping_options(
        self,
        target_space: str,
        target_density: str,
        hemisphere: Literal["left", "right"],
        mapping_method: Literal["auto", "ribbon", "nearest_vertex"],
        distance_mm: float | None,
    ) -> tuple[dict[str, Path] | None, float | None]:
        """Resolve the ribbon boundaries or the nearest-vertex distance."""
        if mapping_method != "nearest_vertex":
            white = self.cache.get_surface_atlas(
                target_space, target_density, hemisphere, "white"
            )
            pial = self.cache.get_surface_atlas(
                target_space, target_density, hemisphere, "pial"
            )
            if white is not None and pial is not None:
                ribbon = {"white": white.fetch(), "pial": pial.fetch()}
                _logger.info(
                    "Surface-to-volume mapping in %s (%s, %s): ribbon-constrained.",
                    target_space,
                    target_density,
                    hemisphere,
                )
                return ribbon, None
            if mapping_method == "ribbon":
                raise ValueError(
                    f"Ribbon mapping requires white and pial surfaces for "
                    f"{target_space!r} ({target_density}, {hemisphere})."
                )

        if mapping_method == "auto":
            _logger.warning(
                "White and pial surfaces are not both registered for %s (%s, %s). "
                "Falling back to nearest-vertex surface-to-volume mapping.",
                target_space,
                target_density,
                hemisphere,
            )
        if distance_mm is None or not isfinite(distance_mm) or distance_mm <= 0:
            raise ValueError(
                "Nearest-vertex mapping requires a finite, positive distance_mm."
            )
        _logger.info(
            "Surface-to-volume mapping in %s (%s, %s): nearest vertex within %g mm.",
            target_space,
            target_density,
            hemisphere,
            distance_mm,
        )
        return None, distance_mm

    # ------------------------------------------------------------------ #
    # Sphere transform resolution                                          #
    # ------------------------------------------------------------------ #

    def _resolve_sphere_transform(
        self,
        source: str,
        target: str,
        density: str,
        hemisphere: Literal["left", "right"],
        output_file_path: str,
        space_path: list[str],
        *,
        add_edge: bool = True,
        provider: str | None = None,
    ) -> SurfaceTransform | None:
        """Return the sphere transform from source to target, composing if needed.

        Args:
            source: Source space name.
            target: Target space name.
            density: Surface mesh density.
            hemisphere: ``'left'`` or ``'right'``.
            output_file_path: Base path used for intermediate output files.
            space_path: Pre-computed path from source to target.
            add_edge: Whether to register composed transforms.
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.

        Returns:
            Resolved :class:`SurfaceTransform`, or ``None`` if no transform
            exists for the path.

        Raises:
            ValueError: If source and target are the same.
        """
        if source == target:
            raise ValueError(f"Source and target spaces are the same: '{source}'")

        # Throw experimental warnings if following transformations encountered
        self._experimental_warn(
            paths=space_path,
            density=density,
            hemisphere=hemisphere,
            spaces=self.experimental_xfms,
            provider=provider,
        )

        if len(space_path) == 2:
            return self.cache.get_surface_transform(
                source=source,
                target=target,
                density=density,
                hemisphere=hemisphere,
                resource_type="sphere",
                provider=provider,
            )

        return self._compose_multihop(
            path=space_path,
            density=density,
            hemisphere=hemisphere,
            output_file_path=output_file_path,
            add_edge=add_edge,
            provider=provider,
        )

    # ------------------------------------------------------------------ #
    # Multi-hop composition                                                #
    # ------------------------------------------------------------------ #

    def _compose_multihop(
        self,
        path: list[str],
        density: str,
        hemisphere: Literal["left", "right"],
        output_file_path: str,
        *,
        add_edge: bool,
        provider: str | None = None,
    ) -> SurfaceTransform:
        """Compose sphere transforms along a multi-hop path.

        Args:
            path: Ordered list of space names from source to target.
            density: Surface mesh density.
            hemisphere: ``'left'`` or ``'right'``.
            output_file_path: Base path for intermediate output files.
            add_edge: Whether to register composed transforms.
            provider: Optional provider name for the first hop lookup.

        Returns:
            The final composed :class:`SurfaceTransform` from path[0] to
            path[-1].

        Raises:
            ValueError: If any intermediate transform is missing.
        """
        current_transform = self.cache.get_surface_transform(
            source=path[0],
            target=path[1],
            density=density,
            hemisphere=hemisphere,
            resource_type="sphere",
            provider=provider,
        )
        if current_transform is None:
            raise ValueError(
                f"No surface transform found from '{path[0]}' to '{path[1]}'"
            )

        for hop_idx, next_space in enumerate(path[2:], start=2):
            current_transform = self._compose_next_hop(
                path=path,
                hop_idx=hop_idx,
                next_space=next_space,
                current_transform=current_transform,
                source=path[0],
                density=density,
                hemisphere=hemisphere,
                output_file_path=output_file_path,
                add_edge=add_edge,
                provider=provider,
            )

        return current_transform

    def _compose_next_hop(
        self,
        path: list[str],
        hop_idx: int,
        next_space: str,
        current_transform: SurfaceTransform,
        source: str,
        density: str,
        hemisphere: Literal["left", "right"],
        output_file_path: str,
        *,
        add_edge: bool,
        provider: str | None = None,
    ) -> SurfaceTransform:
        """Extend current_transform by one hop towards next_space.

        Args:
            path: Full transformation path.
            hop_idx: Current position in path (2-based).
            next_space: The space being added in this hop.
            current_transform: Accumulated transform so far.
            source: Original source space (used for naming).
            density: Surface mesh density.
            hemisphere: ``'left'`` or ``'right'``.
            output_file_path: Base path for output files.
            add_edge: Whether to register the new transform.
            provider: Optional provider name for intermediate lookups.

        Returns:
            New :class:`SurfaceTransform` from source to next_space.
        """
        hop_output = self._hop_output_path(
            output_file_path=output_file_path,
            source=source,
            next_target=next_space,
            density=density,
            hemisphere=hemisphere,
        )
        composed_result = self._two_hops(
            source_space=path[hop_idx - 2],
            mid_space=path[hop_idx - 1],
            target_space=next_space,
            density=density,
            hemisphere=hemisphere,
            output_file_path=hop_output,
            first_transform=current_transform,
            provider=provider,
        )
        if composed_result.path is None:
            raise ValueError(
                f"Failed to compose transform from '{path[hop_idx - 2]}' to "
                f"'{next_space}'"
            )
        new_transform = SurfaceTransform(
            name=f"{source}_to_{next_space}_{density}_{hemisphere}_sphere",
            description=f"Surface transform from '{source}' to '{next_space}'",
            source_space=source,
            target_space=next_space,
            density=density,
            hemisphere=hemisphere,
            resource_type="sphere",
            file_path=composed_result.path,
            weight=float(hop_idx),
            provider=provider or "",
            references=composed_result.references,
            notes=composed_result.notes,
        )
        if add_edge:
            self.cache.add_surface_transform(new_transform)
            self.utils.graph.add_edge(
                new_transform.source_space,
                new_transform.target_space,
                key=self.surface_to_surface_key,
                data=Edge(surface_transforms=[new_transform], volume_transforms=[]),
                weight=new_transform.weight,
            )

        return new_transform

    def _two_hops(
        self,
        source_space: str,
        mid_space: str,
        target_space: str,
        density: str,
        hemisphere: Literal["left", "right"],
        output_file_path: str,
        first_transform: SurfaceTransform | None = None,
        provider: str | None = None,
    ) -> TransformResult:
        """Compose two sphere transforms via project-unproject through mid_space.

        Args:
            source_space: Source space name.
            mid_space: Intermediate space name.
            target_space: Target space name.
            density: Surface mesh density.
            hemisphere: ``'left'`` or ``'right'``.
            output_file_path: Path for the composed output sphere.
            first_transform: Pre-fetched source→mid transform. Fetched from
                cache when ``None``.
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.

        Returns:
            :class:`TransformResult` containing the composed output sphere
            path and accumulated references/notes from both hops.

        Raises:
            ValueError: If any required transform or atlas is missing.
        """
        first_transform = first_transform or self.cache.get_surface_transform(
            source=source_space,
            target=mid_space,
            density=density,
            hemisphere=hemisphere,
            resource_type="sphere",
            provider=provider,
        )
        if first_transform is None:
            raise ValueError(
                f"No surface transform found from {source_space!r} to {mid_space!r}"
            )
        if provider is not None and first_transform.provider != provider:
            self._logger.warning(
                f"Provider {provider!r} not found for hop {source_space!r} to "
                f"{mid_space!r}; falling back to {first_transform.provider!r}. The "
                "composed transform will use mixed providers."
            )
        sphere_in = first_transform.fetch()

        common_density = self.utils.find_common_density(mid_space, target_space)
        mid_atlas = self.cache.get_surface_atlas(
            space=mid_space,
            density=common_density,
            hemisphere=hemisphere,
            resource_type="sphere",
        )
        if mid_atlas is None:
            raise ValueError(
                f"No sphere atlas found for '{mid_space}' at density '{common_density}'"
            )
        sphere_project_to = mid_atlas.fetch()

        unproject_transform = self.cache.get_surface_transform(
            source=mid_space,
            target=target_space,
            density=common_density,
            hemisphere=hemisphere,
            resource_type="sphere",
            provider=provider,
        )
        if unproject_transform is None:
            raise ValueError(
                f"No surface transform found from {mid_space!r} to {target_space!r}"
            )
        if provider is not None and unproject_transform.provider != provider:
            self._logger.warning(
                f"Provider {provider!r} not found for hop {mid_space!r} to "
                f"{target_space!r}; falling back to {unproject_transform.provider!r}. "
                "The composed transform will use mixed providers."
            )
        sphere_unproject_from = unproject_transform.fetch()

        composed_path = surface_sphere_project_unproject(
            sphere_in=sphere_in,
            sphere_project_to=sphere_project_to,
            sphere_unproject_from=sphere_unproject_from,
            sphere_out=output_file_path,
        ).sphere_out

        # Build per-hop metadata from both transforms
        hop1_meta: HopMetadataDict = {
            "source_space": first_transform.source_space,
            "target_space": first_transform.target_space,
            "provider": first_transform.provider,
            "references": [
                format_reference(raw) for raw in (first_transform.references or ())
            ],
            "notes": list(first_transform.notes) if first_transform.notes else [],
        }
        hop2_meta: HopMetadataDict = {
            "source_space": unproject_transform.source_space,
            "target_space": unproject_transform.target_space,
            "provider": unproject_transform.provider,
            "references": [
                format_reference(raw) for raw in (unproject_transform.references or ())
            ],
            "notes": list(unproject_transform.notes)
            if unproject_transform.notes
            else [],
        }

        # Collect node-level metadata for all spaces involved
        space_meta = self.utils.collect_space_metadata(
            [source_space, mid_space, target_space]
        )

        return TransformResult(
            output_path=composed_path,
            metadata=TransformMetadata(
                transforms=[hop1_meta, hop2_meta], spaces=space_meta
            ),
        )

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _hop_output_path(
        self,
        output_file_path: str,
        source: str,
        next_target: str,
        density: str,
        hemisphere: Literal["left", "right"],
    ) -> str:
        """Build a deterministic intermediate file path for a single hop.

        Args:
            output_file_path: Final output path (parent directory is reused).
            source: Original source space name.
            next_target: Space being reached in this hop.
            density: Surface mesh density.
            hemisphere: ``'left'`` or ``'right'``.

        Returns:
            Absolute path string for the intermediate sphere file.
        """
        parent = Path(output_file_path).parent
        fname = (
            f"src-{source}_"
            f"to-{next_target}_"
            f"den-{density}_"
            f"hemi-{hemisphere[0].upper()}_"
            f"sphere.surf.gii"
        )
        return str(parent / fname)

    def _experimental_warn(
        self,
        paths: list[str],
        density: str,
        hemisphere: Literal["left", "right"],
        *,
        spaces: Sequence[tuple[Sequence[str], str | None]] | None = None,
        provider: str | None = None,
    ) -> None:
        """Warn if an experimental transform is actually used along a path.

        The provider applied for each hop is resolved through the cache (same
        fallback as :meth:`GraphCache.get_surface_transform`), so a
        non-experimental default transform does not trigger a false positive.

        Args:
            paths: Transform paths to check.
            density: Surface mesh density, used to resolve the applied provider.
            hemisphere: Hemisphere, used to resolve the applied provider.
            spaces: Experimental transform paths paired with an optional
                provider. A space with provider ``None`` applies to all
                providers.
            provider: Requested provider. ``None`` uses the cache default.
        """
        if not spaces:
            return

        sep = "\x00"
        sep_paths = f"{sep}{sep.join(paths)}{sep}"

        for space, experimental_provider in spaces:
            space = tuple(space)
            if f"{sep}{sep.join(space)}{sep}" in sep_paths:
                ordered = space
            elif f"{sep}{sep.join(reversed(space))}{sep}" in sep_paths:
                ordered = tuple(reversed(space))
            else:
                continue

            if experimental_provider is None or self._applies_provider(
                ordered, experimental_provider, density, hemisphere, provider
            ):
                self._logger.warning(
                    "Experimental transformation found: %s", " -> ".join(ordered)
                )

    def _applies_provider(
        self,
        space: Sequence[str],
        target_provider: str,
        density: str,
        hemisphere: Literal["left", "right"],
        provider: str | None,
    ) -> bool:
        """Return whether any hop along *space* resolves to *target_provider*."""
        for src, tgt in pairwise(space):
            applied = self.cache.get_surface_transform(
                source=src,
                target=tgt,
                density=density,
                hemisphere=hemisphere,
                resource_type="sphere",
                provider=provider,
            )
            if applied is not None and applied.provider == target_provider:
                return True
        return False
