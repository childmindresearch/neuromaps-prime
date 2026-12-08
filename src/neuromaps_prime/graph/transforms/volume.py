"""Volume-to-volume and volume-to-surface transformation operations.

Handles direct volume warping and the two-stage volume→surface→surface
pipeline. All resource lookups go through GraphCache directly.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

from niwrap import workbench
from pydantic import BaseModel

from neuromaps_prime.graph.cache import GraphCache  # noqa: TC001 (pydantic req'd)
from neuromaps_prime.graph.metadata import format_reference
from neuromaps_prime.graph.models import (
    HopMetadataDict,
    TransformMetadata,
    TransformResult,
)
from neuromaps_prime.graph.transforms.surface import SurfaceTransformOps  # noqa: TC001 (pydantic req'd)
from neuromaps_prime.graph.utils import GraphUtils  # noqa: TC001 (pydantic req'd)
from neuromaps_prime.transforms.utils import validate_volume_file
from neuromaps_prime.transforms.volume import (
    label_surface_project,
    metric_surface_project,
    vol_to_vol,
)

if TYPE_CHECKING:
    from pathlib import Path

_logger = logging.getLogger(__name__)


class VolumeTransformOps(BaseModel):
    """Volume-to-volume and volume-to-surface transformation operations.

    Attributes:
        cache: The :class:`GraphCache` instance used for all resource lookups.
        utils: The :class:`GraphUtils` instance for validation and density
            helpers.
        surface_ops: The :class:`SurfaceTransformOps` instance for the surface
            stage of volume-to-surface transformations.
        volume_to_volume_key: Edge key used for volume-to-volume edges in the
            graph.
    """

    model_config = {"arbitrary_types_allowed": True}

    cache: GraphCache
    utils: GraphUtils
    surface_ops: SurfaceTransformOps
    volume_to_volume_key: str = "volume_to_volume"

    # ------------------------------------------------------------------ #
    # Volume-to-volume                                                     #
    # ------------------------------------------------------------------ #

    def transform_volume(
        self,
        input_file: Path,
        source_space: str,
        target_space: str,
        resolution: str,
        resource_type: str,
        output_file_path: str,
        interp: str = "linear",
        interp_params: dict[str, Any] | None = None,
        atlas_resource_type: str = "T1w",
        *,
        provider: str | None = None,
    ) -> TransformResult:
        """Warp a volume image from source_space to target_space.

        Args:
            input_file: NIfTI volume in source_space to transform.
            source_space: Source brain template space name.
            target_space: Target brain template space name.
            resolution: Target volume resolution (e.g. ``'1mm'``, ``'500um'``).
            resource_type: Volume transform resource type (e.g. ``'composite'``).
            output_file_path: Path for the warped output volume.
            interp: Interpolation method passed to the warp tool.
            interp_params: Optional additional interpolation parameters.
            atlas_resource_type: Volume resource type for the reference atlas
                lookup (default ``'T1w'``).
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.

        Returns:
            :class:`TransformResult` containing the output path and
            accumulated references/notes from the transform pipeline.

        Raises:
            FileNotFoundError: If input_file does not exist.
            ValueError: If required transform or reference atlas is missing.
        """
        self.utils.validate_spaces(source_space, target_space)
        validate_volume_file(input_file)

        transform = self.cache.get_volume_transform(
            source=source_space,
            target=target_space,
            resolution=resolution,
            resource_type=resource_type,
            provider=provider,
        )
        if transform is None:
            raise ValueError(
                f"No volume transform found from '{source_space}' to '{target_space}' "
                f"(resolution='{resolution}', resource_type='{resource_type}')"
            )

        target_atlas = self.cache.get_volume_atlas(
            space=target_space, resolution=resolution, resource_type=atlas_resource_type
        )
        if target_atlas is None:
            raise ValueError(
                f"No volume atlas found for '{target_space}' "
                f"(resolution='{resolution}', resource_type='{atlas_resource_type}')"
            )

        output_path = vol_to_vol(
            source=input_file,
            target=target_atlas.fetch(),
            transform=transform.fetch(),
            out_fpath=output_file_path,
            interp=interp,
            interp_params=interp_params,
        )

        # Collect per-hop metadata from the resolved transform
        hop_meta: HopMetadataDict = {
            "source_space": transform.source_space,
            "target_space": transform.target_space,
            "provider": transform.provider,
            "references": [
                format_reference(raw) for raw in (transform.references or ())
            ],
            "notes": list(transform.notes) if transform.notes else [],
        }

        # Collect node-level metadata for source and target spaces
        space_meta = self.utils.collect_space_metadata([source_space, target_space])

        return TransformResult(
            output_path=output_path,
            metadata=TransformMetadata(transforms=[hop_meta], spaces=space_meta),
        )

    # ------------------------------------------------------------------ #
    # Volume-to-surface                                                    #
    # ------------------------------------------------------------------ #

    def transform_volume_to_surface(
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
        add_edge: bool = True,
        provider: str | None = None,
        mapping_method: Literal["auto", "ribbon", "midthickness"] = "auto",
    ) -> TransformResult:
        """Project a volume in the source space onto a surface.

        The projection runs on a mesh in the source volume's space. If the
        target space differs, a separate surface-to-surface transformation
        resamples the resulting GIFTI onto the target mesh.

        Args:
            transformer_type: ``'metric'`` or ``'label'``.
            input_file: NIfTI volume in source_space.
            source_space: Source brain template space name.
            target_space: Target brain template space name.
            hemisphere: ``'left'`` or ``'right'``.
            output_file_path: Path for the final resampled GIFTI output.
            source_density: Density of the surface used for projection. If
                omitted, use the highest available density unless a same-space
                target_density is specified.
            target_density: Density of the output surface. Within one space,
                either density parameter selects the projection mesh. If both
                are given, they must match. Across spaces, defaults to the
                highest available density in the target space.
            area_resource: Surface type used for area correction
                (default ``'midthickness'``).
            mapping_method: Select ribbon mapping or midthickness sampling.
                Auto uses ribbon when both boundary surfaces are registered.
            add_edge: Whether to register composed transforms as graph edges.
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.

        Returns:
            :class:`TransformResult` containing the output path and
            accumulated references/notes from the transform pipeline.

        Raises:
            FileNotFoundError: If input_file does not exist.
            ValueError: If the input is not a NIfTI, the transform or mapping
                method is invalid, same-space densities differ, or a required
                transform or surface resource is missing.
        """
        if transformer_type not in ("metric", "label"):
            raise ValueError(
                f"Invalid transformer_type: '{transformer_type}'. "
                "Must be 'metric' or 'label'."
            )

        self.utils.validate_spaces(source_space, target_space)
        validate_volume_file(input_file)

        project_only = source_space == target_space
        if project_only and target_density is not None:
            if source_density not in (None, target_density):
                raise ValueError(
                    "source_density and target_density must match "
                    "for same-space projection."
                )
            source_density = target_density

        source_density = source_density or self.utils.find_highest_density(
            space=source_space
        )

        projected = self._project_volume_to_surface(
            transformer_type=transformer_type,
            input_file=input_file,
            source_space=source_space,
            source_density=source_density,
            hemisphere=hemisphere,
            area_resource=area_resource,
            mapping_method=mapping_method,
            output_file_path=output_file_path if project_only else None,
        )

        if project_only:
            return TransformResult(
                output_path=projected,
                metadata=TransformMetadata(
                    transforms=[],
                    spaces=self.utils.collect_space_metadata([source_space]),
                ),
            )

        return self.surface_ops.transform_surface(
            transformer_type=transformer_type,
            input_file=projected,
            source_space=source_space,
            target_space=target_space,
            hemisphere=hemisphere,
            output_file_path=output_file_path,
            source_density=source_density,
            target_density=target_density,
            area_resource=area_resource,
            add_edge=add_edge,
            provider=provider,
        )

    # ------------------------------------------------------------------ #
    # Private helpers                                                      #
    # ------------------------------------------------------------------ #

    def _project_volume_to_surface(
        self,
        transformer_type: Literal["metric", "label"],
        input_file: Path,
        source_space: str,
        source_density: str,
        hemisphere: Literal["left", "right"],
        area_resource: str,
        mapping_method: Literal["auto", "ribbon", "midthickness"],
        output_file_path: str | None,
    ) -> Path:
        """Project input_file using ribbon mapping or midthickness sampling.

        Args:
            transformer_type: ``'metric'`` or ``'label'`` — selects the
                projection pipeline (niwrap mapping, ribbon builder, wrapper)
                and the output file extension.
            input_file: NIfTI volume to project.
            source_space: Brain template space of the volume.
            source_density: Surface mesh density to use for projection.
            hemisphere: ``'left'`` or ``'right'``.
            area_resource: Primary surface type for ribbon mapping.
            mapping_method: How to select the projection method.
            output_file_path: Requested output for a same-space projection.

        Returns:
            Path to the projected GIFTI surface file.

        Raises:
            ValueError: If the mapping method is invalid or a required surface
                atlas is missing.
        """
        if mapping_method not in ("auto", "ribbon", "midthickness"):
            raise ValueError(
                f"Invalid volume-to-surface mapping method: {mapping_method!r}"
            )

        fallback = "trilinear" if transformer_type == "metric" else "enclosing voxel"
        ribbon = None
        if mapping_method != "midthickness":
            white = self.cache.get_surface_atlas(
                source_space, source_density, hemisphere, "white"
            )
            pial = self.cache.get_surface_atlas(
                source_space, source_density, hemisphere, "pial"
            )
            if white is not None and pial is not None:
                ribbon = {"white": white.fetch(), "pial": pial.fetch()}
            elif mapping_method == "ribbon":
                raise ValueError(
                    f"Ribbon mapping requires white and pial surfaces for "
                    f"{source_space!r} ({source_density}, {hemisphere})."
                )
            else:
                _logger.warning(
                    "White and pial surfaces are not both registered for %s (%s, %s). "
                    "Falling back to %s volume-to-surface mapping on midthickness.",
                    source_space,
                    source_density,
                    hemisphere,
                    fallback,
                )

        source_surface = self.cache.require_surface_atlas(
            space=source_space,
            density=source_density,
            hemisphere=hemisphere,
            resource_type=area_resource if ribbon is not None else "midthickness",
        ).fetch()
        _logger.info(
            "Volume-to-surface mapping in %s (%s, %s): %s.",
            source_space,
            source_density,
            hemisphere,
            "ribbon-constrained" if ribbon is not None else fallback,
        )

        if transformer_type == "metric":
            metric_ribbon_surfs = (
                workbench.volume_to_surface_mapping_ribbon_constrained(
                    inner_surf=ribbon["white"], outer_surf=ribbon["pial"]
                )
                if ribbon is not None
                else None
            )
            out_fpath = output_file_path or (
                f"src-{source_space}_"
                f"den-{source_density}_"
                f"hemi-{hemisphere}_"
                f"desc-volume_annot.func.gii"
            )
            return metric_surface_project(
                volume=input_file,
                surface=source_surface,
                ribbon_surfs=metric_ribbon_surfs,
                out_fpath=out_fpath,
            )
        label_ribbon_surfs = (
            workbench.volume_label_to_surface_mapping_ribbon_constrained(
                inner_surf=ribbon["white"], outer_surf=ribbon["pial"]
            )
            if ribbon is not None
            else None
        )
        out_fpath = output_file_path or (
            f"src-{source_space}_"
            f"den-{source_density}_"
            f"hemi-{hemisphere}_"
            f"desc-volume_annot.label.gii"
        )
        return label_surface_project(
            volume=input_file,
            surface=source_surface,
            ribbon_surfs=label_ribbon_surfs,
            out_fpath=out_fpath,
        )
