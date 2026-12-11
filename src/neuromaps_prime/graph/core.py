"""Core NeuromapsGraph class.

Thin orchestrator that wires together GraphCache, GraphBuilder, GraphUtils,
SurfaceTransformOps, and VolumeTransformOps into the public API.

Graph structure:
  - Nodes: Brain template spaces
  - Edges: Transformations between spaces
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import networkx as nx
from platformdirs import user_cache_dir

from neuromaps_prime.graph.builder import GraphBuilder
from neuromaps_prime.graph.cache import GraphCache
from neuromaps_prime.graph.metadata import print_metadata_summary
from neuromaps_prime.graph.models import (
    Edge,
    Node,
    SurfaceAnnotation,
    SurfaceAtlas,
    SurfaceTransform,
    TransformResult,
    VolumeAnnotation,
    VolumeAtlas,
    VolumeTransform,
)
from neuromaps_prime.graph.transforms.surface import SurfaceTransformOps
from neuromaps_prime.graph.transforms.volume import VolumeTransformOps
from neuromaps_prime.graph.utils import GraphUtils
from neuromaps_prime.niwrap import setup_runner

NEUROMAPS_DATA_DIR = Path(user_cache_dir("neuromaps_prime"))


class NeuromapsGraph(nx.MultiDiGraph):
    """Multi-directed graph of brain template spaces and their transformations."""

    surface_to_surface_key = "surface_to_surface"
    volume_to_volume_key = "volume_to_volume"

    def __init__(
        self,
        runner: Literal["auto", "local", "docker", "podman", "singularity"] = "auto",
        tmp_dir: str | Path | None = None,
        image_overrides: dict[str, str] | None = None,
        verbose: int = 0,
        yaml_file: Path | None = None,
        data_dir: Path = NEUROMAPS_DATA_DIR,
        *,
        _testing: bool = False,
        **kwargs,  # noqa: ANN003 (ignore annotation for kwargs)
    ) -> None:
        """Initialize NeuromapsGraph with appropriate runner and populate.

        Args:
            runner: Type of runner to use. "auto" detects the first available
                container runtime, falling back to "local".
            tmp_dir: Working directory to output to
            image_overrides: Dictionary containing overrides for container tags.
            yaml_file: Path to the graph definition YAML. Defaults to the
                bundled ``neuromaps_graph.yaml``.
            data_dir: Directory to save remote data. Defaults to system cache directory.
            verbose: Verbosity level (0=WARNING, 1=INFO, 2+=DEBUG)
            _testing: When ``True``, skip YAML loading (for unit tests).
            **kwargs: Additional keyword arguments passed for runner setup.
        """
        # Setup
        super().__init__()
        self.runner_ctx = setup_runner(
            runner=runner,
            tmp_dir=tmp_dir,
            image_overrides=image_overrides,
            verbose=verbose,
            **kwargs,
        )
        # Resource locations
        if not data_dir.exists():
            data_dir.mkdir(parents=True, exist_ok=True)
        # Graph initialization
        self.data_dir = data_dir
        self.yaml_path = yaml_file
        self._cache = GraphCache()
        self.utils = GraphUtils(graph=self, cache=self._cache)
        self.surface_ops = SurfaceTransformOps(cache=self._cache, utils=self.utils)
        self.volume_ops = VolumeTransformOps(
            cache=self._cache, utils=self.utils, surface_ops=self.surface_ops
        )
        self._builder = GraphBuilder(cache=self._cache, data_dir=self.data_dir)
        # Testing
        if not _testing:
            if self.yaml_path is not None:
                self._builder.build_from_yaml(self, self.yaml_path)
            else:
                # If no YAML path is provided build from default
                # (tested through initialization in fixture)
                self._builder.build_default(self)  # pragma: nocover

    # ------------------------------------------------------------------ #
    # Graph mutation                                                       #
    # ------------------------------------------------------------------ #

    def add_transform(
        self, transform: SurfaceTransform | VolumeTransform, key: str
    ) -> None:
        """Register a transform as both a graph edge and a cache entry.

        Args:
            transform: The :class:`SurfaceTransform` or :class:`VolumeTransform`
                to register.
            key: Edge key (``'surface_to_surface'`` or ``'volume_to_volume'``).

        Raises:
            TypeError: If transform is not a supported transform type.
        """
        match transform:
            case SurfaceTransform():
                self._cache.add_surface_transform(transform)
                edge = Edge(surface_transforms=[transform], volume_transforms=[])
            case VolumeTransform():
                self._cache.add_volume_transform(transform)
                edge = Edge(surface_transforms=[], volume_transforms=[transform])
            case _:
                raise TypeError(f"Unsupported transform type: {type(transform)}")

        self.add_edge(
            transform.source_space,
            transform.target_space,
            key=key,
            data=edge,
            weight=transform.weight,
        )

    def add_atlas(self, atlas: SurfaceAtlas | VolumeAtlas) -> None:
        """Register an atlas to a graph node and a cache entry.

        Args:
            atlas: SurfaceAtlas or VolumeAtlas to add to existing node.

        Raises:
            TypeError: If atlas is not SurfaceAtlas or VolumeAtlas.
            ValueError: If atlas space is not present in the graph.
        """
        if not isinstance(atlas, (SurfaceAtlas | VolumeAtlas)):
            raise TypeError(f"Unsupported atlas type: {type(atlas)}")

        node_name = atlas.space
        if node_name not in self.nodes:
            raise ValueError(
                f"Node '{node_name}' not found. Available nodes: {sorted(self.nodes)}"
            )

        node_data = self.nodes[node_name]["data"]
        match atlas:
            case SurfaceAtlas():
                node_data.surfaces.append(atlas)
                self._cache.add_surface_atlas(atlas)
            case VolumeAtlas():
                node_data.volumes.append(atlas)
                self._cache.add_volume_atlas(atlas)

    # ------------------------------------------------------------------ #
    # Validation                                                           #
    # ------------------------------------------------------------------ #
    def validate_spaces(self, source: str, target: str) -> None:
        """Assert that both source and target exist as nodes in the graph.

        Args:
            source: Source space name.
            target: Target space name.

        Raises:
            ValueError: If either space is absent from the graph.
        """
        self.utils.validate_spaces(source, target)  # pragma: no cover

    # ------------------------------------------------------------------ #
    # Path finding                                                         #
    # ------------------------------------------------------------------ #

    def find_path(
        self, source: str, target: str, edge_type: str | None = None
    ) -> list[str]:
        """Find the shortest weighted path between two spaces.

        Args:
            source: Source space name.
            target: Target space name.
            edge_type: Restrict traversal to ``'surface_to_surface'`` or
                ``'volume_to_volume'`` edges. Uses all edges when ``None``.

        Returns:
            Ordered list of space names, or an empty list when no path exists.
        """
        return self.utils.find_path(source, target, edge_type)

    # ------------------------------------------------------------------ #
    # Resource fetching                                                    #
    # ------------------------------------------------------------------ #

    def fetch_surface_atlas(
        self,
        space: str,
        density: str,
        hemisphere: Literal["left", "right"],
        resource_type: str,
    ) -> SurfaceAtlas | None:
        """Fetch a surface atlas resource.

        Args:
            space: Brain template space name.
            density: Surface mesh density (e.g. ``'32k'``).
            hemisphere: ``'left'`` or ``'right'``.
            resource_type: Surface type (e.g. ``'sphere'``, ``'midthickness'``).

        Returns:
            The matching :class:`~neuromaps_prime.graph.models.SurfaceAtlas`, or
            ``None`` if not found.
        """
        return self._cache.get_surface_atlas(
            space=space,
            density=density,
            hemisphere=hemisphere,
            resource_type=resource_type,
        )

    def fetch_volume_atlas(
        self, space: str, resolution: str, resource_type: str
    ) -> VolumeAtlas | None:
        """Fetch a volume atlas resource.

        Args:
            space: Brain template space name.
            resolution: Volume resolution (e.g. ``'1mm'``).
            resource_type: Volume type (e.g. ``'T1w'``).

        Returns:
            The matching :class:`~neuromaps_prime.graph.models.VolumeAtlas`, or
            ``None`` if not found.
        """
        return self._cache.get_volume_atlas(
            space=space, resolution=resolution, resource_type=resource_type
        )

    def fetch_surface_to_surface_transform(
        self,
        source: str,
        target: str,
        density: str,
        hemisphere: Literal["left", "right"],
        resource_type: str,
        provider: str | None = None,
    ) -> SurfaceTransform | None:
        """Fetch a surface-to-surface transform resource.

        Args:
            source: Source space name.
            target: Target space name.
            density: Surface mesh density.
            hemisphere: ``'left'`` or ``'right'``.
            resource_type: Surface type (e.g. ``'sphere'``).
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.

        Returns:
            The matching :class:`~neuromaps_prime.graph.models.SurfaceTransform`, or
            ``None`` if not found.
        """
        return self._cache.get_surface_transform(
            source=source,
            target=target,
            density=density,
            hemisphere=hemisphere,
            resource_type=resource_type,
            provider=provider,
        )

    def fetch_volume_to_volume_transform(
        self,
        source: str,
        target: str,
        resolution: str,
        resource_type: str,
        provider: str | None = None,
    ) -> VolumeTransform | None:
        """Fetch a volume-to-volume transform resource.

        Args:
            source: Source space name.
            target: Target space name.
            resolution: Volume resolution.
            resource_type: Volume type.
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.

        Returns:
            The matching :class:`~neuromaps_prime.graph.models.VolumeTransform`, or
            ``None`` if not found.
        """
        return self._cache.get_volume_transform(
            source=source,
            target=target,
            resolution=resolution,
            resource_type=resource_type,
            provider=provider,
        )

    def fetch_surface_annotation(
        self, space: str, label: str, density: str, hemisphere: Literal["left", "right"]
    ) -> SurfaceAnnotation | None:
        """Fetch a surface atlas resource.

        Args:
            space: Brain template space name.
            label: Annotation label.
            density: Surface mesh density (e.g. ``'32k'``).
            hemisphere: ``'left'`` or ``'right'``.

        Returns:
            The matching :class:`~neuromaps_prime.graph.models.SurfaceAnnotation`, or
            ``None`` if not found.
        """
        return self._cache.get_surface_annotation(
            space=space, label=label, density=density, hemisphere=hemisphere
        )

    def fetch_volume_annotation(
        self, space: str, label: str, resolution: str
    ) -> VolumeAnnotation | None:
        """Fetch a volume atlas resource.

        Args:
            space: Brain template space name.
            label: Annotation label.
            resolution: Volume resolution (e.g. ``'1mm'``).

        Returns:
            The matching :class:`~neuromaps_prime.graph.models.VolumeAtlas`, or
            ``None`` if not found.
        """
        return self._cache.get_volume_annotation(
            space=space, label=label, resolution=resolution
        )

    # ------------------------------------------------------------------ #
    # Search                                                               #
    # ------------------------------------------------------------------ #

    def search_surface_atlases(
        self,
        space: str,
        density: str | None = None,
        hemisphere: Literal["left", "right"] | None = None,
        resource_type: str | None = None,
    ) -> list[SurfaceAtlas]:
        """Search surface atlases for a space with optional filters.

        Args:
            space: Brain template space name.
            density: Optional density filter.
            hemisphere: Optional hemisphere filter.
            resource_type: Optional resource type filter.

        Returns:
            List of matching :class:`~neuromaps_prime.graph.models.SurfaceAtlas`
            entries.
        """
        return self._cache.get_surface_atlases(
            space=space,
            density=density,
            hemisphere=hemisphere,
            resource_type=resource_type,
        )

    def search_surface_transforms(
        self,
        source_space: str,
        target_space: str,
        density: str | None = None,
        hemisphere: Literal["left", "right"] | None = None,
        resource_type: str | None = None,
    ) -> list[SurfaceTransform]:
        """Search surface transforms between two spaces with optional filters.

        Args:
            source_space: Source space name.
            target_space: Target space name.
            density: Optional density filter.
            hemisphere: Optional hemisphere filter.
            resource_type: Optional resource type filter.

        Returns:
            List of matching :class:`~neuromaps_prime.graph.models.SurfaceTransform`
            entries.
        """
        return self._cache.get_surface_transforms(
            source=source_space,
            target=target_space,
            density=density,
            hemisphere=hemisphere,
            resource_type=resource_type,
        )

    def search_volume_atlases(
        self,
        space: str,
        resolution: str | None = None,
        resource_type: str | None = None,
    ) -> list[VolumeAtlas]:
        """Search volume atlases for a space with optional filters.

        Args:
            space: Brain template space name.
            resolution: Optional resolution filter.
            hemisphere: Optional hemisphere filter.
            resource_type: Optional resource type filter.

        Returns:
            List of matching :class:`~neuromaps_prime.graph.models.VolumeAtlas`
            entries.
        """
        return self._cache.get_volume_atlases(
            space=space, resolution=resolution, resource_type=resource_type
        )

    def search_volume_transforms(
        self,
        source_space: str,
        target_space: str,
        resolution: str | None = None,
        resource_type: str | None = None,
    ) -> list[VolumeTransform]:
        """Search volume transforms between two spaces with optional filters.

        Args:
            source_space: Source space name.
            target_space: Target space name.
            resolution: Optional resolution filter.
            resource_type: Optional resource type filter.

        Returns:
            List of matching :class:`~neuromaps_prime.graph.models.VolumeTransform`
            entries.
        """
        return self._cache.get_volume_transforms(
            source=source_space,
            target=target_space,
            resolution=resolution,
            resource_type=resource_type,
        )

    # ------------------------------------------------------------------ #
    # Density helpers                                                      #
    # ------------------------------------------------------------------ #

    def find_common_density(self, mid_space: str, target_space: str) -> str:
        """Find the highest density shared between mid_space and target_space.

        Args:
            mid_space: Intermediate space name.
            target_space: Target space name.

        Returns:
            Highest common density string.

        Raises:
            ValueError: If no common density exists.
        """
        return self.utils.find_common_density(mid_space, target_space)

    def find_highest_density(self, space: str) -> str:
        """Return the highest surface density available for space.

        Args:
            space: Brain template space name.

        Returns:
            Highest density string.

        Raises:
            ValueError: If no atlases are registered for space.
        """
        return self.utils.find_highest_density(space)

    # ------------------------------------------------------------------ #
    # Node introspection                                                   #
    # ------------------------------------------------------------------ #

    def get_node_data(self, node_name: str) -> Node:
        """Return the :class:`~neuromaps_prime.graph.models.Node` for node_name.

        Args:
            node_name: Name of the node to retrieve.

        Returns:
            The ``Node`` data object.

        Raises:
            ValueError: If node_name is not present in the graph.
        """
        return self.utils.get_node_data(node_name)

    # ------------------------------------------------------------------ #
    # Transformers                                                         #
    # ------------------------------------------------------------------ #

    def _print_metadata_if_verbose(self, result: TransformResult) -> None:
        """Print a grouped metadata summary when verbosity is ≥ 1."""
        if self.runner_ctx.verbose >= 1:
            print_metadata_summary(result)

    def surface_to_surface_transformer(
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
        metadata_path: Path | None = None,
        provider: str | None = None,
    ) -> TransformResult:
        """Resample a metric or label GIFTI from source_space to target_space.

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
            area_resource: Surface type for area correction
                (default ``'midthickness'``).
            resampling_method: Method used for metric resampling.
                Defaults to ``'ADAP_BARY_AREA'``.
            add_edge: Whether to register composed transforms.
            metadata_path: Optional path to write metadata to. Format is
                inferred from the file extension (``.md`` or ``.json``).
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.

        Returns:
            :class:`~neuromaps_prime.graph.models.TransformResult` containing
            the output path. Acts like a :class:`~pathlib.Path` when used
            without attribute access.
        """
        result = self.surface_ops.transform_surface(
            transformer_type=transformer_type,
            input_file=input_file,
            source_space=source_space,
            target_space=target_space,
            hemisphere=hemisphere,
            output_file_path=output_file_path,
            resampling_method=resampling_method,
            source_density=source_density,
            target_density=target_density,
            area_resource=area_resource,
            add_edge=add_edge,
            provider=provider,
        )

        # Print metadata summary if verbose
        self._print_metadata_if_verbose(result)

        if metadata_path and result:
            result.save_metadata(metadata_path)

        return result

    def surface_to_volume_transformer(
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
        metadata_path: Path | None = None,
        provider: str | None = None,
        mapping_method: Literal["auto", "ribbon", "nearest_vertex"] = "auto",
        distance_mm: float | None = None,
    ) -> TransformResult:
        """Resample a GIFTI to the target surface and map it into a volume.

        Args:
            transformer_type: ``'metric'`` or ``'label'``.
            input_file: GIFTI metric or label in source_space.
            ref_volume: NIfTI defining the output voxel grid, in the same
                physical coordinate system as the target surface.
            source_space: Source brain template space.
            target_space: Target brain template space.
            hemisphere: ``'left'`` or ``'right'``.
            output_file_path: Path for the mapped NIfTI output.
            source_density: Source surface density. Estimated from the input
                when ``None``.
            target_density: Defaults to source density in the same space or
                the highest available density in a different space.
            area_resource: Surface type for area correction
                (default ``'midthickness'``).
            resampling_method: Method used for metric resampling.
                Defaults to ``'ADAP_BARY_AREA'``.
            add_edge: Whether to register composed transforms.
            metadata_path: Optional path to write metadata to. Format is
                inferred from the file extension (``.md`` or ``.json``).
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.
            mapping_method: Select ribbon mapping or nearest-vertex mapping.
                Auto prefers ribbon when white and pial are both registered.
            distance_mm: Maximum distance in mm. Required for nearest-vertex mapping.

        Returns:
            :class:`~neuromaps_prime.graph.models.TransformResult` containing
            the output path. Acts like a :class:`~pathlib.Path` when used
            without attribute access.
        """
        result = self.surface_ops.transform_surface_to_volume(
            transformer_type=transformer_type,
            input_file=input_file,
            ref_volume=ref_volume,
            source_space=source_space,
            target_space=target_space,
            hemisphere=hemisphere,
            output_file_path=output_file_path,
            source_density=source_density,
            target_density=target_density,
            area_resource=area_resource,
            resampling_method=resampling_method,
            add_edge=add_edge,
            provider=provider,
            mapping_method=mapping_method,
            distance_mm=distance_mm,
        )

        # Print metadata summary if verbose
        self._print_metadata_if_verbose(result)

        if metadata_path and result:
            result.save_metadata(metadata_path)

        return result  # pragma: no cover

    def volume_to_volume_transformer(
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
        metadata_path: Path | None = None,
        provider: str | None = None,
    ) -> TransformResult:
        """Warp a volume image from source_space to target_space.

        Args:
            input_file: NIfTI volume to transform.
            source_space: Source brain template space.
            target_space: Target brain template space.
            resolution: Target volume resolution (e.g. ``'2mm'``).
            resource_type: Volume transform resource type (e.g. ``'composite'``).
            output_file_path: Path for the warped output volume.
            interp: Interpolation method.
            interp_params: Optional interpolation parameters.
            atlas_resource_type: Volume resource type for the reference atlas
                lookup (default ``'T1w'``).
            metadata_path: Optional path to write metadata to. Format is
                inferred from the file extension (``.md`` or ``.json``).
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.

        Returns:
            :class:`~neuromaps_prime.graph.models.TransformResult` containing
            the output path. Acts like a :class:`~pathlib.Path` when used
            without attribute access.
        """
        result = self.volume_ops.transform_volume(
            input_file=input_file,
            source_space=source_space,
            target_space=target_space,
            resolution=resolution,
            resource_type=resource_type,
            output_file_path=output_file_path,
            interp=interp,
            interp_params=interp_params,
            atlas_resource_type=atlas_resource_type,
            provider=provider,
        )

        # Print metadata summary if verbose
        self._print_metadata_if_verbose(result)

        if metadata_path and result:
            result.save_metadata(metadata_path)

        return result

    def volume_to_surface_transformer(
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
        metadata_path: Path | None = None,
        provider: str | None = None,
        mapping_method: Literal["auto", "ribbon", "midthickness"] = "auto",
    ) -> TransformResult:
        """Project a volume to a surface and resample if the target space differs.

        Args:
            transformer_type: ``'metric'`` or ``'label'``.
            input_file: NIfTI volume in source_space.
            source_space: Source brain template space.
            target_space: Target brain template space.
            hemisphere: ``'left'`` or ``'right'``.
            output_file_path: Path for the final resampled GIFTI output.
            source_density: Density of the surface used for projection. If
                omitted, use the highest available density unless a same-space
                target_density is specified.
            target_density: Density of the output surface. Within one space,
                either density parameter selects the projection mesh. If both
                are given, they must match. Across spaces, defaults to the
                highest available density in the target space.
            area_resource: Surface type for area correction
                (default ``'midthickness'``).
            add_edge: Whether to register composed transforms.
            metadata_path: Optional path to write metadata to. Format is
                inferred from the file extension (``.md`` or ``.json``).
            provider: Optional provider name. Falls back to the first
                registered provider when ``None``.
            mapping_method: Select ribbon mapping or midthickness sampling.
                Auto prefers ribbon when white and pial are both registered.
                Midthickness sampling uses trilinear interpolation for metrics
                and the enclosing voxel for labels.

        Returns:
            :class:`~neuromaps_prime.graph.models.TransformResult` containing
            the output path. Acts like a :class:`~pathlib.Path` when used
            without attribute access.
        """
        result = self.volume_ops.transform_volume_to_surface(
            transformer_type=transformer_type,
            input_file=input_file,
            source_space=source_space,
            target_space=target_space,
            hemisphere=hemisphere,
            output_file_path=output_file_path,
            source_density=source_density,
            target_density=target_density,
            area_resource=area_resource,
            add_edge=add_edge,
            provider=provider,
            mapping_method=mapping_method,
        )

        # Print metadata summary if verbose
        self._print_metadata_if_verbose(result)

        if metadata_path and result:
            result.save_metadata(metadata_path)

        return result
