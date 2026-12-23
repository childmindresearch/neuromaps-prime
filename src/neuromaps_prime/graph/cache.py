"""Cache layer for NeuromapsGraph atlas and transform resources.

Provides O(1) keyed lookups for all resource types, plus filtered list
queries and require_* helpers that raise on a miss.
"""

from __future__ import annotations

from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from neuromaps_prime.graph.models import (
    SurfaceAnnotation,  # noqa: TC001 (pydantic req'd)
    SurfaceAtlas,  # noqa: TC001 (pydantic req'd)
    SurfaceTransform,  # noqa: TC001 (pydantic req'd)
    VolumeAnnotation,  # noqa: TC001 (pydantic req'd)
    VolumeAtlas,  # noqa: TC001 (pydantic req'd)
    VolumeTransform,  # noqa: TC001 (pydantic req'd)
)


class SurfaceAtlasKey(NamedTuple):
    """Lookup key for surface atlases."""

    space: str
    density: str
    hemisphere: str
    resource_type: str


class SurfaceTransformKey(NamedTuple):
    """Lookup key for surface transforms."""

    source: str
    target: str
    density: str
    hemisphere: str
    resource_type: str
    provider: str


class SurfaceAnnotationKey(NamedTuple):
    """Lookup key for surface annotations."""

    space: str
    label: str
    density: str
    hemisphere: str


class VolumeAtlasKey(NamedTuple):
    """Lookup key for volume atlases."""

    space: str
    resolution: str
    resource_type: str


class VolumeTransformKey(NamedTuple):
    """Lookup key for volume transforms."""

    source: str
    target: str
    resolution: str
    resource_type: str
    provider: str


class VolumeAnnotationKey(NamedTuple):
    """Lookup key for volume annotations."""

    space: str
    label: str
    resolution: str


class GraphCache(BaseModel):
    """Container for all atlas, transform, and annotation lookup tables.

    All dictionaries are keyed by named tuples so that lookups are O(1) and
    key fields are accessed by name rather than by position.
    The cache is intentionally mutable: the graph builder populates it during
    construction and transform operations may extend it with composed
    multi-hop transforms at runtime.

    Attributes:
        surface_atlas: Maps :class:`SurfaceAtlasKey` (``space``, ``density``,
            ``hemisphere``, ``resource_type``) to a :class:`SurfaceAtlas`.
        surface_transform: Maps :class:`SurfaceTransformKey` (``source``,
            ``target``, ``density``, ``hemisphere``, ``resource_type``,
            ``provider``) to a :class:`SurfaceTransform`.
        surface_annotation: Maps :class:`SurfaceAnnotationKey` (``space``,
            ``label``, ``density``, ``hemisphere``) to a
            :class:`SurfaceAnnotation`.
        volume_atlas: Maps :class:`VolumeAtlasKey` (``space``, ``resolution``,
            ``resource_type``) to a :class:`VolumeAtlas`.
        volume_transform: Maps :class:`VolumeTransformKey` (``source``,
            ``target``, ``resolution``, ``resource_type``, ``provider``) to a
            :class:`VolumeTransform`.
        volume_annotation: Maps :class:`VolumeAnnotationKey` (``space``,
            ``label``, ``resolution``) to a :class:`VolumeAnnotation`.
    """

    model_config = {"arbitrary_types_allowed": True}

    surface_atlas: dict[SurfaceAtlasKey, SurfaceAtlas] = Field(default_factory=dict)
    surface_transform: dict[SurfaceTransformKey, SurfaceTransform] = Field(
        default_factory=dict
    )
    surface_annotation: dict[SurfaceAnnotationKey, SurfaceAnnotation] = Field(
        default_factory=dict
    )
    volume_atlas: dict[VolumeAtlasKey, VolumeAtlas] = Field(default_factory=dict)
    volume_transform: dict[VolumeTransformKey, VolumeTransform] = Field(
        default_factory=dict
    )
    volume_annotation: dict[VolumeAnnotationKey, VolumeAnnotation] = Field(
        default_factory=dict
    )

    # ------------------------------------------------------------------ #
    # Surface atlas                                                        #
    # ------------------------------------------------------------------ #

    def add_surface_atlas(self, atlas: SurfaceAtlas) -> None:
        """Insert or overwrite a surface atlas entry."""
        key = SurfaceAtlasKey(
            space=atlas.space,
            density=atlas.density,
            hemisphere=atlas.hemisphere.lower(),
            resource_type=atlas.resource_type,
        )
        self.surface_atlas[key] = atlas

    def get_surface_atlas(
        self,
        space: str,
        density: str,
        hemisphere: Literal["left", "right"],
        resource_type: str,
    ) -> SurfaceAtlas | None:
        """Return the matching :class:`SurfaceAtlas`, or ``None``."""
        return self.surface_atlas.get(
            SurfaceAtlasKey(
                space=space,
                density=density,
                hemisphere=hemisphere.lower(),
                resource_type=resource_type,
            )
        )

    def get_surface_atlases(
        self,
        space: str,
        density: str | None = None,
        hemisphere: Literal["left", "right"] | None = None,
        resource_type: str | None = None,
    ) -> list[SurfaceAtlas]:
        """Return all surface atlases for *space* with optional filters.

        Args:
            space: Brain template space name.
            density: Optional density filter.
            hemisphere: Optional hemisphere filter.
            resource_type: Optional resource type filter.

        Returns:
            All matching :class:`SurfaceAtlas` entries (may be empty).
        """
        return [
            atlas
            for key, atlas in self.surface_atlas.items()
            if key.space == space
            and (density is None or key.density == density)
            and (hemisphere is None or key.hemisphere == hemisphere.lower())
            and (resource_type is None or key.resource_type == resource_type)
        ]

    def require_surface_atlas(
        self,
        space: str,
        density: str,
        hemisphere: Literal["left", "right"],
        resource_type: str,
    ) -> SurfaceAtlas:
        """Return the matching :class:`SurfaceAtlas` or raise ``ValueError``.

        Args:
            space: Brain template space name.
            density: Surface mesh density.
            hemisphere: ``'left'`` or ``'right'``.
            resource_type: Surface resource type.

        Returns:
            The matching :class:`SurfaceAtlas`.

        Raises:
            ValueError: If no matching atlas is found.
        """
        atlas = self.get_surface_atlas(space, density, hemisphere, resource_type)
        if atlas is None:
            raise ValueError(
                f"No '{resource_type}' surface atlas found for space '{space}' "
                f"(density='{density}', hemisphere='{hemisphere}')"
            )
        return atlas

    # ------------------------------------------------------------------ #
    # Surface annotation                                                   #
    # ------------------------------------------------------------------ #

    def add_surface_annotation(self, annotation: SurfaceAnnotation) -> None:
        """Insert or overwrite a surface annotation entry."""
        key = SurfaceAnnotationKey(
            space=annotation.space,
            label=annotation.label,
            density=annotation.density,
            hemisphere=annotation.hemisphere.lower(),
        )
        self.surface_annotation[key] = annotation

    def get_surface_annotation(
        self, space: str, label: str, density: str, hemisphere: Literal["left", "right"]
    ) -> SurfaceAnnotation | None:
        """Return the matching :class:`SurfaceAnnotation`, or ``None``."""
        return self.surface_annotation.get(
            SurfaceAnnotationKey(
                space=space, label=label, density=density, hemisphere=hemisphere.lower()
            )
        )

    def get_surface_annotations(
        self,
        space: str,
        label: str | None = None,
        density: str | None = None,
        hemisphere: Literal["left", "right"] | None = None,
    ) -> list[SurfaceAnnotation]:
        """Return all surface annotations for *space* with optional filters.

        Args:
            space: Brain template space name.
            label: Optional annotation label filter (e.g. ``'myelin'``).
            density: Optional density filter.
            hemisphere: Optional hemisphere filter.

        Returns:
            All matching :class:`SurfaceAnnotation` entries (may be empty).
        """
        return [
            annotation
            for key, annotation in self.surface_annotation.items()
            if key.space == space
            and (label is None or key.label == label)
            and (density is None or key.density == density)
            and (hemisphere is None or key.hemisphere == hemisphere.lower())
        ]

    def require_surface_annotation(
        self, space: str, label: str, density: str, hemisphere: Literal["left", "right"]
    ) -> SurfaceAnnotation:
        """Return the matching :class:`SurfaceAnnotation` or raise ``ValueError``.

        Args:
            space: Brain template space name.
            label: Annotation label (e.g. ``'myelin'``).
            density: Surface mesh density.
            hemisphere: ``'left'`` or ``'right'``.

        Returns:
            The matching :class:`SurfaceAnnotation`.

        Raises:
            ValueError: If no matching annotation is found.
        """
        annotation = self.get_surface_annotation(space, label, density, hemisphere)
        if annotation is None:
            raise ValueError(
                f"No '{label}' surface annotation found for space '{space}' "
                f"(density='{density}', hemisphere='{hemisphere}')"
            )
        return annotation

    # ------------------------------------------------------------------ #
    # Surface transform                                                    #
    # ------------------------------------------------------------------ #

    def add_surface_transform(self, transform: SurfaceTransform) -> None:
        """Insert or overwrite a surface transform entry."""
        key = SurfaceTransformKey(
            source=transform.source_space,
            target=transform.target_space,
            density=transform.density,
            hemisphere=transform.hemisphere.lower(),
            resource_type=transform.resource_type,
            provider=transform.provider,
        )
        self.surface_transform[key] = transform

    def get_surface_transform(
        self,
        source: str,
        target: str,
        density: str,
        hemisphere: Literal["left", "right"],
        resource_type: str,
        *,
        provider: str | None = None,
    ) -> SurfaceTransform | None:
        """Return the matching :class:`SurfaceTransform`, or ``None``.

        If *provider* is ``None`` or not found, falls back to the first
        registered transform matching the other fields.
        """
        if provider is not None:
            result = self.surface_transform.get(
                SurfaceTransformKey(
                    source=source,
                    target=target,
                    density=density,
                    hemisphere=hemisphere.lower(),
                    resource_type=resource_type,
                    provider=provider,
                )
            )
            if result is not None:
                return result
        for key, transform in self.surface_transform.items():
            if (
                key.source == source
                and key.target == target
                and key.density == density
                and key.hemisphere == hemisphere.lower()
                and key.resource_type == resource_type
            ):
                return transform
        return None

    def get_surface_transforms(
        self,
        source: str,
        target: str,
        density: str | None = None,
        hemisphere: Literal["left", "right"] | None = None,
        resource_type: str | None = None,
        *,
        provider: str | None = None,
    ) -> list[SurfaceTransform]:
        """Return all surface transforms between two spaces with optional filters.

        Args:
            source: Source brain template space name.
            target: Target brain template space name.
            density: Optional density filter.
            hemisphere: Optional hemisphere filter.
            resource_type: Optional resource type filter.
            provider: Optional provider filter.

        Returns:
            All matching :class:`SurfaceTransform` entries (may be empty).
        """
        return [
            transform
            for key, transform in self.surface_transform.items()
            if key.source == source
            and key.target == target
            and (density is None or key.density == density)
            and (hemisphere is None or key.hemisphere == hemisphere.lower())
            and (resource_type is None or key.resource_type == resource_type)
            and (provider is None or key.provider == provider)
        ]

    # ------------------------------------------------------------------ #
    # Volume atlas                                                         #
    # ------------------------------------------------------------------ #

    def add_volume_atlas(self, atlas: VolumeAtlas) -> None:
        """Insert or overwrite a volume atlas entry."""
        key = VolumeAtlasKey(
            space=atlas.space,
            resolution=atlas.resolution,
            resource_type=atlas.resource_type,
        )
        self.volume_atlas[key] = atlas

    def get_volume_atlas(
        self, space: str, resolution: str, resource_type: str
    ) -> VolumeAtlas | None:
        """Return the matching :class:`VolumeAtlas`, or ``None``."""
        return self.volume_atlas.get(
            VolumeAtlasKey(
                space=space, resolution=resolution, resource_type=resource_type
            )
        )

    def get_volume_atlases(
        self,
        space: str,
        resolution: str | None = None,
        resource_type: str | None = None,
    ) -> list[VolumeAtlas]:
        """Return all volume atlases for *space* with optional filters.

        Args:
            space: Brain template space name.
            resolution: Optional resolution filter.
            resource_type: Optional resource type filter.

        Returns:
            All matching :class:`VolumeAtlas` entries (may be empty).
        """
        return [
            atlas
            for key, atlas in self.volume_atlas.items()
            if key.space == space
            and (resolution is None or key.resolution == resolution)
            and (resource_type is None or key.resource_type == resource_type)
        ]

    def require_volume_atlas(
        self, space: str, resolution: str, resource_type: str
    ) -> VolumeAtlas:
        """Return the matching :class:`VolumeAtlas` or raise ``ValueError``.

        Args:
            space: Brain template space name.
            resolution: Voxel resolution string (e.g. ``'250um'``).
            resource_type: Volume resource type.

        Returns:
            The matching :class:`VolumeAtlas`.

        Raises:
            ValueError: If no matching atlas is found.
        """
        atlas = self.get_volume_atlas(space, resolution, resource_type)
        if atlas is None:
            raise ValueError(
                f"No '{resource_type}' volume atlas found for space '{space}' "
                f"(resolution='{resolution}')"
            )
        return atlas

    # ------------------------------------------------------------------ #
    # Volume annotation                                                    #
    # ------------------------------------------------------------------ #

    def add_volume_annotation(self, annotation: VolumeAnnotation) -> None:
        """Insert or overwrite a volume annotation entry."""
        key = VolumeAnnotationKey(
            space=annotation.space,
            label=annotation.label,
            resolution=annotation.resolution,
        )
        self.volume_annotation[key] = annotation

    def get_volume_annotation(
        self, space: str, label: str, resolution: str
    ) -> VolumeAnnotation | None:
        """Return the matching :class:`VolumeAnnotation`, or ``None``."""
        return self.volume_annotation.get(
            VolumeAnnotationKey(space=space, label=label, resolution=resolution)
        )

    def get_volume_annotations(
        self, space: str, label: str | None = None, resolution: str | None = None
    ) -> list[VolumeAnnotation]:
        """Return all volume annotations for *space* with optional filters.

        Args:
            space: Brain template space name.
            label: Optional annotation label filter (e.g. ``'myelin'``).
            resolution: Optional resolution filter.

        Returns:
            All matching :class:`VolumeAnnotation` entries (may be empty).
        """
        return [
            annotation
            for key, annotation in self.volume_annotation.items()
            if key.space == space
            and (label is None or key.label == label)
            and (resolution is None or key.resolution == resolution)
        ]

    def require_volume_annotation(
        self, space: str, label: str, resolution: str
    ) -> VolumeAnnotation:
        """Return the matching :class:`VolumeAnnotation` or raise ``ValueError``.

        Args:
            space: Brain template space name.
            label: Annotation label (e.g. ``'myelin'``).
            resolution: Voxel resolution string (e.g. ``'250um'``).

        Returns:
            The matching :class:`VolumeAnnotation`.

        Raises:
            ValueError: If no matching annotation is found.
        """
        annotation = self.get_volume_annotation(space, label, resolution)
        if annotation is None:
            raise ValueError(
                f"No '{label}' volume annotation found for space '{space}' "
                f"(resolution='{resolution}')"
            )
        return annotation

    # ------------------------------------------------------------------ #
    # Volume transform                                                     #
    # ------------------------------------------------------------------ #

    def add_volume_transform(self, transform: VolumeTransform) -> None:
        """Insert or overwrite a volume transform entry."""
        key = VolumeTransformKey(
            source=transform.source_space,
            target=transform.target_space,
            resolution=transform.resolution,
            resource_type=transform.resource_type,
            provider=transform.provider,
        )
        self.volume_transform[key] = transform

    def get_volume_transform(
        self,
        source: str,
        target: str,
        resolution: str,
        resource_type: str,
        *,
        provider: str | None = None,
    ) -> VolumeTransform | None:
        """Return the matching :class:`VolumeTransform`, or ``None``.

        If *provider* is ``None`` or not found, falls back to the first
        registered transform matching the other fields.
        """
        if provider is not None:
            result = self.volume_transform.get(
                VolumeTransformKey(
                    source=source,
                    target=target,
                    resolution=resolution,
                    resource_type=resource_type,
                    provider=provider,
                )
            )
            if result is not None:
                return result
        for key, transform in self.volume_transform.items():
            if (
                key.source == source
                and key.target == target
                and key.resolution == resolution
                and key.resource_type == resource_type
            ):
                return transform
        return None

    def get_volume_transforms(
        self,
        source: str,
        target: str,
        resolution: str | None = None,
        resource_type: str | None = None,
        *,
        provider: str | None = None,
    ) -> list[VolumeTransform]:
        """Return all volume transforms between two spaces with optional filters.

        Args:
            source: Source brain template space name.
            target: Target brain template space name.
            resolution: Optional resolution filter.
            resource_type: Optional resource type filter.
            provider: Optional provider filter.

        Returns:
            All matching :class:`VolumeTransform` entries (may be empty).
        """
        return [
            transform
            for key, transform in self.volume_transform.items()
            if key.source == source
            and key.target == target
            and (resolution is None or key.resolution == resolution)
            and (resource_type is None or key.resource_type == resource_type)
            and (provider is None or key.provider == provider)
        ]

    # ------------------------------------------------------------------ #
    # Bulk helpers (used by GraphBuilder)                                  #
    # ------------------------------------------------------------------ #

    def add_surface_atlases(self, atlases: list[SurfaceAtlas]) -> None:
        """Bulk-insert surface atlases."""
        for atlas in atlases:
            self.add_surface_atlas(atlas)

    def add_surface_annotations(self, annotations: list[SurfaceAnnotation]) -> None:
        """Bulk-insert surface annotations."""
        for annotation in annotations:
            self.add_surface_annotation(annotation)

    def add_surface_transforms(self, transforms: list[SurfaceTransform]) -> None:
        """Bulk-insert surface transforms."""
        for transform in transforms:
            self.add_surface_transform(transform)

    def add_volume_atlases(self, atlases: list[VolumeAtlas]) -> None:
        """Bulk-insert volume atlases."""
        for atlas in atlases:
            self.add_volume_atlas(atlas)

    def add_volume_annotations(self, annotations: list[VolumeAnnotation]) -> None:
        """Bulk-insert volume annotations."""
        for annotation in annotations:
            self.add_volume_annotation(annotation)

    def add_volume_transforms(self, transforms: list[VolumeTransform]) -> None:
        """Bulk-insert volume transforms."""
        for transform in transforms:
            self.add_volume_transform(transform)

    def clear(self) -> None:
        """Evict all entries from every cache table."""
        self.surface_atlas.clear()
        self.surface_transform.clear()
        self.surface_annotation.clear()
        self.volume_atlas.clear()
        self.volume_transform.clear()
        self.volume_annotation.clear()
