"""Tests associated with volume-to-surface transformation."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import MagicMock, patch

import pytest

from neuromaps_prime.graph.models import TransformResult

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from typing import Literal

    from neuromaps_prime.graph import NeuromapsGraph


class BasicParams(NamedTuple):
    """Test param object."""

    input_file: Path
    source_space: str
    target_space: str
    hemisphere: Literal["left", "right"]
    output_file_path: str
    source_density: str | None
    target_density: str | None
    transformer_type: Literal["label", "metric"]


class TestVolumeToSurfaceTransformer:
    """Unit tests for volume to surface transformer."""

    @pytest.fixture
    def mock_transformer(self, graph: NeuromapsGraph) -> NeuromapsGraph:
        """Create a mock transformer with volume_ops internals replaced.

        Replaces volume_ops.utils, volume_ops.cache, and volume_ops.surface_ops
        with MagicMocks so internal calls are interceptable without hitting
        Pydantic's __setattr__ validation.
        """
        graph.volume_ops.utils = MagicMock(
            find_highest_density=MagicMock(return_value="32k")
        )
        graph.volume_ops.cache = MagicMock()
        graph.volume_ops.surface_ops = MagicMock()
        return graph

    @pytest.fixture
    def basic_params(self, tmp_path: Path) -> BasicParams:
        """Basic parameters for volume-to-surface transformation testing."""
        input_file = tmp_path / "input.nii.gz"
        input_file.touch()
        return BasicParams(
            transformer_type="metric",
            input_file=input_file,
            source_space="Yerkes19",
            target_space="CIVETNMT",
            hemisphere="left",
            output_file_path=str(tmp_path / "output.func.gii"),
            source_density="32k",
            target_density="41k",
        )

    def make_atlas_side_effect(
        self,
        tmp_path: Path,
        **entities: dict[str, str],  # noqa: ARG002
    ) -> Callable[[str, Literal["left", "right"], str, str], MagicMock]:
        """Create a side effect returning distinct atlases per resource type."""

        def fetch_surface_atlas_side_effect(
            space: str,
            density: str,
            hemisphere: Literal["left", "right"],
            resource_type: str,
        ) -> MagicMock:
            fname = f"hemi-{hemisphere}_den-{density}_space-{space}_{resource_type}"
            surf_file = tmp_path / f"{fname}.surf.gii"
            surf_file.touch()
            return MagicMock(fetch=MagicMock(return_value=surf_file))

        return fetch_surface_atlas_side_effect

    @contextmanager
    def mock_projections(
        self, projected_file: Path
    ) -> Generator[SimpleNamespace, None, None]:
        """Patch all four projection targets and yield their mocks as attributes."""
        with (
            patch(
                "neuromaps_prime.graph.transforms.volume.workbench.volume_to_surface_mapping_ribbon_constrained",
                return_value=MagicMock(),
            ) as metric_ribbon,
            patch(
                "neuromaps_prime.graph.transforms.volume.workbench.volume_label_to_surface_mapping_ribbon_constrained",
                return_value=MagicMock(),
            ) as label_ribbon,
            patch(
                "neuromaps_prime.graph.transforms.volume.metric_surface_project",
                return_value=projected_file,
            ) as metric_project,
            patch(
                "neuromaps_prime.graph.transforms.volume.label_surface_project",
                return_value=projected_file,
            ) as label_project,
        ):
            yield SimpleNamespace(
                metric_ribbon=metric_ribbon,
                label_ribbon=label_ribbon,
                metric_project=metric_project,
                label_project=label_project,
            )

    @pytest.mark.parametrize("transformer_type", ["metric", "label"])
    def test_volume_to_surface_success(
        self,
        mock_transformer: NeuromapsGraph,
        basic_params: BasicParams,
        transformer_type: Literal["label", "metric"],
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Test successful volume-to-surface transformation."""
        basic_params = basic_params._replace(transformer_type=transformer_type)
        expected_output = Path(basic_params.output_file_path)
        projected_file = tmp_path / "projected.func.gii"
        projected_file.touch()

        mock_transformer.volume_ops.cache.get_surface_atlas.side_effect = (
            self.make_atlas_side_effect(tmp_path)
        )
        mock_transformer.volume_ops.cache.require_surface_atlas.side_effect = (
            self.make_atlas_side_effect(tmp_path)
        )
        with (
            self.mock_projections(projected_file) as m,
            caplog.at_level("INFO", logger="neuromaps_prime.graph.transforms.volume"),
        ):
            mock_transformer.volume_ops.surface_ops.transform_surface.return_value = (
                TransformResult(output_path=expected_output)
            )
            result = mock_transformer.volume_to_surface_transformer(
                **basic_params._asdict()
            )

        mock_transformer.volume_ops.utils.validate_spaces.assert_called_once_with(
            basic_params.source_space, basic_params.target_space
        )
        assert mock_transformer.volume_ops.cache.get_surface_atlas.call_count == 2
        mock_transformer.volume_ops.cache.require_surface_atlas.assert_called_once()
        white = tmp_path / (
            f"hemi-{basic_params.hemisphere}_den-{basic_params.source_density}_"
            f"space-{basic_params.source_space}_white.surf.gii"
        )
        pial = tmp_path / (
            f"hemi-{basic_params.hemisphere}_den-{basic_params.source_density}_"
            f"space-{basic_params.source_space}_pial.surf.gii"
        )
        if transformer_type == "metric":
            m.metric_ribbon.assert_called_once_with(inner_surf=white, outer_surf=pial)
            m.label_ribbon.assert_not_called()
            m.metric_project.assert_called_once()
            m.label_project.assert_not_called()
        else:
            m.label_ribbon.assert_called_once_with(inner_surf=white, outer_surf=pial)
            m.metric_ribbon.assert_not_called()
            m.label_project.assert_called_once()
            m.metric_project.assert_not_called()
        mock_transformer.volume_ops.surface_ops.transform_surface.assert_called_once()
        assert "ribbon-constrained." in caplog.text
        assert result == expected_output

    @pytest.mark.parametrize(
        ("transformer_type", "expected_ext"), [("metric", "func"), ("label", "label")]
    )
    def test_projected_filename_extension(
        self,
        mock_transformer: NeuromapsGraph,
        basic_params: BasicParams,
        tmp_path: Path,
        transformer_type: Literal["label", "metric"],
        expected_ext: str,
    ) -> None:
        """Test projected file path uses correct extension for metric vs label."""
        basic_params = basic_params._replace(transformer_type=transformer_type)
        projected_file = tmp_path / f"projected.{expected_ext}.gii"
        projected_file.touch()

        mock_transformer.volume_ops.cache.require_surface_atlas.side_effect = (
            self.make_atlas_side_effect(tmp_path)
        )
        mock_transformer.volume_ops.surface_ops.transform_surface.return_value = (
            TransformResult(output_path=projected_file)
        )
        with self.mock_projections(projected_file) as m:
            mock_transformer.volume_to_surface_transformer(**basic_params._asdict())

        mock_project = (
            m.metric_project if transformer_type == "metric" else m.label_project
        )
        _, kwargs = mock_project.call_args
        assert f".{expected_ext}.gii" in kwargs["out_fpath"]

    def test_surface_to_surface_called_with_correct_args(
        self,
        mock_transformer: NeuromapsGraph,
        basic_params: BasicParams,
        tmp_path: Path,
    ) -> None:
        """Test surface_ops.transform is called with correct forwarded args."""
        projected_file = tmp_path / "projected.func.gii"
        projected_file.touch()

        mock_transformer.volume_ops.cache.require_surface_atlas.side_effect = (
            self.make_atlas_side_effect(tmp_path)
        )
        mock_transformer.volume_ops.surface_ops.transform_surface.return_value = Path(
            basic_params.output_file_path
        )

        with self.mock_projections(projected_file):
            mock_transformer.volume_to_surface_transformer(**basic_params._asdict())
        mock_transformer.volume_ops.surface_ops.transform_surface.assert_called_once_with(
            transformer_type=basic_params.transformer_type,
            input_file=projected_file,
            source_space=basic_params.source_space,
            target_space=basic_params.target_space,
            hemisphere=basic_params.hemisphere,
            output_file_path=basic_params.output_file_path,
            source_density=basic_params.source_density,
            target_density=basic_params.target_density,
            area_resource="midthickness",
            add_edge=True,
            provider=None,
        )

    def test_no_source_surface_atlas(
        self, mock_transformer: NeuromapsGraph, basic_params: BasicParams
    ) -> None:
        """Test ValueError raised when source midthickness surface atlas not found."""
        mock_transformer.volume_ops.cache.require_surface_atlas.side_effect = (
            ValueError(
                "No 'midthickness' surface atlas found for space "
                f"'{basic_params.source_space}' "
                f"(density='32k', hemisphere='{basic_params.hemisphere}')"
            )
        )
        with pytest.raises(
            ValueError, match="No 'midthickness' surface atlas found for space"
        ):
            mock_transformer.volume_to_surface_transformer(**basic_params._asdict())
        mock_transformer.volume_ops.cache.require_surface_atlas.assert_called_once()

    @pytest.mark.parametrize("transformer_type", ["metric", "label"])
    @pytest.mark.parametrize(
        ("source_density", "target_density", "expected_density"),
        [
            ("10k", None, "10k"),
            (None, "10k", "10k"),
            ("10k", "10k", "10k"),
            (None, None, "32k"),
        ],
        ids=["source-only", "target-only", "both-match", "default"],
    )
    def test_same_space_midthickness_fallback(
        self,
        mock_transformer: NeuromapsGraph,
        basic_params: BasicParams,
        transformer_type: Literal["metric", "label"],
        source_density: str | None,
        target_density: str | None,
        expected_density: str,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Project directly onto the selected mesh without a surface route."""
        params = basic_params._replace(
            transformer_type=transformer_type,
            target_space=basic_params.source_space,
            source_density=source_density,
            target_density=target_density,
        )
        ops = mock_transformer.volume_ops
        ops.cache.get_surface_atlas.return_value = None
        ops.cache.require_surface_atlas.side_effect = self.make_atlas_side_effect(
            tmp_path
        )
        expected_output = Path(params.output_file_path)
        with self.mock_projections(expected_output) as m:
            result = mock_transformer.volume_to_surface_transformer(**params._asdict())

        project = m.metric_project if transformer_type == "metric" else m.label_project
        assert project.call_args.kwargs["ribbon_surfs"] is None
        assert project.call_args.kwargs["out_fpath"] == params.output_file_path
        ops.cache.require_surface_atlas.assert_called_once_with(
            space=params.source_space,
            density=expected_density,
            hemisphere=params.hemisphere,
            resource_type="midthickness",
        )
        ops.surface_ops.transform_surface.assert_not_called()
        assert result == expected_output
        method = "trilinear" if transformer_type == "metric" else "enclosing voxel"
        assert f"Falling back to {method} volume-to-surface" in caplog.text

    def test_same_space_rejects_conflicting_densities(
        self, mock_transformer: NeuromapsGraph, basic_params: BasicParams
    ) -> None:
        """Reject conflicting mesh densities before starting projection."""
        params = basic_params._replace(
            target_space=basic_params.source_space,
            source_density="32k",
            target_density="10k",
        )
        ops = mock_transformer.volume_ops

        with pytest.raises(
            ValueError, match="source_density and target_density must match"
        ):
            mock_transformer.volume_to_surface_transformer(**params._asdict())

        ops.cache.require_surface_atlas.assert_not_called()
        ops.surface_ops.transform_surface.assert_not_called()

    @pytest.mark.parametrize("missing_surface", ["white", "pial"])
    def test_explicit_ribbon_requires_both_surfaces(
        self,
        mock_transformer: NeuromapsGraph,
        basic_params: BasicParams,
        missing_surface: str,
    ) -> None:
        """An explicit ribbon request errors when either boundary is missing."""
        cache = mock_transformer.volume_ops.cache
        cache.get_surface_atlas.side_effect = lambda *args: (
            None if args[-1] == missing_surface else MagicMock()
        )
        with pytest.raises(ValueError, match="requires white and pial"):
            mock_transformer.volume_to_surface_transformer(
                **basic_params._asdict(), mapping_method="ribbon"
            )

    def test_invalid_transformer_type(
        self, graph: NeuromapsGraph, basic_params: BasicParams
    ) -> None:
        """Test error raised if invalid type."""
        basic_params = basic_params._replace(
            transformer_type="invalid"  # type: ignore[arg-type]
        )
        with pytest.raises(ValueError, match="Invalid transformer_type"):
            graph.volume_ops.transform_volume_to_surface(**basic_params._asdict())
