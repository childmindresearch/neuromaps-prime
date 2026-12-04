"""Tests associated with surface-to-volume transformation."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import MagicMock, patch

import pytest

from neuromaps_prime.graph.models import TransformResult

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

    from neuromaps_prime.graph import NeuromapsGraph


class BasicParams(NamedTuple):
    """Test param object."""

    input_file: Path
    ref_volume: Path
    source_space: str
    target_space: str
    hemisphere: Literal["left", "right"]
    output_file_path: str
    source_density: str
    target_density: str | None


class TestTransformSurfaceToVolume:
    """Unit tests for SurfaceTransformOps.transform_surface_to_volume."""

    @pytest.fixture
    def mock_ops(self, graph: NeuromapsGraph) -> NeuromapsGraph:
        """Forcefully mock surface operations methods."""
        graph.surface_ops.cache = MagicMock()
        graph.surface_ops.utils = MagicMock()

        # This bypasses Pydantic's "object has no field" check
        object.__setattr__(graph.surface_ops, "transform_surface", MagicMock())
        return graph

    @pytest.fixture
    def basic_params(self, tmp_path: Path) -> BasicParams:
        """Basic parameters for surface-to-volume transformation testing."""
        input_file = tmp_path / "in.func.gii"
        input_file.touch()
        ref_volume = tmp_path / "ref.nii.gz"
        ref_volume.touch()
        return BasicParams(
            input_file=input_file,
            ref_volume=ref_volume,
            source_space="fsLR",
            target_space="MNI152",
            hemisphere="left",
            output_file_path=str(tmp_path / "out.nii.gz"),
            source_density="32k",
            target_density="2mm",
        )

    def make_atlas_side_effect(self, tmp_path: Path) -> Callable:
        """Create a side effect returning valid atlas objects."""

        def get_surface_atlas_side_effect(
            space: str, density: str, hemisphere: str, resource_type: str
        ) -> MagicMock:
            fname = f"space-{space}_den-{density}_hemi-{hemisphere}_{resource_type}"
            surf_file = tmp_path / f"{fname}.surf.gii"
            surf_file.touch()
            return MagicMock(file_path=surf_file)

        return get_surface_atlas_side_effect

    @pytest.mark.parametrize("transformer_type", ["metric", "label"])
    def test_happy_path(
        self,
        mock_ops: NeuromapsGraph,
        basic_params: BasicParams,
        transformer_type: Literal["metric", "label"],
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Metric and label paths call correct workbench fn and return volume path."""
        expected_ext = "label.gii" if transformer_type == "label" else "shape.gii"
        out_surface = tmp_path / f"out.{expected_ext}"

        mock_ops.surface_ops.transform_surface.return_value = TransformResult(
            output_path=out_surface
        )
        mock_ops.surface_ops.cache.get_surface_atlas.side_effect = (
            self.make_atlas_side_effect(tmp_path)
        )

        expected_out = Path(basic_params.output_file_path)
        produced = tmp_path / "runner_output" / "out.nii.gz"
        produced.parent.mkdir(parents=True, exist_ok=True)
        produced.touch()

        wb_fn_name = f"{transformer_type}_to_volume_mapping"
        wb_patch = f"neuromaps_prime.graph.transforms.surface.workbench.{wb_fn_name}"

        with (
            patch(wb_patch, return_value=MagicMock(volume_out=produced)) as mock_wb,
            caplog.at_level("INFO", logger="neuromaps_prime.graph.transforms.surface"),
        ):
            result = mock_ops.surface_ops.transform_surface_to_volume(
                transformer_type=transformer_type, **basic_params._asdict()
            )

        assert result == expected_out
        assert "ribbon-constrained." in caplog.text
        mock_ops.surface_ops.transform_surface.assert_called_once()
        assert mock_ops.surface_ops.transform_surface.call_args.kwargs[
            "output_file_path"
        ].endswith(expected_ext)
        mock_wb.assert_called_once()

    @pytest.mark.parametrize("resampling_method", ["ADAP_BARY_AREA", "BARYCENTRIC"])
    def test_resampling_method_forwarded(
        self,
        mock_ops: NeuromapsGraph,
        basic_params: BasicParams,
        tmp_path: Path,
        resampling_method: str,
    ) -> None:
        """Test that the requested metric resampling method is forwarded."""
        out_surface = tmp_path / "out.shape.gii"
        mock_ops.surface_ops.transform_surface.return_value = TransformResult(
            output_path=out_surface
        )
        mock_ops.surface_ops.cache.get_surface_atlas.side_effect = (
            self.make_atlas_side_effect(tmp_path)
        )

        produced = tmp_path / "runner_output" / "out.nii.gz"
        produced.parent.mkdir(parents=True, exist_ok=True)
        produced.touch()

        with patch(
            "neuromaps_prime.graph.transforms.surface.workbench.metric_to_volume_mapping",
            return_value=MagicMock(volume_out=produced),
        ):
            mock_ops.surface_ops.transform_surface_to_volume(
                transformer_type="metric",
                resampling_method=resampling_method,
                **basic_params._asdict(),
            )

        assert (
            mock_ops.surface_ops.transform_surface.call_args.kwargs["resampling_method"]
            == resampling_method
        )

    def test_target_density_logic(
        self, mock_ops: NeuromapsGraph, basic_params: BasicParams, tmp_path: Path
    ) -> None:
        """Test target_density fallback to highest available when None."""
        params = basic_params._replace(target_density=None)
        mock_ops.surface_ops.transform_surface.return_value = TransformResult(
            output_path=tmp_path / "out.shape.gii"
        )
        mock_ops.surface_ops.utils.find_highest_density.return_value = "164k"
        mock_ops.surface_ops.cache.get_surface_atlas.side_effect = (
            self.make_atlas_side_effect(tmp_path)
        )

        wb_patch = (
            "neuromaps_prime.graph.transforms.surface.workbench"
            ".metric_to_volume_mapping"
        )
        # Simulate the runner having written the output inside its own
        # per-run output directory; the wrapper relocates it.
        produced = tmp_path / "runner_output" / "out.nii.gz"
        produced.parent.mkdir(parents=True, exist_ok=True)
        produced.touch()
        with patch(wb_patch, return_value=MagicMock(volume_out=produced)):
            mock_ops.surface_ops.transform_surface_to_volume(
                transformer_type="metric", **params._asdict()
            )

        mock_ops.surface_ops.utils.find_highest_density.assert_called_once_with(
            space=params.target_space
        )
        # Verify get_surface_atlas used the 'highest' density found
        _, kwargs = mock_ops.surface_ops.cache.get_surface_atlas.call_args_list[0]
        assert kwargs["density"] == "164k"

    def test_raises_on_failed_surface_transform(
        self, mock_ops: NeuromapsGraph, basic_params: BasicParams
    ) -> None:
        """FileNotFoundError raised when the intermediate surface transform fails."""
        mock_ops.surface_ops.transform_surface.return_value = TransformResult()

        with pytest.raises(FileNotFoundError, match="Unable to perform transformation"):
            mock_ops.surface_ops.transform_surface_to_volume(
                transformer_type="metric", **basic_params._asdict()
            )

    def test_raises_on_missing_target_atlas(
        self, mock_ops: NeuromapsGraph, basic_params: BasicParams, tmp_path: Path
    ) -> None:
        """FileNotFoundError raised when target surface atlas cannot be found."""
        mock_ops.surface_ops.transform_surface.return_value = TransformResult(
            output_path=tmp_path / "out.shape.gii"
        )
        mock_ops.surface_ops.cache.get_surface_atlas.return_value = None

        with pytest.raises(FileNotFoundError, match="Unable to find target surface"):
            mock_ops.surface_ops.transform_surface_to_volume(
                transformer_type="metric", **basic_params._asdict()
            )

    @pytest.mark.parametrize("transformer_type", ["metric", "label"])
    @pytest.mark.parametrize("same_space", [False, True])
    def test_midthickness_only_nearest_vertex(
        self,
        mock_ops: NeuromapsGraph,
        basic_params: BasicParams,
        transformer_type: Literal["metric", "label"],
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        *,
        same_space: bool,
    ) -> None:
        """Use nearest-vertex mapping after resampling or directly on the input."""
        if same_space:
            basic_params = basic_params._replace(
                target_space=basic_params.source_space, target_density=None
            )
        intermediate = tmp_path / "resampled.func.gii"
        mock_ops.surface_ops.transform_surface.return_value = TransformResult(
            output_path=intermediate
        )
        mock_ops.surface_ops.utils.collect_space_metadata.return_value = None
        mid = MagicMock()
        mock_ops.surface_ops.cache.get_surface_atlas.side_effect = [mid, None, None]
        result_path = Path(basic_params.output_file_path)
        volume_path = tmp_path / "wb-output.nii.gz"
        volume_path.touch()
        wb_fn = (
            "neuromaps_prime.graph.transforms.surface.workbench."
            f"{transformer_type}_to_volume_mapping"
        )
        with patch(wb_fn, return_value=MagicMock(volume_out=volume_path)) as wb:
            result = mock_ops.surface_to_volume_transformer(
                transformer_type=transformer_type,
                distance_mm=0.4,
                **basic_params._asdict(),
            )

        assert result == result_path
        assert wb.call_args.kwargs["distance"] == 0.4
        assert wb.call_args.kwargs["ribbon_constrained"] is None
        assert wb.call_args.kwargs[transformer_type] == (
            basic_params.input_file if same_space else intermediate
        )
        assert mock_ops.surface_ops.transform_surface.call_count == int(not same_space)
        assert "Falling back to nearest-vertex surface-to-volume" in caplog.text

    def test_explicit_ribbon_requires_both_boundaries(
        self, mock_ops: NeuromapsGraph, basic_params: BasicParams, tmp_path: Path
    ) -> None:
        """Require both boundaries even when a nearest-vertex distance is given."""
        ops = mock_ops.surface_ops
        ops.transform_surface.return_value = TransformResult(
            output_path=tmp_path / "out.func.gii"
        )
        ops.cache.get_surface_atlas.side_effect = [MagicMock(), None, MagicMock()]
        with pytest.raises(ValueError, match="requires white and pial"):
            mock_ops.surface_to_volume_transformer(
                transformer_type="metric",
                mapping_method="ribbon",
                distance_mm=0.4,
                **basic_params._asdict(),
            )

    @pytest.mark.parametrize("distance", [None, 0, -1, float("inf"), float("nan")])
    def test_nearest_vertex_needs_positive_finite_distance(
        self,
        mock_ops: NeuromapsGraph,
        basic_params: BasicParams,
        distance: float | None,
        tmp_path: Path,
    ) -> None:
        """Reject invalid distance limits before invoking Workbench mapping."""
        mock_ops.surface_ops.transform_surface.return_value = TransformResult(
            output_path=tmp_path / "out.func.gii"
        )
        with pytest.raises(ValueError, match="finite, positive distance_mm"):
            mock_ops.surface_to_volume_transformer(
                transformer_type="metric",
                mapping_method="nearest_vertex",
                distance_mm=distance,
                **basic_params._asdict(),
            )
