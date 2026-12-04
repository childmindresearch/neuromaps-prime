"""Unit tests for volume transformations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import MagicMock, patch

import pytest
from niwrap import ants, workbench

from neuromaps_prime.transforms.volume import (
    INTERP_NOPARAMS,
    INTERP_PARAMS,
    label_surface_project,
    metric_surface_project,
    vol_to_vol,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from typing import Any

# Interpolators that are currently implemented and should work
DEVELOPED_INTERPS = [*INTERP_PARAMS, *INTERP_NOPARAMS]


def fake_workbench_result(
    path: str | Path, output: MagicMock
) -> Callable[..., MagicMock]:
    """Build a side effect that touches ``path`` and returns an ``output`` mock."""

    def create_output(
        *args: Any,  # noqa: ANN401, ARG001
        **kwargs: Any,  # noqa: ANN401, ARG001
    ) -> MagicMock:
        Path(path).touch()
        return output

    return create_output


def expected_transform_kwarg(transform: Path) -> list[Any]:
    """Build the expected ``transform`` kwarg passed to ``ants_apply_transforms``."""
    return [ants.ants_apply_transforms_transform_file_name(transform)]


class TestVolumetricTransform:
    """Unit tests for volumetric transformations using `vol_to_vol`."""

    @pytest.fixture
    def mock_paths(self, tmp_path: Path) -> dict[str, Path]:
        """Create mock file paths for testing."""
        source = tmp_path / "source.nii.gz"
        target = tmp_path / "target.nii.gz"
        transform = tmp_path / "transform.h5"
        output = tmp_path / "output.nii.gz"

        source.touch()
        target.touch()
        transform.touch()

        return {
            "source": source,
            "target": target,
            "transform": transform,
            "output": output,
        }

    @pytest.fixture
    def mock_ants_transform(
        self, mock_paths: dict[str, Path]
    ) -> Generator[MagicMock, None, None]:
        """Fixture to mock ANTs transform with consistent behavior."""
        with patch(
            "neuromaps_prime.transforms.volume.ants.ants_apply_transforms"
        ) as mock_ants:
            mock_ants.side_effect = fake_workbench_result(
                mock_paths["output"],
                MagicMock(
                    output=MagicMock(output_image_outfile=str(mock_paths["output"]))
                ),
            )
            yield mock_ants

    @pytest.mark.parametrize("interp", DEVELOPED_INTERPS)
    def test_vol_to_vol_implemented_interps(
        self, mock_ants_transform: MagicMock, mock_paths: dict[str, Path], interp: str
    ) -> None:
        """Test implemented interpolators."""
        interp_params = {"gaussian": {"sigma": 1.5}, "BSpline": {"order": 3}}
        result = vol_to_vol(
            source=mock_paths["source"],
            target=mock_paths["target"],
            transform=mock_paths["transform"],
            out_fpath=str(mock_paths["output"]),
            interp=interp,
            interp_params=interp_params.get(interp),  # type: ignore[arg-type]
        )
        mock_ants_transform.assert_called_once()
        call_kwargs = mock_ants_transform.call_args.kwargs
        assert call_kwargs["input_image"] == mock_paths["source"]
        assert call_kwargs["reference_image"] == mock_paths["target"]
        assert call_kwargs["transform"] == expected_transform_kwarg(
            mock_paths["transform"]
        )
        assert "interpolation" in call_kwargs
        assert "output" in call_kwargs
        assert result == mock_paths["output"]
        assert result.exists()

    @pytest.mark.parametrize("interp", ["foo", "bar", "invalid"])
    def test_vol_to_vol_unsupported_interps(
        self, mock_paths: dict[str, Path], interp: str
    ) -> None:
        """Test unsupported interpolators for raising ValueError."""
        with pytest.raises(ValueError, match="Unsupported interpolator"):
            vol_to_vol(
                source=mock_paths["source"],
                target=mock_paths["target"],
                transform=mock_paths["transform"],
                out_fpath=str(mock_paths["output"]),
                interp=interp,
            )

    def test_interp_params_handling(
        self, mock_ants_transform: MagicMock, mock_paths: dict[str, Path]
    ) -> None:
        """Test various interp_params inputs are handled correctly."""
        result = vol_to_vol(
            source=mock_paths["source"],
            target=mock_paths["target"],
            transform=mock_paths["transform"],
            out_fpath=str(mock_paths["output"]),
            interp="gaussian",
            interp_params={"sigma": 1.5, "alpha": 0.7},
        )
        mock_ants_transform.assert_called_once()
        assert result.exists()

    @patch("neuromaps_prime.transforms.volume._get_interp_params")
    @patch("neuromaps_prime.transforms.volume.ants.ants_apply_transforms")
    def test_interp_params_called_correctly(
        self,
        mock_ants: MagicMock,
        mock_get_params: MagicMock,
        mock_paths: dict[str, Path],
    ) -> None:
        """Test interpolation param is correctly called with args."""
        mock_get_params.return_value = {"mocked": "params"}

        mock_ants.side_effect = fake_workbench_result(
            mock_paths["output"],
            MagicMock(output=MagicMock(output_image_outfile=str(mock_paths["output"]))),
        )

        interp_params = {"sigma": 1.5, "alpha": 0.7}
        vol_to_vol(
            source=mock_paths["source"],
            target=mock_paths["target"],
            transform=mock_paths["transform"],
            out_fpath=str(mock_paths["output"]),
            interp="gaussian",
            interp_params=interp_params,
        )
        mock_get_params.assert_called_once_with("gaussian", interp_params)
        call_kwargs = mock_ants.call_args.kwargs
        assert call_kwargs["interpolation"] == mock_get_params.return_value
        assert call_kwargs["transform"] == expected_transform_kwarg(
            mock_paths["transform"]
        )


class Vol2SurfOutput(NamedTuple):
    """Vol2Surf output typed object."""

    volume: Path
    surface: Path
    ribbon_surfs: (  # type: ignore[valid-type]
        workbench.VolumeToSurfaceMappingRibbonConstrainedParamsDict
    )
    output: str


class TestVolumeToSurfaceProjection:
    """Unit tests for projecting volumes to surface (`metric_surface_project`)."""

    @pytest.fixture
    def mock_paths(self, tmp_path: Path) -> Vol2SurfOutput:
        """Create mock file paths for testing."""
        volume = tmp_path / "annotation.nii.gz"
        surface = tmp_path / "midthickness.surf.gii"
        ribbon_surfs = workbench.volume_to_surface_mapping_ribbon_constrained(
            inner_surf=tmp_path / "inner.surf.gii",
            outer_surf=tmp_path / "outer.surf.gii",
        )
        Path(ribbon_surfs["inner-surf"]).touch()
        Path(ribbon_surfs["outer-surf"]).touch()
        output = str(tmp_path / "annotation.surf.gii")

        return Vol2SurfOutput(
            volume=volume, surface=surface, ribbon_surfs=ribbon_surfs, output=output
        )

    @pytest.fixture
    def mock_wb_project(
        self, mock_paths: Vol2SurfOutput
    ) -> Generator[MagicMock, None, None]:
        """Fixture to mock workbench volume to surface mapping behavior."""
        with patch(
            "neuromaps_prime.transforms.volume.workbench.volume_to_surface_mapping"
        ) as mock_wb:
            mock_wb.side_effect = fake_workbench_result(
                mock_paths.output, MagicMock(metric_out=mock_paths.output)
            )
            yield mock_wb

    def test_metric_surface_project(
        self, mock_wb_project: MagicMock, mock_paths: Vol2SurfOutput
    ) -> None:
        """Test volume-to-surface projection."""
        result = metric_surface_project(
            volume=mock_paths.volume,
            surface=mock_paths.surface,
            ribbon_surfs=mock_paths.ribbon_surfs,
            out_fpath=mock_paths.output,
        )
        mock_wb_project.assert_called_once_with(
            volume=mock_paths.volume,
            surface=mock_paths.surface,
            ribbon_constrained=mock_paths.ribbon_surfs,
            metric_out=Path(mock_paths.output).name,
        )
        assert str(result) == mock_paths.output
        assert result.exists()

    def test_metric_surface_project_trilinear(
        self, mock_wb_project: MagicMock, mock_paths: Vol2SurfOutput
    ) -> None:
        """Pass the trilinear flag when projecting a metric onto midthickness."""
        result = metric_surface_project(
            volume=mock_paths.volume,
            surface=mock_paths.surface,
            ribbon_surfs=None,
            out_fpath=mock_paths.output,
        )
        mock_wb_project.assert_called_once_with(
            volume=mock_paths.volume,
            surface=mock_paths.surface,
            metric_out=Path(mock_paths.output).name,
            trilinear=True,
        )
        assert result == Path(mock_paths.output)
        assert result.exists()

    @pytest.mark.parametrize("use_ribbon", [True, False])
    def test_label_surface_project(
        self, mock_paths: Vol2SurfOutput, *, use_ribbon: bool
    ) -> None:
        """Use ribbon mapping or enclosing-voxel sampling for labels."""
        ribbon = mock_paths.ribbon_surfs if use_ribbon else None
        with (
            patch(
                "neuromaps_prime.transforms.volume.workbench.volume_label_import",
                return_value=MagicMock(output=mock_paths.volume),
            ) as mock_import,
            patch(
                "neuromaps_prime.transforms.volume.workbench.volume_label_to_surface_mapping",
                side_effect=fake_workbench_result(
                    mock_paths.output, MagicMock(label_out=mock_paths.output)
                ),
            ) as mock_wb,
        ):
            result = label_surface_project(
                volume=mock_paths.volume,
                surface=mock_paths.surface,
                ribbon_surfs=ribbon,
                out_fpath=mock_paths.output,
            )
        mock_import.assert_called_once_with(
            input_=mock_paths.volume, label_list_file="", output="wb_label.nii.gz"
        )
        mock_wb.assert_called_once_with(
            volume=mock_paths.volume,
            surface=mock_paths.surface,
            ribbon_constrained=ribbon,
            label_out=Path(mock_paths.output).name,
        )
        assert str(result) == mock_paths.output
        assert result.exists()

    def test_label_ribbon_constrained_params(self, tmp_path: Path) -> None:
        """Test the real label ribbon-constrained params dict keys and paths."""
        inner = tmp_path / "inner.surf.gii"
        outer = tmp_path / "outer.surf.gii"
        ribbon = workbench.volume_label_to_surface_mapping_ribbon_constrained(
            inner_surf=inner, outer_surf=outer
        )
        assert ribbon["inner-surf"] == inner
        assert ribbon["outer-surf"] == outer
