"""Fixtures shared by the real-data regression suites.

The regression suites all drive the same production transformation graph on
real data, so the graph is built once per test class via a shared class-scoped
fixture rather than redeclared in each test class.
"""

from __future__ import annotations

from itertools import pairwise

import pytest

from neuromaps_prime.graph import NeuromapsGraph
from neuromaps_prime.graph.cache import SurfaceTransformKey
from neuromaps_prime.graph.transforms.surface import EXPERIMENTAL_XFMS


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register options for configuring regression test behaviour.

    The ``--include-experimental`` flag enables experimental surface
    transformations in regression tests. By default, experimental
    transformations are excluded.
    """
    parser.addoption(
        "--include-experimental",
        action="store_true",
        default=False,
        help="Include experimental transforms in regression tests.",
    )


@pytest.fixture(scope="class")
def graph(request: pytest.FixtureRequest) -> NeuromapsGraph:
    """Load the real transformation graph, excluding experimental transforms by default.

    Experimental transforms are included when ``--include-experimental`` is set.
    """
    runner = request.config.getoption("--runner").lower()
    graph = NeuromapsGraph(runner=runner)

    if request.config.getoption("--include-experimental"):
        return graph

    experimental_transforms = {
        (source, target, provider)
        for path, provider in EXPERIMENTAL_XFMS
        for source, target in pairwise(path)
        for source, target in ((source, target), (target, source))
    }

    for source, target, key, edge_data in list(graph.edges(keys=True, data=True)):
        if key != graph.surface_to_surface_key:
            continue

        edge = edge_data["data"]
        retained_transforms = []

        for transform in edge.surface_transforms:
            is_experimental = False

            for (
                experimental_source,
                experimental_target,
                experimental_provider,
            ) in experimental_transforms:
                if (
                    experimental_source == transform.source_space
                    and experimental_target == transform.target_space
                    and (
                        experimental_provider is None
                        or experimental_provider == transform.provider
                    )
                ):
                    is_experimental = True
                    break

            if is_experimental:
                cache_key = SurfaceTransformKey(
                    source=transform.source_space,
                    target=transform.target_space,
                    density=transform.density,
                    hemisphere=transform.hemisphere.lower(),
                    resource_type=transform.resource_type,
                    provider=transform.provider,
                )
                graph._cache.surface_transform.pop(cache_key, None)
            else:
                retained_transforms.append(transform)

        edge.surface_transforms = retained_transforms

        if not retained_transforms:
            graph.remove_edge(source, target, key)

    return graph
