import tempfile
import unittest
from pathlib import Path

from budgeted_reasoning.evaluate import analyze_streams
from tests.test_evaluate import make_benchmark

try:
    import matplotlib  # noqa: F401

    HAVE_MATPLOTLIB = True
except ImportError:  # pragma: no cover - optional analysis dependency
    HAVE_MATPLOTLIB = False


@unittest.skipUnless(HAVE_MATPLOTLIB, "matplotlib is not installed")
class PlottingTests(unittest.TestCase):
    def test_figures_are_written(self) -> None:
        from budgeted_reasoning.plotting import (
            plot_allocation_diagnostics,
            plot_benchmark_curves,
        )

        streams = make_benchmark("alpha", 6) + make_benchmark("beta", 4)
        summary, _ = analyze_streams(streams, n_replicates=2, seed=3, n_bootstrap=20)
        with tempfile.TemporaryDirectory() as tmp:
            curves = plot_benchmark_curves(summary, Path(tmp) / "curves.png", dpi=80)
            allocation = plot_allocation_diagnostics(
                summary, Path(tmp) / "allocation.png", dpi=80
            )
            self.assertTrue(curves.exists())
            self.assertGreater(curves.stat().st_size, 5_000)
            self.assertTrue(allocation.exists())
            self.assertGreater(allocation.stat().st_size, 5_000)

    def test_single_benchmark_plot(self) -> None:
        from budgeted_reasoning.plotting import plot_benchmark_curves

        streams = make_benchmark("alpha", 4)
        summary, _ = analyze_streams(streams, n_replicates=2, seed=3, n_bootstrap=10)
        with tempfile.TemporaryDirectory() as tmp:
            path = plot_benchmark_curves(summary, Path(tmp) / "one.png", dpi=60)
            self.assertTrue(path.exists())


if __name__ == "__main__":
    unittest.main()
