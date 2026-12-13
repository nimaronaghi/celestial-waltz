"""Layout regressions on a real, headless Matplotlib canvas."""

from importlib.util import find_spec
import unittest

from celestial_waltz.figure_checks import check_layout


@unittest.skipUnless(find_spec("matplotlib"), "install the plot extra to check geometry")
class TestFigureChecks(unittest.TestCase):
    @staticmethod
    def figure():
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=(6, 4))
        FigureCanvasAgg(fig)
        fig.subplots_adjust(left=.2, right=.8, top=.8, bottom=.25)
        return fig, fig.subplots()

    def test_visible_text_and_outside_legend_clear_the_axes(self):
        fig, ax = self.figure()
        ax.set_title("Distance", loc="left")
        ax.set_xlabel("Time")
        ax.set_ylabel("Separation")
        ax.plot([1, 2], label="Measured")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.24))
        ax.text(.5, .5, "Group", transform=ax.transAxes)
        ax.text(.5, .5, "Hidden", transform=ax.transAxes, visible=False)
        ax.text(.5, .5, "Transparent", transform=ax.transAxes, alpha=0)
        ax.text(.5, .5, "No ink", transform=ax.transAxes, color="none")
        self.assertEqual(check_layout(fig), [])

    def test_ignore_offscreen_ticks_even_on_wide_log_scale(self):
        fig, ax = self.figure()
        ax.set_yscale("log")
        ax.set_yticks([1e-20, 1e-15, 1], ["Offscreen" * 12, "First", "Last"])
        ax.set_ylim(1e-16, 1)
        self.assertEqual(check_layout(fig), [])

    def test_detect_clipped_legend_and_overlapping_title(self):
        fig, ax = self.figure()
        ax.set_title("First title")
        ax.set_title("Second title spanning the panel width", loc="left")
        ax.plot([0, 1], label="A long series label")
        ax.legend(loc="upper left", bbox_to_anchor=(1.2, 1))
        fig.text(.98, .01, "Edge text")
        problems = "\n".join(check_layout(fig))
        self.assertIn("legend is clipped", problems)
        self.assertIn("'Edge text' is clipped", problems)
        self.assertRegex(problems, "title.*overlaps.*title")

    def test_crowded_tick_labels(self):
        fig, ax = self.figure()
        ax.set_xticks([.49, .5], ["one", "two"])
        self.assertIn("'one' overlaps axes 1 'two'", "\n".join(check_layout(fig)))

    def test_partial_clipping_within_an_axes(self):
        fig, ax = self.figure()
        ax.text(.98, .5, "Boundary", clip_on=True)
        ax.text(-2, .5, "Outside", clip_on=True)
        self.assertEqual(check_layout(fig), ["axes 1 'Boundary' is clipped by the axes"])

    def test_shared_axes_do_not_trigger_spurious_overlap(self):
        fig, left = self.figure()
        right = left.twinx()
        left.set_ylabel("Position")
        right.set_ylabel("Velocity")
        self.assertEqual(check_layout(fig), [])
        for ax, tag in [(left, "left"), (right, "right")]:
            ax.text(.5, .5, tag, transform=ax.transAxes)
        self.assertIn("'left' overlaps axes 2 'right'", "\n".join(check_layout(fig)))

    def test_legend_over_text_and_data(self):
        fig, ax = self.figure()
        line, = ax.plot([0, 1], [0, 1], label="Series")
        legend = ax.legend(loc="center")
        ax.text(.5, .5, "Value", ha="center", va="center")
        problems = "\n".join(check_layout(fig))
        self.assertIn("legend covers plotted data", problems)
        self.assertRegex(problems, "Value.*overlaps.*legend")
        line.set_visible(False)
        self.assertFalse(any("plotted data" in p for p in check_layout(fig)))
        dots = ax.scatter([.5, .1], [.5, .3], alpha=[0, 1])
        self.assertFalse(any("plotted data" in p for p in check_layout(fig)))
        dots.set_alpha([1, 0])
        self.assertTrue(any("plotted data" in p for p in check_layout(fig)))
        legend.set_visible(False)
        self.assertEqual(check_layout(fig), [])
