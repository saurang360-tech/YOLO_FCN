import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backend_bases import KeyEvent
from matplotlib.figure import Figure

from dataset_visuliser import VOCDatasetBrowser
from prediction_viewer import PredictionBrowser


class SampleDataset:
    split = "val"

    def __init__(self):
        self.reads = []

    def __len__(self):
        return 3

    def __getitem__(self, index):
        self.reads.append(index)
        return {
            "image": np.zeros((3, 4, 4), dtype=np.float32),
            "boxes": np.empty((0, 4)),
            "labels": np.empty(0, dtype=int),
            "original_size": (4, 4),
            "image_id": str(index),
        }


class SampleModel:
    input_shape = (3, 4, 4)

    def forward(self, image):
        return np.zeros((25, 1, 1), dtype=np.float32)


@pytest.mark.parametrize("viewer_class", [VOCDatasetBrowser, PredictionBrowser])
def test_navigation_and_index_use_the_same_position(viewer_class, monkeypatch):
    def make_figure(**kwargs):
        figure = Figure(**kwargs)
        FigureCanvasAgg(figure)
        return figure

    monkeypatch.setattr("matplotlib.pyplot.figure", make_figure)
    dataset = SampleDataset()
    if viewer_class is PredictionBrowser:
        viewer = viewer_class(SampleModel(), dataset)
    else:
        viewer = viewer_class(dataset)
    canvas = viewer.fig.canvas

    def press(key):
        canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, key))

    press("left")
    assert viewer.position == 2
    assert viewer.index_box.text == "3"
    assert dataset.reads == [0, 2]

    viewer.index_box.begin_typing()
    try:
        press("right")
        press("backspace")
        press("0")
        press("enter")
        assert viewer.position == 2
        assert "Enter an" in viewer.status.get_text()
        press("backspace")
        press("2")
        press("enter")
        assert viewer.position == 1
        assert viewer.index_box.text == "2"
        assert dataset.reads == [0, 2, 1]
    finally:
        viewer.index_box.stop_typing()
