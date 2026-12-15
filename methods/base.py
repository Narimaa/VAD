from abc import ABC, abstractmethod

from evaluation import evaluate
from scoring import windows_to_frames


class Method(ABC):
    """A detector evaluated on a WindowData. `run` returns a finalized result dict."""
    name = ""

    def __init__(self, cfg):
        self.cfg = cfg

    @abstractmethod
    def run(self, data, frame_hw=None, want_speed=False):
        ...

    def evaluate_windows(self, win_scores, data, return_pooled=False):
        """Window scores -> frame scores -> metrics."""
        frames = windows_to_frames(win_scores, data, self.cfg)
        return evaluate(frames, data.gt, return_pooled=return_pooled)
