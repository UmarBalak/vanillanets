"""Terminal training views."""

from vanillanets.callbacks import Callback, TrainingContext
from vanillanets.monitoring.live import LiveMonitor


class ConsoleMonitor(Callback):
    """Print compact ANSI-coloured epoch progress lines.

    Parameters
    ----------
    every : int, optional
        Emit every nth epoch.
    stream : file-like object, optional
        Output destination. Defaults to standard output.
    color : bool, optional
        Turn ANSI styling on or off. Disable it when saving output to a file.
    """

    def __init__(self, every=1, stream=None, color=True):
        if isinstance(every, bool) or not isinstance(every, int) or every < 1:
            raise ValueError("every must be a positive integer")
        self.every = every
        self.stream = stream
        self.color = bool(color)

    def _style(self, value, code):
        return f"\033[{code}m{value}\033[0m" if self.color else value

    def on_epoch_end(self, ctx: TrainingContext):
        if ctx.epoch % self.every:
            return
        logs = ctx.logs
        line = self._style(f"epoch {ctx.epoch}", "1;36")
        if "loss" in logs:
            line += f"  loss={float(logs['loss']):.5f}"
        for name in ctx.model.metrics:
            if name in logs:
                line += f"  {name}={float(logs[name]):.5f}"
        if "val_loss" in logs and logs["val_loss"] is not None:
            line += f"  val_loss={float(logs['val_loss']):.5f}"
        if "lr" in logs:
            line += self._style(f"  lr={float(logs['lr']):.3g}", "2")

        if self.stream is None:
            print(line)
        else:
            self.stream.write(line + "\n")
            flush = getattr(self.stream, "flush", None)
            if flush is not None:
                flush()
