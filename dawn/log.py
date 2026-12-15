"""Console logging: rich on the main process (colours, aligned time/level columns, rich
tracebacks), warnings only on the other ranks. `DAWN_PLAIN_LOG=1` switches to plain logging.

Messages keep their plain-text tags ("[train] step=...", "[val] step=...", "PEAK_MEMORY ...")
so `grep` over a tee'd log file works as before. When the output is not a terminal (e.g.
`| tee run.log`), lines are laid out at 200 columns instead of rich's 80 so they do not wrap,
and rich colours only with FORCE_COLOR set (scripts/train.sh sets it in a terminal and
keeps its train.log plain). Colours: `[train]` / `[val]` tags, and their fields name / value.
"""

from __future__ import annotations

import logging
import os
import re
import sys

log = logging.getLogger("dawn")
_console = None
_plain = False


TAGS = {"[train]": "bold magenta", "[val]": "bold green"}
TRAIN_KEY = "cyan"
TRAIN_VALUES = (("loss", "bold yellow"), ("mem", "green"), ("lr", "blue"), ("eta", "magenta"),
                ("step", "bold white"), ("epoch", "white"))
FIELD = re.compile(r"([\w/.]+)=(\S+)")


def _lines():
    """A rich highlighter: `[train]` and `[val]` lines get their tag's colour and their
    `name=value` fields coloured (names cyan, values by kind); the rest rich's default."""
    from rich.highlighter import Highlighter, ReprHighlighter

    default = ReprHighlighter()

    class Lines(Highlighter):
        def highlight(self, text):
            plain = text.plain
            for tag, style in TAGS.items():
                start = plain.find(tag)
                if start != -1 and not plain[:start].strip(" :rank0123456789"):
                    break
            else:
                default.highlight(text)
                return
            text.stylize(style, start, start + len(tag))
            for match in FIELD.finditer(plain, start + len(tag)):
                key = match.group(1)
                value = next((style for name, style in TRAIN_VALUES if key.startswith(name)), "yellow")
                text.stylize(TRAIN_KEY, *match.span(1))
                text.stylize(value, *match.span(2))
            for match in re.finditer(r"\S+ step/s", plain):
                text.stylize("bold cyan", *match.span())

    return Lines()


def console():
    global _console
    if _console is None:
        from rich.console import Console

        width = None if sys.stderr.isatty() else int(os.environ.get("COLUMNS", 200))
        _console = Console(stderr=True, width=width)
    return _console


def setup_logging(rank=0):
    global _plain
    level = logging.INFO if rank == 0 else logging.WARNING
    plain = os.environ.get("DAWN_PLAIN_LOG", "") not in ("", "0")
    try:
        from rich.logging import RichHandler
    except ImportError:
        plain = True
    if plain:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            f"%(asctime)s %(levelname)s rank{rank}: %(message)s"))
    else:
        handler = RichHandler(console=console(), show_path=False, markup=False,
                              highlighter=_lines(),
                              rich_tracebacks=True, tracebacks_show_locals=False,
                              log_time_format="%m-%d %H:%M:%S")
        handler.setFormatter(logging.Formatter("%(message)s" if rank == 0 else f"rank{rank}: %(message)s"))
    _plain = plain
    logging.basicConfig(level=level, handlers=[handler], force=True)
    # chatty libraries stay at warnings
    for name in ("urllib3", "PIL", "matplotlib", "httpx", "accelerate", "accelerate.checkpointing"):
        logging.getLogger(name).setLevel(logging.WARNING)


def show_config(cfg):
    """The merged run config as a highlighted YAML panel (plain YAML without rich)."""
    from omegaconf import OmegaConf

    text = OmegaConf.to_yaml(cfg)
    if _plain:
        log.info("config:\n%s", text)
        return
    from rich.panel import Panel
    from rich.syntax import Syntax

    console().print(Panel(Syntax(text, "yaml", theme="ansi_dark", background_color="default"),
                          title=f"config: {cfg.output}", expand=False))


def duration(seconds):
    """1h02m / 3m05s: a short ETA for titles."""
    seconds = max(int(seconds), 0)
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
    return f"{seconds // 60}m{seconds % 60:02d}s"


def set_title(text):
    """The process title, as ps / htop / nvidia-smi show it (progress first: nvidia-smi
    truncates). A no-op without the setproctitle package."""
    try:
        import setproctitle
    except ImportError:
        return
    setproctitle.setproctitle(text)
