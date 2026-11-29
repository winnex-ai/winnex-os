"""winnex-code — a Python front end for the C++ agent.

The engine does the work and reports it as JSON. This package draws it.

    from winnex_code import run
    for event in run("create a README"):
        print(event.type, event.text or event.tool)

    winnex-code-interactive        # the terminal interface
"""
from ._engine import EngineNotFound, Event, find_engine, run

__version__ = "0.1.0"
__all__ = ["EngineNotFound", "Event", "find_engine", "run"]
