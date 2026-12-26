"""Run MGP on Scenario 1 with PPCA initialization."""

from functools import partial

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulation_studies import _runner

run = partial(_runner.run, 1, "ppca")
main = partial(_runner.main, 1, "ppca")

if __name__ == "__main__":
    main()
