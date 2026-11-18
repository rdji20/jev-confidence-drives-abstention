"""python -m jevconf <command>

Commands: preflight | phase1-calib | phase1-main | noul | difficulty | pilot | phase2 <variant>
          | preflight-report | pilot-report | build | analyze | html
"""
from __future__ import annotations

import asyncio
import sys

from . import runners


def main(argv: list[str]) -> None:
    if not argv:
        print(__doc__); return
    cmd, *rest = argv
    conc, reps = 12, 1
    for i, a in enumerate(rest):
        if a == "--concurrency":
            conc = int(rest[i + 1])
        if a == "--reps":
            reps = int(rest[i + 1])
    if cmd == "preflight":
        asyncio.run(runners.run_preflight(concurrency=conc))
    elif cmd == "phase1-calib":
        asyncio.run(runners.run_phase1("calib", conc, reps))
    elif cmd == "phase1-main":
        asyncio.run(runners.run_phase1("main", conc, reps))
    elif cmd == "noul":
        asyncio.run(runners.run_noul(conc, reps))
    elif cmd == "difficulty":
        asyncio.run(runners.run_difficulty(conc))
    elif cmd == "pilot":
        asyncio.run(runners.run_phase2_pilot(conc))
    elif cmd == "phase2":
        asyncio.run(runners.run_phase2(rest[0], conc, reps))
    elif cmd == "preflight-report":
        from . import analysis
        analysis.preflight_report()
    elif cmd == "pilot-report":
        from . import analysis
        analysis.pilot_report()
    elif cmd == "build":
        from . import analysis
        analysis.build_master(rest[0] if rest and not rest[0].startswith("--") else None)
    elif cmd == "analyze":
        from . import analysis
        analysis.run_all(rest[0] if rest and not rest[0].startswith("--") else None)
    elif cmd == "html":
        from . import html_report
        print(html_report.write())
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
