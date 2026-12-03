"""
manage_collective.py - for you (not participants): see, listen to, and delete
recordings in the collective, e.g. when someone asks for theirs to be removed.

Run it in PowerShell from the pds folder:
    .\\.venv\\Scripts\\python manage_collective.py

Commands
  p 2   play recording 2 (press Enter to stop early)
  d 2   delete recording 2 (asks you to confirm)
  s     recording-length stats (averages)
  r     refresh the list
  q     quit
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

FOLDER = Path(__file__).resolve().parent / "collective"
STATS_FILE = Path(__file__).resolve().parent / "recording_stats.json"


def show_stats(path=STATS_FILE):
    try:
        data = json.loads(Path(path).read_text())
    except (FileNotFoundError, ValueError):
        print("  no stats yet")
        return
    for kind, label in (("made", "all recordings made"), ("added", "added to the collective")):
        d = data.get(kind, {})
        n, total = d.get("count", 0), d.get("seconds", 0.0)
        avg = f"{total / n:.1f}s average" if n else "-"
        print(f"  {label:26s} {n:4d}   {avg}")


def recordings(folder):
    """Oldest first. Filenames are timestamps: 20261111-152301-123456.wav"""
    out = []
    for f in sorted(folder.glob("*.wav")):
        try:
            when = datetime.strptime(f.stem, "%Y%m%d-%H%M%S-%f")
        except ValueError:
            when = datetime.fromtimestamp(f.stat().st_mtime)
        try:
            sr, data = wavfile.read(f)
            seconds = len(data) / sr
        except Exception:
            seconds = float("nan")
        out.append((f, when, seconds))
    return out


def show(recs):
    print()
    if not recs:
        print("  the collective is empty")
    for i, (f, when, seconds) in enumerate(recs, 1):
        note = "  (newest)" if i == len(recs) else ""
        print(f"  {i}.  {when:%a %d %b %Y  %I:%M %p}   {seconds:4.1f}s   {f.name}{note}")
    print()


def play(path):
    sr, data = wavfile.read(path)
    audio = data.astype(np.float32) / 32768.0
    print(f"  playing {path.name} ... press Enter to stop")
    sd.play(audio, sr)
    try:
        input()
    finally:
        sd.stop()


def pick(recs, arg):
    try:
        n = int(arg)
        if 1 <= n <= len(recs):
            return recs[n - 1]
    except (TypeError, ValueError):
        pass
    print(f"  no recording number {arg!r} - pick 1 to {len(recs)}")
    return None


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER
    if not folder.exists():
        print(f"no collective folder at {folder}")
        return
    print(f"collective folder: {folder}")
    print("commands:  p N  play    d N  delete    s  stats    r  refresh    q  quit")
    recs = recordings(folder)
    show(recs)
    show_stats()
    print()
    while True:
        try:
            line = input("> ").strip().split()
        except EOFError:
            break
        if not line:
            continue
        cmd, arg = line[0].lower(), (line[1] if len(line) > 1 else None)
        if cmd == "q":
            break
        elif cmd == "s":
            show_stats()
        elif cmd == "r":
            recs = recordings(folder)
            show(recs)
        elif cmd == "p":
            rec = pick(recs, arg)
            if rec:
                play(rec[0])
        elif cmd == "d":
            rec = pick(recs, arg)
            if not rec:
                continue
            f, when, _ = rec
            answer = input(f"  delete {when:%a %d %b %I:%M %p} ({f.name})? this can't be undone. type yes: ")
            if answer.strip().lower() == "yes":
                f.unlink(missing_ok=True)
                print("  deleted.")
                recs = recordings(folder)
                show(recs)
            else:
                print("  kept.")
        else:
            print("commands:  p N  play    d N  delete    s  stats    r  refresh    q  quit")


if __name__ == "__main__":
    main()
