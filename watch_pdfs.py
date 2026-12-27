"""Watch the PDF folder and auto-ingest new or changed files into Qdrant.

Usage:
    python watch_pdfs.py [pdf_dir]

Runs the full pipeline (extract -> chunk -> embed -> upsert) whenever a PDF
is added or modified, debounced so multi-step copies trigger one ingest.
Also runs once at startup to catch anything added while the watcher was off.

Keep it running in the background (or as a service on the VM); the existing
ingest_pdfs.py CLI still works for manual runs.
"""

import sys
import threading
import time
from pathlib import Path

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from config import PDF_DIR
from ingest_pdfs import ingest

DEBOUNCE_SECONDS = 3.0  # wait for file writes/copy to settle before ingesting


class PdfEventHandler(FileSystemEventHandler):
    """Triggers ingest() a few seconds after the last .pdf filesystem event."""

    def __init__(self) -> None:
        self._timer: threading.Timer | None = None
        self._lock = threading.Lock()

    def _queue(self, event) -> None:
        src = getattr(event, "src_path", "")
        if not src.lower().endswith(".pdf"):
            return
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(DEBOUNCE_SECONDS, self._run)
            self._timer.start()

    # Fires for both new files and changes to existing ones.
    on_created = _queue
    on_modified = _queue

    def _run(self) -> None:
        print(f"\n[watcher] change detected — running ingest pipeline...")
        try:
            result = ingest()
            print(f"[watcher] done: {result}")
        except Exception as e:  # keep watching even if one ingest fails
            print(f"[watcher] ingest failed: {e}")


def main() -> None:
    pdf_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(PDF_DIR)
    if not pdf_dir.is_dir():
        sys.exit(f"PDF directory not found: {pdf_dir}")

    # Catch anything added while the watcher was not running.
    print(f"[watcher] initial pass over {pdf_dir.resolve()} ...")
    try:
        ingest(pdf_dir)
    except Exception as e:
        print(f"[watcher] initial ingest failed: {e}")

    observer = Observer()
    observer.schedule(PdfEventHandler(), str(pdf_dir), recursive=False)
    observer.start()
    print(f"[watcher] watching {pdf_dir.resolve()} for new PDFs "
          f"(debounce {DEBOUNCE_SECONDS}s, Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
    print("[watcher] stopped.")


if __name__ == "__main__":
    main()