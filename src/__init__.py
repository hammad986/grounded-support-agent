import sys

# Tweet text is full of emoji and non-Latin script. Windows consoles still
# default to cp1252, which raises on print() rather than mangling the output.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
