set positional-arguments

# Run the batch transcriber once (todo/ -> finished/)
transcribe *args:
    uv run transcribe.py "$@"

# Run overnight: hold the machine awake, lowest priority, Ctrl-C once to finish the current file and stop
night *args:
    systemd-inhibit --what=sleep:idle --why="batch transcription" nice -n 19 uv run transcribe.py "$@"

# Polish raw transcripts with an LLM second pass and write a summary (asks for source documents)
polish *args:
    uv run polish.py "$@"

# Show the installed command's version
version:
    batch-transcribe --version
