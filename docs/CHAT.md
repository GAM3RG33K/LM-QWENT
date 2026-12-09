# Interactive chat

    build/lmq chat /path/to/UD-IQ1_S -i [--context N] [--max-tokens N] [--temp T] [--no-think] [--effort xhigh|high|low|off]

`-i` keeps one session alive: each message is appended to what the model already holds, so a follow-up only reads the new tokens ("earlier tokens reused" in the status line). Type `/quit` (or an empty line) to leave. Default context is 8192; use `--context 131072` for long conversations (and `--ram-gb` for larger windows, see PERFORMANCE.md).

Context compression: when the next message plus the reply limit would pass 90% of the window (windows of 4096 tokens or more), the model first writes a summary of the conversation (up to 700 tokens, thinking off). The conversation is then rebuilt as the system prompt, the summary and the last messages, read once into a fresh session, and your message is answered from there. Checked 2026-12-09 with `--context 4096`: a codeword given in the first message was kept in the summary and recalled after the compression.

Not yet in interactive mode: `--tools`, images and video, and in-chat commands to change thinking, effort or sampling (planned, see the notes in the project plan).
