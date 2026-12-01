PI ZERO 2 W TERNARY LLM: EDITOR COMPLETION (offline setup)
==========================================================

This card runs a language model on the Pi Zero 2 W with no operating system.
Plug the Zero's USB DATA port (the one nearer the middle, not PWR) into your
computer. It appears as a USB serial port. Your editor speaks HTTP, the Zero
speaks serial only, so zero_complete_server.py (next to this file, on the
card) translates between them. It needs only Python 3 (no packages, no
network).

1. Copy zero_complete_server.py from this card to your computer.
2. Find the serial port:
     macOS:  ls /dev/cu.usbmodemZERO2W01*
     Linux:  ls /dev/ttyACM*      (you may need: sudo usermod -aG dialout $USER,
                                   then log in again)
3. Start the bridge and leave it running:
     macOS:  python3 zero_complete_server.py
     Linux:  python3 zero_complete_server.py --port /dev/ttyACM0
   (--port also works on macOS.) It listens on http://127.0.0.1:8013.
   Wait for the Zero to boot first (about 30 s after power-up).
4. Editor (Kiro / VS Code with the llama-vscode extension), settings.json:
     "llama-vscode.endpoint": "http://127.0.0.1:8013",
     "llama-vscode.max_parallel_completions": 1,
     "llama-vscode.t_max_predict_ms": 60000,
     "llama-vscode.t_max_prompt_ms": 60000,
     "llama-vscode.ring_n_chunks": 0

Expect about 14-20 seconds per suggestion: the model runs on the board at
roughly 4 tokens per second. Only the text before the cursor is used (the
last 200 characters; --max-chars N changes that).

Quick check without an editor, with the bridge running:
     curl http://127.0.0.1:8013/health

Ollama is not involved: it does not serve /infill, and the model runs on the
Zero itself.
