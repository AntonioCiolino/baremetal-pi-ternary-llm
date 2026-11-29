// Not part of the kernel: assembled by `make print-consts` so that the shell tests read the
// platform addresses from src/platform.inc instead of repeating them.
#include "../src/platform.inc"
.equ JOB_ADDR,    (RAM_END - 0x10000)      // src/llmjob.S
.equ CHATCFG_ADDR, (RAM_END - 0x10000)     // src/chat.S
.global RAM_BASE
.global RAM_END
.global MODEL_BASE
.global MODEL_MAX
.global UART_BASE
.global JOB_ADDR
.global CHATCFG_ADDR
