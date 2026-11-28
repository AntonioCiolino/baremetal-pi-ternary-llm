// Multi-core support. B2 stub: workers park here until the dispatch code is added.
.global smp_worker
.section .text
smp_worker:
1:  wfe
    b       1b
