# Review: TriLM 830M (7f12544...HEAD), pass 3
Evidence: commit messages, full diff, orchestrator-note.md. Suites not re-run.

Prior blocker (unrequested chat.S changes) withdrawn: the orchestrator note records that the user requested the penalty, sentence stop and /clear. They stay in scope.

Met: MODEL_MAX 0x15000000, faulttest 4 and run-faulttests.sh moved to 0x1C000000 (heap, still a valid exec-from-heap fault). Recorded results: test 175, faults 9, model 32, llm green with ctx_clamp, --real 5/6 stated honestly with the near-tie cause, --tok 39/39, --chat 3 turns. Memory numbers are concrete, the clamp figure is corrected, unverified items are marked. The ctx_clamp test checks the clamp message, the KV size, the RAM_END bound and ref equality. The CHAT_NOSTOP SKIP is justified by the host-side stop-matters check.

## Blocker 1: docs describe the old chat behaviour (README.md "Chat loop"; docs/model-notes.md section 9; .kiro/steering/project-context.md Chat loop paragraph)
The task requires README, model-notes and steering to be current. After 9f74365/4198ca9:
- README says "greedy generation until the model's eos id or 64 tokens" and that the test covers "two turns..."; it omits the 1.1 repetition penalty, the first-sentence stop and /clear.
- model-notes section 9 says "greedy generation (cap 64...)" and has no mention of the new rules, CHAT_NOPEN/CHAT_NOSTOP or the history ring.
- project-context says "greedy generate up to 64 tokens or eos" and "bitnet and TriLM both match ref_engine". docs/size-report.md says "One real chat turn each matches ref_engine", which now holds only against the penalised, sentence-stopped simulation in tools/chat_test.py, not plain greedy ref_engine.
Consequence: a reader (or later session) is told chat is plain greedy and that replies equal ref_engine greedy, and cannot find /clear. Correction: update those four places to state the penalty, the stop rule, /clear, the build flags, and that chat tests compare with the simulation in chat_test.py; reword the size-report line accordingly. No code change needed.

## Waiver
The user said to treat the task as closed because the only blocker is docs. The verdict in review.json stays CHANGES_REQUESTED; the four docs listed in Blocker 1 are still stale.
