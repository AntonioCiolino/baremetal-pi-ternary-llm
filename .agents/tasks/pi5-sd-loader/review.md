# Pi 5 SD model loader: semantic review (commits e850043..d6bbaba vs 492d774)

**Verdict**: APPROVED

The change gives the Pi 5 kernel its own SDHCI driver, FAT32 reader, DTB-driven 2 MiB allocator and card loader. `/model NAME` now loads card models into RAM on demand, with LRU eviction. The initramfs bitnet stays pinned as boot default and as the fallback when the SD path fails. Evidence in FEAT-001..005 `findings` (not re-run): `make test-virt` green, `make test-sd` 64 PASS, slow `--real` 2 PASS. All of it is QEMU only, and every doc and steering entry says so.

Watch for: (1) the loader does not enforce the "piece < 2 GiB" rule, only the 2 MiB multiple (confirmed, non-blocking, the prep script writes 1 GiB pieces); (2) `/model` marks card-only models with `card M MiB` but never prints the word "resident" (confirmed, cosmetic); (3) duplicate item number 16 in the bring-up doc's unverified list (confirmed, nit).

## High-level view

Memory is now owned by a byte map with one byte per 2 MiB granule, built from the firmware DTB (`/memory`, `/reserved-memory`, memreserve, the DTB blob, the initrd range). Slot arenas and card models both come from it, which also removes the old latent risk of writing into firmware-reserved memory.

The SD path is PIO-only, with every wait under a `cntvct_el0` deadline. Capacity and block range are validated before any hardware access. FAT32 is the only filesystem, and anything that is not FAT32 is refused with a printed reason. The loader reads `/MODELS/STEM.BIN` plus `.B01`.. pieces into consecutive memory, checks the model header and maps the result read-only.

Eviction is limited to resident card slots that are not active and not the load target. Initramfs slots can never be evicted. Eviction happens only when free plus evictable bytes can hold the request, so a failed `/model` changes nothing.

<details>
<summary>Issues (3)</summary>

1. **No upper bound on piece size** — `card_scan` (loader.S ~l.258-282) checks that every non-last piece is a multiple of 2 MiB but accepts pieces of 2 GiB or more. Add a `< 2 GiB` check with the existing "bad piece size" message, or document that the limit is only enforced by the prep script. (confirmed, non-blocking)
2. **`/model` does not say "resident"** — resident models show `ctx=P/N`, card-only models show `card M MiB`. The two are distinguishable, but the docs say "resident or still on the card". Optionally print an explicit tag. (confirmed, cosmetic)
3. **Duplicate numbering in the unverified list** — hardware-bringup-pi5.md has two items numbered 16 (the FEAT-005 summary and the FEAT-002 SD driver entry). Renumber. (confirmed, nit)

</details>

<details>
<summary>Details</summary>

## Requirement check

Loading any size from SD: `fat_read` is bounded only by destination memory. `sd_read` takes a 64-bit LBA and chunks of 2048 blocks, and the 4 GiB FAT32 file limit is the only cap. Verified by the slow QEMU run with a 7B model (three pieces) and a 4B model (two pieces) resident together, with `/model` switching without reload.

Residency and LRU: `slot_evict_lru` picks the smallest `SX_TICK` among resident `SXF_CARD` slots that are not active and not `ld_target`. `card_load` evicts only when free plus evictable bytes suffice. `slot_arena_get` evicts only when the largest free extent is below `ctx*kv + ARENA_MIN`, and otherwise takes the largest extent and lets `engine_init` clamp the context. `no room for NAME` leaves the previous slot active.

Pinned boot default and fallback: initramfs slots do not carry `SXF_CARD`, so they are never evictable. `card_boot` prints `SD: init failed rc N` (silent for rc 1 on virt) and the initramfs path continues unchanged. The no-card case is a test case in `--loader`.

FAT32 only: `fat_mount` accepts only MBR types 0x0B/0x0C and uses the cluster count (>= 65525) and BPB checks. Anything else prints `fat: not FAT32`. There is no FAT16 code, and the `--fat` group has FAT16 and bad-BPB negative images. Names are 8.3 only, with LFN and deleted entries skipped.

DTB memory map: reserved ranges come from the DTB and are honoured. A mutation (`MEM_MUTATE`) shows the tests detect ignoring them. With no DTB (QEMU virt) the kernel reserves nothing beyond its own image and the model chain. That is expected, and the Pi firmware does pass one.

SD driver bounds: `sd_wait` uses a `cntvct_el0` deadline for every poll (reset 100 ms, cmd 200, busy 500, ACMD41 1000). Command retries are limited to 3 tries per chunk. `sd_read` rejects out-of-range requests (rc 10) before touching hardware, and the CSD is decoded for v1 and v2 (rc 12 otherwise). Two mutations (no capacity check, byte reversal) are detected.

zero2w untouched: `git diff --stat 492d774 HEAD -- zero2w` is empty. The diff touches `pi5/`, `.kiro/steering/project-context.md` and `.agents/tasks/pi5-sd-loader/` only.

Docs and steering: hardware-bringup-pi5.md has the "SD model loader" section and unverified items 15-17, README and commands.md/testing-notes.md are updated, and project-context.md has a paragraph that states "NOTHING verified on a Pi 5". No hardware claim appears anywhere. Wording such as "Firmware loading only a 221 MB initramfs file is the measured part" refers to the earlier 2026-11-29 measurement.

## Piece-size rule

The plan (decision 10) says each piece must be under 2 GiB and a multiple of 2 MiB except the last. The multiple-of-2-MiB part is enforced. The size cap is not. A 2 GiB or larger piece would load, since `fat_read` takes a 32-bit size and the FAT32 limit is 4 GiB. The prep script uses `PIECE=1073741824`, so the card the user gets satisfies the rule. Nothing is broken, but the guard that the requirement implies is missing.

## Test coverage

Covered: the allocator and DTB edge cases (12 DTB shapes), SD init on the adopt and full paths with 256 MiB and 4 GiB images, no card and no controller, FAT scenarios (fragmentation, directory spanning, LFN, damaged chains, FAT16 rejected), split and unsplit loads, a missing piece, padded files, eviction and an 8 GiB real run.

Not tested: the real write path of `prep-sd-pi5-card.sh` (only `--dry-run` with a faked diskutil), and `sd_diag` (not wired to a command). Both are stated in the findings and docs.

## Hardware

Nothing is measured on a Pi 5. The unverified list covers the controller base, adopt versus full init, 1.8 V state, clock quirks, PIO speed and firmware reservations.

</details>

<details>
<summary>File map</summary>

Full diff: `git diff 492d774 HEAD`.

- pi5/src/sdhci.S: PIO SDHCI driver with deadline waits
- pi5/src/fat32.S: FAT32-only reader
- pi5/src/loader.S: `/MODELS` scan, piece-wise load, progress
- pi5/src/memmap.S, fdt.S: DTB memory map and 2 MiB allocator, `/mem`
- pi5/src/chat.S: slot states, on-demand `/model`, LRU eviction
- pi5/src/mmu.S, engine.S, model.inc, platform.inc, main.S: RO/RW remap, arena end, constants, test hooks
- pi5/src/*test.S, tests/run-sdtests.sh, tools/*: QEMU test kernels and tooling
- pi5/scripts/prep-sd-pi5-card.sh: card prep with 1 GiB pieces
- pi5/docs, README, Makefile, .kiro/steering/project-context.md: docs and steering

</details>
