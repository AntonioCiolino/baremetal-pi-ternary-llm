// Model file contract, shared by model.S, modelblob.S and mmu.S.
//
// Delivery, chosen at build time:
//   default          the firmware loads the model file at MODEL_BASE. boot/config.txt has
//                    "initramfs model.bin 0x00800000" (no "=" in that line).
//   -DMODEL_LINKED   modelblob.S .incbin's MODEL_FILE into the .model section, which
//                    link.ld puts on a 2MB boundary.
// Either way the file starts with this 64-byte little-endian header:
//    0  u64  magic "TERNLLM\0"
//    8  u32  version (MODEL_VERSION)
//   12  u32  header size (MODEL_HDR_SIZE)
//   16  u64  total file size in bytes, header included
//   24  ...  reserved, zero (the tensor table is defined with the model layer)
// MODEL_BASE is 2MB aligned and sits above the kernel, .bss, stack and guard arena
// (0x80000 to 0x600000). MODEL_MAX is the most mmu.S will map read-only there.
// Everything above MODEL_BASE + MODEL_MAX up to RAM_END is read-write heap.
.equ MODEL_BASE,     0x00800000
.equ MODEL_MAX,      0x10000000
.equ MODEL_VERSION,  1
.equ MODEL_HDR_SIZE, 64
.equ MODEL_MAGIC,    0x004D4C4C4E524554
