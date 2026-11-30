# Bare-metal AArch64 build -> $(BUILD)/kernel8.img
# Uses aarch64-none-elf-gcc if present, otherwise clang + ld.lld + llvm-objcopy.
# PLATFORM=pi5 (default: the Raspberry Pi 5 SD-card kernel, BUILD=build-pi5)
#          | virt (the same code on QEMU virt + cortex-a76, the test target, BUILD=build-virt)
# The test targets always use virt. The Pi Zero 2 W lives in ../zero2w.
PLATFORM ?= pi5
ifeq ($(PLATFORM),pi5)
  CPU        := cortex-a76
  PLAT_FLAGS := -DPLAT_PI5
  RAM_BASE   := 0
  BUILD      ?= build-pi5
else ifeq ($(PLATFORM),virt)
  CPU        := cortex-a76
  PLAT_FLAGS := -DPLAT_VIRT
  RAM_BASE   := 0x40000000
  BUILD      ?= build-virt
else
  $(error PLATFORM must be pi5 or virt)
endif
SRCS  := $(wildcard src/*.S)
OBJS  := $(patsubst src/%.S,$(BUILD)/%.o,$(SRCS))
LDS   := linker/link.ld

ifneq ($(shell command -v aarch64-none-elf-gcc 2>/dev/null),)
  CC      := aarch64-none-elf-gcc
  CFLAGS  := -mcpu=$(CPU) -ffreestanding -nostdlib
  LD      := aarch64-none-elf-ld
  OBJCOPY := aarch64-none-elf-objcopy
else
  # Homebrew's llvm and lld are keg-only and not on PATH by default. Add them if found.
  BREW_DIRS := $(foreach f,llvm lld,$(shell brew --prefix $(f) 2>/dev/null))
  ifneq ($(strip $(BREW_DIRS)),)
    export PATH := $(subst $(eval) ,:,$(strip $(addsuffix /bin,$(BREW_DIRS)))):$(PATH)
  endif
  CC      := clang
  CFLAGS  := --target=aarch64-none-elf -mcpu=$(CPU) -ffreestanding -nostdlib
  LD      := ld.lld
  OBJCOPY := llvm-objcopy
endif

# HDR=off: no header UART console (src/hdruart.S, same as EXTRA_CFLAGS=-DHDR_OFF).
ifeq ($(HDR),off)
  PLAT_FLAGS += -DHDR_OFF
endif
CFLAGS += $(PLAT_FLAGS) $(EXTRA_CFLAGS)
all: $(BUILD)/kernel8.img

$(BUILD)/%.o: src/%.S $(wildcard src/*.inc) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/kernel8.elf: $(OBJS) $(LDS)
	$(LD) -nostdlib --defsym=RAM_BASE=$(RAM_BASE) -T $(LDS) -Map=$(BUILD)/kernel8.map $(OBJS) -o $@

$(BUILD)/kernel8.img: $(BUILD)/kernel8.elf
	$(OBJCOPY) -O binary $< $@

$(BUILD):
	mkdir -p $@

# Tests: the four suites on QEMU virt (cortex-a76, 4 cores, 8 GB); QEMU has no raspi5 machine.
test:
	PLATFORM=virt tests/run-selftest.sh
test-faults:
	PLATFORM=virt tests/run-faulttests.sh
test-model:
	PLATFORM=virt tests/run-modeltests.sh
test-llm:
	PLATFORM=virt tests/run-llmtests.sh
test-llm-real:
	PLATFORM=virt tests/run-llmtests.sh --slow
test-hdr:
	PLATFORM=virt tests/run-hdrtests.sh
test-sd:
	PLATFORM=virt tests/run-sdtests.sh
test-virt: test test-faults test-model test-llm test-hdr test-sd
# Platform addresses as shell assignments (from src/platform.inc via linker/consts.S).
print-consts:
	@mkdir -p $(BUILD)
	@$(CC) $(CFLAGS) -c linker/consts.S -o $(BUILD)/consts.o
	@llvm-nm $(BUILD)/consts.o | awk '{printf "%s=0x%s\n", $$3, $$1}'

run: all
	scripts/run-qemu.sh

debug: all
	scripts/debug-gdb.sh

clean:
	rm -f $(BUILD)/*.o $(BUILD)/*.elf $(BUILD)/*.img $(BUILD)/*.map

.PHONY: all print-consts test-sd test-virt test-hdr run test test-faults test-model test-llm test-llm-real clean
