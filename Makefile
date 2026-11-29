# Bare-metal AArch64 build -> $(BUILD)/kernel8.img
# Uses aarch64-none-elf-gcc if present, otherwise clang + ld.lld + llvm-objcopy.
# PLATFORM=zero2w (default, Pi Zero 2 W, BUILD=build) | pi5 (Raspberry Pi 5, BUILD=build-pi5)
#          | virt (the Pi 5 code on QEMU virt + cortex-a76, the test target, BUILD=build-virt)
PLATFORM ?= zero2w
ifeq ($(PLATFORM),zero2w)
  CPU        := cortex-a53
  PLAT_FLAGS :=
  RAM_BASE   := 0
  BUILD      ?= build
else ifeq ($(PLATFORM),pi5)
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
  $(error PLATFORM must be zero2w, pi5 or virt)
endif
BUILD ?= build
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

test: all
	tests/run-selftest.sh
test-faults:
	tests/run-faulttests.sh
test-model:
	tests/run-modeltests.sh
test-llm:
	tests/run-llmtests.sh
test-llm-real:
	tests/run-llmtests.sh --slow
# The four suites on the Pi 5 code under QEMU virt (cortex-a76).
test-virt:
	PLATFORM=virt tests/run-selftest.sh
	PLATFORM=virt tests/run-faulttests.sh
	PLATFORM=virt tests/run-modeltests.sh
	PLATFORM=virt tests/run-llmtests.sh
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

.PHONY: all print-consts test-virt run debug test test-faults test-model test-llm test-llm-real clean
