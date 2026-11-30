# Bare-metal AArch64 build for Raspberry Pi Zero 2 W -> build/kernel8.img
# Uses aarch64-none-elf-gcc if present, otherwise clang + ld.lld + llvm-objcopy.

BUILD ?= build
SRCS  := $(wildcard src/*.S)
OBJS  := $(patsubst src/%.S,$(BUILD)/%.o,$(SRCS))
LDS   := linker/link.ld

ifneq ($(shell command -v aarch64-none-elf-gcc 2>/dev/null),)
  CC      := aarch64-none-elf-gcc
  CFLAGS  := -mcpu=cortex-a53 -ffreestanding -nostdlib
  LD      := aarch64-none-elf-ld
  OBJCOPY := aarch64-none-elf-objcopy
else
  # Homebrew's llvm and lld are keg-only and not on PATH by default. Add them if found.
  BREW_DIRS := $(foreach f,llvm lld,$(shell brew --prefix $(f) 2>/dev/null))
  ifneq ($(strip $(BREW_DIRS)),)
    export PATH := $(subst $(eval) ,:,$(strip $(addsuffix /bin,$(BREW_DIRS)))):$(PATH)
  endif
  CC      := clang
  CFLAGS  := --target=aarch64-none-elf -mcpu=cortex-a53 -ffreestanding -nostdlib
  LD      := ld.lld
  OBJCOPY := llvm-objcopy
endif

CFLAGS += $(EXTRA_CFLAGS) -I$(BUILD)
# Version string printed at boot and by /version: VERSION file + git commit (+ "-dirty" when zero2w/ has uncommitted changes) + build time.
# $(BUILD)/version.inc is rewritten only when the text changes (minute resolution).
VERSION_STR := zero2w $(shell cat VERSION 2>/dev/null || echo 0.0.0) git $(shell git rev-parse --short=7 HEAD 2>/dev/null || echo unknown)$(shell git diff --quiet HEAD -- . 2>/dev/null || echo -dirty) built $(shell date '+%Y-%m-%d %H:%M')
all: $(BUILD)/kernel8.img

$(BUILD)/version.inc: FORCE | $(BUILD)
	@printf '.asciz "%s"\n' "$(VERSION_STR)" > $@.tmp; cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@
FORCE:
$(BUILD)/main.o $(BUILD)/helper.o: $(BUILD)/version.inc
$(BUILD)/%.o: src/%.S $(wildcard src/*.inc) | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/kernel8.elf: $(OBJS) $(LDS)
	$(LD) -nostdlib -T $(LDS) -Map=$(BUILD)/kernel8.map $(OBJS) -o $@

$(BUILD)/kernel8.img: $(BUILD)/kernel8.elf
	$(OBJCOPY) -O binary $< $@

$(BUILD):
	mkdir -p $@

test: all
	tests/run-selftest.sh
test-faults:
	tests/run-faulttests.sh
test-sboot:
	tests/run-sboottests.sh
test-usb:
	tests/run-usbtests.sh
test-model:
	tests/run-modeltests.sh
test-llm:
	tests/run-llmtests.sh
test-llm-real:
	tests/run-llmtests.sh --slow

run: all
	scripts/run-qemu.sh

debug: all
	scripts/debug-gdb.sh

clean:
	rm -f $(BUILD)/*.o $(BUILD)/*.elf $(BUILD)/*.img $(BUILD)/*.map

.PHONY: all run debug test test-faults test-model test-llm test-llm-real clean test-sboot test-usb
