#!/usr/bin/env python3
"""Compare the DWC_* .equ lines in src/usbcdc.S with an independent DWC2 register table.

The table below is typed from the Synopsys DWC2 register map as listed in Linux hw.h (see
docs/usb-gadget-findings.md); it shares nothing with the assembly source.
Usage: usb_regcheck.py [src/usbcdc.S]. Exit 0 when every literal DWC_ constant matches."""
import re
import sys

TABLE = {
    "DWC_BASE": 0x3F980000,
    "DWC_GOTGCTL": 0x000, "DWC_GAHBCFG": 0x008, "DWC_GUSBCFG": 0x00C, "DWC_GRSTCTL": 0x010,
    "DWC_GINTSTS": 0x014, "DWC_GINTMSK": 0x018, "DWC_GRXSTSP": 0x020, "DWC_GRXFSIZ": 0x024,
    "DWC_GNPTXFSIZ": 0x028, "DWC_GSNPSID": 0x040, "DWC_GHWCFG3": 0x04C, "DWC_GHWCFG4": 0x050,
    "DWC_DIEPTXF1": 0x104, "DWC_DIEPTXF2": 0x108,
    "DWC_DCFG": 0x800, "DWC_DCTL": 0x804, "DWC_DSTS": 0x808, "DWC_DIEPMSK": 0x810,
    "DWC_DOEPMSK": 0x814, "DWC_DAINT": 0x818, "DWC_DAINTMSK": 0x81C,
    "DWC_DIEPCTL0": 0x900, "DWC_DIEPINT0": 0x908, "DWC_DIEPTSIZ0": 0x910,
    "DWC_DOEPCTL0": 0xB00, "DWC_DOEPINT0": 0xB08, "DWC_DOEPTSIZ0": 0xB10,
    "DWC_PCGCTL": 0xE00, "DWC_FIFO0": 0x1000, "DWC_EPSTRIDE": 0x20,
    "DWC_GOTGCTL_BVALOEN": 6, "DWC_GOTGCTL_BVALOVAL": 7, "DWC_GAHBCFG_GLBLINTR": 0,
    "DWC_GUSBCFG_PHYIF16": 3, "DWC_GUSBCFG_ULPI_UTMI": 4, "DWC_GUSBCFG_PHYSEL": 6,
    "DWC_GUSBCFG_TRDT_SHIFT": 10, "DWC_GUSBCFG_FHMOD": 29, "DWC_GUSBCFG_FDMOD": 30,
    "DWC_GRSTCTL_CSFTRST": 0, "DWC_GRSTCTL_RXFFLSH": 4, "DWC_GRSTCTL_TXFFLSH": 5,
    "DWC_GRSTCTL_TXFNUM_SHIFT": 6, "DWC_GRSTCTL_AHBIDLE": 31,
    "DWC_GINT_CURMOD": 0, "DWC_GINT_RXFLVL": 4, "DWC_GINT_USBSUSP": 11, "DWC_GINT_USBRST": 12,
    "DWC_GINT_ENUMDONE": 13, "DWC_GINT_IEPINT": 18, "DWC_GINT_OEPINT": 19, "DWC_GINT_WKUP": 31,
    "DWC_DCTL_SFTDISCON": 1, "DWC_GHWCFG4_DEDFIFO": 25,
    "DWC_EPCTL_USBACT": 15, "DWC_EPCTL_EPTYPE_SHIFT": 18, "DWC_EPCTL_STALL": 21,
    "DWC_EPCTL_TXFNUM_SHIFT": 22, "DWC_EPCTL_CNAK": 26, "DWC_EPCTL_SNAK": 27,
    "DWC_EPCTL_SETD0PID": 28, "DWC_EPCTL_EPDIS": 30, "DWC_EPCTL_EPENA": 31,
    "DWC_TSIZ_PKTCNT_SHIFT": 19, "DWC_DOEPTSIZ_SUPCNT_SHIFT": 29,
    "DWC_RXSTS_BCNT_SHIFT": 4, "DWC_RXSTS_PKTSTS_SHIFT": 17,
}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "src/usbcdc.S"
    found = {}
    for line in open(path):
        m = re.match(r"\s*\.equ\s+(DWC_\w+)\s*,\s*(0x[0-9A-Fa-f]+|\d+)\s*(//.*)?$", line)
        if m:
            found[m.group(1)] = int(m.group(2), 0)
    bad = 0
    for name, want in TABLE.items():
        if name not in found:
            print("FAIL regcheck: %s missing in %s" % (name, path))
            bad += 1
        elif found[name] != want:
            print("FAIL regcheck: %s = 0x%X, table says 0x%X" % (name, found[name], want))
            bad += 1
    for name in found:
        if name not in TABLE:
            print("FAIL regcheck: %s is not in the independent table" % name)
            bad += 1
    if bad == 0:
        print("regcheck: %d DWC2 constants match" % len(TABLE))
    return 1 if bad else 0


sys.exit(main())
