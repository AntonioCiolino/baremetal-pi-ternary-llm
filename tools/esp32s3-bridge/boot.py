# Pass-through mode: the only USB serial port is the Pi console bridge
# (usb_cdc.data). The REPL port is off so the ESP32-S3's USB endpoints fit;
# the CIRCUITPY drive stays on. Delete this file to get the REPL back.
import usb_cdc
import usb_hid
import usb_midi

usb_hid.disable()
usb_midi.disable()
usb_cdc.enable(console=False, data=True)
