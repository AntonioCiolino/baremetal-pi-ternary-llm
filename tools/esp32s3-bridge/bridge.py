# USB <-> UART bridge for Pi Zero 2 W console bring-up.
# XIAO ESP32-S3: TX (D6/GPIO43) -> Pi pin 10 (GPIO15 RX)
#                RX (D7/GPIO44) <- Pi pin 8  (GPIO14 TX)
#                GND            -- Pi pin 6
# 3.3 V logic, 115200 8N1. Needs boot.py (usb_cdc.data).
import board
import busio
import usb_cdc

uart = busio.UART(board.TX, board.RX, baudrate=115200, timeout=0)
host = usb_cdc.data
host.timeout = 0
host.write_timeout = 0

while True:
    n = uart.in_waiting
    if n:
        data = uart.read(n)
        if data:
            host.write(data)
    n = host.in_waiting
    if n:
        data = host.read(n)
        if data:
            uart.write(data)
