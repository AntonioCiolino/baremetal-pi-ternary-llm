// USB serial <-> UART bridge for talking to the bare-metal Pi Zero 2 W from a Mac.
// ESP32-C6 (Arduino core 3.x). Board settings: "USB CDC On Boot: Enabled", so `Serial` is the
// USB-C port the Mac sees (/dev/cu.usbmodem*), and `Serial1` is a hardware UART on two GPIOs.
//
// Wiring (3.3 V on both sides, no level shifter, do NOT connect 5V or 3V3 between the boards;
// the Pi has its own power supply):
//   ESP32-C6 GND        -> Pi pin 6  (GND)
//   ESP32-C6 PI_TX_PIN  -> Pi pin 10 (GPIO15, Pi RX)
//   ESP32-C6 PI_RX_PIN  -> Pi pin 8  (GPIO14, Pi TX)
// The default pins below are GPIO16/GPIO17 (the C6's default UART0 pins on most dev boards).
// Change them if your board labels other pins.
//
// On the Mac: `screen /dev/cu.usbmodem* 115200` (quit: Ctrl-A then K), or any WebSerial page.
// The built-in LED (if LED_BUILTIN is defined) blinks on traffic from the Pi.

#define PI_BAUD    115200
#define PI_TX_PIN  16
#define PI_RX_PIN  17

void setup() {
  Serial.begin(PI_BAUD);                                   // USB CDC (baud is ignored by USB)
  Serial1.begin(PI_BAUD, SERIAL_8N1, PI_RX_PIN, PI_TX_PIN);  // to the Pi's PL011
#ifdef LED_BUILTIN
  pinMode(LED_BUILTIN, OUTPUT);
#endif
}

void loop() {
  uint8_t buf[128];
  size_t n = Serial1.available();
  if (n) {
    if (n > sizeof(buf)) n = sizeof(buf);
    n = Serial1.readBytes(buf, n);
    Serial.write(buf, n);
#ifdef LED_BUILTIN
    digitalWrite(LED_BUILTIN, !digitalRead(LED_BUILTIN));
#endif
  }
  n = Serial.available();
  if (n) {
    if (n > sizeof(buf)) n = sizeof(buf);
    n = Serial.readBytes(buf, n);
    Serial1.write(buf, n);
  }
}
