/*
  Paper scan data collector - NodeMCU ESP-32S V1.1 and GY-31 / TCS3200

  S2=P25, S3=P26, OUT=P27. SCAN connects P32 to GND when pressed.
  P33 -> 330 ohms -> status LED anode; cathode -> GND.
  On the GY-31, wire S0 to GND and S1 to 3V3 (2% frequency scaling).
  The module's LED-control pin stays open for the initial lamp check.

  Upload this sketch, close Arduino Serial Monitor, then run log_scans.py
  on the PC. Enter class, sheet ID, and color. Wait for Ready and press SCAN.
*/
#include <Arduino.h>

constexpr int S2_PIN = 25;
constexpr int S3_PIN = 26;
constexpr int OUT_PIN = 27;
constexpr int SCAN_PIN = 32;
constexpr int STATUS_PIN = 33;

constexpr int CHANNELS = 4;
constexpr int PULSES = 5;
constexpr unsigned long TIMEOUT_US = 60000;
constexpr unsigned long DEBOUNCE_MS = 30;

// Filter order: red, green, blue, clear.
const uint8_t S2_LEVEL[] = {LOW, HIGH, LOW, HIGH};
const uint8_t S3_LEVEL[] = {LOW, HIGH, HIGH, LOW};
const char* const CHANNEL[] = {"red", "green", "blue", "clear"};

int lastButton = HIGH;
int stableButton = HIGH;
unsigned long changedAt = 0;

bool readChannels(float hz[]) {
  for (int ch = 0; ch < CHANNELS; ++ch) {
    digitalWrite(S2_PIN, S2_LEVEL[ch]);
    digitalWrite(S3_PIN, S3_LEVEL[ch]);
    delay(10);
    unsigned long totalHigh = 0;
    for (int i = 0; i < PULSES; ++i) {
      unsigned long high = pulseIn(OUT_PIN, HIGH, TIMEOUT_US);
      if (high == 0) {
        Serial.printf("ERROR,No pulses on %s. Check light on the paper, OUT/P27, VCC, GND and S0/S1.\n",
                      CHANNEL[ch]);
        return false;
      }
      totalHigh += high;
    }
    // TCS3200 has a nominal 50% duty cycle. Frequency = 1 / (2 * high time).
    hz[ch] = 500000.0f * PULSES / totalHigh;
  }
  return true;
}

void captureScan() {
  // The logger keeps the class active at the start of the scan.
  Serial.println("SCAN_BEGIN");
  float hz[CHANNELS];
  digitalWrite(STATUS_PIN, HIGH);
  bool complete = readChannels(hz);
  digitalWrite(STATUS_PIN, LOW);

  if (complete) {
    Serial.printf("SCAN,%.1f,%.1f,%.1f,%.1f\n", hz[0], hz[1], hz[2], hz[3]);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(S2_PIN, OUTPUT);
  pinMode(S3_PIN, OUTPUT);
  digitalWrite(S2_PIN, LOW);
  digitalWrite(S3_PIN, LOW);
  pinMode(OUT_PIN, INPUT_PULLDOWN);
  pinMode(SCAN_PIN, INPUT_PULLUP);
  pinMode(STATUS_PIN, OUTPUT);
  digitalWrite(STATUS_PIN, LOW);
  lastButton = stableButton = digitalRead(SCAN_PIN);
  Serial.println("READY,Paper scan logger firmware");
}

void loop() {
  int reading = digitalRead(SCAN_PIN);
  if (reading != lastButton) {
    lastButton = reading;
    changedAt = millis();
  }
  if (reading != stableButton && millis() - changedAt >= DEBOUNCE_MS) {
    stableButton = reading;
    if (stableButton == LOW) captureScan();
  }
  delay(1);
}
