/*
 * CPDM-HopKAN wearable — ESP32-S3 multi-rate physiological logger (research prototype)  v2
 * =========================================================================================
 * NOT a medical device. No induced heat exposure. IRB approval required for any human data
 * beyond the builder's own safe, at-rest self-test. See HARDWARE_PLAN.md safety section.
 *
 * Streams timestamped CSV over Serial (115200). Multi-rate sampling:
 *   PPG/BVP 64 Hz, ACC 32 Hz, EDA 4 Hz, skin+ambient temp 1 Hz.
 * Emits a per-sensor "present" flag (from live I2C probe) so the model's quality/dropout
 * gate can react to a sensor being unplugged mid-session.
 *
 * v2 vs v1: real I2C drivers replace the read_* stubs, presence flags come from an actual
 * I2C address probe in detect_sensors(), and PPG is read from the MAX3010x FIFO.
 *
 * Host pipeline: collect CSV -> 60 s / 10 s windows -> 25 V2 features -> len-6 causal
 * sequences -> cpdm_hopkan_v3 inference -> ALERT / ABSTAIN command back over serial.
 *
 * ---- Required Arduino libraries (Library Manager) ----
 *   SparkFun MAX3010x Pulse and Proximity Sensor Library   (MAX30102 PPG/HR)
 *   Adafruit MAX31865 ... NO — use: SparkFun MAX30205, or Adafruit MLX90632 if substituted
 *   Adafruit SHT31 Library                                 (ambient T + RH)
 *   Adafruit MPU6050 + Adafruit Unified Sensor             (3-axis accel)
 *   Wire (built-in)
 * If you substitute a sensor, swap the matching driver + read_* body only; the emit()
 * CSV contract and the host parser do not change.
 */

#include <Arduino.h>
#include <Wire.h>
#include "MAX30105.h"        // SparkFun MAX3010x lib also drives the MAX30102
#include "Adafruit_SHT31.h"
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

// ---- pin / addr config (edit for your board) ----
const int PIN_EDA_ADC = 4;      // GSR analog (ESP32-S3 ADC1 channel; GPIO4 = ADC1_CH3)
const int PIN_VIBRATE = 5;      // haptic alert (through NPN transistor + flyback diode)
const int PIN_SDA      = 8;     // ESP32-S3 default I2C SDA
const int PIN_SCL      = 9;     // ESP32-S3 default I2C SCL

// I2C 7-bit addresses (see WIRING_GUIDE.md)
const uint8_t ADDR_MAX3010x = 0x57;  // PPG
const uint8_t ADDR_MAX30205 = 0x48;  // skin temp (A0..A2 = GND -> 0x48)
const uint8_t ADDR_SHT31    = 0x44;  // ambient T/RH (ADDR pin low)
const uint8_t ADDR_MPU6050  = 0x68;  // accel (AD0 low)

// ---- sample periods (micros) ----
const uint32_t T_PPG = 1000000UL / 64;   // 64 Hz
const uint32_t T_ACC = 1000000UL / 32;   // 32 Hz
const uint32_t T_EDA = 1000000UL / 4;    // 4 Hz
const uint32_t T_TMP = 1000000UL / 1;    // 1 Hz
uint32_t last_ppg=0,last_acc=0,last_eda=0,last_tmp=0;

// ---- sensor presence flags (set by live I2C probe in detect_sensors) ----
bool have_ppg=false, have_acc=false, have_temp=false, have_amb=false;
// EDA is analog (no I2C ack); treated present if the ADC pin reads in a plausible band.
bool have_eda=false;

// ---- driver objects ----
MAX30105        ppg;
Adafruit_SHT31  sht = Adafruit_SHT31();
Adafruit_MPU6050 mpu;

// ===== helpers =====
bool i2c_present(uint8_t addr) {
  Wire.beginTransmission(addr);
  return (Wire.endTransmission() == 0);
}

// MAX30205: read 16-bit temperature register 0x00, 0.00390625 degC/LSB
float read_skin_temp() {
  if (!have_temp) return NAN;
  Wire.beginTransmission(ADDR_MAX30205);
  Wire.write(0x00);
  if (Wire.endTransmission(false) != 0) return NAN;
  if (Wire.requestFrom((int)ADDR_MAX30205, 2) != 2) return NAN;
  int16_t raw = (Wire.read() << 8) | Wire.read();
  return raw * 0.00390625f;
}

float read_bvp() {
  if (!have_ppg) return NAN;
  return (float) ppg.getIR();   // IR channel = BVP surrogate; HR/HRV computed on host
}

void read_acc(float &x, float &y, float &z) {
  if (!have_acc) { x = y = z = NAN; return; }
  sensors_event_t a, g, t;
  mpu.getEvent(&a, &g, &t);
  x = a.acceleration.x; y = a.acceleration.y; z = a.acceleration.z;  // m/s^2
}

float read_eda() {
  // GSR volts across the divider. Real EDA in microsiemens is derived on host from the
  // known bridge resistors; here we log raw volts + presence.
  float v = analogRead(PIN_EDA_ADC) * (3.3f / 4095.0f);
  have_eda = (v > 0.02f && v < 3.28f);   // rails => electrodes off / shorted
  return v;
}

float read_amb_temp()  { return have_amb ? sht.readTemperature() : NAN; }
float read_amb_humid() { return have_amb ? sht.readHumidity()    : NAN; }

void detect_sensors() {
  have_ppg  = i2c_present(ADDR_MAX3010x);
  have_temp = i2c_present(ADDR_MAX30205);
  have_amb  = i2c_present(ADDR_SHT31);
  have_acc  = i2c_present(ADDR_MPU6050);

  if (have_ppg) {
    ppg.begin(Wire, I2C_SPEED_FAST);
    // 0x1F ~6.4mA, sampleAvg 4, mode 2 (red+IR), 400 Hz ADC, 411us pulse, 4096 range
    ppg.setup(0x1F, 4, 2, 400, 411, 4096);
    ppg.setPulseAmplitudeRed(0x0A);
    ppg.setPulseAmplitudeIR(0x1F);
  }
  if (have_amb)  sht.begin(ADDR_SHT31);
  if (have_acc) {
    mpu.begin(ADDR_MPU6050);
    mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
    mpu.setGyroRange(MPU6050_RANGE_500_DEG);
    mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_VIBRATE, OUTPUT); digitalWrite(PIN_VIBRATE, LOW);
  analogReadResolution(12);
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(400000);
  detect_sensors();
  // CSV header: t_ms,stream,v1,v2,v3,present
  Serial.println("t_ms,stream,v1,v2,v3,present");
  // one-line boot manifest for the host log (prefixed # so the parser skips it)
  Serial.print("# boot ppg="); Serial.print(have_ppg);
  Serial.print(" temp=");      Serial.print(have_temp);
  Serial.print(" amb=");       Serial.print(have_amb);
  Serial.print(" acc=");       Serial.print(have_acc);
  Serial.println();
}

void emit(const char* stream, float a, float b, float c, bool present) {
  Serial.print(millis());        Serial.print(',');
  Serial.print(stream);          Serial.print(',');
  Serial.print(a,4);             Serial.print(',');
  Serial.print(b,4);             Serial.print(',');
  Serial.print(c,4);             Serial.print(',');
  Serial.println(present ? 1 : 0);
}

// Host sends "ALERT\n" / "ABSTAIN\n" back over serial to drive the UX.
void poll_host_commands() {
  if (!Serial.available()) return;
  String s = Serial.readStringUntil('\n');
  if (s.startsWith("ALERT")) {
    digitalWrite(PIN_VIBRATE, HIGH); delay(400); digitalWrite(PIN_VIBRATE, LOW);
  } else if (s.startsWith("ABSTAIN")) {
    for (int i=0;i<2;i++){ digitalWrite(PIN_VIBRATE,HIGH); delay(80);
                           digitalWrite(PIN_VIBRATE,LOW);  delay(80); }
  }
}

// periodic re-probe so a mid-session unplug flips the present flag (every ~2 s)
uint32_t last_probe = 0;
void loop() {
  uint32_t now = micros();
  if (now - last_ppg >= T_PPG) { last_ppg = now; emit("PPG", read_bvp(), NAN, NAN, have_ppg); }
  if (now - last_acc >= T_ACC) { last_acc = now; float x,y,z; read_acc(x,y,z); emit("ACC", x,y,z, have_acc); }
  if (now - last_eda >= T_EDA) { last_eda = now; float v = read_eda(); emit("EDA", v, NAN, NAN, have_eda); }
  if (now - last_tmp >= T_TMP) { last_tmp = now; emit("TMP", read_skin_temp(), read_amb_temp(), read_amb_humid(), have_temp || have_amb); }
  if (millis() - last_probe >= 2000) { last_probe = millis();
    have_ppg  = i2c_present(ADDR_MAX3010x);
    have_temp = i2c_present(ADDR_MAX30205);
    have_amb  = i2c_present(ADDR_SHT31);
    have_acc  = i2c_present(ADDR_MPU6050);
  }
  poll_host_commands();
}
