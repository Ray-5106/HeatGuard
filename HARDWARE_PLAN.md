# HeatGuard/CPDM-HopKAN Wearable — Hardware Plan & Firmware (research prototype)

## >>> BUILD PACKAGE DELIVERED (2026-07-18) — ready to physically build <<<
Everything buildable is now in `hardware/`:
- `heatguard_firmware_v2.ino` — real I2C drivers (MAX30102 PPG, MAX30205 skin temp, SHT31
  ambient T/RH, MPU-6050 accel, GSR ADC) + live I2C-probe presence detection (mid-session
  unplug flips the `present` flag every 2 s). Same CSV contract as v1.
- `WIRING_GUIDE.md` — pin-by-pin table, I2C address map (0x44/0x48/0x57/0x68), pull-ups, EDA
  on GPIO4 (ADC1), haptic on GPIO5 via NPN+flyback.
- `BOM_order_list.csv` — orderable parts, qty, ~$86 total, library per part.
- `BENCH_TEST_PROTOCOL.md` — I2C scan → per-sensor sanity → timed multi-rate logging →
  latency → battery → EDA-dropout demo (ties to the B6 abstention result) → IRB self-log.
- `host_logger.py` — serial→CSV capture with measured-Hz + dropout report. **Self-test PASSED**
  (PPG≈64/ACC≈32/EDA≈4/TMP≈1 Hz, dropout detection works, 0 parse errors).
**NEXT (physical, Ray):** order parts → I2C scan → flash v2 → run bench protocol → capture
evidence (rate table, latency, battery, dropout trace, photo) for the paper hardware section.
Still gated on real skin data: IRB approval before anything beyond a safe at-rest self-test.

---

Last updated: 2026-07-12. **Framed as a research screening prototype and data logger, NOT a medical
device.** No heat-to-symptom human exposure. Any human data collection needs IRB/ethics approval and
a safe, supervised, stop-early protocol.

## Purpose
Reduce CPDM-HopKAN to practice on-wrist: log HR/PPG, EDA, skin temperature, ambient temperature +
humidity, and motion; stream to a host for inference (or run a quantized model on-device later);
demonstrate latency, battery, sensor-dropout handling, and an alert/abstain UX.

## Bill of materials (indicative; substitute equivalents)
| Function | Part | Notes |
|---|---|---|
| MCU + BLE/Wi-Fi | ESP32 (e.g., ESP32-WROOM / ESP32-S3) | S3 has vector ops for later on-device NN |
| PPG / HR | MAX30102 (I2C) | red/IR PPG → HR, HRV(IBI); wrist/finger |
| EDA / GSR | Grove GSR v1.2 or DIY Ag/AgCl + op-amp (ADC) | 2 dry electrodes; 4 Hz+ |
| Skin temperature | MAX30205 or MLX90632 (I2C) | body-temp accurate |
| Ambient T + humidity | SHT31 or DHT22 (I2C/1-wire) | environmental context |
| Motion | MPU-6050 / LSM6DS3 (I2C) | 3-axis accel (+gyro) for motion/quality gate |
| Power | 3.7V LiPo + TP4056 charger + boost | log runtime for battery claim |
| Optional display/haptic | 0.96" OLED (I2C) + vibration motor | alert/abstain UX |

## Wiring (I2C bus)
- Shared I2C: MAX30102, MAX30205/MLX90632, SHT31, MPU-6050 on SDA/SCL (unique addresses).
- EDA analog → ESP32 ADC pin (e.g., GPIO34). Vibration motor via transistor/GPIO. OLED on I2C.
- (Reuse/adapt the existing `HeatGuard_diagram_wiring.png` as the schematic figure.)

## Sampling design (match the model's expectations)
- PPG/BVP: 64 Hz (HR, IBI, HRV). EDA: 4 Hz. Skin/ambient temp: 1–4 Hz. Accel: 32 Hz.
- On host (or ESP32-S3 later): 60-second windows, 10-second stride; compute the same 25 V2 features
  (NeuroKit2 offline / lightweight on-device DSP), build length-6 causal sequences, run CPDM-HopKAN.
- Onboarding: first ~5 min of confirmed rest = personal-memory calibration; embargo the overlap.

## Firmware
- `heatguard_firmware_esp32.ino` — logger + JSON/CSV streaming over serial + BLE stub. Timestamped
  multi-rate sampling, sensor-present detection (for the dropout/quality gate), and an alert/abstain
  hook. Inference runs on the paired host in v1; on-device TFLite-Micro/ESP-DL is a v2 stretch.

## Milestones
1. Bench bring-up: each sensor reads sane values (serial plotter).
2. Timed multi-rate logging to CSV on host; verify rates + no dropout.
3. Feature/inference on host from the live stream; measure end-to-end latency.
4. Battery-life log; sensor-dropout demo (unplug EDA → model abstains/degrades gracefully).
5. (IRB permitting) small safe self-logging session at rest + light activity — NO heat stress.

## Safety / ethics (non-negotiable)
Prototype only; not for diagnosis. No induced heat strain on humans. Electrical safety for skin-
contact electrodes (isolated, low current). IRB approval before any human data beyond the builder's
own safe, at-rest self-test.
