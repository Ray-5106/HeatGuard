# HeatGuard / CPDM-HopKAN Wearable — Wiring Guide (v2)

_Last updated: 2026-07-18. Companion to `heatguard_firmware_v2.ino` and `HARDWARE_PLAN.md`._
_Research prototype / data logger. NOT a medical device. See safety note at bottom._

## Board: ESP32-S3 (DevKitC-1 or equivalent)
The S3 is chosen for the vector ops needed for a later on-device NN (v2 stretch). Any ESP32
works for v1 (host-side inference); if you use a plain ESP32-WROOM, change `PIN_SDA/PIN_SCL`
to 21/22 and `PIN_EDA_ADC` to 34 in the firmware.

## Shared I2C bus
All digital sensors sit on one I2C bus. Each has a unique 7-bit address — no conflicts.

| Sensor | Function | I2C addr (7-bit) | Firmware object |
|---|---|---|---|
| MAX30102 | PPG / HR / HRV (IR + red) | `0x57` | `ppg` (MAX30105 lib) |
| MAX30205 | Skin temperature | `0x48` (A0–A2 → GND) | direct register read |
| SHT31 | Ambient temp + humidity | `0x44` (ADDR → GND) | `sht` |
| MPU-6050 | 3-axis accel (+gyro) | `0x68` (AD0 → GND) | `mpu` |

> Run an I2C scanner sketch first (see `BENCH_TEST_PROTOCOL.md` step 1) and confirm you see
> `0x44, 0x48, 0x57, 0x68`. If MAX30205 collides with anything, strap its A0/A1/A2 to pick a
> different address in 0x48–0x4F and update `ADDR_MAX30205`.

## Connection table

### Power rails
| Rail | Feeds |
|---|---|
| 3V3 (from ESP32-S3 regulator, or LiPo→3.3 V boost/LDO) | MAX30102 VIN, MAX30205 VDD, SHT31 VIN, MPU-6050 VCC, GSR VCC |
| GND (common) | every sensor GND, LiPo −, transistor emitter |

### I2C signal lines (to every digital sensor)
| ESP32-S3 pin | Net | Notes |
|---|---|---|
| GPIO8 (SDA) | I2C SDA | one 4.7 kΩ pull-up to 3V3 for the whole bus |
| GPIO9 (SCL) | I2C SCL | one 4.7 kΩ pull-up to 3V3 for the whole bus |

Most breakout boards include pull-ups; if several are stacked, remove extras so the bus sees
~2–4.7 kΩ total, not the parallel sum.

### EDA / GSR (analog)
| From | To ESP32-S3 | Notes |
|---|---|---|
| GSR module SIG (analog out) | GPIO4 (ADC1_CH3) | ADC1 only — ADC2 is unusable when Wi-Fi/BLE is on |
| GSR VCC / GND | 3V3 / GND | 2 dry Ag/AgCl electrodes on fingers or wrist |

### Haptic alert (output)
| From | To | Notes |
|---|---|---|
| GPIO5 | NPN base via 1 kΩ | 2N2222/2N3904; motor between 3V3 and collector |
| Motor + flyback diode | across motor | 1N4148 cathode → 3V3 (protects the transistor) |

### PPG placement
MAX30102 sits skin-side against the wrist (or a fingertip clip for cleaner HR). Shield from
ambient light. Firm, consistent contact matters more than anything for HRV quality.

## Sampling rates (must match the model's expectations)
PPG/BVP 64 Hz · ACC 32 Hz · EDA 4 Hz · skin+ambient temp 1 Hz — set in the firmware periods.
Host then builds 60 s windows / 10 s stride → 25 V2 features → len-6 causal sequences.

## Reuse the existing schematic figure
`HeatGuard_diagram_wiring.png` (repo root) is the block schematic — annotate it with the
addresses/pins above for the paper's hardware figure rather than drawing a new one.

## Safety / electrical (non-negotiable)
Skin-contact electrodes must be isolated and low-current. Run the whole thing from the LiPo
(floating), never from a mains-tethered USB supply while electrodes are on skin. Prototype
only, no induced heat strain, IRB approval before any human data beyond the builder's own
safe, at-rest self-test.
