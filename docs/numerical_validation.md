## Numerical Data Validation Policy

The numerical validation constraints were established through an AI-assisted subject matter assessment considering the course dataset definitions, physical limitations, automotive operating conditions and historical data distributions.

The objective is to reject impossible or implausible measurements while retaining abnormal vehicle conditions that may provide useful evidence of impending mechanical failures.

The dataset consists of synthetic fleet data supplied by the course and represents pickup trucks, vans and box trucks.

### Telemetry Constraints

| Feature | Valid range (inclusive) | Rationale |
|---|---|---|
| odometer_km | 0–3,000,000 km | Negative accumulated mileage is invalid. The upper limit accommodates extensively used commercial vehicles. |
| km_today | 0–3,000 km | Negative travel distance is impossible. The upper limit corresponds to an average speed of 125 km/h over an entire 24-hour period, which is already generous for delivery vehicles. |
| engine_hours_today | 0–24 hours | Engine running time cannot exceed the duration of a day. |
| idle_min | 0–1,440 minutes | A day contains 1,440 minutes. |
| avg_speed_kmh | 0–160 km/h | Provides a generous daily average-speed limit for commercial delivery vehicles. |
| harsh_brake_count | 0–200 | Historical maximum was 24. The selected limit allows more than eight times the historical maximum while detecting extreme event-count corruption. |
| harsh_accel_count | 0–200 | Historical maximum was 19. The selected limit accommodates substantial variation in driving conditions. |
| max_engine_temp_c | -60–300°C | Accommodates extremely cold conditions and abnormal overheating measurements. Elevated temperatures may contain important predictive information. |
| min_oil_pressure_kpa | 0–2,000 kPa | A broad pressure range that retains zero-pressure readings potentially associated with lubrication failure. |
| min_battery_v | 0–60 V | Accommodates conventional 12 V and 24 V electrical systems and abnormal voltage readings. Assumes a low-voltage electrical system rather than a high-voltage traction battery. |
| min_tire_pressure_kpa | 0–1,200 kPa | Accommodates commercial tire pressures while retaining readings associated with underinflation and punctures. |
| fuel_l_per_100km | 0–1,000 L/100 km | Fuel consumption cannot be negative. The generous upper limit accommodates extreme consumption ratios while screening gross numerical corruption. |
| active_fault_codes | 0–100 | Historical maximum was six. The upper limit accommodates multiple simultaneous faults while rejecting implausibly large counts. |
| cargo_load_pct | 0–200% | Negative cargo load is invalid. Loads exceeding 100% are retained to accommodate possible overloading. Assumes the percentage is relative to rated capacity. |
| ambient_temp_c | -100–70°C | Covers extreme terrestrial environmental temperatures with a conservative buffer. |
| last_service_odometer_km | 0–3,000,000 km | Uses the same plausibility limits as the current odometer reading. |

### Repair Constraints

| Feature | Valid range (inclusive) | Rationale |
|---|---|---|
| cost_usd | 0–100,000 USD | Accommodates minor maintenance and major commercial vehicle repairs while screening extreme financial data corruption. |
| downtime_days | 0–365 days | Accommodates prolonged repairs and parts shortages while identifying unusually large downtime records for investigation. |

### Historical Evidence

The January–June 2025 historical dataset contains 25,759 raw telemetry records and 529 repair records.

The maximum observed harsh braking count was 24, the maximum harsh acceleration count was 19, and the maximum number of active fault codes was six.

The dataset guide describes telemetry at the vehicle-day level. Although the guide does not explicitly define the accumulation period of harsh driving event counts, their historical magnitudes support treating them as daily measurements rather than lifetime cumulative counters.

### Validation Requirements

- All nonmissing numerical values must be finite.
- Event counts must be nonnegative integers.
- Negative ambient temperatures are permitted.
- Abnormal but plausible measurements must not be removed solely because they indicate poor vehicle health.
- Records exceeding the selected plausibility constraints require investigation.
- Original source files must remain unchanged.

### Limitations and Assumptions

The selected finite bounds are project-specific engineering decisions and are not universally applicable automotive standards.

Some limits are derived directly from physical constraints, such as the number of hours or minutes in a day. Other limits are conservative screening assumptions informed by the fleet category and historical observations.

The constraints do not represent manufacturer-certified safe operating ranges. Passing validation does not establish that a vehicle is safe to operate.

### References
1. AI-assisted automotive and predictive maintenance subject matter assessment(CHATGPT).