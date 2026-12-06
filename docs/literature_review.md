# Literature review: physical plausibility of the 1D CubeSat thruster benchmark

## 1. Scope and method

**Purpose.** Check whether the provisional parameters and performance objectives of the ME 575 benchmark (6U CubeSat as a 1D point mass, unilateral thruster $0 \le F \le F_{max}$, constant opposing force $F_d$) are supported by published small-spacecraft data, and say plainly where they are not.

**Date of search.** 2026-12-04. Web search plus retrieval of primary documents (NASA NTRS reports, Cal Poly CDS, ECSS standard, conference papers, a manufacturer datasheet, mission pages).

**Topics searched.** (i) 6U mass limits and flown masses; (ii) small-satellite thruster thrust, specific impulse, minimum impulse bit; (iii) positioning accuracy and timescales in formation flying, proximity operations, free-flyers and docking; (iv) environmental disturbance forces in LEO and on ground testbeds.

**Verification levels** (recorded per source in the `note` field of `references.bib`):

| Level | Meaning |
|---|---|
| V1 | Value read directly from the text of the fetched document (PDF text extracted locally). |
| V2 | Page fetched; value extracted by an automated page summarizer, not re-read line by line. |
| V3 | Seen only in a search-result snippet, or bibliographic record only. |

**Quantity labels used below.**

| Label | Meaning |
|---|---|
| [LITERATURE] | Taken from a cited source (verification level given where it is not V1). |
| [ASSUMPTION] | Engineering assumption of the project. |
| [HYPOTHETICAL] | Benchmark condition, not physically derived. |
| [DERIVED] | Computed here; formula shown. |

**Baseline under review (unchanged by this document).**

| Parameter | Value | Label |
|---|---|---|
| Mass $m$ | 11 kg | [ASSUMPTION] |
| Max thrust $F_{max}$ | 0.1 N, unilateral, continuously variable | [ASSUMPTION] |
| Opposing force $F_d$ | $-0.01$ N, constant | [HYPOTHETICAL] |
| Maneuver | 1 m step from rest | [HYPOTHETICAL] |
| Plant step / run length | 0.05 s / 300 s | [ASSUMPTION] |
| Forward acceleration | $(F_{max}+F_d)/m = 0.09/11 = 8.18\times10^{-3}$ m/s² | [DERIVED] |
| Braking deceleration | $\lvert F_d\rvert/m = 0.01/11 = 9.09\times10^{-4}$ m/s² | [DERIVED] |
| Minimum-time 1 m rest-to-rest | 49.4 s (see below) | [DERIVED] |

Minimum time [DERIVED]: full thrust for $t_1$, then coast against $F_d$ for $t_2$, with $a_1 t_1 = a_2 t_2$ and $\tfrac12 a_1 t_1^2 + \tfrac12 a_2 t_2^2 = 1$ m, $a_1 = 8.18\times10^{-3}$, $a_2 = 9.09\times10^{-4}$ m/s². This gives $t_1 = \sqrt{2/(a_1(1+a_1/a_2))} = 4.94$ s, $t_2 = 44.50$ s, $T = 49.4$ s, peak velocity $a_1 t_1 = 40.5$ mm/s. Thrust is on for only the first 0.10 m; the remaining 0.90 m is an unpowered coast.

## 2. 6U CubeSat mass and propulsion characteristics

| Item | Value | Label / source |
|---|---|---|
| CDS 6U "typical maximum mass" | 12.00 kg (1U 2.00, 3U 6.00, 12U 24.00 kg) | [LITERATURE] [@cds_rev14_1] Table 1 |
| Status of that limit | Not a hard limit: larger masses "may be evaluated on a mission-to-mission basis" with the dispenser provider | [LITERATURE] [@cds_rev14_1] note 2.2.10.1 |
| ASTERIA (6U, LEO, no propulsion) | 10.165 kg (same page also rounds to 12 kg elsewhere) | [LITERATURE, V2] [@eoportal_asteria] |
| MarCO-A/B (6U, interplanetary, cold gas) | 13.5 kg each | [LITERATURE, V3, tertiary] [@wikipedia_marco]; not stated in the JPL press kit [@jpl_marco_presskit] |
| MarCO propulsion module | 3.49 kg wet, 755 N·s, R236fa; > 40 m/s TCM ΔV | [LITERATURE] [@vacco_marco_mips]; ΔV [LITERATURE, V2] [@eoportal_marco] |
| Lunar Flashlight (6U, green monoprop) | "about 30 pounds" = 13.6 kg (30 × 0.4536) | [LITERATURE, V2] [@nasa_lunar_flashlight]; conversion [DERIVED] |
| Lunar Flashlight propulsion system (LFPS) | < 5.5 kg wet, ~2.4U, 4 × 0.1 N, > 3.5 kN·s | [LITERATURE, V2] [@nasa_soa_propulsion] |
| CPOD (3U, cold gas, for comparison) | ~5 kg each, propulsion 1.25 kg wet | [LITERATURE, V2] [@nasa_cpod; @nasa_soa_propulsion] |
| CanX-4/-5 (20 cm cube, cold gas) | ~6.5 kg each | [LITERATURE] [@roth2016canx45] |
| Seeker (3U free-flyer, cold gas N₂) | 4.2 kg | [LITERATURE] [@banker2019seeker] |

**Finding.** 11 kg lies between a flown 6U without propulsion (10.2 kg) and the CDS typical maximum (12 kg). Flown 6U spacecraft that carry propulsion are heavier (13.5–14 kg) and exceed the CDS typical maximum by waiver. A propulsion module takes 1.25–5.5 kg and 1–2.5U of the bus.

## 3. Thruster force ranges and the continuous-thrust approximation

### 3.1 Technology ranges

Summary ranges from the NASA state-of-the-art report [LITERATURE, V2] [@nasa_soa_propulsion]:

| Technology | Thrust | Isp (s) |
|---|---|---|
| Cold gas | 10 µN – 3.6 N | 40 – 110 |
| Hydrazine monopropellant | 0.25 – 28 N | 180 – 285 |
| Alternative ("green") mono/bipropellant | 50 mN – 22 N | 150 – 310 |
| Electrothermal | 0.1 mN – 1 N | 20 – 350 |
| Electrospray | 20 µN – 20 mN | 225 – 3000 |
| Hall-effect | 0.25 – 55 mN | 200 – 1920 |

### 3.2 Specific products and flight systems

| System | Type / propellant | Thrust per thruster (count) | Isp (s) | Total impulse | Flight | Label / source |
|---|---|---|---|---|---|---|
| VACCO MarCO MiPS | Cold gas, R236fa | 25 mN (4 axial + 4 RCS) | not stated | 755 N·s | MarCO (6U) | [LITERATURE] [@vacco_marco_mips] |
| VACCO CPOD | Cold gas, R236fa | 10 mN (8) | 40 | 186 N·s | CPOD (3U) | [LITERATURE, V2] [@nasa_soa_propulsion] |
| UTIAS-SFL CNAPS | Cold gas, SF₆ | 12.5 – 50 mN depending on nozzle selection (4) | 45 | 16 m/s ΔV on 6.5 kg | CanX-4/-5 | [LITERATURE] [@roth2016canx45] |
| GomSpace NanoProp 6U | Cold gas, butane | 0.1 – 10 mN, proportional (4) | 60 – 110 | 80 N·s | GOMX-4B (6U) | [LITERATURE, V2] [@nasa_soa_propulsion] |
| GomSpace NanoProp CGP3 | Cold gas, butane | 0.01 – 1 mN, proportional (4) | 60 – 110 | 40 N·s | TW-1 (3U) | [LITERATURE, V2] [@nasa_soa_propulsion] |
| Moog 058E143–146 | Cold gas, N₂ (thruster head) | 10 – 40 mN | 60 | n/a | CHAMP, GRACE | [LITERATURE, V2] [@nasa_soa_propulsion] |
| Seeker 1.0 | Cold gas, N₂ | not found (12) | not found | 5.8 m/s ΔV on 4.2 kg | Seeker (3U) | [LITERATURE] [@banker2019seeker] |
| ECAPS 0.1 N HPGP | Green monoprop, LMP-103S | 0.03 – 0.1 N | 196 – 209 | n/a (thruster head) | ArgoMoon (6U) | [LITERATURE, V2] [@nasa_soa_propulsion] |
| NASA MSFC LFPS | Green monoprop, ASCENT, pump-fed | 0.1 N (4) | > 200 | > 3.5 kN·s | Lunar Flashlight (6U) | [LITERATURE, V2] [@nasa_soa_propulsion] |
| VACCO ArgoMoon hybrid MiPS | LMP-103S + R134a | 0.1 N (1) | 190 | 0.78 kN·s | ArgoMoon (6U) | [LITERATURE, V2] [@nasa_soa_propulsion] |
| Busek BGT-X5 | Green monoprop, ASCENT | 0.5 N | 220 – 225 | 0.57 kN·s | not flown per table | [LITERATURE, V2] [@nasa_soa_propulsion] |
| Aerojet MPS-130 | Green monoprop, ASCENT | 0.25 – 1.0 N (4) | not stated | 1.1 – 2.7 kN·s | not flown per table | [LITERATURE, V2] [@nasa_soa_propulsion] |
| SPHERES (ISS interior) | Cold gas, CO₂ | 0.11 N ± 0.01 N (12) | not stated | 0.17 kg CO₂ | ISS | [LITERATURE] [@spheres_factsheet] |
| Astrobee (ISS interior) | Fan/impeller air nozzles | max 0.3 N per nozzle (12) | n/a | n/a (battery) | ISS | [LITERATURE] [@daley2020astrobee_nozzle] |

Flight caveat [LITERATURE, V2] [@nasa_soa_propulsion; @nasa_lunar_flashlight; @nasa_cpod]: the 0.1 N-class LFPS thrusters under-performed in flight (three of four) and the mission ended without reaching lunar orbit; CPOD ran out of propellant before docking; MarCO-B developed a propellant leak.

### 3.3 Thrust-to-mass comparison [DERIVED]

| Case | $F/m$ (m/s²) | Arithmetic |
|---|---|---|
| Benchmark, thruster alone | $9.09\times10^{-3}$ | 0.1 / 11 |
| MarCO, one 25 mN thruster | $1.9\times10^{-3}$ | 0.025 / 13.5 |
| MarCO, four axial thrusters together | $7.4\times10^{-3}$ | 0.100 / 13.5 |
| Lunar Flashlight, one 0.1 N thruster | $7.4\times10^{-3}$ | 0.1 / 13.6 |
| CanX-4/-5 | $1.9\times10^{-3}$ – $7.7\times10^{-3}$ | (0.0125 … 0.050) / 6.5 |
| SPHERES, one thruster | $2.6\times10^{-2}$ | 0.11 / 4.16 |
| Astrobee, one nozzle | $3\times10^{-2}$ | 0.3 / 10 |

**Finding.** 100 mN of total axial thrust on an 11 kg 6U is plausible. It equals a single 0.1 N green-monopropellant thruster (ECAPS HPGP, LFPS) or four 25 mN cold-gas thrusters fired together (MarCO). A single cold-gas thruster on a CubeSat is more typically 10–50 mN. The benchmark acceleration ($9\times10^{-3}$ m/s²) is at the upper edge of what flown CubeSats achieve and about one third of what the ISS free-flyers achieve.

### 3.4 Continuous averaged thrust versus pulsed reality

- Chemical and most cold-gas CubeSat thrusters are solenoid-valve on/off devices. The MarCO datasheet gives a minimum impulse bit of 0.5 mN·s and valve response < 20 ms [LITERATURE] [@vacco_marco_mips]. On 11 kg that is $\Delta v_{min} = 0.5\times10^{-3}/11 = 4.5\times10^{-5}$ m/s [DERIVED].
- The CanX-4/-5 controller converted the LQR acceleration to an impulse over a 75 s control period (60 s to slew the single thrust axis, 10 s thrust window, on-time capped at 15 s), and withheld commands smaller than the minimum impulse bit; the mean interval between thrusts in one experiment was 8 min 40 s [LITERATURE] [@roth2016canx45]. That is impulsive control at a rate three orders of magnitude slower than the benchmark's 0.05 s step.
- Proportional (continuously throttled) thrust does exist, but at lower force: 0.1–10 mN per nozzle for the NanoProp 6U [LITERATURE, V2] [@nasa_soa_propulsion]. The MarCO datasheet also lists "closed-loop, variable thrust control" without quantifying the range [LITERATURE] [@vacco_marco_mips]. No source was found for a continuously throttled 0–100 mN CubeSat thruster.
- Consequence for the model [DERIVED]: if the 0.1 N thruster were on/off with a minimum on-time equal to the plant step, one pulse gives $F_{max}\,\Delta t = 0.1 \times 0.05 = 5$ mN·s, i.e. $\Delta v = 4.5\times10^{-4}$ m/s. Holding position against $F_d$ needs a 10 % duty cycle ($\lvert F_d\rvert / F_{max}$), e.g. one 0.05 s pulse every 0.5 s. The resulting limit cycle has a velocity ripple of about $\pm 0.2$ mm/s and a position ripple of about 0.02 mm ($(\Delta v/2)^2 / (2 a_2)$ with $\Delta v = 0.41$ mm/s net). The duty-cycle average is therefore a good approximation of *this* plant at a 0.05 s pulse quantum; it is not a good approximation of a CanX-style 75 s control cadence.

## 4. Translational positioning and proximity-operations performance

| System | Environment / scale | Reported accuracy and timescale | Label / source |
|---|---|---|---|
| CanX-4/-5 | LEO (~660 km), 6.5 kg pair, separations 50 m – 1 km | Requirement: sub-metre control error (2σ, 95.45 %). Achieved 3D-RMS control error 0.45 – 0.60 m (Table 4: 0.453, 0.513, 0.602, 0.594 m); first test 0.81 m RMS, max 2.25 m. True error expected 5–10 cm larger due to relative-position bias. | [LITERATURE] [@roth2016canx45]; altitude [LITERATURE, V2] [@eoportal_canx45] |
| CanX-4/-5 convergence | same | After reconfiguration errors of 2.9 m – 35 m and 4.4 mm/s – 4 cm/s, sub-metre control was reached in about 26 min (7 thrusts) to 45 min, or "within the first orbit". Maintenance cost 1.2 – 5.6 cm/s per orbit. | [LITERATURE] [@roth2016canx45] |
| CanX-4/-5 navigation | same | Carrier-phase differential GPS, "centimetre-level relative position knowledge"; requirement 10 cm. | [LITERATURE, V2] [@bonin2015canx45; @eoportal_canx45] |
| AeroCube-10 | LEO, 1.5U pair | Natural-motion circumnavigation for imaging at 64 m, 30 m, 22 m. No control-error figure obtained. | [LITERATURE, V2] [@gangestad2021aerocube10] |
| CPOD | LEO, 3U pair | Docking planned, not achieved; closest approach "a few hundred yards". No accuracy figure. | [LITERATURE, V2] [@nasa_cpod] |
| Seeker 1.0 | LEO near Cygnus, 3U | ~30 min planned operations, up to 1 h endurance. No position-control accuracy found in the overview paper. | [LITERATURE] [@banker2019seeker] |
| SPHERES | ISS cabin, 4.16 kg, ≤ 3 m metrology range | Ultrasonic global metrology: position accuracy "tbd (~10)" mm, position variability 2 mm, update ≤ 5 Hz. These are sensing figures, not closed-loop control error. | [LITERATURE] [@spheres_factsheet] |
| Astrobee | ISS cabin, ~10 kg | "Roughly 1 cm position accuracy needed for successful mating with the dock"; dock accommodates up to about 1 cm alignment error. | [LITERATURE] [@bualat2021astrobee] |
| IDSS docking interface | Crewed-vehicle docking | Initial contact conditions: closing rate 0.05 – 0.10 m/s, lateral rate ≤ 0.04 m/s, lateral misalignment ≤ 0.10 m, angular misalignment ≤ 4.0°, angular rates ≤ 0.20 °/s. | [LITERATURE] [@idss_idd_revF] Table 3.3.1.1-2 |

**Findings.**

1. On-orbit nanosatellite relative position control that has actually been demonstrated is at the 0.5 m RMS level, with convergence over tens of minutes, limited by GPS-based relative navigation and by a single thrust axis that must be slewed before each firing.
2. Centimetre-level figures (1 cm) appear only for short-range docking with dedicated relative sensors inside the ISS (Astrobee fiducial docking; SPHERES ultrasonic metrology).
3. The only formal contact-condition standard found (IDSS) is far looser than the project objectives: 0.10 m and 0.04–0.10 m/s versus 0.010 m and 0.001 m/s.
4. No source was found that states a settling-time or percent-overshoot requirement for a metre-scale translational step of a CubeSat-class vehicle. Not found does not mean none exists; flight-results papers for Astrobee and SPHERES controllers were not read in full.

## 5. External disturbance forces and assessment of the −10 mN opposing force

### 5.1 Inputs

- Atmospheric total density, JB-2006, ECSS Table G-4 [LITERATURE] [@ecss_e_st_10_04c]. Activity definitions: low $F_{10.7}=65$, $A_p=0$; moderate 140, 15; high long-term 250, 45 [LITERATURE, V2]. The standard warns of up to ±100 % density variation at 400–500 km for some conditions [LITERATURE, V2].

| Altitude | Low | Moderate | High (long term) | High (short term) |
|---|---|---|---|---|
| 400 km | $4.63\times10^{-13}$ | $4.22\times10^{-12}$ | $1.09\times10^{-11}$ | $1.57\times10^{-11}$ kg/m³ |
| 500 km | $5.44\times10^{-14}$ | $8.60\times10^{-13}$ | $3.04\times10^{-12}$ | $4.95\times10^{-12}$ kg/m³ |

- Orbital speed and mean motion [DERIVED] from $\mu = 3.986\times10^{14}$ m³/s², $R_E = 6378$ km: at 400 km $v = \sqrt{\mu/r} = 7669$ m/s, $n = \sqrt{\mu/r^3} = 1.131\times10^{-3}$ rad/s (period 92.6 min); at 500 km $v = 7613$ m/s, $n = 1.107\times10^{-3}$ rad/s.
- Projected area [ASSUMPTION]: 6U faces 0.1×0.2 = 0.02 m², 0.1×0.3 = 0.03 m², 0.2×0.3 = 0.06 m² (body only, no deployed panels). Drag coefficient $C_d = 2.2$ [ASSUMPTION]; no source was retrieved for this value.
- Solar radiation pressure at 1 AU: $P = S/c = 1361/2.998\times10^{8} = 4.54\times10^{-6}$ N/m² [DERIVED, with $S = 1361$ W/m² as an ASSUMPTION]; the commonly quoted $4.56\times10^{-6}$ N/m² corresponds to $S = 1367$ W/m² [LITERATURE, V3] [@orekit_srp].
- Linearized relative motion (Clohessy–Wiltshire) [@clohessy1960terminal] (background, V3): radial equation $\ddot{x} - 2n\dot{y} - 3n^2 x = a_x$, so a deputy held at a fixed radial offset $x$ must cancel a differential acceleration $3n^2x$; at a fixed cross-track offset $z$, $n^2 z$.

### 5.2 Disturbance table [DERIVED unless noted]

| Source | Formula | Numbers | Force on the 6U | Ratio $\lvert F_d\rvert$ / force |
|---|---|---|---|---|
| Drag, 400 km, moderate activity | $\tfrac12\rho v^2 C_d A$ | $0.5 \times 4.22\times10^{-12} \times 7669^2 \times 2.2 \times (0.02…0.06)$ | $5.5\times10^{-6}$ – $1.6\times10^{-5}$ N | 600 – 1800 |
| Drag, 400 km, low activity | same | $\rho = 4.63\times10^{-13}$ | $6.0\times10^{-7}$ – $1.8\times10^{-6}$ N | 5600 – 17000 |
| Drag, 400 km, high short-term, largest face | same | $\rho = 1.57\times10^{-11}$, $A = 0.06$ | $6.1\times10^{-5}$ N (worst case) | 164 |
| Drag, 500 km, moderate activity | same | $\rho = 8.60\times10^{-13}$, $v = 7613$ | $1.1\times10^{-6}$ – $3.3\times10^{-6}$ N | 3000 – 9100 |
| Drag, 500 km, low activity | same | $\rho = 5.44\times10^{-14}$ | $6.9\times10^{-8}$ – $2.1\times10^{-7}$ N | $5\times10^{4}$ – $1.4\times10^{5}$ |
| Solar radiation pressure | $P A (1+\epsilon)$, $\epsilon \in [0, 0.8]$ [ASSUMPTION] | $4.56\times10^{-6} \times (0.02…0.06) \times (1…1.8)$ | $9\times10^{-8}$ – $4.9\times10^{-7}$ N | $2\times10^{4}$ – $1.1\times10^{5}$ |
| CW differential gravity, radial hold, 400 km | $3n^2 x\,m$ | $3 \times (1.131\times10^{-3})^2 = 3.84\times10^{-6}$ s⁻²; × 11 kg | $4.2\times10^{-5}$ N per metre of radial offset | 237 (per metre) |
| CW cross-track hold, 400 km | $n^2 z\,m$ | $1.28\times10^{-6}$ s⁻² × 11 kg | $1.4\times10^{-5}$ N per metre | 710 (per metre) |
| CW Coriolis term | $2 n v_{rel}\,m$ | $2 \times 1.131\times10^{-3} \times 0.0405 \times 11$ at the benchmark's peak 40.5 mm/s | $1.0\times10^{-3}$ N (transient, perpendicular to the motion) | 10 |
| Air-bearing table tilt | $m g \sin\theta$ | $\theta$ for 10 mN: $\arcsin(9.09\times10^{-4}/9.807)$ | 10 mN at $\theta = 0.0053° = 19$ arcsec = 0.093 mm/m slope | 1 |

Differential drag between two similar vehicles is smaller than the absolute drag rows above; CanX-4/-5 navigation neglected it at ≤ 1 km separation [LITERATURE] [@roth2016canx45].

Not quantified: thruster plume impingement and umbilical/tether forces. No quantitative source was located for either; they are omitted rather than estimated.

### 5.3 What would produce exactly −10 mN on 11 kg? [DERIVED]

| Candidate | Requirement | Verdict |
|---|---|---|
| Aerodynamic drag | $\rho = F / (\tfrac12 v^2 C_d A) = 0.01/(0.5 \times 7669^2 \times 2.2 \times 0.06) = 2.6\times10^{-9}$ kg/m³. Table G-4 gives $3.1$–$4.5\times10^{-9}$ at 140 km and $0.9$–$1.6\times10^{-9}$ at 160 km [LITERATURE] [@ecss_e_st_10_04c]. | Needs ~140–160 km altitude, i.e. final re-entry decay. Not an operational orbit. |
| Solar radiation pressure | $A = 0.01 / 4.56\times10^{-6} \approx 2200$ m² (absorbing). | Solar-sail scale. No. |
| CW radial differential gravity | $x = a/(3n^2) = 9.09\times10^{-4}/3.84\times10^{-6} = 237$ m (247 m at 500 km). | Physically possible: forced station-keeping ~240 m above or below a target. But the force then varies by $4.2\times10^{-5}$ N per metre and is accompanied by Coriolis coupling; it is "constant" only to 0.4 % over a 1 m move. |
| CW cross-track hold | $z = a/n^2 = 710$ m. | Same comment; not a natural mission geometry. |
| Air-bearing table tilt | 19 arcsec (0.093 mm per metre). | Plausible for an imperfectly levelled planar testbed. A patent describes tilting such a table deliberately to impose a gravity-induced acceleration [LITERATURE, V3] [@uspatent10297168]; one testbed paper treats in-plane gravity as negligible and notes that testbeds are usually not thoroughly characterized [LITERATURE] [@banerjee2021slider]. No published residual-acceleration number was verified. |
| Opposing thruster stuck on or leaking | 10 mN is one CPOD thruster, or the top of the NanoProp 6U range [LITERATURE, V2] [@nasa_soa_propulsion]. | Plausible as a *fault* case, not as an environment. No leak-thrust magnitude was found (MarCO-B's leak is reported without one). |

Propellant cost of the opposing force [DERIVED]: cancelling 10 mN costs $0.01 \times 3600 = 36$ N·s per hour. That would exhaust CNAPS-class capacity (16 m/s × 6.5 kg ≈ 100 N·s) in 2.8 h, CPOD (186 N·s) in 5.2 h, MarCO (755 N·s) in 21 h, and LFPS (> 3500 N·s) in 97 h. Over the 300 s run it is 3 N·s.

### 5.4 Conclusion on the −10 mN opposing force

A persistent 10 mN force on an 11 kg 6U is **not representative of any natural LEO environment**. It exceeds aerodynamic drag at 400 km by a factor of 164 (extreme solar activity, largest face) to about 17 000 (low activity, smallest face) — two to four orders of magnitude — and exceeds drag at 500 km and solar radiation pressure by three to five orders of magnitude. The resulting acceleration, $9.09\times10^{-4}$ m/s² ($9.3\times10^{-5}\,g$), can be matched only by (a) forced station-keeping about 240 m radially offset from a reference orbit, where it would not be constant, (b) a 19 arcsec tilt of a ground air-bearing table, or (c) an actuator fault. It should stay labelled [HYPOTHETICAL].

Its real function in the benchmark is structural: with a unilateral thruster and $F_d = 0$ the vehicle cannot decelerate at all, so a rest-to-rest move is impossible. $F_d$ is the only braking authority. It acts as a stand-in for an opposing thruster or a gravity-like bias, and sets the 9:1 asymmetry between acceleration and braking that makes the problem interesting for constrained controllers.

## 6. Assessment of the baseline parameters

| Parameter | Baseline | Assessment | Basis |
|---|---|---|---|
| Mass | 11 kg [ASSUMPTION] | **Plausible.** Inside the CDS typical maximum (12 kg) and above a flown 6U without propulsion (10.2 kg). Flown 6U with propulsion are 13.5–14 kg. | [@cds_rev14_1; @eoportal_asteria; @nasa_lunar_flashlight] |
| Max thrust | 0.1 N [ASSUMPTION] | **Plausible** as a 0.1 N green-monoprop thruster or 4 × 25 mN cold gas. High for a single cold-gas thruster (10–50 mN). | [@nasa_soa_propulsion; @vacco_marco_mips; @roth2016canx45] |
| Continuous 0–0.1 N throttling | [ASSUMPTION] | **Not supported as hardware.** Proportional thrust found only up to 10 mN; 0.1 N-class units are pulsed. Acceptable as a duty-cycle average at the 0.05 s step (Section 3.4). | [@nasa_soa_propulsion; @vacco_marco_mips] |
| Unilateral thruster, no opposing thruster | [ASSUMPTION] | **Unusual.** The proximity-operations vehicles surveyed carry 8–12 thrusters for bidirectional force (MarCO 8, CPOD 8, Seeker 12, SPHERES 12, Astrobee 12 nozzles). CanX-4/-5 is the closest analogue: one thrust axis, reoriented by attitude slews. | [@vacco_marco_mips; @nasa_cpod; @banker2019seeker; @spheres_factsheet; @daley2020astrobee_nozzle; @roth2016canx45] |
| Opposing force | −0.01 N [HYPOTHETICAL] | **Not supported as an orbital environment** (Section 5.4). Supported only as a testbed-tilt, offset station-keeping or fault analogue. | [@ecss_e_st_10_04c] plus derivations |
| Maneuver | 1 m step from rest [HYPOTHETICAL] | **Scale is reasonable** for final approach, docking or inspection repositioning (Astrobee, SPHERES, IDSS scales). Much smaller than demonstrated CubeSat formation control resolution (0.5 m RMS). | [@bualat2021astrobee; @idss_idd_revF; @roth2016canx45] |
| Plant step | 0.05 s [ASSUMPTION] | **Reasonable** as a simulation step: of the order of a valve response time (< 20 ms). Much faster than flown CubeSat translational control cadence (75 s). | [@vacco_marco_mips; @roth2016canx45] |
| Run length | 300 s [ASSUMPTION] | **Reasonable**: 6 × the minimum time (49.4 s). Short relative to the orbit period (5.4 % of 92.6 min), which limits but does not remove the error from ignoring orbital dynamics (Section 9). | [DERIVED] |

## 7. Candidate parameter values for future revisions

These are alternatives only. The baseline in Section 1 is unchanged.

| Parameter | Candidate value | Rationale | Label / source |
|---|---|---|---|
| Mass | 12 kg | CDS typical 6U maximum | [LITERATURE] [@cds_rev14_1] |
| Mass | 13.6 kg | Flown 6U with 0.1 N-class propulsion (Lunar Flashlight, "about 30 pounds") | [LITERATURE, V2] [@nasa_lunar_flashlight] |
| Mass | 10.2 kg | Flown 6U without propulsion (ASTERIA) | [LITERATURE, V2] [@eoportal_asteria] |
| $F_{max}$ | 0.025 N | One MarCO cold-gas thruster | [LITERATURE] [@vacco_marco_mips] |
| $F_{max}$ | 0.050 N | CNAPS maximum | [LITERATURE] [@roth2016canx45] |
| $F_{max}$ | 0.010 N, truly proportional | NanoProp 6U; would make the continuous-thrust assumption literal | [LITERATURE, V2] [@nasa_soa_propulsion] |
| $F_{max}$ range in blow-down | 0.03 – 0.1 N | ECAPS 0.1 N HPGP thrust range; candidate for a thrust-uncertainty study | [LITERATURE, V2] [@nasa_soa_propulsion] |
| Thrust uncertainty | ± 10 % | SPHERES thrust variability 0.01 N on 0.11 N | [LITERATURE] [@spheres_factsheet] |
| Minimum impulse bit | 0.5 mN·s | MarCO MiPS | [LITERATURE] [@vacco_marco_mips] |
| Valve response / min on-time | 20 ms | MarCO MiPS (< 20 ms) | [LITERATURE] [@vacco_marco_mips] |
| $F_d$ (environmental) | $-1.6\times10^{-5}$ N | Drag, 400 km, moderate activity, 0.06 m² face | [DERIVED] from [@ecss_e_st_10_04c] |
| $F_d$ (environmental worst case) | $-6\times10^{-5}$ N | Drag, 400 km, high short-term activity, 0.06 m² face | [DERIVED] from [@ecss_e_st_10_04c] |
| $F_d$ (relative motion) | $+4.2\times10^{-5}\,x$ N ($x$ in m, radial) | CW gravity-gradient term; position-dependent, destabilizing | [DERIVED], background [@clohessy1960terminal] |
| $F_d$ (testbed) | $m g \sin\theta$ with measured table slope | Maps the benchmark onto a planar air-bearing experiment | [DERIVED]; qualitative [@uspatent10297168] |
| Opposing actuator | Second thruster, $-F_{max} \le F \le F_{max}$ | Matches flown RCS layouts; with it $F_d$ can be set to an environmental value | [LITERATURE] thruster counts, Section 6 |
| Position sensor noise | 2 mm (1σ) with ~10 mm bias | SPHERES metrology variability and accuracy | [LITERATURE] [@spheres_factsheet] |
| Position sensor bias (on orbit) | 50 – 100 mm | CanX-4/-5 relative-position bias | [LITERATURE] [@roth2016canx45] |
| Sensor update rate | 5 Hz | SPHERES global metrology maximum | [LITERATURE] [@spheres_factsheet] |
| Terminal tolerance (docking-like) | 0.10 m lateral, 0.04 m/s lateral rate | IDSS initial contact conditions | [LITERATURE] [@idss_idd_revF] |
| Terminal tolerance (small free-flyer dock) | ~0.01 m | Astrobee dock | [LITERATURE] [@bualat2021astrobee] |

Note: if $\lvert F_d\rvert$ is reduced to an environmental value while the thruster stays unilateral, braking deceleration falls to $1.5\times10^{-6}$ – $5.5\times10^{-6}$ m/s² ($F_d/m$ for the two drag candidates) and a 1 m rest-to-rest move takes roughly 10 – 20 minutes ($t \approx \sqrt{2 \times 1\,\text{m}/a_2}$ = 600 – 1170 s) [DERIVED]. An environmental $F_d$ therefore requires the bidirectional-actuator candidate as well.

## 8. Assessment of the nominal performance objectives

| Objective | Provisional value | Comparable published figure | Assessment |
|---|---|---|---|
| Settling time | ≤ 120 s | None found for a metre-scale step. CanX-4/-5 took 26–45 min to converge to sub-metre error [@roth2016canx45]. | **Engineering benchmark objective.** Internally consistent: 2.4 × the minimum time of 49.4 s [DERIVED]. The settling band is not defined and must be. |
| Overshoot | ≤ 5 % (50 mm) | None found. IDSS allows 0.10 m lateral misalignment at contact [@idss_idd_revF]. | **Engineering benchmark objective.** Physically meaningful here because overshoot can only be removed by $F_d$: returning 50 mm from rest takes $\sqrt{2 \times 0.05 / 9.09\times10^{-4}} = 10.5$ s and arrives at 9.5 mm/s [DERIVED]. |
| Steady-state RMS position error | ≤ 10 mm | Astrobee docking ~1 cm [@bualat2021astrobee]; SPHERES metrology accuracy ~10 mm, variability 2 mm [@spheres_factsheet]; CanX-4/-5 0.45–0.60 m RMS on orbit [@roth2016canx45]. | **Supported in order of magnitude** by intra-vehicular free-flyer docking. Roughly 50 × tighter than demonstrated on-orbit CubeSat formation control. Reasonable only if a short-range relative sensor is implied. |
| Steady-state RMS velocity | ≤ 1 mm/s | IDSS lateral rate 0.04 m/s, closing 0.05–0.10 m/s [@idss_idd_revF]; CanX-4/-5 reconfiguration velocity errors 4.4–6.7 mm/s [@roth2016canx45]. | **Engineering benchmark objective.** 40–100 × tighter than IDSS contact rates. No source found that requires 1 mm/s. |

**Observations.**

1. In the noise-free baseline the two steady-state objectives are easy for any controller that supplies the 10 mN bias (integral action, feedforward, or a disturbance estimate): even a crude on/off duty cycle gives ~0.02 mm and ~0.2 mm/s ripple (Section 3.4). They discriminate between controllers only through bias rejection (a PD or plain LQR law without integral action leaves an offset of $\lvert F_d\rvert / K_p$).
2. The transient objectives are where the unilateral constraint matters: braking authority is 9 times weaker than acceleration, so thrust must stop after about 0.10 m of travel in the time-optimal case.
3. No objective currently measures propellant, which is the dominant real-world cost (Section 5.3).

**Recommended targets** (all [HYPOTHETICAL] benchmark objectives unless a source is named):

| Metric | Recommendation |
|---|---|
| Settling time | Keep ≤ 120 s; define it as the last time $\lvert p - 1\rvert$ exceeds a stated band. A ±10 mm band is consistent with the steady-state position objective and the Astrobee dock tolerance [@bualat2021astrobee]; ±2 % (20 mm) is the classical alternative. Report $t_s / 49.4$ s as a normalized figure. |
| Overshoot | Keep ≤ 5 % (50 mm) as a benchmark; optionally add a stricter ≤ 1 % (10 mm) tier matching the docking-scale tolerance. |
| Steady-state position | Keep ≤ 10 mm RMS, cited as "docking-class, order of the Astrobee dock tolerance", not as a CubeSat flight requirement. State the evaluation window (e.g. the last 100 s). |
| Steady-state velocity | Keep ≤ 1 mm/s RMS, labelled benchmark; note that IDSS-class contact needs only ≤ 40 mm/s. |
| Add: impulse used | $J = \int_0^{300} F\,dt$ (N·s), compared with the hold-only lower bound $\lvert F_d\rvert \times 300 = 3$ N·s [DERIVED]. |
| Add: robustness | Repeat with mass 10.2–13.6 kg, thrust ±10 %, and sensor noise of 2 mm (Section 7), so that the steady-state objectives become discriminating. |

## 9. Limitations of the simplified model

1. **No orbital relative dynamics.** The plant is a double integrator. In LEO the CW terms add a position-dependent acceleration ($3n^2 x = 3.8\times10^{-6}$ m/s² per metre, 0.4 % of $\lvert F_d\rvert/m$ for a 1 m move) and a Coriolis acceleration ($2 n v = 9.2\times10^{-5}$ m/s² at 40.5 mm/s, 10 % of $\lvert F_d\rvert/m$) acting perpendicular to the motion [DERIVED]. The run is 5.4 % of an orbit. Along the single axis the error is small; cross-axis coupling is not represented at all.
2. **One dimension.** No cross-axis motion, no approach-corridor or line-of-sight constraints, no collision-avoidance constraints.
3. **No attitude coupling or thrust-vector pointing.** CanX-4/-5 needed up to 60 s of slewing before each thrust and inhibited firing if pointing error exceeded 6° or rate exceeded 0.3 °/s [LITERATURE] [@roth2016canx45]. Thruster misalignment torque and momentum build-up are absent.
4. **Unilateral thruster without an opposing thruster.** Flown proximity-operations vehicles use 8–12 thrusters giving force in both directions (Section 6). The benchmark's braking comes entirely from the hypothetical $F_d$.
5. **No PWM, minimum impulse bit or valve dynamics.** Real 0.1 N-class thrusters are on/off with a minimum impulse bit (0.5 mN·s for MarCO) and finite valve response (< 20 ms) [LITERATURE] [@vacco_marco_mips]. Thrust rise/decay, blow-down thrust loss (0.03–0.1 N for the HPGP thruster) and thrust variability (±10 % on SPHERES) are ignored.
6. **Constant mass, unlimited propellant.** Holding against 10 mN costs 36 N·s per hour [DERIVED]; propellant mass change over 300 s is negligible, but total-impulse limits are real (Section 5.3).
7. **Perfect state knowledge.** No sensor noise, bias, delay or estimator. Published relative-navigation performance ranges from ~2–10 mm (SPHERES, ≤ 3 m range) to 5–10 cm bias (CanX-4/-5 differential GPS). The 10 mm and 1 mm/s objectives are meaningful only against a stated sensor model.
8. **Constant, known-sign disturbance.** Real disturbances vary with attitude, solar activity (density changes by a factor of ~30 between low and high short-term activity at 400 km, Table G-4), position (CW) and time, and are three to five orders of magnitude smaller than the baseline $F_d$.
9. **No actuator faults.** The flight record for this class of propulsion includes under-performing thrusters (Lunar Flashlight), leaks (MarCO-B) and propellant depletion (CPOD) [LITERATURE, V2] [@nasa_soa_propulsion; @nasa_cpod; @nasa_lunar_flashlight].
10. **Source-quality limits of this review.** The NASA state-of-the-art product rows are V2 (summarizer-extracted, final ~30 % of the page not read) and the report itself does not independently verify vendor values. MarCO's 13.5 kg is tertiary. $C_d = 2.2$ and surface reflectivity are assumptions without a retrieved source. No verified number was found for air-bearing table residual acceleration, plume impingement force, Seeker thruster thrust, or closed-loop position accuracy of Astrobee/SPHERES controllers.

## 10. Addendum for the integrated model (full-scope recovery)

The review above was written for the one-dimensional thruster benchmark. The approved
project also has an attitude subsystem with four reaction wheels, restored in the
full-scope recovery (`docs/recovery_plan.md`). This addendum lists the sources that
subsystem rests on and how far each was verified. It is not a new literature survey.

| Source | Used for | Verification |
|---|---|---|
| Navabi and Hosseini [@navabi2017fl] | feedback-linearization attitude law, four-wheel pyramid, benchmark case (60 kg, J = diag(4, 4, 3) kg·m², target Euler angles [10, −30, 40]°, Q = 0.1 I, R = 100 I) | equations and values taken from the project's copy when the attitude model was written; venue and pages V3; the LQR gains of the benchmark (0.0316, 0.2535) are reproduced by this project's code to four decimals (`results/attitude_benchmark/navabi.json`) |
| Markley and Crassidis [@markley2014fundamentals] | quaternion and rigid-body conventions | V3 (record only) |
| NASA state of the art, GNC chapter [@nasa_soa_gnc] | wheel torque and momentum limits (BCT RWp015) | V3 (historical research notes) |
| Wie, Weiss and Arapostathis [@wie1989quaternion] | classical quaternion feedback, the family of the attitude PID | V3, pages not verified |

What is **not** supported by a source and is a project assumption: the inertia (uniform
box), the 0.5 deg/s slew-rate limit, the 30 and 60 arcsec pointing figures, the 1 mm/s
lateral-speed objective, the thrust direction and the zero thrust-line offset, the
disturbance-torque levels of the experiments, and all sensor-noise levels
(`docs/requirements.md`). CanX-4/-5 slewing before each thrust and inhibiting thrust
above a pointing error of 6° [@roth2016canx45] (Section 9, item 3) is the closest
published practice to the pointing gate used by the PID and LQR families here.
