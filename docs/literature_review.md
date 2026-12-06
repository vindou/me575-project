# Literature review: 6U CubeSat with four reaction wheels and one unilateral thruster

This review gives the published basis of the integrated spacecraft model
([integrated_model.md](integrated_model.md)), of its parameters and of the four
controller architectures ([integrated_controllers.md](integrated_controllers.md)), and
says plainly what the literature does not support. Part I (Sections 1 to 10) is organized
around the integrated spacecraft. Part II (Sections 11 to 19) keeps the detailed survey
of propulsion, positioning performance and disturbance forces that was written for the
one-axis translational study; it still applies to the axial channel of the integrated
model and to the benchmark conditions.

Bibliography: [references.bib](references.bib). What was read of each source, and how,
is recorded in [source_verification.md](source_verification.md), not in the BibTeX file.

## Part I. The integrated spacecraft

## 1. Scope, method and labels

**Searches.** Two sessions: 2026-12-04 (translational benchmark: mass, propulsion,
positioning performance, disturbance forces) and 2026-12-06 (spacecraft with reaction
wheels and one body-fixed thruster, wheel arrays, hardware specifications, controller
foundations). Bibliographic data were taken from Crossref records, publisher or
repository records, or the title pages of the documents.

**Access levels.** A technical claim is attributed to a source only at the level at
which the source was read.

| Level | Meaning |
|---|---|
| FULL | the relevant text of the document was read |
| PARTIAL | part of the text was read, or a different version (preprint, thesis chapter, conference version) |
| ABSTRACT | only the abstract was read; claims are limited to what the abstract says |
| METADATA | bibliographic record only; no technical claim is attributed |

The 2026-12-04 session used the levels V1 (values read from the document text), V2
(page fetched, values extracted by an automated summarizer) and V3 (search-result
snippet or record only). They are kept in Part II and in
[source_verification.md](source_verification.md).

**Provenance classes** (Section 7), for every parameter, modeling assumption and
requirement:

| Class | Meaning |
|---|---|
| L | directly supported by published literature or a hardware specification |
| D | derived analytically from stated assumptions |
| S | literature-informed engineering selection: the literature shows values of this kind, not this value for this spacecraft |
| H | hypothetical benchmark condition |
| U | unsupported or unverified |

Part II uses the older labels [LITERATURE], [ASSUMPTION], [HYPOTHETICAL] and [DERIVED],
which correspond to L, S or U, H and D.

## 2. The spacecraft class: reaction wheels and one unilateral body-fixed thruster

### 2.1 Published work on this class

The combination studied here, full attitude control by reaction wheels and a single
thruster that pushes along one body direction, is an established class in the
literature. The sources below were located and read to the level shown.

| Source | Actuators as stated | Model | How translation is controlled | Access |
|---|---|---|---|---|
| Hakima and Emami [@hakima2020concurrent]; same material in Hakima's thesis, Chapter 6 [@hakima2020thesis] | one fixed ion thruster, unilateral, 0 to 1.25 mN; three orthogonal reaction wheels (20 mN·m, 0.18 N·m·s); 8U, 16 kg | rigid body, quaternion kinematics, inertial two-body translation | a desired acceleration vector sets the thrust magnitude, and the torque law aligns the thrust axis with it, at the same time ("concurrent"); Lyapunov and LaSalle argument, asymptotic | article ABSTRACT; thesis chapter FULL |
| Muralidharan and Emami [@muralidharan2017concurrent] | "one-axis unilateral thruster and three-axis attitude actuator" | not read | attitude channels and the single thrust used "concurrently" for three-dimensional tracking and rendezvous | ABSTRACT |
| Oland, Schlanbusch and Kristiansen [@oland2013underactuated] | "one main thruster for translational control and reaction wheels for full attitude control" | not read | backstepping that couples position tracking to the attitude; uniform global exponential stability "assuming that the thrust is non-zero" | ABSTRACT |
| Wu et al., conference paper [@wu2009decoupled] | "one body fixed thruster and reaction wheels" | not read | the thrust-vector trajectory is designed first, then the target attitude quaternion is computed from it | ABSTRACT |
| Wu et al., journal paper [@wu2009integrated] | single thruster with one-axis thrust, 0 ≤ u ≤ u₊; wheel torques about three axes, bounded; body rate bounded (0.8 deg/s) | rigid body, quaternion kinematics, linear relative orbital motion | open-loop minimum-fuel trajectory optimization over thrust and torque together (pseudospectral); not a feedback law | FULL |
| CanX-4 and CanX-5 flight results [@roth2016canx45; @bonin2015canx45] | four cold-gas nozzles on one face (one thrust axis, 12.5 to 50 mN); three orthogonal reaction wheels; about 6 to 6.5 kg | linear relative orbital motion for the control law | LQR computes the thrust; the attitude system slews the thrust axis to the commanded direction before each thrust | PARTIAL (nearly complete) |
| CanX-4/-5 design theses [@eyer2009thesis; @roth2010thesis; @newman2015thesis] | as above (design values: 5 mN per nozzle, about 7 kg) | as above | attitude target is the unit vector along the desired thrust; slew, then thrust; prediction of the target over the slew time | FULL for the sections on attitude targeting; PARTIAL for [@newman2015thesis] |

Statements used in this project, each with its source:

- A spacecraft whose thruster "can only produce force in one direction in the body
  frame" is treated as underactuated [@hakima2020concurrent] (abstract). Hakima's
  thesis defines this by counting inputs against degrees of freedom
  [@hakima2020thesis] (p. 108).
- "Assuming the thruster is fixed in the spacecraft BF frame, the spacecraft must change
  attitude to change thrust direction", and because a slew takes time "the thruster
  cannot fire in any direction in a neighboring time interval. Hence, the translational
  and rotational dynamics are coupled" [@wu2009integrated] (Section 2).
- On CanX-4/-5, "having only one axis of thrust requires that the attitude control
  system be able to quickly slew the spacecraft during formation flight"
  [@roth2016canx45] (Section 2.2).

### 2.2 Two strategies in the literature

- **Concurrent steering.** The thrust axis is steered towards a desired force direction
  while the thruster fires. A translational law produces a desired acceleration vector;
  its norm gives the thrust magnitude and its direction gives the attitude command
  [@hakima2020thesis] (Section 6.3). The sources read at abstract level describe their
  methods in the same terms [@muralidharan2017concurrent; @oland2013underactuated].
  Hakima attributes the construction to the control of vertical take-off aerial
  vehicles [@hakima2020thesis] (p. 112); those sources were not read here.
- **Slew, then thrust.** A translational law computes the next thrust vector, the
  attitude system turns the thrust axis onto it, and the thruster fires when the
  pointing error is small enough. This is how CanX-4 and CanX-5 flew: a 75 s control
  period, 60 s of it for reorienting the thrust axis by up to 180°, and a thrust that is
  not executed unless the pointing error is below 6° and the transverse rate below
  0.3 deg/s [@roth2016canx45] (Section 4). The design theses note the cost: the slew
  time delays the thrust, so the attitude target has to be predicted ahead
  [@eyer2009thesis] (Section 4.10.7), [@roth2010thesis] (Section 5.3).

Wu et al. treat both problems as one open-loop optimization and report that the optimal
solution itself begins with a slew before the first thrust [@wu2009integrated]
(Section 5.1).

### 2.3 Braking and reversal by reorientation

- The CanX-4/-5 design contains an explicit braking maneuver: after separation the
  relative velocity "must be countered by thrusting in the opposite direction", the
  arresting thrust is converted into an attitude target, and the attitude system
  "begins to slew the deputy prior to initiating the thrust" [@eyer2009thesis]
  (Section 4.9). This is design work before launch, not a flight result.
- In flight, the attitude system was commissioned with "a series of reorientations
  ranging from 45-180 degrees" before thrusts [@newman2015thesis] (Section 4.1.1), and
  the flight software allots 60 s for a reorientation of up to 180°
  [@roth2016canx45; @bonin2015canx45].
- None of the feedback-control papers on concurrent steering, at the level read,
  discusses a reversal of the thrust direction for braking.

So turning a single thrust axis around to decelerate is documented engineering practice
for this class of spacecraft, at slew rates of about 3 deg/s on a 6 to 7 kg
nanosatellite. It is not something this project has done (Section 2.5).

### 2.4 What the literature read does not contain

- **No controllability or reachability theorem** for the translation of a spacecraft
  through its attitude was found in any source read. Underactuation is asserted by
  counting inputs. The stability results that exist are for specific closed loops and
  carry conditions: non-zero thrust [@oland2013underactuated] (abstract), a non-zero
  desired acceleration [@hakima2020thesis] (p. 112). This project therefore makes no
  controllability claim by citation.
- **No source matches this project's configuration.** Every source of Section 2.1 that
  states a wheel count has three orthogonal wheels; none of them has four wheels in a
  pyramid, a 6U bus or a 100 mN thruster. The closest in size are CanX-4/-5 (6 to 7 kg, 12.5 to 50 mN) and Hakima's
  8U at 16 kg with 1.25 mN.
- **No slew-rate limit of 0.5 deg/s** appears anywhere. The only rate bound found in
  this class is 0.8 deg/s per axis in the optimization study of Wu et al., for a much
  larger spacecraft (inertia 18 to 39 kg·m²) [@wu2009integrated] (Section 5).

Not read, and therefore not used for any claim: the full texts of
[@muralidharan2017concurrent], [@oland2013underactuated], [@wu2009decoupled] and the
journal text of [@hakima2020concurrent]; several related titles known only from their
records ([source_verification.md](source_verification.md), Section 4).

### 2.5 Where this project stands

The project's task is narrower than either strategy of Section 2.2. The attitude
reference is prescribed and constant: it puts the thrust axis on the positioning axis
for the whole run. No controller turns a desired force into an attitude reference, so
none can ask for a braking burn or a lateral correction. The PID and LQR families
correspond to the slew-then-thrust practice only in their pointing gate (they thrust
when the pointing error is below a threshold, as CanX-4/-5 did with a 6° threshold
[@roth2016canx45]); the MPC and MPPI families steer wheels and thrust together, but
towards the same fixed attitude.

Consequences, stated at the right level
([integrated_model.md](integrated_model.md), Section 4):

- that the thruster cannot brake is true at one instant and true within the prescribed
  task; it is not true of the spacecraft over a maneuver;
- that braking in the experiments comes only from the opposing force follows from the
  fixed reference, not from the actuator set;
- reorientation-based braking and lateral correction are supported by the literature as
  practice for this class (Section 2.3) and by this project's analysis of the time they
  would take, and by no simulation of this project.

## 3. Rigid-body dynamics, quaternion kinematics and wheel arrays

- **Equations of motion.** The model is a rigid body with internal wheel momentum:
  total angular momentum J ω + A h, wheel torque acting on the body and, with opposite
  sign, on the wheel. The standard reference is Markley and Crassidis
  [@markley2014fundamentals]: quaternion kinematics (Section 3.2.1), rigid-body dynamics
  and internal torques (Sections 3.3.2 and 3.3.5), reaction wheels and redundant wheel
  configurations (Section 4.8). Only the table of contents of this book was read in
  this review; the section numbers are from it, and the equations of the project were
  not compared with the text. The project's own evidence for its equations is
  numerical: conservation of inertial angular momentum, fourth-order convergence and
  agreement with the two reduced models (tests listed in
  [verification.md](verification.md)).
- **The same model in the spacecraft class of Section 2.** Hakima uses unit-quaternion
  kinematics and Euler's rigid-body equation with the body-frame thrust rotated into
  the inertial frame [@hakima2020thesis] (Eqs. 6.1 to 6.4); Wu et al. use quaternion
  kinematics, Euler's equation and the thrust axis rotated by the quaternion
  [@wu2009integrated] (Eqs. 3 to 9). Neither carries wheel momentum as a state, and
  neither models wheel momentum saturation; this project does.
- **Four-wheel pyramid.** Navabi and Hosseini use four wheels in a pyramid with the
  spin axes tilted 35.264° from the body xy plane, rotated 45° about the body z axis,
  and allocated by the right pseudoinverse. This was read in the journal version of
  their work [@navabi2018modares] (Eqs. 9 and 10; in Persian, read in part); the
  conference paper cited by the project [@navabi2017fl] was read at abstract level
  only, and its abstract does not mention the pyramid.
- **Why 35.26°.** For symmetric wheel arrays, Markley et al. show that an elevation of
  35.26° "results in the largest minimum dimension" of the torque and momentum
  envelopes, and that for four wheels the minimum momentum storage is 1.633 times that
  of one wheel [@markley2010envelopes] (Section IV; preprint read). Hablani obtains the
  same optimum cant angle for equal torque requirements about the three axes
  [@hablani1993sizing]. Both state that the best angle depends on the requirements.
  Markley et al. place the wheels at azimuths 0°, 90°, 180°, 270°; the project and
  Navabi and Hosseini use 45°, 135°, 225°, 315°, which is the same array rotated about
  its axis.
- **Agreement with the project's numbers.** 1.633 × 4 mN·m = 6.53 mN·m, the
  worst-direction torque authority computed by the project's analysis script; the
  per-body-axis values (9.24 mN·m, 34.6 mN·m·s) follow from A Aᵀ = (4/3) I. The
  project's figures are computed, not cited; the publication confirms the
  worst-direction factor.
- **Four wheels on small spacecraft.** NASA's state-of-the-art report says that "a
  four-wheel configuration is often used to provide fault tolerance" and that wheels
  are often mounted skewed [@nasa_soa_gnc] (Section 5.2). The flown 6U spacecraft read
  here used three orthogonal wheels: ASTERIA [@pong2018asteria] and Lunar Flashlight
  [@mcelrath2023lfl]. Four wheels in a pyramid on a 6U are a selection of this
  project, consistent with practice but not taken from a flown 6U.

## 4. Hardware basis: bus, wheels and slew rates

### 4.1 Bus mass, geometry and inertia

| Quantity | Project | Published | Source |
|---|---|---|---|
| Mass | 11 kg | 6U "typical maximum mass" 12.00 kg; larger by waiver | [@cds_rev14_1] Table 1; [@cds_6u_rev1] 3.2.9 |
| | | ASTERIA (flown 6U, no propulsion) 10.165 kg, measured | [@pong2018asteria] Table 2 |
| | | 6U with a 100 mN-class thruster: 14 kg reference CubeSat | [@vacco_argomoon] |
| Envelope | 0.1 × 0.2 × 0.3 m | 100.0 × 226.3 × 366.0 mm | [@cds_rev14_1] Appendix B drawing; [@cds_6u_rev1] |
| | | ASTERIA chassis 106.2 × 239.4 × 366 mm | [@pong2018asteria] Table 2 |
| Inertia | diag(0.1192, 0.0917, 0.0458) kg·m², uniform box 0.1 × 0.2 × 0.3 m at 11 kg | ASTERIA, arrays deployed, measured: 0.0969, 0.1235, 0.1918 kg·m² | [@pong2018asteria] Table 2 |
| Centre of mass | at the geometric centre; thrust line through it | allowed offset ±4.5, ±2, ±7 cm; ASTERIA measured 1 to 6 mm | [@cds_rev14_1] Table 2; [@pong2018asteria] |

- The mass is inside the published range. It is a selection, not a value from a source.
- **The box dimensions are not the 6U envelope.** 0.1 × 0.2 × 0.3 m is the nominal
  "six 10 cm units" idealization; the specification envelope is 13 % and 22 % longer in
  the two larger dimensions. A uniform box of the specification envelope at 11 kg would
  have diag(0.170, 0.132, 0.056) kg·m² (m (b² + c²)/12), which is 1.22 to 1.44 times
  the project values.
- **A uniform box is not supported by any source.** The one measured 6U inertia set
  found (ASTERIA, with deployed arrays) differs from both boxes, most on its largest
  axis. The project's inertia is an assumption of class U for its values and D for its
  arithmetic. The plant-variation experiment covers inertia scaled by 0.5 to 2.0 and
  principal axes rotated by up to 40° ([recovery_results.md](recovery_results.md),
  Section 4.4), which includes the specification-envelope box but not the ASTERIA
  inertia ratios.

### 4.2 Reaction wheels

| Quantity | Project | Published | Source |
|---|---|---|---|
| Wheel torque limit | 4 mN·m | RWp015: maximum torque 0.004 N·m | [@bct_rw_2025]; [@nasa_soa_gnc] Table 5-3 |
| Wheel momentum capacity | 15 mN·m·s | RWp015: maximum momentum 0.015 N·m·s | same |
| Wheel mass, size, peak power | not modelled | 0.13 kg, 42 × 42 × 19 mm, 5.5 W | same |

- Both limits are the manufacturer's datasheet values and are repeated in NASA's
  report. The datasheet does not give a wheel speed limit, rotor inertia, friction or a
  torque-speed curve; the model's torque limit is independent of wheel speed, which is
  an idealization.
- **Sizing.** The manufacturer pairs the 15 mN·m·s class with a 4 kg 3U and the
  50 mN·m·s class with a 14 kg 6U [@bct_adcs_2025]; Lunar Flashlight, a flown 6U, used
  three 50 mN·m·s wheels with 7 mN·m [@mcelrath2023lfl]. The RWp015 is therefore small
  for a 6U by the manufacturer's own pairing. This matters for the momentum results
  (wheels full after about 1750 s at 10 µN·m), which would scale with the capacity.
- The integrated unit XACT-15 lists a maximum torque of 0.005 N·m, not 0.004
  [@bct_adcs_2025]; the datasheets do not explain the difference. The project uses the
  bare-wheel value.

### 4.3 Slew rates

| Source | Figure |
|---|---|
| Project requirement R4 | 0.5 deg/s, soft |
| BCT XACT-50 on a 14 kg 6U [@bct_adcs_2025] | "up to 10 deg/sec" (capability, not a limit); slewing error specified at 1 deg/s |
| Lunar Flashlight, 6U, under wheel control [@mcelrath2023lfl] | rotations at 4 and 6 deg/s |
| CanX-4/-5, about 6.5 kg [@roth2016canx45; @bonin2015canx45] | up to 180° in 60 s, an average of 3 deg/s |
| Wu et al., optimization study, large spacecraft [@wu2009integrated] | body-rate bound 0.8 deg/s per axis |
| Slew-rate-limited quaternion feedback [@wie2002rapid] | a slew-rate limit among the constraints of the control logic (abstract; simulated with control moment gyros) |

**No source gives 0.5 deg/s.** The value comes from the project's earlier attitude
model and is a conservative assumption: it is 6 to 20 times below the rates published
for spacecraft of this size. It is the single assumption that most shapes the
conclusions about reorientation: a 180° thrust reversal takes at least 360 s at
0.5 deg/s, 60 s at the CanX-4/-5 rate, and about 12 to 15 s if only the modelled wheel
torque and momentum limit it (by analysis, [integrated_model.md](integrated_model.md),
Section 4.4). At 3 deg/s about the axis of largest inertia the body would carry
6.2 mN·m·s, 18 % of the wheel set's 34.6 mN·m·s (by arithmetic).

## 5. Propulsion: one 100 mN thruster and the average-thrust model

Part II, Section 13, has the full survey. The points that matter for the integrated
model:

- **100 mN is a real thrust class on 6U spacecraft.** The Bradford ECAPS 100 mN HPGP
  thruster has a thrust range of 30 to 100 mN [@ecaps_100mn]; the ArgoMoon propulsion
  system "uses one 100 mN green thruster" on a 14 kg CubeSat [@vacco_argomoon];
  Lunar Flashlight carried four 100 mN thrusters [@kilcoin2022ascent; @mcelrath2023lfl].
  A single 100 mN thruster on an 11 kg 6U is therefore a literature-informed selection.
- **No source describes a thruster of this class that is throttled continuously from
  zero.** They are on-off devices with a smallest impulse: minimum impulse bit ≤ 5 mN·s
  [@ecaps_100mn]; 3.6 mN·s measured, rise time about 70 ms and decay about 100 ms
  [@kilcoin2022ascent] (Table 1); in flight, pulses between 50 and 950 ms at 1 Hz
  [@mcelrath2023lfl]. The 30 to 100 mN range of the ECAPS thruster is listed beside an
  inlet-pressure range and is not described as a commanded throttle.
- **The average-thrust model is supported in principle.** For a pulse-width
  pulse-frequency modulator, "in its linear range, the average torque produced equals
  the demand torque input"; the limits named are the deadband, the minimum pulse width
  and saturation [@song1999pwpf] (conference version read). Lunar Flashlight used
  exactly this in flight: "the thruster pulse width choice combined with a 1 Hz firing
  rate produces an average torque level" [@mcelrath2023lfl]. No text was found that
  states the condition usually given for averaging, that the pulse period be short
  compared with the vehicle dynamics; the standard textbooks were not accessible.
- **Where the model is weakest** (by arithmetic from the cited values, not simulated):
  with a 5 mN·s minimum impulse bit and one pulse per 0.5 s controller interval, the
  smallest non-zero average thrust is 10 mN. That is exactly the thrust needed to hold
  position against the benchmark force. The fine modulation around 10 mN on which the
  steady-state results rest (position RMS of millimetres) is below the resolution of
  such a thruster at that pulse rate; a real system would show a limit cycle
  (Section 13.4 estimates its size for a faster pulse rate). Short pulses also deliver
  more impulse than force times on-time: 27 mN·s for a 150 ms pulse on Lunar
  Flashlight [@mcelrath2023lfl].
- **Thrust and wheels together.** Lunar Flashlight did not use its wheels during
  thruster maneuvers "since the thruster torques would overwhelm their torque
  capability" [@mcelrath2023lfl]. The project assumes the thrust line passes through
  the centre of mass and tests offsets of up to 5 mm
  ([recovery_results.md](recovery_results.md), Section 4.4); a 100 mN thrust with a
  40 mm offset would equal the wheel torque limit of one wheel (by arithmetic).

## 6. Foundations of the four controller architectures

| Architecture | Foundation | Source and access | What the project does differently |
|---|---|---|---|
| Attitude PID | quaternion-error feedback with rate damping; Lyapunov stability of proportional-derivative quaternion laws | [@wie1985quaternion] (abstract: large-angle maneuvers with reaction jets, Lyapunov analysis); [@wen1991attitude] (abstract: "globally stable" laws of proportional-derivative plus feedforward form); [@wie1989quaternion] (METADATA only) | adds an integral state and anti-windup [@astrom2008feedback], pole placement on the local model, 2 Hz sampling; no global stability is claimed |
| Slew-rate limit in the attitude laws | saturation of the attitude-error term so that a large slew proceeds at a bounded rate | [@wie2002rapid] (abstract: retargeting logic under "actuator saturation, slew rate limit, control bandwidth limit") | the project's limiter was derived for its own laws; the form used in the publication was not read |
| Axial PID and axial LQR | PID with anti-windup; discrete LQR on the exact zero-order-hold double integrator | [@astrom2008feedback]; [@franklin2015feedback]; [@anderson1990optimal] | unchanged from the translational study |
| Feedback-linearization LQR (attitude) | input-output linearization with the quaternion vector part as output, LQR on the resulting double integrators, pseudoinverse wheel allocation | [@navabi2018modares] (journal version, PARTIAL: outputs, LQR weights Q = 0.1 I₆, R = 100 I₃, gains 0.0316 and 0.2535, pyramid); [@navabi2017fl] (abstract: input-output linearization, zero dynamics, torque distribution); theory in [@khalil2002nonlinear] (Chapter 13) and [@slotine1991applied] | sampled at 2 Hz with held torque, error limit for the slew rate, model mismatch and wheel limits; the law is nonlinear state feedback and the LQR property is not claimed for the simulated loop |
| MPC | nonlinear model predictive control; single shooting; limited-memory BFGS | [@rawlings2017mpc]; [@liu1989limited]; [@nocedal2006numerical] | no terminal constraint or set, fixed iteration count, bounds by parameterization, soft state penalties; no stability or feasibility guarantee |
| MPPI | sampling-based path-integral control: cost-weighted average of sampled input perturbations with weights exp(−S/λ) | [@williams2017mppi] (METADATA; the related preprint was read: control-affine dynamics assumed); [@williams2018information] (manuscript PARTIAL: derivation without the control-affine assumption, constraints handled by clamping inside the rollout) | normalized cost spread, several annealed rounds per update, no control-cost correction term; an annealed sampling optimizer in the MPPI family, not the published control law |
| Thrust gate on pointing error (PID, LQR) | thrust withheld until the thrust axis is on target | CanX-4/-5: thrust not executed above 6° pointing error or 0.3 deg/s [@roth2016canx45] | gate of 0.5° to 1.5°, chosen by the tuning search |
| Guidance from a desired force to an attitude reference | concurrent steering or slew-then-thrust (Section 2.2) | [@hakima2020thesis]; [@eyer2009thesis] | **not implemented in this project** |

The benchmark used to check the project's feedback-linearization law reproduces the
published gains (0.0316, 0.2535) to four decimals
(`results/attitude_benchmark/navabi.json`). One detail is unresolved: the project's
benchmark uses target Euler angles [10, −30, 40]°, taken from the project's copy of the
conference paper, while the journal version lists six maneuvers of which none is
[10, −30, 40]° (the first is [20, −30, −40]°). The conference paper could not be
re-read, so the angles are recorded as unverified. The gain check does not depend on
them.

## 7. Parameter provenance

Classes as in Section 1: **L** literature or hardware specification, **D** derived,
**S** literature-informed selection, **H** hypothetical benchmark condition, **U**
unsupported or unverified.

| Parameter, assumption or requirement | Value | Class | Basis |
|---|---|---|---|
| Mass | 11 kg | S | below the 12.00 kg typical maximum [@cds_rev14_1]; between a flown 6U without propulsion, 10.165 kg [@pong2018asteria], and 14 kg for a 6U with a 100 mN thruster [@vacco_argomoon] |
| Body dimensions for the inertia | 0.1 × 0.2 × 0.3 m | U | nominal-unit idealization; the specification envelope is 100.0 × 226.3 × 366.0 mm [@cds_rev14_1] |
| Inertia | diag(0.1192, 0.0917, 0.0458) kg·m² | D from a U assumption | uniform box; no source supports a uniform mass distribution; measured 6U values differ [@pong2018asteria] |
| Centre of mass at the geometric centre, thrust line through it | offset 0 | U | within the allowed range [@cds_rev14_1] but not a published value; offsets up to 5 mm tested |
| Number of wheels | 4 | S | four wheels "often used to provide fault tolerance" [@nasa_soa_gnc]; flown 6U spacecraft read here used three [@pong2018asteria; @mcelrath2023lfl] |
| Wheel arrangement | pyramid, 35.26° from the body xy plane, azimuths 45° + k·90° | L for the geometry, S for its use here | geometry as in [@navabi2018modares]; angle maximizes the worst-direction envelope [@markley2010envelopes; @hablani1993sizing] |
| A Aᵀ = (4/3) I, authority 9.24 / 6.53 mN·m, capacity 34.6 mN·m·s | | D | computed and tested; worst-direction factor 1.633 agrees with [@markley2010envelopes] |
| Wheel torque limit | 4 mN·m | L | BCT RWp015 datasheet [@bct_rw_2025]; [@nasa_soa_gnc] Table 5-3 |
| Wheel momentum capacity | 15 mN·m·s | L | same |
| Use of the RWp015 on a 6U | | S | the manufacturer pairs the 50 mN·m·s class with a 6U [@bct_adcs_2025] |
| Torque limit independent of wheel speed; no friction, imbalance or speed limit | | U | not in the datasheet; idealization |
| No momentum unloading | | S | flown systems carry magnetorquers for it [@pong2018asteria; @roth2016canx45]; left out on purpose |
| Thrust maximum | 100 mN | S | thrust class of [@ecaps_100mn; @vacco_argomoon; @kilcoin2022ascent] |
| One thruster, unilateral, body-fixed | along body +z | S | spacecraft class of Section 2; CanX-4/-5 single thrust axis [@roth2016canx45]; ArgoMoon single 100 mN thruster [@vacco_argomoon] |
| Continuously variable thrust 0 to 100 mN | duty-cycle average | S for the averaging, U as hardware | averaging of pulsed thrust [@song1999pwpf; @mcelrath2023lfl]; no continuously throttled 100 mN thruster found; resolution limit in Section 5 |
| No thrust transients, minimum impulse bit or pulse nonlinearity | | U | published values exist [@kilcoin2022ascent; @mcelrath2023lfl] and are not modelled |
| Constant opposing force | −10 mN along the positioning axis | **H** | not an orbital disturbance: two to five orders of magnitude above drag and solar pressure (Section 15); present because the task fixes the attitude reference |
| Free space: no gravity, orbit or gravity-gradient torque | | S | adequate over minutes and metres for the axial motion (Section 19, item 1); the sources of Section 2 that model orbits include these terms |
| Rigid body, constant mass | | S | standard in the sources of Section 2 [@hakima2020thesis; @wu2009integrated] |
| Slew-rate limit R4 | 0.5 deg/s | U | no source; conservative against 3 to 10 deg/s published for this size (Section 4.3) |
| Prescribed constant attitude reference | thrust axis on the positioning axis | S (task definition) | narrower than the practice of Section 2.2; the reason braking depends on the opposing force |
| Plant step | 0.05 s | S | of the order of a valve response time (Section 16) |
| Controller update interval | 0.5 s | S | project choice; published rates nearby: attitude loop 2 s on CanX-4/-5 [@roth2016canx45], 5 Hz commands on ASTERIA [@pong2018asteria], 1 Hz thruster pulses on Lunar Flashlight [@mcelrath2023lfl]; sensitivity measured in the experiments |
| Maneuver | 20° attitude error, 1 m step | H | benchmark; scale comparable to docking and inspection repositioning (Section 16) |
| Pointing objectives R6, R8 | 60 arcsec band, 30 arcsec RMS | U | no source; for scale, an integrated attitude unit specifies about ±10 to ±25 arcsec (1σ) pointing accuracy [@bct_adcs_2025] |
| Position and velocity objectives R7, R10, R11, R12 | 20 mm, 10 mm RMS, 1 mm/s, 5 % | H | benchmark objectives; order of magnitude of intra-vehicular docking only (Section 18) |
| Lateral-speed objective R13 | 1 mm/s | U | no source |
| Momentum warning level R5 | 0.8 h_max | U | project choice |
| Disturbance-torque levels of the experiments | up to 50 µN·m | U | parametric levels, not an environment model |
| Sensor-noise levels | | U | project choices ([requirements.md](requirements.md)) |
| Navabi benchmark case | J = diag(4, 4, 3) kg·m², Q = 0.1 I, R = 100 I, wheel inertia 5 × 10⁻⁴ kg·m² | L | [@navabi2018modares] (journal version) |
| Navabi benchmark mass and target angles | 60 kg; [10, −30, 40]° | U | from the project's copy of [@navabi2017fl]; not found in the journal version; not re-read |

## 8. Claim-to-source table

Each technical claim the final report is likely to make, with the key to cite and the
level at which the source supports it.

| Claim | Cite | Support |
|---|---|---|
| A spacecraft with one unilateral body-fixed thruster and three-axis attitude control is underactuated in translation | [@hakima2020concurrent] | abstract, verbatim |
| With a body-fixed thruster the attitude must change to change the thrust direction, which couples translation and rotation | [@wu2009integrated] | full text, Section 2 |
| Translation of such a spacecraft is controlled in the literature by steering the thrust axis towards a desired force direction | [@hakima2020thesis]; [@oland2013underactuated]; [@muralidharan2017concurrent] | thesis chapter in full; the two papers at abstract level |
| A flown nanosatellite pair with one thrust axis slewed before each thrust, up to 180° in 60 s, and withheld thrust above 6° or 0.3 deg/s | [@roth2016canx45]; [@bonin2015canx45] | text read |
| A braking burn is obtained by slewing the thrust axis against the velocity | [@eyer2009thesis] | Section 4.9, design work before launch |
| Rigid-body dynamics with wheel momentum; quaternion kinematics | [@markley2014fundamentals] | contents only; standard reference, equations not compared |
| Four-wheel pyramid at 35.26° with pseudoinverse allocation | [@navabi2018modares]; [@markley2010envelopes] | journal version in part; preprint in full |
| 35.26° maximizes the worst-direction torque and momentum of a symmetric four-wheel array | [@markley2010envelopes]; [@hablani1993sizing] | text read; both say the angle depends on requirements |
| Wheel limits 4 mN·m and 15 mN·m·s | [@bct_rw_2025]; [@nasa_soa_gnc] | datasheet and report table |
| 6U mass limit and envelope | [@cds_rev14_1] | Table 1 and Appendix B |
| 100 mN thrusters exist and have flown on 6U spacecraft | [@ecaps_100mn]; [@vacco_argomoon]; [@mcelrath2023lfl] | text read |
| Pulsed thrusters realize a commanded force on average | [@song1999pwpf]; [@mcelrath2023lfl] | conference version; flight paper |
| The −10 mN force is far above orbital disturbance forces | [@ecss_e_st_10_04c] with the derivation of Section 15 | density table read; force computed here |
| Feedback-linearization attitude law with LQR | [@navabi2017fl]; [@navabi2018modares]; [@khalil2002nonlinear] | abstract; journal version in part; textbook chapter title |
| Quaternion-error feedback | [@wie1985quaternion]; [@wen1991attitude] | abstracts |
| Slew-rate limit in quaternion feedback | [@wie2002rapid] | abstract |
| MPC | [@rawlings2017mpc] | book |
| L-BFGS | [@liu1989limited]; [@nocedal2006numerical] | records; book |
| MPPI | [@williams2017mppi]; [@williams2018information] | record and related preprint; manuscript in part |

Claims with **no** source, which the report must present as this project's own
assumptions, analysis or results: the 0.5 deg/s limit; the inertia; every objective
value; the time bounds for reorientation; the local controllability ranks; all
closed-loop results.

## 9. Corrected interpretations, unsupported claims and gaps

### 9.1 Interpretations corrected in this revision

| Earlier statement | Corrected statement |
|---|---|
| The thruster cannot brake; the opposing force is the only braking authority of the spacecraft | True at one instant and within the prescribed task (fixed attitude reference). The spacecraft can reverse its thrust direction by a 180° slew; this is published practice for the class (Section 2.3) and was analysed, not simulated, here |
| Lateral velocity cannot be removed by this actuator set | It is not removed by these controllers. It can be removed by tilting the thrust axis while thrusting, at the cost of pointing accuracy and time |
| The 0 mN case is a limit of the actuator set | It is a limit of the prescribed task and of controllers without a guidance layer |
| These limits are structural; no controller can remove them | A controller with attitude-reference generation could; none was built |
| Large slews fail for a physical reason | They fail because of the 0.5 deg/s limit, which is a project assumption well below published rates (Section 4.3), together with the benchmark force |
| The pyramid and its angle are taken from the conference paper of Navabi and Hosseini | The geometry was confirmed in the journal version; the reason for the angle is in [@markley2010envelopes] |
| Wheel limits from NASA's report (recorded from notes) | Confirmed from the manufacturer's datasheet and the report's table |
| The spacecraft is a 0.1 × 0.2 × 0.3 m box | That is an idealization; the 6U envelope is larger, and the inertia is unsupported |

### 9.2 Claims that remain unsupported or unverified

1. The slew-rate limit of 0.5 deg/s (no source; conservative).
2. The inertia tensor (uniform box of nominal dimensions).
3. Every performance objective value (pointing, position, velocity, lateral speed,
   overshoot, settling bands).
4. A continuously throttled 100 mN thruster as hardware; the validity of the
   average-thrust model at a 0.5 s update interval near 10 mN.
5. Use of the 15 mN·m·s wheel class on a 6U, and four wheels in a pyramid on a 6U, as
   flown practice.
6. Maneuver-level controllability of the translation: argued and bounded by analysis,
   supported as practice by the literature, proved nowhere in the sources read, and not
   demonstrated in simulation.
7. The target angles and mass of the Navabi benchmark as used by the project.
8. The equations of the project against the text of [@markley2014fundamentals] (not
   compared; verified numerically instead).
9. Content of sources read at abstract or record level only: [@wie1989quaternion],
   [@wie1985quaternion], [@wen1991attitude], [@wie2002rapid],
   [@muralidharan2017concurrent], [@oland2013underactuated], [@wu2009decoupled], the
   journal text of [@williams2017mppi].

### 9.3 Sources that could not be accessed

Listed with reasons in [source_verification.md](source_verification.md), Section 4.
The ones that matter most: the full texts of the three papers on underactuated
translational control named above; the conference paper of Navabi and Hosseini; the
chapter text of Markley and Crassidis; the textbooks of Sidi and Wie on pulse
modulation; a Mars Cube One attitude-control paper (for a 6U slew rate).

## 10. References recommended for the final report

For a 5 to 8 page IEEE report, about twenty references carry the argument. In order of
importance within each group:

| Purpose | Keys |
|---|---|
| Spacecraft class and underactuation | [@hakima2020concurrent], [@oland2013underactuated], [@muralidharan2017concurrent], [@wu2009integrated] |
| Flown precedent for a single thrust axis steered by attitude | [@roth2016canx45], [@bonin2015canx45] |
| Dynamics and wheel array | [@markley2014fundamentals], [@markley2010envelopes] |
| Hardware and bus parameters | [@bct_rw_2025], [@cds_rev14_1], [@nasa_soa_gnc], one of [@ecaps_100mn] or [@vacco_argomoon] |
| Average-thrust model and its flight use | [@song1999pwpf], [@mcelrath2023lfl] |
| Attitude laws | [@navabi2017fl], [@wie1985quaternion] or [@wen1991attitude], [@wie2002rapid] |
| LQR, MPC, MPPI | [@anderson1990optimal], [@rawlings2017mpc], [@liu1989limited], [@williams2017mppi], [@williams2018information] |
| The −10 mN force is not an orbital disturbance | [@ecss_e_st_10_04c] |

Use with care or leave out: [@wie1989quaternion] (not read at all; cite only for the
existence of the method), [@navabi2018modares] (in Persian; cite beside the conference
paper when the pyramid geometry or the LQR weights are quoted), the theses
[@hakima2020thesis; @eyer2009thesis; @roth2010thesis; @newman2015thesis] (cite where a
specific statement is quoted), and the web and tertiary entries of Part II.

## Part II. Supporting survey: axial channel and benchmark conditions

The sections below were written for the one-axis translational study (search of
2026-12-04) and are kept with corrections of interpretation only. "The benchmark" in
them is the axial channel of the integrated model with the attitude fixed on the
positioning axis. Statements there about braking refer to that fixed-attitude model
(Section 2.5).

## 11. Baseline of the axial benchmark

Values of the axial channel (unchanged by this review; classes in Section 17).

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

## 12. 6U CubeSat mass and propulsion characteristics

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

## 13. Thruster force ranges and the continuous-thrust approximation

### 13.1 Technology ranges

Summary ranges from the NASA state-of-the-art report [LITERATURE, V2] [@nasa_soa_propulsion]:

| Technology | Thrust | Isp (s) |
|---|---|---|
| Cold gas | 10 µN – 3.6 N | 40 – 110 |
| Hydrazine monopropellant | 0.25 – 28 N | 180 – 285 |
| Alternative ("green") mono/bipropellant | 50 mN – 22 N | 150 – 310 |
| Electrothermal | 0.1 mN – 1 N | 20 – 350 |
| Electrospray | 20 µN – 20 mN | 225 – 3000 |
| Hall-effect | 0.25 – 55 mN | 200 – 1920 |

### 13.2 Specific products and flight systems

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

### 13.3 Thrust-to-mass comparison [DERIVED]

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

### 13.4 Continuous averaged thrust versus pulsed reality

- Chemical and most cold-gas CubeSat thrusters are solenoid-valve on/off devices. The MarCO datasheet gives a minimum impulse bit of 0.5 mN·s and valve response < 20 ms [LITERATURE] [@vacco_marco_mips]. On 11 kg that is $\Delta v_{min} = 0.5\times10^{-3}/11 = 4.5\times10^{-5}$ m/s [DERIVED].
- The CanX-4/-5 controller converted the LQR acceleration to an impulse over a 75 s control period (60 s to slew the single thrust axis, 10 s thrust window, on-time capped at 15 s), and withheld commands smaller than the minimum impulse bit; the mean interval between thrusts in one experiment was 8 min 40 s [LITERATURE] [@roth2016canx45]. That is impulsive control at a rate three orders of magnitude slower than the benchmark's 0.05 s step.
- Proportional (continuously throttled) thrust does exist, but at lower force: 0.1–10 mN per nozzle for the NanoProp 6U [LITERATURE, V2] [@nasa_soa_propulsion]. The MarCO datasheet also lists "closed-loop, variable thrust control" without quantifying the range [LITERATURE] [@vacco_marco_mips]. No source was found for a continuously throttled 0–100 mN CubeSat thruster.
- Consequence for the model [DERIVED]: if the 0.1 N thruster were on/off with a minimum on-time equal to the plant step, one pulse gives $F_{max}\,\Delta t = 0.1 \times 0.05 = 5$ mN·s, i.e. $\Delta v = 4.5\times10^{-4}$ m/s. Holding position against $F_d$ needs a 10 % duty cycle ($\lvert F_d\rvert / F_{max}$), e.g. one 0.05 s pulse every 0.5 s. The resulting limit cycle has a velocity ripple of about $\pm 0.2$ mm/s and a position ripple of about 0.02 mm ($(\Delta v/2)^2 / (2 a_2)$ with $\Delta v = 0.41$ mm/s net). The duty-cycle average is therefore a good approximation of *this* plant at a 0.05 s pulse quantum; it is not a good approximation of a CanX-style 75 s control cadence.

## 14. Translational positioning and proximity-operations performance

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

## 15. External disturbance forces and assessment of the −10 mN opposing force

### 15.1 Inputs

- Atmospheric total density, JB-2006, ECSS Table G-4 [LITERATURE] [@ecss_e_st_10_04c]. Activity definitions: low $F_{10.7}=65$, $A_p=0$; moderate 140, 15; high long-term 250, 45 [LITERATURE, V2]. The standard warns of up to ±100 % density variation at 400–500 km for some conditions [LITERATURE, V2].

| Altitude | Low | Moderate | High (long term) | High (short term) |
|---|---|---|---|---|
| 400 km | $4.63\times10^{-13}$ | $4.22\times10^{-12}$ | $1.09\times10^{-11}$ | $1.57\times10^{-11}$ kg/m³ |
| 500 km | $5.44\times10^{-14}$ | $8.60\times10^{-13}$ | $3.04\times10^{-12}$ | $4.95\times10^{-12}$ kg/m³ |

- Orbital speed and mean motion [DERIVED] from $\mu = 3.986\times10^{14}$ m³/s², $R_E = 6378$ km: at 400 km $v = \sqrt{\mu/r} = 7669$ m/s, $n = \sqrt{\mu/r^3} = 1.131\times10^{-3}$ rad/s (period 92.6 min); at 500 km $v = 7613$ m/s, $n = 1.107\times10^{-3}$ rad/s.
- Projected area [ASSUMPTION]: 6U faces 0.1×0.2 = 0.02 m², 0.1×0.3 = 0.03 m², 0.2×0.3 = 0.06 m² (body only, no deployed panels). Drag coefficient $C_d = 2.2$ [ASSUMPTION]; no source was retrieved for this value.
- Solar radiation pressure at 1 AU: $P = S/c = 1361/2.998\times10^{8} = 4.54\times10^{-6}$ N/m² [DERIVED, with $S = 1361$ W/m² as an ASSUMPTION]; the commonly quoted $4.56\times10^{-6}$ N/m² corresponds to $S = 1367$ W/m² [LITERATURE, V3] [@orekit_srp].
- Linearized relative motion (Clohessy–Wiltshire) [@clohessy1960terminal] (background, V3): radial equation $\ddot{x} - 2n\dot{y} - 3n^2 x = a_x$, so a deputy held at a fixed radial offset $x$ must cancel a differential acceleration $3n^2x$; at a fixed cross-track offset $z$, $n^2 z$.

### 15.2 Disturbance table [DERIVED unless noted]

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

### 15.3 What would produce exactly −10 mN on 11 kg? [DERIVED]

| Candidate | Requirement | Verdict |
|---|---|---|
| Aerodynamic drag | $\rho = F / (\tfrac12 v^2 C_d A) = 0.01/(0.5 \times 7669^2 \times 2.2 \times 0.06) = 2.6\times10^{-9}$ kg/m³. Table G-4 gives $3.1$–$4.5\times10^{-9}$ at 140 km and $0.9$–$1.6\times10^{-9}$ at 160 km [LITERATURE] [@ecss_e_st_10_04c]. | Needs ~140–160 km altitude, i.e. final re-entry decay. Not an operational orbit. |
| Solar radiation pressure | $A = 0.01 / 4.56\times10^{-6} \approx 2200$ m² (absorbing). | Solar-sail scale. No. |
| CW radial differential gravity | $x = a/(3n^2) = 9.09\times10^{-4}/3.84\times10^{-6} = 237$ m (247 m at 500 km). | Physically possible: forced station-keeping ~240 m above or below a target. But the force then varies by $4.2\times10^{-5}$ N per metre and is accompanied by Coriolis coupling; it is "constant" only to 0.4 % over a 1 m move. |
| CW cross-track hold | $z = a/n^2 = 710$ m. | Same comment; not a natural mission geometry. |
| Air-bearing table tilt | 19 arcsec (0.093 mm per metre). | Plausible for an imperfectly levelled planar testbed. A patent describes tilting such a table deliberately to impose a gravity-induced acceleration [LITERATURE, V3] [@uspatent10297168]; one testbed paper treats in-plane gravity as negligible and notes that testbeds are usually not thoroughly characterized [LITERATURE] [@banerjee2021slider]. No published residual-acceleration number was verified. |
| Opposing thruster stuck on or leaking | 10 mN is one CPOD thruster, or the top of the NanoProp 6U range [LITERATURE, V2] [@nasa_soa_propulsion]. | Plausible as a *fault* case, not as an environment. No leak-thrust magnitude was found (MarCO-B's leak is reported without one). |

Propellant cost of the opposing force [DERIVED]: cancelling 10 mN costs $0.01 \times 3600 = 36$ N·s per hour. That would exhaust CNAPS-class capacity (16 m/s × 6.5 kg ≈ 100 N·s) in 2.8 h, CPOD (186 N·s) in 5.2 h, MarCO (755 N·s) in 21 h, and LFPS (> 3500 N·s) in 97 h. Over the 300 s run it is 3 N·s.

### 15.4 Conclusion on the −10 mN opposing force

A persistent 10 mN force on an 11 kg 6U is **not representative of any natural LEO environment**. It exceeds aerodynamic drag at 400 km by a factor of 164 (extreme solar activity, largest face) to about 17 000 (low activity, smallest face) — two to four orders of magnitude — and exceeds drag at 500 km and solar radiation pressure by three to five orders of magnitude. The resulting acceleration, $9.09\times10^{-4}$ m/s² ($9.3\times10^{-5}\,g$), can be matched only by (a) forced station-keeping about 240 m radially offset from a reference orbit, where it would not be constant, (b) a 19 arcsec tilt of a ground air-bearing table, or (c) an actuator fault. It should stay labelled [HYPOTHETICAL].

Its real function in the benchmark follows from the prescribed task: with the thrust axis held on the positioning axis and $F_d = 0$, the thruster cannot decelerate the vehicle, so a rest-to-rest move at fixed attitude is impossible. Within that task $F_d$ is the only braking authority. It acts as a stand-in for an opposing thruster or a gravity-like bias, and sets the 9:1 asymmetry between acceleration and braking that makes the problem interesting for constrained controllers. It is not needed by the spacecraft as such, which could brake by reversing its thrust direction (Section 2.3).

## 16. Assessment of the baseline parameters

| Parameter | Baseline | Assessment | Basis |
|---|---|---|---|
| Mass | 11 kg [ASSUMPTION] | **Plausible.** Inside the CDS typical maximum (12 kg) and above a flown 6U without propulsion (10.2 kg). Flown 6U with propulsion are 13.5–14 kg. | [@cds_rev14_1; @eoportal_asteria; @nasa_lunar_flashlight] |
| Max thrust | 0.1 N [ASSUMPTION] | **Plausible** as a 0.1 N green-monoprop thruster or 4 × 25 mN cold gas. High for a single cold-gas thruster (10–50 mN). | [@nasa_soa_propulsion; @vacco_marco_mips; @roth2016canx45] |
| Continuous 0–0.1 N throttling | [ASSUMPTION] | **Not supported as hardware.** Proportional thrust found only up to 10 mN; 0.1 N-class units are pulsed. Acceptable as a duty-cycle average at the 0.05 s step (Section 13.4). | [@nasa_soa_propulsion; @vacco_marco_mips] |
| Unilateral thruster, no opposing thruster | [ASSUMPTION] | **Unusual.** The proximity-operations vehicles surveyed carry 8–12 thrusters for bidirectional force (MarCO 8, CPOD 8, Seeker 12, SPHERES 12, Astrobee 12 nozzles). CanX-4/-5 is the closest analogue: one thrust axis, reoriented by attitude slews (Section 2). The integrated model has the same layout. | [@vacco_marco_mips; @nasa_cpod; @banker2019seeker; @spheres_factsheet; @daley2020astrobee_nozzle; @roth2016canx45] |
| Opposing force | −0.01 N [HYPOTHETICAL] | **Not supported as an orbital environment** (Section 15.4). Supported only as a testbed-tilt, offset station-keeping or fault analogue. | [@ecss_e_st_10_04c] plus derivations |
| Maneuver | 1 m step from rest [HYPOTHETICAL] | **Scale is reasonable** for final approach, docking or inspection repositioning (Astrobee, SPHERES, IDSS scales). Much smaller than demonstrated CubeSat formation control resolution (0.5 m RMS). | [@bualat2021astrobee; @idss_idd_revF; @roth2016canx45] |
| Plant step | 0.05 s [ASSUMPTION] | **Reasonable** as a simulation step: of the order of a valve response time (< 20 ms). Much faster than flown CubeSat translational control cadence (75 s). | [@vacco_marco_mips; @roth2016canx45] |
| Run length | 300 s [ASSUMPTION] | **Reasonable**: 6 × the minimum time (49.4 s). Short relative to the orbit period (5.4 % of 92.6 min), which limits but does not remove the error from ignoring orbital dynamics (Section 19). | [DERIVED] |

## 17. Candidate parameter values for future revisions

These are alternatives only. The baseline in Section 11 is unchanged.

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
| Opposing actuator | Second thruster, $-F_{max} \le F \le F_{max}$ | Matches flown RCS layouts; with it $F_d$ can be set to an environmental value | [LITERATURE] thruster counts, Section 16 |
| Position sensor noise | 2 mm (1σ) with ~10 mm bias | SPHERES metrology variability and accuracy | [LITERATURE] [@spheres_factsheet] |
| Position sensor bias (on orbit) | 50 – 100 mm | CanX-4/-5 relative-position bias | [LITERATURE] [@roth2016canx45] |
| Sensor update rate | 5 Hz | SPHERES global metrology maximum | [LITERATURE] [@spheres_factsheet] |
| Terminal tolerance (docking-like) | 0.10 m lateral, 0.04 m/s lateral rate | IDSS initial contact conditions | [LITERATURE] [@idss_idd_revF] |
| Terminal tolerance (small free-flyer dock) | ~0.01 m | Astrobee dock | [LITERATURE] [@bualat2021astrobee] |

Note: if $\lvert F_d\rvert$ is reduced to an environmental value while the thruster stays unilateral, braking deceleration falls to $1.5\times10^{-6}$ – $5.5\times10^{-6}$ m/s² ($F_d/m$ for the two drag candidates) and a 1 m rest-to-rest move takes roughly 10 – 20 minutes ($t \approx \sqrt{2 \times 1\,\text{m}/a_2}$ = 600 – 1170 s) [DERIVED]. An environmental $F_d$ therefore requires either the bidirectional-actuator candidate or braking by reorientation (Section 2.3), which this project analysed and did not implement.

## 18. Assessment of the nominal performance objectives

| Objective | Provisional value | Comparable published figure | Assessment |
|---|---|---|---|
| Settling time | ≤ 120 s | None found for a metre-scale step. CanX-4/-5 took 26–45 min to converge to sub-metre error [@roth2016canx45]. | **Engineering benchmark objective.** Internally consistent: 2.4 × the minimum time of 49.4 s [DERIVED]. The settling band is not defined and must be. |
| Overshoot | ≤ 5 % (50 mm) | None found. IDSS allows 0.10 m lateral misalignment at contact [@idss_idd_revF]. | **Engineering benchmark objective.** Physically meaningful here because overshoot can only be removed by $F_d$: returning 50 mm from rest takes $\sqrt{2 \times 0.05 / 9.09\times10^{-4}} = 10.5$ s and arrives at 9.5 mm/s [DERIVED]. |
| Steady-state RMS position error | ≤ 10 mm | Astrobee docking ~1 cm [@bualat2021astrobee]; SPHERES metrology accuracy ~10 mm, variability 2 mm [@spheres_factsheet]; CanX-4/-5 0.45–0.60 m RMS on orbit [@roth2016canx45]. | **Supported in order of magnitude** by intra-vehicular free-flyer docking. Roughly 50 × tighter than demonstrated on-orbit CubeSat formation control. Reasonable only if a short-range relative sensor is implied. |
| Steady-state RMS velocity | ≤ 1 mm/s | IDSS lateral rate 0.04 m/s, closing 0.05–0.10 m/s [@idss_idd_revF]; CanX-4/-5 reconfiguration velocity errors 4.4–6.7 mm/s [@roth2016canx45]. | **Engineering benchmark objective.** 40–100 × tighter than IDSS contact rates. No source found that requires 1 mm/s. |

**Observations.**

1. In the noise-free baseline the two steady-state objectives are easy for any controller that supplies the 10 mN bias (integral action, feedforward, or a disturbance estimate): even a crude on/off duty cycle gives ~0.02 mm and ~0.2 mm/s ripple (Section 13.4). They discriminate between controllers only through bias rejection (a PD or plain LQR law without integral action leaves an offset of $\lvert F_d\rvert / K_p$).
2. The transient objectives are where the unilateral constraint matters: braking authority is 9 times weaker than acceleration, so thrust must stop after about 0.10 m of travel in the time-optimal case.
3. No objective currently measures propellant, which is the dominant real-world cost (Section 15.3).

**Recommended targets** (all [HYPOTHETICAL] benchmark objectives unless a source is named):

| Metric | Recommendation |
|---|---|
| Settling time | Keep ≤ 120 s; define it as the last time $\lvert p - 1\rvert$ exceeds a stated band. A ±10 mm band is consistent with the steady-state position objective and the Astrobee dock tolerance [@bualat2021astrobee]; ±2 % (20 mm) is the classical alternative. Report $t_s / 49.4$ s as a normalized figure. |
| Overshoot | Keep ≤ 5 % (50 mm) as a benchmark; optionally add a stricter ≤ 1 % (10 mm) tier matching the docking-scale tolerance. |
| Steady-state position | Keep ≤ 10 mm RMS, cited as "docking-class, order of the Astrobee dock tolerance", not as a CubeSat flight requirement. State the evaluation window (e.g. the last 100 s). |
| Steady-state velocity | Keep ≤ 1 mm/s RMS, labelled benchmark; note that IDSS-class contact needs only ≤ 40 mm/s. |
| Add: impulse used | $J = \int_0^{300} F\,dt$ (N·s), compared with the hold-only lower bound $\lvert F_d\rvert \times 300 = 3$ N·s [DERIVED]. |
| Add: robustness | Repeat with mass 10.2–13.6 kg, thrust ±10 %, and sensor noise of 2 mm (Section 17), so that the steady-state objectives become discriminating. |

## 19. Limitations of the one-axis reduced model

1. **No orbital relative dynamics.** The plant is a double integrator. In LEO the CW terms add a position-dependent acceleration ($3n^2 x = 3.8\times10^{-6}$ m/s² per metre, 0.4 % of $\lvert F_d\rvert/m$ for a 1 m move) and a Coriolis acceleration ($2 n v = 9.2\times10^{-5}$ m/s² at 40.5 mm/s, 10 % of $\lvert F_d\rvert/m$) acting perpendicular to the motion [DERIVED]. The run is 5.4 % of an orbit. Along the single axis the error is small; cross-axis coupling is not represented at all.
2. **One dimension.** No cross-axis motion, no approach-corridor or line-of-sight constraints, no collision-avoidance constraints.
3. **No attitude coupling or thrust-vector pointing** (added in the integrated model). CanX-4/-5 needed up to 60 s of slewing before each thrust and inhibited firing if pointing error exceeded 6° or rate exceeded 0.3 °/s [LITERATURE] [@roth2016canx45]. Thruster misalignment torque and momentum build-up are absent.
4. **Unilateral thruster without an opposing thruster.** Flown proximity-operations vehicles use 8–12 thrusters giving force in both directions (Section 16). With the attitude fixed, the benchmark's braking comes entirely from the hypothetical $F_d$.
5. **No PWM, minimum impulse bit or valve dynamics.** Real 0.1 N-class thrusters are on/off with a minimum impulse bit (0.5 mN·s for MarCO) and finite valve response (< 20 ms) [LITERATURE] [@vacco_marco_mips]. Thrust rise/decay, blow-down thrust loss (0.03–0.1 N for the HPGP thruster) and thrust variability (±10 % on SPHERES) are ignored.
6. **Constant mass, unlimited propellant.** Holding against 10 mN costs 36 N·s per hour [DERIVED]; propellant mass change over 300 s is negligible, but total-impulse limits are real (Section 15.3).
7. **Perfect state knowledge.** No sensor noise, bias, delay or estimator. Published relative-navigation performance ranges from ~2–10 mm (SPHERES, ≤ 3 m range) to 5–10 cm bias (CanX-4/-5 differential GPS). The 10 mm and 1 mm/s objectives are meaningful only against a stated sensor model.
8. **Constant, known-sign disturbance.** Real disturbances vary with attitude, solar activity (density changes by a factor of ~30 between low and high short-term activity at 400 km, Table G-4), position (CW) and time, and are three to five orders of magnitude smaller than the baseline $F_d$.
9. **No actuator faults.** The flight record for this class of propulsion includes under-performing thrusters (Lunar Flashlight), leaks (MarCO-B) and propellant depletion (CPOD) [LITERATURE, V2] [@nasa_soa_propulsion; @nasa_cpod; @nasa_lunar_flashlight].
10. **Source-quality limits of this review.** The NASA state-of-the-art product rows are V2 (summarizer-extracted, final ~30 % of the page not read) and the report itself does not independently verify vendor values. MarCO's 13.5 kg is tertiary. $C_d = 2.2$ and surface reflectivity are assumptions without a retrieved source. No verified number was found for air-bearing table residual acceleration, plume impingement force, Seeker thruster thrust, or closed-loop position accuracy of Astrobee/SPHERES controllers.
