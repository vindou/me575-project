# Source verification record

This file records, for every entry of [references.bib](references.bib), what was
actually read and at which level, and lists the sources that could not be accessed. It
is kept apart from the BibTeX file so that these working remarks do not appear in a
typeset bibliography. The literature review ([literature_review.md](literature_review.md))
attributes a technical claim to a source only at the level recorded here.

## 1. Levels

| Level | Meaning |
|---|---|
| FULL | the relevant text of the document was read |
| PARTIAL | part of the text, or another version (preprint, thesis chapter, conference version), was read |
| ABSTRACT | only the abstract was read |
| METADATA | bibliographic record only |
| V1, V2, V3 | levels of the 2026-12-04 session: values read from the document text; values extracted from a fetched page by an automated summarizer; search-result snippet or record only |

Bibliographic fields were taken from Crossref records where a DOI exists, otherwise
from publisher or repository records or from the document's title page. Reading was
done by automated retrieval and text extraction; nobody compared the extracted
passages with a printed copy. Sessions: 2026-12-04 and 2026-12-06.

## 2. Sources added or re-verified on 2026-12-06

| Key | Level | What was read, and limits |
|---|---|---|
| `hakima2020concurrent` | ABSTRACT | Crossref record. Abstract: low-thrust propulsion and three reaction wheels; "Since the thruster can only produce force in one direction in the body frame, the spacecraft is considered to be underactuated"; simultaneous rendezvous and attitude synchronization; eight-unit form factor; stability "is proved". The journal text was not opened. Specifics are cited from the thesis chapter that the author states was published as this article. |
| `hakima2020thesis` | FULL (Chapter 6, abstract, publication and reference lists) | Repository PDF. One fixed unilateral ion thruster, 0 to 1.25 mN, along body -X; three mutually perpendicular reaction wheels, 20 mN m and 0.18 N m s; 16 kg, I = diag(0.118, 0.124, 0.123) kg m^2, 8U. Unit quaternion, rigid body, inertial two-body translation (Eqs. 6.1 to 6.4). Desired acceleration vector sets the thrust magnitude (Eq. 6.5) and the torque law aligns the thrust axis with it (Eqs. 6.7, 6.8); "concurrent by nature". Lyapunov function and LaSalle argument, asymptotic. Construction attributed to VTOL aerial-vehicle control (references not read). No statement on braking, controllability, reachability or slew-rate limits. Other chapters not read. |
| `muralidharan2017concurrent` | ABSTRACT | Crossref record (no issue number recorded); abstract from a university repository record. "one-axis unilateral thruster and three-axis attitude actuator"; attitude channels and single thrust used "concurrently" for three-dimensional tracking and rendezvous; orbit transfer comparable to Hohmann. The abstract does not say reaction wheels and gives no parameters. Publisher page behind a captcha; no open copy found. |
| `oland2013underactuated` | ABSTRACT | Crossref record; full author names from the Norwegian research archive record. "one main thruster for translational control and reaction wheels for full attitude control"; backstepping "to couple the position tracking problem with the attitude"; uniform global exponential stability "assuming that the thrust is non-zero". Not in the abstract: number of wheels, whether the thrust is one-sided, how the attitude reference is built, any parameter. |
| `wu2009decoupled` | ABSTRACT | Crossref record. "one body fixed thruster and reaction wheels"; two decoupling conditions; the thrust-vector trajectory is designed first and the target attitude quaternion computed from it. Nothing beyond the abstract was read. Affiliation and ISBN seen only in a third-party index and not used. |
| `wu2009integrated` | FULL | Publisher PDF, 10 pages. Single thruster with one-axis thrust, 0 <= u <= u+ (Eq. 15); torque bound (Eq. 16); body-rate bound (Eq. 24), 0.8 deg/s in the examples; J = diag(37.25, 18.32, 38.95) kg m^2; linear relative motion, quaternion kinematics, Euler equation; open-loop optimal control by the Gauss pseudospectral method. Quotes used in the review are from Sections 2 and 5.1. No feedback law, no stability or controllability analysis, no wheel momentum model. |
| `eyer2009thesis` | FULL (abstract, Sections 2.4.6 to 2.4.8, end of 4.9, 4.10.6 to 4.10.7) | Repository PDF. Four 5 mN thrusters on one face; 6.85 kg deputy; three orthogonal reaction wheels and three magnetorquers; slew for each successive thrust; attitude target is the unit vector along the thrust (Eq. 4.43); arresting thrust "in the opposite direction" with a slew before it (Section 4.9, Eqs. 4.25, 4.26); attitude-target prediction over the slew time. Design work before launch. Remainder not read. |
| `roth2010thesis` | FULL (Sections 2.3.1, 2.3.3, 5.2.3, 5.3 to 5.3.2, parts of 6.6) | Repository PDF. Thrust vectoring by orienting the satellite with the attitude control system; "before each control thrust, it is necessary to align the thrust axis with the desired thrust direction"; two methods to deal with the slew delay; phase delay from waiting to slew. Design work before launch. Remainder not read. |
| `newman2015thesis` | PARTIAL (abstract, Sections 1.3.2, 1.3.3, 4.1.1, one further paragraph) | Repository PDF with a poorly spaced text layer; PDF page numbers only. Nozzles on one face require quick slews before thrusts; on-orbit commissioning with reorientations of 45 to 180 degrees, 60 s allowance, abort above 6 degrees or 0.3 deg/s. A sentence about turning around to decelerate is in its literature review and describes another study; it is not used. |
| `markley2010envelopes` | FULL (preprint) | Crossref record for the journal article. The NTRS preprint was read, not the published text; section and equation references are the preprint's. Elevation 35.26 deg "results in the largest minimum dimension of each of the envelopes"; four-wheel minimum storage 1.633 times one wheel; wheels at azimuths 0, 90, 180, 270 deg about the array axis; the angle is a compromise that depends on requirements. Calls the four-wheel array "tetrahedral". |
| `hablani1993sizing` | FULL (scanned, equations partly illegible) | NTRS record and PDF. Four-wheel pyramid: optimum cant angle from the ratio of required torques or momenta (Eq. 72); 35.26 deg for equal requirements about the three axes. A journal version is believed to exist and was not looked up. |
| `navabi2018modares` | PARTIAL | Journal page metadata; PDF read in part (English abstract, equations, tables, captions; the body is in Persian and equation extraction is imperfect). Outputs are the quaternion vector part; LQR on the linearized system; four-wheel pyramid with beta = 35.264 deg and theta = 45 deg, right pseudoinverse; I = diag(4, 4, 3) kg m^2, wheel inertia 5e-4 kg m^2, Q = 0.1 I (6x6), R = 100 I (3x3), gains 0.0316 and 0.2535; six maneuvers, the first [20, -30, -40] deg; none is [10, -30, 40] deg. Spacecraft mass and wheel torque limit not found. No DOI. |
| `bct_rw_2025` | FULL | Read from an Internet Archive capture; the manufacturer's site now redirects and the original URL is dead. RWp015: 0.015 N m s, 0.004 N m, 0.13 kg, 42 x 42 x 19 mm, 5.5 W peak. RWp050 and RWp100: 0.050 and 0.100 N m s, 0.007 N m. The 2023 revision gives the same values for these three wheels. "For information only and subject to change." No wheel speed, rotor inertia, friction or mounting geometry. |
| `bct_adcs_2025` | FULL | Internet Archive capture (REV 1/2025; REV 1/2024 also read). XACT-15: 15 mN m s per axis, 0.005 N m, "up to 10 deg/sec (4kg, 3U CubeSat)". XACT-50: 50 mN m s per axis, 0.006 N m, "up to 10 deg/sec (14kg, 6U CubeSat)". Slewing error specified at 1 deg/s. Pointing accuracy about +/-10 arcsec (two axes) and +/-25 arcsec (third), 1 sigma. A fourth wheel is offered "for improved performance and redundancy"; its orientation is not stated. |
| `cds_6u_rev1` | FULL | Superseded by Rev 14 of the general specification. Maximum mass 12.00 kg (3.2.9); drawing 100.0 x 226.3 x 366.0 mm. |
| `pong2018asteria` | FULL | Internet Archive copy of the repository PDF. Table 2: 10.165 kg measured; chassis 366 x 239.4 x 106.2 mm; inertia with arrays deployed 0.0969, 0.1235, 0.1918 kg m^2; centre-of-mass offsets 1 to 6 mm. Three reaction wheels and three torque rods; commands to the attitude unit at 5 Hz. States no slew rate. |
| `mcelrath2023lfl` | FULL | PDF from the authors' institution. Paper number AAS 23-260 on the title page; the conference name is not printed in the text read and is therefore not in the BibTeX entry. Three 50 mN m s wheels, 7 mN m; thrusters of about 100 mN pulsed at 1 Hz with widths of 50 to 950 ms; wheels not used during thruster maneuvers; 150 ms pulses gave 27 mN s; rotations at 4 and 6 deg/s. |
| `ecaps_100mn` | FULL (archived page) | Internet Archive capture of 2023-08-10; the live site did not respond. Thrust range 30 to 100 mN listed beside an inlet pressure range of 2.3 to 4.5 bar; Isp 196 to 209 s; minimum impulse bit <= 5 mN s; solenoid valve. No dated or numbered datasheet was obtained. The page does not say the thrust is throttled on command. |
| `vacco_argomoon` | FULL | Datasheet X17025000, Rev 7/17. "uses one 100 mN green thruster to develop 783 N-sec of total impulse ... for a 14 kg CubeSat"; four 25 mN cold-gas thrusters. No thrust range, Isp, impulse bit or throttling. |
| `kilcoin2022ascent` | FULL | NTRS PDF. Table 1: thrust range 30 to 220 mN; pulse-mode thrust 100 mN; minimum impulse bit requirement < 5 mN s, value printed as "3.6 mN"; response 70 ms; decay 100 ms. |
| `song1999pwpf` | PARTIAL (conference version) | Crossref record for the journal article. The repository copy filed under this citation is the 1997 conference version; the journal text was not read. "In its linear range, the average torque produced equals the demand torque input"; limits: deadband, minimum pulse width, saturation. No statement of a time-scale condition for the averaging. |
| `wie1985quaternion` | ABSTRACT | Crossref record. Abstract: large-angle feedback reorientation maneuvers using reaction jets; closed-loop stability analysis with the Liapunov theorem. Actuators are jets with pulse modulation, not wheels. |
| `wen1991attitude` | ABSTRACT | Crossref record. Abstract: "a large family of globally stable control laws" from a quaternion Lyapunov function; proportional-derivative feedback plus feedforward; tracking problem. The abstract does not say "asymptotically". |
| `wie2002rapid` | ABSTRACT | Crossref record. Abstract: nonlinear feedback logic for large-angle retargeting "subject to various physical constraints, including the actuator saturation, slew rate limit, control bandwidth limit"; simulated with control moment gyros. The form of the limiter was not read. |
| `khalil2002nonlinear` | METADATA | Library and publisher catalogue records. Chapter 13 "Feedback Linearization" from the publisher's chapter list. Section number of input-output linearization not read. |
| `liu1989limited` | METADATA | Crossref record only. |
| `navabi2017fl` | ABSTRACT | Crossref record (title, venue, Istanbul 19-22 June 2017, pages 97-103, DOI). Abstract read through an aggregator copy: input-output linearization with the state variables as outputs, zero-dynamics analysis, wheel torque distribution. The abstract does not mention LQR, a pyramid or any number. The project's equations and benchmark values were taken from the project's own copy of the paper when the attitude model was written (historical branch); that copy was not re-read in this revision. Publisher page not readable by automated request. |
| `markley2014fundamentals` | METADATA and table of contents | Crossref; front matter read (series page, copyright page, preface, contents). Section numbers used in the review are from the printed contents: 2.7 and 3.2.1 quaternions and quaternion kinematics; 3.3.2 rigid body dynamics; 3.3.5 internal torques; 4.8 to 4.8.3 reaction wheels and redundant wheel configurations; 7.2 attitude control, regulation case. Chapter text not read: that 4.8.3 treats a pyramid, or that 7.2 is a quaternion feedback law, is inferred from titles only. Series volume 33 from a tool summary of the publisher page. |
| `nasa_soa_gnc` | FULL | Web page read (last updated May 18, 2026). Table 5-3: RWp015 0.130 kg, 5.5 W peak, 0.004 N m peak torque, 0.015 N m s. Table 5-2: XACT-15 and XACT-50 three wheels; CubeSpace CubeADCS '3/4(Pyramid)'. Section 5.2: four-wheel configuration 'often used to provide fault tolerance'; skewed mounting. States no slew rate and no skew angle. The report reproduces vendor values without independent verification. |
| `wie1989quaternion` | METADATA | Crossref record only (the record spells the title 'Quarternion'; the printed title was not seen). Publisher page refused automated access and no abstract is available from aggregators. No technical claim is attributed to this paper. |
| `roth2016canx45` | PARTIAL (13 of 15 pages) | 2026-12-04: values read from extracted PDF text (V1): about 6.5 kg, 20 cm cube; four thrusters, 260 g SF6, Isp 45 s, 16 m/s; 12.5 to 50 mN; LQR period 75 s (60 s slew, 10 s thrust, 15 s cap); Tables 1 and 4; convergence times. 2026-12-06: re-read from an Internet Archive copy (the original URL now returns 404); pages 11 and 12 failed text extraction. Confirmed with quotes: three sets of orthogonal magnetorquers and reaction wheels; nozzles on a single face; up to 180 degrees in 60 s; thrust not executed above 6 deg pointing error or 0.3 deg/s; attitude loop period 2 s. Conference place and dates (Valletta, Malta, 30 May to 3 June 2016) seen only in search summaries and therefore not in the BibTeX entry. No paper number is printed. |
| `bonin2015canx45` | PARTIAL | 2026-12-04: abstract page (V2). 2026-12-06: PDF text from an Internet Archive copy; system overview, propulsion and control passages read, the rest keyword-searched. Paper number SSC15-I-4 printed on page 1. About 6 kg; 18 m/s; '75 s, of which 15 s is allotted for thrusting ... 60 s to perform a full 180 deg reorientation'; impulses 7.5 to 375 mN s; discrete-time LQR on the HCW error dynamics. The 6 deg / 0.3 deg/s thresholds were not found in this paper. |
| `cds_rev14_1` | FULL | Table 1 (6U 12.00 kg, 'typical maximum mass'), notes 2.2.10 and 2.2.10.1, Table 2 (centre-of-gravity range for 6U: 4.5, 2, 7 cm) read from the text; Appendix B drawing of the 6U rendered and read: 100.0 x 226.3 x 366.0 mm. Rev 14.1 effective February 2022 per the change summary. The document nowhere states 100 x 200 x 300 mm. |
| `williams2017mppi` | METADATA; related preprint FULL | Crossref record. The journal text was not read. The preprint arXiv:1509.01149 by the same authors has a different title ('Model Predictive Path Integral Control using Covariance Variable Importance Sampling'); read: control-affine dynamics assumed (Eq. 1), reward-weighted average update with exp(-S/lambda) weights (Eq. 56, Algorithm 1), no treatment of control constraints. Whether the journal text matches the preprint was not checked. |
| `williams2018information` | PARTIAL (manuscript) | Crossref record. arXiv:1707.02342 read in part (Sections III-B to III-E, IV-2, Algorithms 1 and 2): weights exp(-(S_k - min S)/lambda) per rollout; derivation does not require control-affine dynamics; control constraints handled by a clamping function inside the rollout dynamics (Section III-D3). Published journal text not compared. |
| `slotine1991applied` | METADATA | Library of Congress record (publisher, year, ISBN). Earlier note: describing-function analysis (Chapter 5), verified from the title page and contents. That feedback linearization is Chapter 6 rests on indirect evidence only (a search summary, and a citing paper giving pp. 207-271). |
| `rawlings2017mpc` | METADATA and front matter | Authors' book page and front matter of the first printing: Nob Hill Publishing, Madison, Wisconsin, 2017, ISBN 978-0-9759377-3-0. Earlier note: stability and terminal conditions (Sections 2.4, 2.6), offset-free MPC (Sections 1.5, 5.5), verified against the authors' copy. The 2020 paperback printing is cited by the authors with Santa Barbara, CA. |
| `nasa_soa_propulsion` | FULL (2026-12-06); V2 (2026-12-04) | 2026-12-04: technology ranges and product rows extracted by an automated summarizer from the first part of the page (V2); those rows in Part II of the review keep that level. 2026-12-06: page read (last updated May 18, 2026). Table 4-3: ECAPS 0.1 N HPGP 0.03 to 0.1 N, 196 to 209 s; LFPS 0.1 N (4), > 200 s, > 3.5 kN s; VACCO ArgoMoon 0.1 N (1), 190 s, 0.78 kN s. States no minimum impulse bit or throttling. Vendor values are reproduced as documented and not independently verified. |

## 3. Sources of the earlier sessions (records unchanged)

The text of each record is the remark that was previously stored in the `note` field of
the BibTeX entry.

| Key | Record |
|---|---|
| `vacco_marco_mips` | V1: read from extracted PDF text: 755 N-s total impulse, 3490 g wet mass, 4 axial and 4 RCS 25 mN thrusters, R236fa, minimum impulse bit 0.5 mN-s, valve response < 20 ms, closed-loop variable thrust control. Datasheet states values are based on customer requirements. |
| `jpl_marco_presskit` | V2: page fetched; confirms 6U, stowed size 36.6 x 24.3 x 11.8 cm, eight cold-gas thrusters, R236FA, five TCM opportunities. The page does NOT state spacecraft mass. |
| `eoportal_marco` | V2: page fetched; 8 thrusters (4 canted for attitude control, 4 for TCMs), R-236FA, 755 Ns total impulse, >40 m/s TCM delta-V (another section says >30 m/s). No spacecraft mass or thrust value on the page. Publication year not determined. |
| `wikipedia_marco` | V3: tertiary source, search snippet only: launch mass 13.5 kg each. Not confirmed in any primary source found in this session (the JPL press kit page gives no mass). |
| `eoportal_asteria` | V2: page fetched; spacecraft mass 10.165 kg in the spacecraft table (other sections round to 12 kg), 6U, no propulsion, ~400 km / 51.6 deg orbit, deployed from ISS 21 Nov 2017. Publication year not determined. |
| `nasa_lunar_flashlight` | V2: page fetched; 6U CubeSat weighing about 30 pounds, ASCENT green monopropellant, launched 11 Dec 2022, propulsion unable to generate enough thrust for lunar orbit, mission ended. A figure of "approximately 14 kg after fueling" appeared in a search snippet only (V3). Publication year not determined. |
| `nasa_cpod` | V2: page fetched; two 3U CubeSats (~10 x 10 x 33 cm, ~5 kg each), VACCO cold-gas system with eight thrusters, launched 25 May 2022, mission ended June 2023 after fuel depletion, docking not completed, approach to within a few hundred yards. No positioning/docking accuracy figures on the page. Publication year not determined. |
| `eoportal_canx45` | V2: page fetched; used only for orbit (sun-synchronous, ~660 km) and requirement statement (1 m control, 10 cm relative position determination). Propulsion and mass figures on this page are internally inconsistent (e.g. 5 vs 10 mN, 15 vs 7 kg) and were NOT used; the Roth et al. 2016 paper is used instead. Publication year not determined. |
| `bualat2021astrobee` | V1: read from extracted PDF text: 32 cm cube, mass approximately 10 kg, fan-based propulsion; roughly 1 cm position accuracy needed for dock mating; dock accommodates up to about 1 cm alignment error. Paper ID SpaceOps-2021,9,x1518. Author list ends with "and The Astrobee Team". |
| `daley2020astrobee_nozzle` | V1: read from extracted PDF text: twelve nozzles, maximum 0.3 N for one nozzle, approx. 11 m/s exit velocity, 12.5-inch cube. Year inferred from the NTRS identifier and symposium number; the text itself was written in 2019. |
| `spheres_factsheet` | V1: read from extracted PDF text: mass 4.16 kg wet / 3.55 kg dry, CO2 mass 0.17 kg, 12 thrusters, 0.11 N per thruster (variability 0.01 N), global metrology position accuracy "tbd (~10)" mm, position variability 2 mm, max update rate 5 Hz. Authoring organization inferred (file hosted by NASA; sheet has no explicit author line). |
| `banker2019seeker` | V1: read from extracted PDF text: Table 4: 3U, 4.2 kg, 6-DOF control via 12 cold-gas thrusters, nitrogen, 5.8 m/s linear delta-V, ~1 hour operation. No per-thruster thrust value found in the extracted text. |
| `gangestad2021aerocube10` | V2: abstract page fetched: 1.5U CubeSats, warm-gas propulsion, closed from >1000 km to <100 m, natural-motion circumnavigation imaging at 64 m, 30 m and 22 m. Paper number SSC21-I-11 inferred by the fetch tool from a file name. Full paper not read; no control-accuracy figure obtained. |
| `idss_idd_revF` | V1: Table 3.3.1.1-2 (Initial Contact Conditions) read from extracted PDF text: closing rate 0.05--0.10 m/s, lateral rate 0.04 m/s, lateral misalignment 0.10 m, pitch/yaw and roll rates 0.20 deg/s, misalignments 4.0 deg. Corporate author name assumed; not read from the title page. |
| `ecss_e_st_10_04c` | V1: Table G-4 (JB-2006 total density vs altitude for low / moderate / high long-term / high short-term activity) read from extracted PDF text. Activity definitions (F10.7 = 65/140/250, Ap = 0/15/45) and the +/-100 percent variability statement at 400--500 km read via the SPENVIS HTML mirror of the same standard (V2). A 2020 Rev. 1 exists and was not read. |
| `orekit_srp` | V3: search snippet only: reference solar radiation pressure at 1 AU = 4.56e-6 N/m^2 (solar flux 1367 W/m^2 divided by c). Software documentation, not a primary physical reference; the value is reproduced independently in the review as S/c. Author attribution assumed. |
| `clohessy1960terminal` | V3: not read. Bibliographic record and DOI seen in a search snippet of the Wikipedia reference list for the Clohessy-Wiltshire equations. Cited for background as the origin of the linearized relative-motion equations; the 3 n^2 x term used in the review is the standard textbook form and was not checked against the original paper. |
| `banerjee2021slider` | V1: introduction read from extracted PDF text: planar air-bearing platforms on an epoxy-topped 4 x 4 m flat table; statement that in-plane gravity components are treated as negligible and that "there is usually no thorough characterization of the test beds in the literature". No residual-acceleration or tilt number obtained. |
| `uspatent10297168` | V3: search snippet only; inventors, assignee and year not read. Used only for the qualitative statement that tilting an air-bearing test-bed surface away from level imparts a gravitational acceleration to the test vehicle and that residual gravity depends on flatness and horizontality. |
| `astrom2008feedback` | First edition. PID control (Chapter 10), integrator windup (Section 10.4). Routh--Hurwitz appears only as Exercise 4.16; cite franklin2015feedback for it. Verified against the authors' electronic edition, https://www.cds.caltech.edu/~murray/books/AM08/pdf/am08-complete_28Sep12.pdf |
| `franklin2015feedback` | Routh's stability criterion (Section 3.6.3), pole placement (Sections 7.5, 7.6), zero-order-hold equivalent (Section 8.3.2), integrator antiwindup (Section 9.3.1). Verified against the publisher's table of contents, https://scsolutions.com/?p=404. Publisher's address unconfirmed. |
| `anderson1990optimal` | Mainly continuous time; discrete-time regulators in Sections 2.4 and 5.7. Authors, title and publisher verified from the title page of the author-hosted scan (Prentice-Hall International edition, copyright 1989, ISBN 0-13-638651-2), https://users.cecs.anu.edu.au/~john/papers/BOOK/B03.PDF; the 1990 US edition and its ISBN are from the Open Library record. That the book states the stabilizability and detectability conditions is unconfirmed (section titles only). |
| `bryson1975applied` | Revised printing (original: Blaisdell, 1969). Bibliographic data verified (Crossref, Internet Archive metadata). That "Bryson's rule" for the quadratic weights is stated in this book, and where, is UNCONFIRMED: the text could not be opened. Do not cite it for the rule without checking a copy. |
| `nocedal2006numerical` | Line-search methods (Chapter 3), limited-memory BFGS (Section 7.2). Verified, https://link.springer.com/book/10.1007/978-0-387-40065-5 |
| `athans1966optimal` | Time-optimal control of the double-integral plant (Section 7-2). Verified from catalogue records and the contents of the Dover reprint (ISBN 978-0-486-45328-6). The book's treatment of ASYMMETRIC acceleration bounds is unconfirmed; the asymmetric case used in this project is derived in docs/phase3a_analysis.md and does not rely on it. |

`athans1966optimal` is cited only in the documents of the translational study.

## 4. Sources that could not be accessed, and sources left out

| Source | Status | Consequence |
|---|---|---|
| Muralidharan and Emami 2017, full text | publisher page behind a captcha; no open copy | cited for its abstract only |
| Oland, Schlanbusch and Kristiansen 2013, full text | publisher page not readable; repository record has no file | cited for its abstract only; its construction of the attitude reference is not quoted |
| Hakima and Emami 2020, journal text | not opened | specifics cited from the thesis chapter |
| Wu et al. 2009 (conference), full text | not readable | cited for its abstract only |
| Navabi and Hosseini 2017 (conference), full text | publisher page not readable; the project's own copy was not re-read | benchmark target angles and mass recorded as unverified |
| Markley and Crassidis 2014, chapter text | publisher login | cited as the standard reference by section title only |
| Wie, Weiss and Arapostathis 1989 | no abstract or text available | no technical claim attributed |
| Williams, Aldrich and Theodorou 2017, journal text | not read | algorithm described from the related preprint and the 2018 paper |
| Sidi, *Spacecraft Dynamics and Control* (1997); Wie, *Space Vehicle Dynamics and Control* (2nd ed., 2008) | no text access | not in the bibliography; the pulse-modulation statement is cited from Song et al. instead |
| Mars Cube One attitude-control paper (NTRS 20210006328) | no downloadable file | no slew rate for that 6U is reported |
| CubeSpace reaction-wheel and attitude-unit brochures | download failed | the pyramid option of that product is cited from NASA's table only |
| Blue Canyon Technologies datasheets, live copies | site redirects; original URLs dead | read from Internet Archive captures; the BibTeX entries give the original URLs |
| Bradford ECAPS site, live copy | no response | read from an Internet Archive capture of 2023 |
| Roth et al. 2016, original URL | returns 404 | read from an Internet Archive copy; pages 11 and 12 not extracted |

Located by record only and **not** added to the bibliography, because nothing of them
was read: Hua, Hamel, Morin and Samson, IEEE Trans. Automatic Control 54(8), 2009
(thrust-propelled underactuated vehicles); Zong, Emami and Muralidharan, J. Guidance,
Control, and Dynamics 42(11), 2019; Zhao and Emami, IEEE Aerospace Conference 2021;
Oland and Andersen, RAST 2019; Soderlund and Phillips, AIAA SciTech 2022; a paper in
Trans. Inst. Meas. Control 40(11) on integrated translational and rotational control
with a single main thruster (DOI 10.1177/0142331217697373), whose author name order
could not be resolved; Kasiri and Fani Saberi 2023 on four-wheel configurations;
Krøvel's 2005 thesis on pulse modulators (read, secondary). Garcia and How (American
Control Conference 2005) was opened and does not concern a single body-fixed thruster.

## 5. Disagreements between sources

| Item | Sources | Handling |
|---|---|---|
| CanX-4/-5 mass, velocity capability, thrust window | about 6.5 kg, 16 m/s, 10 s thrust with a 15 s cap [roth2016canx45]; about 6 kg, 18 m/s, 15 s allotted [bonin2015canx45]; design theses: about 7 kg, 5 mN per nozzle, 13 to 14 m/s | the 2016 flight-results paper is used; the range is stated where it matters |
| Navabi benchmark target angles | project benchmark [10, -30, 40] deg; journal version lists [20, -30, -40] deg first and no [10, -30, 40] deg | recorded as unverified; the gain check does not depend on the angles |
| Torque of the 15 mN m s wheel | 0.004 N m for the bare wheel; 0.005 N m for the integrated unit | the bare-wheel value is used |
| Larger wheels (RWp500, RW1) | manufacturer and NASA table differ in mass and torque | not used by the project |
| Song et al. page range | 433-440 (Crossref); 433-444 (repository cover sheet) | Crossref value used |
| Rawlings et al. publisher address | Madison, WI (2017 first printing); Santa Barbara, CA (2020 paperback) | first printing cited |

## 6. Entries not recommended for the final report

`wikipedia_marco` (tertiary), `orekit_srp` (software documentation), `uspatent10297168`
(inventors and year not read), and the mission web pages of Part II of the review where
a primary paper exists. They support background statements of the translational study
only.
