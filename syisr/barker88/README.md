# 390us Barker / 88-beam EPB

Requested event:2023-03-12 evening through2023-03-13 morning, Beijing local time.
Start chronology at17:30; requested plume interval20:50--02:50, with longer
context where the same configuration is available. All exported times useUTC.

First deliverable: **inverse-filtered zenith RTI**, not matched-filtered power.
Next: finite-beam time-dependent perpendicular-to-B cuts under an explicitly
tested weak-parallel-structure assumption. Start with1minute products; a
sub-beam parameter grid is not proof of sub-beam resolution.

Raw archive: `$DATA_ROOT/L0/2023/Barker/20230312`.
Products: `$OUTPUT_ROOT/barker88/20230312`.
Compute throughSlurm on one available node,<=16allocatedcores, one thread per
MPI worker. Preserve signed estimates and useHDF5 for scientific data.

The2023 recording stores1321complex samples when its header gate-width field
is1320. Verified frame stride is11592bytes, including a1024byte header. This
differs from the newer reader's sample-count convention and must not silently
change processing of other campaigns. Sampling100kHz, nominal bandwidth code2
(0.1MHz), pulse390us, code-width field29meaning30us. The archived voltage
envelope confirms the13chip sequence+++++--++-+-+.

Inverse decoding follows Lehtinen,Damtie&Nygren(2004),
https://doi.org/10.5194/angeo-22-1623-2004: invert the sparse chip coding
filter, then match the elementary chip. Do not invert the rectangular chip's
spectral zeros. Use linear convolution and quantify truncation and boundary
effects. The distinct stochastic lag inversion in Damtie etal.(2004),
https://doi.org/10.5194/angeo-22-3-2004, is not the same operation.

Receiver timing: retain the actual0.1MHz response and its time grid in the
forward model. A supplied264tap response has an energy centroid at130.96875
on an inferred1us grid. Establish that this response applies to this hardware
configuration before treating its latency as an absolute calibration. Track
code-filter alignment separately; never subtract a pulse duration by habit or
double-count a delay already included in a calibrated range origin.

## Event identification and coherent receive-boundary correction

The supplied GIF is labeled13March20:50--14March02:28 Beijing. A13March
zenith check shows the depletion; the initial12March zenith comparison does
not. The target chronology is now13March17:30--14March05:00 Beijing.
The raw20230313 session starts17:30:59, consistent with the stated17:30start.
The earlier-night comparison is retained separately.

A very strong partial coded pulse is present at the receive-window front.
Zero-padding it before an infinite-code inverse produces false low-range
bands. Unconstrained finite code-matrix inversion alone does not fix this.
The boundary model fits the received fragment of the complete coded waveform
with the supplied receiver response, independently in complex voltage for
every pulse, then applies the sidelobe-free inverse to the residual. It uses
no lag-profile inversion and no coherent averaging or mean subtraction.
Injected fully received F-region echoes are preserved in the complete
projection+inverse chain; exact tests and template/residual arrays areHDF5.
The fitted nuisance timing shift is not an independent absolute RF-range
calibration; the adopted131us range offset remains explicitly provisional.

## Dwell-coherent fixed-clutter rejection

After partial-pulse correction and linear inverse decoding, estimate the complex
mean independently over N consecutive same-pointing pulses and subtract it
before forming power. Decoding and this temporal projection commute. Never
combine scan-separated dwells into one coherent mean. Split at minute/file
boundaries and retain the actual N; singleton groups remain unchanged.
The N/(N-1) power correction is unbiased for pulse-uncorrelated ISR and noise;
physical narrow-spectrum scatter is also suppressed and correlated thermal
scatter need not obey that correction. `zenith_clutter_rti.h5` retains both
original and corrected signed power, leaving `zenith_rti.h5` intact.

The vertical RTI now displays measured gates down to100km slant range (height
above the radar for the zenith beam). The conservative boundary threshold no
longer hides100--175km. The missing-kernel L1 fraction is retained in QA HDF5;
at100km it is about0.019. Receiver-response injections recover a100km target
near101km with the provisional delay. This is not independent absolute range
calibration or proof of unaffected low-range amplitude.

##88-beam flux-tube morphology

`allbeams.slurm` uses sixteen MPI ranks and produces60second coherent-clutter
corrected power integrations every30seconds. All88 pointings remain available;
low/nonpositive signed estimates remain signed. Adjacent frames share pulses.
`geometry.slurm` maps angular quadrature points along dated IGRF14 field lines
onto a plane normal to B at400km above Sanya. The archived expanded-array
SYISR2 table at430MHz supplies each pointing's one-way widths; its Gaussian
Tx/Rx product is used for the two-way response. Two pointings have undefined
archive widths: these have an explicitly flagged planar-array fallback and
reduced inversion weight. Expanded-array operation inMarch2023 is an explicit
campaign assumption; historical stage and actual sidelobe patterns still need
independent confirmation.

The fitted unknown is relative depletion on this plane, constant along each
field line. Forward predictions integrate angular response, receiver/Barker
power range response, and actual two-subwindow acquisition times in a drifting
frame. Cross-beam depletion lags at equal mapped height give a provisional
147.6m/s eastward drift (61selected pair estimates; central80percent roughly
129--158m/s). Eastward10--400m/s selection is an explicit prior. Temporal drift
shear and evolution within each60second window are not represented.

Relative beam responses are matched to the quiet09:40--10:40UTC Fregion
under an approximately horizontal-uniformity assumption. After that correction,
a smooth time/altitude background is defined from the65th percentile of
range-squared SNR in20km height bins. It is a normalization reference, not
calibrated electron density. Enhanced echoes are retained in measured data
and residuals but robustly downweighted in the depletion fit. Beam holdouts
select the regularization for pilot frames; all88 enter the final fit.
The adaptive grid is2km in the central cavity region and8km outside, with
coordinate arrays stored explicitly. Missing support remains missing in plots.
A fine grid is not evidence of sub-beam resolution. Continuous2/4/8/16km
Gaussian cavity injections, independent of the pixel basis, test recovery;
these tests are optimistic because the assumed beam/receiver model is known
and the injection test does not include drift/model mismatch.

`flux_morphology.h5` stores the ordered plane sequence plus measured/predicted
SNR and relative echo for each fitted beam/range. A three-dimensional field is
obtained by following the same flux tubes; field-aligned extent/structure is
prescribed by symmetry, not independently measured. `ambiguity_examples.h5`
retains actual3D angular/radial quadrature locations and their magnetic-plane
projections. Full measured RTIs remain in `all88_rti.h5`. `flux_full_calibrated_parts`
contains restartable frame checkpoints. No scientific products belong in Git.

##Three MP4 comparisons

The movies share the same time sequence, Storm scale and along-B view:

- Nominal: only measurement-supported model pixels.
- Spatial: artificial2degree one-way footprints seed the coverage expansion;
  nearest-seeded Gaussian image interpolation fills the convex coverage envelope.
  Existing nominal supported values remain unchanged. This is a visualization
  of missing information, not additional measurements or a hardware beam claim.
- Drift-assisted: neighbouring inferred planes are advected using the inferred
  fixed eastward speed, with Gaussian time weights sigma120seconds and a
  +/-300second window. Existing nominal supported values remain unchanged.
  Field-line symmetry and local advection are physical priors; this is not a
  self-consistent electrodynamic calculation or a joint raw-data temporal fit.

`movies/movie_diagnostics.h5` retains coverage and model-level temporal
consistency. The latter uses neighbours at least60seconds away to avoid directly
sharing pulses with the current integration, and is not independent raw-data
validation. MP4s are rendered on fixed Rustplotlib axes at1920x1440,12fps;
1379frames represent60second integrations on30second steps. Data, movie assets,
runtime dependencies and MP4 products stay outside Git.

##F-region peak power cross-calibration

`peak_crosscal.slurm` fits broad quiet F-region peak profiles in09:40--10:40UTC
using range-squared signed power and true geographic altitude. One constant
power factor per beam is applied throughout the event. The shape fit is robust
against narrow enhancements; peak heights and widths may differ across beams.
This is a relative density-peak proxy under common quiet peak density and Te/Ti,
not an absolute density calibration or proof of horizontal uniformity.

The first-half-hour gain estimates reduce second-half-hour median absolute
peak mismatch from about28percent to2.6percent in this event. This gain-stability
check is conditional on broad profile shapes learned from the full quiet hour;
it does not hold out the shape-estimation stage. Beams39 and47 are less stable
(roughly28percent and18percent held-out mismatch) and already receive reduced
inversion weight because their archived antenna response is undefined.

`peak_crosscal/power_crosscalibration.h5` retains factors, fitted profiles and
validation data. `crosscalibrated_power.h5` applies the same factor to signed
signal power, noise power and SEM for all88 beams. SNR alone is invariant under
that unit conversion. Set `SYISR_PEAK_POWER_CALIBRATION` to the factor file when
inverting: the forward model then converts the fixed power gains to the actual
time-dependent SNR response using measured beam noise, so power calibration is
not confused with noise normalization. `SYISR_MIN_BACKGROUND_SNR=1` selects the
lower-cutoff run. Keep each calibration/cutoff case in its own output root.

##Fixed radar display geometry

Acquisition-time drift shifts belong in the moving-frame forward response and
its information-support mask, not in the displayed physical beam footprint.
The movie exporter now uses the unshifted radar response for beam display;
range coverage can still vary with the SNR selection. Temporal inpainting
continues to use the separate advected constraint support. The plasma model
and its drift correction are unchanged. The centroid audit in
`radar_support_mask.h5` demonstrates fixed beam positions across scan phases.
`movies.slurm` builds this display mask if missing; use
`SYISR_MOVIE_DIRECTORY=movies_fixed_beams` to preserve earlier exports.

### Magnetic-meridian sections

`meridians.slurm SOURCE DATA_ROOT` builds five fixed vertical magnetic-meridian
planes at magnetic-east offsets -150, -75, 0, 75 and 150 km. Their normal is
horizontal magnetic east at the 400-km radar reference; magnetic north is the
horizontal dated IGRF direction. Each point is placed at its true WGS84 altitude
(100–1100 km, 5-km sampling), then traced along curved IGRF field lines to the
existing cross-field reconstruction. The planes themselves remain fixed.

The movie uses Storm, 60-s integrations and 30-s steps. Supported current-frame
flux tubes retain their fitted value. Gaps use the inferred eastward drift and
neighbouring frames within +/-5 minutes, with Gaussian time weighting sigma120s.
Stippling identifies drift-filled flux tubes; white means insufficient support.
Neither class establishes direct local sampling along the field: the sections
assume field-aligned invariance. Five-km section sampling is not a claim of
five-km physical resolving power. This renders the existing reconstruction; it
does not refit the raw data or independently measure field-aligned structure.

`meridians/meridian_sections.h5` stores relative echo, support classes, physical
axes and drift assumptions. `epb_magnetic_meridians.mp4` shows all five sections.
The geometry lookup records numerical altitude error for validation. All data
and rendered products remain outside Git.

Both movie families include a fixed physical-geometry inset. The cross-field
plane passes through the radar zenith at 400-km geodetic altitude and is
perpendicular to the reference IGRF field; its viewing arrow points along B.
Meridian sections A–E have matching labels and leader lines to five actual
section boundaries, viewed from magnetic east. Context field curves use the
same dated IGRF trace as the reconstruction. Inset surfaces identify geometry,
not density. The cross-field movie canvas is 2400x1440 pixels; the five-section
movie is 2400x1600. The data raster is not reduced to make room for the inset.

### Altitude boundary for flux-tube extension

Flux-tube continuation stops at 250-km true geodetic altitude. Below that,
`low_altitude.py` grids the measured range profiles at the actual nominal
beam positions, using archived two-way angular widths and slant-range
interpolation. Neighbouring frames can fill gaps only by eastward horizontal
advection on constant-altitude surfaces, within +/-5 minutes. It does not read
the fitted flux-plane values and never transports information northward or
along B. The 60-s integrated data use frame-midpoint positions; that integration
and the decoded range response remain resolution limits. Native signed power
is preserved; the displayed relative echo proxy is bounded to 0–1.

`low_altitude.slurm SOURCE ROOT` computes the MPI product
`low_altitude/beam_drift_only.h5`. Both movie families use it to replace every
point below 250 km, including blanking unsupported points. Meridian support
classes 3/4 mean direct beam/drift-only support below250 km; classes1/2 remain
reserved for the flux-tube model at higher altitude. The cutoff is marked in
the meridian panels. `SYISR_MERIDIAN_DIRECTORY` selects a new output directory.
The cross-field nominal and spatial variants retain only direct lower-altitude
footprints; their drift variant can also use the lower-altitude drift fill.

### Stabilized full-depth cross-field cut

The along-B cross-field view can again use the original full-depth flux-plane
model; the250km restriction continues to apply to magnetic-meridian sections.
`stable_cut.slurm SOURCE ROOT pilot` compares the original drift-filled cut
against modest regularization: drift-align +/-30s frames, contrast-gate their
averaging, then apply a5tap Gaussian across the local mapped beam-ray direction
(sigma3km, support+/-6km, relative-echo contrast scale0.18). The image raster is
not blurred or resized. Nominal beam widths and the original inversion stay
unchanged. Original coverage is retained. Narrow gaps are bridged only when supported
values within6km on both sides across a ray agree within0.18 relative echo. These are explicit additional
priors on the derived2D cut, not additional observations.

Pilot checks compare the candidates through the original finite-beam/range
response, including actual within-frame acquisition-time quadrature, with the
measured relative echoes on four frames. Synthetic narrow-cavity tests protect
contrast and centring. These checks do not establish physical sub-beam fidelity.
Use `stable_cut.slurm SOURCE ROOT full` after reviewing the pilot; products are
`stable_cut/stabilized_cut.h5` and `epb_stabilized_full_depth.mp4`. Motion-aligned
frame-change metrics include real evolution and are not a pure noise estimate.
