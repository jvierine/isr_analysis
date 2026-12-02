#!/usr/bin/env python3
"""Beam-weighted 430 MHz sky brightness temperature along the SYISR beam.

Reads the UTC times of a noise-power HDF5 product and writes, for each time,
the GSM2016 (PyGDSM) Rayleigh-Jeans brightness temperature including the CMB,
weighted by an elliptical Gaussian one-way (receive) power pattern. For the
zenith beam the north-south axis lies along declination at every sidereal time,
so the pattern is evaluated in the local north/east tangent plane around the
ICRS zenith direction. Widths are the published 2022 zenith full HPBWs
(NS 1.46 deg, EW 1.07 deg; Yue et al. 2022, doi:10.1029/2022JA030451), not a
measured pattern of these acquisitions. Sidelobes, ground pickup and losses
are not modelled; they enter the fitted receiver term.

Oblique beams (elevation below 89.95 deg) use the local elevation and horizontal
directions at the beam position as pattern axes. The elevation-plane width is
the zenith NS width broadened by 1/sin(el) (phased-array scan broadening), the
horizontal width is the zenith EW width. This approximation suits beams steered
along the NS plane (azimuth near 0 or 180 deg); it is not a measured pattern.

usage: gdsm_sky.py NOISE_POWER.h5 OUT_SKY.h5 [AZ_DEG EL_DEG]
"""
import sys

import astropy.units as u
import h5py
import healpy as hp
import numpy as np
import pygdsm
from astropy.coordinates import AltAz, EarthLocation, SkyCoord, get_sun
from astropy.time import Time

SITE = EarthLocation(lat=18.3492 * u.deg, lon=109.6222 * u.deg, height=50 * u.m)
FREQ_MHZ = 430.0
FWHM_NS_DEG, FWHM_EW_DEG = 1.46, 1.07


def main(noise_path, out_path, az=None, el=None):
    with h5py.File(noise_path, 'r') as f:
        t_unix = f['utc_unix_s'][:]
        az = float(f.attrs['azimuth_deg']) if az is None else float(az)
        el = float(f.attrs['elevation_deg']) if el is None else float(el)
    oblique = abs(el - 90.0) > 0.05
    if oblique and min(abs((az + 180) % 360 - 180), abs(az % 360 - 180)) > 20:
        raise SystemExit('oblique beams are supported only near the NS plane (azimuth within 20 deg of 0 or 180)')
    gsm = pygdsm.GlobalSkyModel16(freq_unit='MHz', data_unit='TRJ', resolution='hi', include_cmb=True)
    sky = gsm.generate(FREQ_MHZ)  # Galactic HEALPix, RING ordering
    nside = hp.get_nside(sky)
    times = Time(t_unix, format='unix', scale='utc')
    frame = AltAz(obstime=times, location=SITE)
    zen = SkyCoord(alt=np.full(len(times), el) * u.deg, az=np.full(len(times), az) * u.deg,
                   frame=frame).icrs
    sun_altaz = get_sun(times).transform_to(frame)
    sun_el = sun_altaz.alt.deg
    # Angular distance of the Sun from the beam axis.
    beam_unit = np.array([np.cos(np.radians(el)) * np.sin(np.radians(az)), np.cos(np.radians(el)) * np.cos(np.radians(az)), np.sin(np.radians(el))])
    sun_unit = np.stack([np.cos(sun_altaz.alt.rad) * np.sin(sun_altaz.az.rad), np.cos(sun_altaz.alt.rad) * np.cos(sun_altaz.az.rad), np.sin(sun_altaz.alt.rad)], axis=1)
    sun_beam = np.degrees(np.arccos(np.clip(sun_unit @ beam_unit, -1, 1)))
    ns_width = FWHM_NS_DEG / np.sin(np.radians(el)) if oblique else FWHM_NS_DEG
    sig_n = np.radians(ns_width) / np.sqrt(8 * np.log(2))
    sig_e = np.radians(FWHM_EW_DEG) / np.sqrt(8 * np.log(2))
    if oblique:
        # A point slightly higher in elevation gives the local "up" axis on the sky.
        up_pt = SkyCoord(alt=np.full(len(times), el + 0.05) * u.deg, az=np.full(len(times), az) * u.deg, frame=frame).icrs
    pix_theta, pix_phi = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))
    pix_gal = SkyCoord(l=pix_phi * u.rad, b=(np.pi / 2 - pix_theta) * u.rad, frame='galactic')
    # Equatorial unit vectors of all pixels once (ICRS).
    icrs = pix_gal.icrs
    ra, dec = icrs.ra.rad, icrs.dec.rad
    v = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)
    radius = np.radians(4 * max(ns_width, FWHM_EW_DEG))
    t_beam = np.empty(len(times))
    t_center = np.empty(len(times))
    t_wide = np.empty(len(times))
    zgal = zen.galactic
    for i in range(len(times)):
        a, d = zen.ra.rad[i], zen.dec.rad[i]
        c = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)])
        if oblique:
            ua, ud = up_pt.ra.rad[i], up_pt.dec.rad[i]
            uv = np.array([np.cos(ud) * np.cos(ua), np.cos(ud) * np.sin(ua), np.sin(ud)])
            north = uv - (uv @ c) * c  # elevation-plane axis
            north /= np.linalg.norm(north)
            east = np.cross(north, c)  # horizontal axis
        else:
            east = np.array([-np.sin(a), np.cos(a), 0.0])
            north = np.cross(c, east)
        cvec = hp.ang2vec(np.pi / 2 - zgal.b.rad[i], zgal.l.rad[i])
        idx = hp.query_disc(nside, cvec, radius)
        x = v[idx] @ east
        y = v[idx] @ north
        w = np.exp(-0.5 * ((y / sig_n) ** 2 + (x / sig_e) ** 2))
        t_beam[i] = np.sum(w * sky[idx]) / np.sum(w)
        w2 = np.exp(-0.5 * ((y / (2 * sig_n)) ** 2 + (x / (2 * sig_e)) ** 2))
        t_wide[i] = np.sum(w2 * sky[idx]) / np.sum(w2)
        t_center[i] = hp.get_interp_val(sky, np.pi / 2 - zgal.b.rad[i], zgal.l.rad[i])
    with h5py.File(out_path, 'w') as f:
        f['utc_unix_s'] = t_unix
        f['sky_temperature_k'] = t_beam
        f['sky_temperature_beam_centre_k'] = t_center
        f['sky_temperature_doubled_beam_k'] = t_wide
        f['sun_elevation_deg'] = sun_el
        f['sun_beam_angle_deg'] = sun_beam
        f['zenith_ra_deg'] = zen.ra.deg
        f['zenith_dec_deg'] = zen.dec.deg
        f['zenith_galactic_l_deg'] = zgal.l.deg
        f['zenith_galactic_b_deg'] = zgal.b.deg
        f.attrs.update(
            frequency_mhz=FREQ_MHZ, azimuth_deg=az, elevation_deg=el,
            site_lat_deg=18.3492, site_lon_deg=109.6222,
            beam_fwhm_ns_deg=ns_width, beam_fwhm_ew_deg=FWHM_EW_DEG,
            sky_model=f'PyGDSM {getattr(pygdsm, "__version__", "unknown")} GlobalSkyModel16, hi resolution, '
                      'Rayleigh-Jeans brightness temperature including CMB',
            beam_model='Elliptical Gaussian one-way power pattern from published 2022 zenith full HPBWs '
                       '(NS 1.46, EW 1.07 deg; Yue et al. 2022 doi:10.1029/2022JA030451); not a measured '
                       'pattern. sky_temperature_doubled_beam_k doubles both widths as a sensitivity case.',
            limitations='Main-beam sky only: sidelobes, ground pickup, feed/line losses and radome are '
                        'absorbed by the fitted receiver term.',
            healpix_nside=nside)


if __name__ == '__main__':
    main(*sys.argv[1:])
