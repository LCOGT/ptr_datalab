from unittest import mock
import json
import os
import tempfile
from types import SimpleNamespace

from astropy.io import fits
from astropy.wcs import WCS
from django.test import TestCase
import numpy as np
from numpy.testing import assert_almost_equal

from datalab.datalab_session.analysis import centroiding, line_profile, source_catalog
from datalab.datalab_session.data_operations import light_curve as light_curve_module


class TestAnalysis(TestCase):
    analysis_test_path = 'datalab/datalab_session/tests/test_files/analysis/'
    analysis_fits_1_path = f'datalab/datalab_session/tests/test_files/fits_1.fits.fz'

    def setUp(self):
        with open(f'{self.analysis_test_path}test_line_profile.json') as f:
            self.test_line_profile_data = json.load(f)['test_line_profile']
        
        with open(f'{self.analysis_test_path}test_source_catalog.json') as f:
            self.test_source_catalog_data = json.load(f)['test_source_catalog']
    
    @mock.patch('datalab.datalab_session.analysis.line_profile.FileCache')
    def test_line_profile(self, mock_file_cache):
        mock_instance = mock_file_cache.return_value
        mock_instance.get_fits.return_value = self.analysis_fits_1_path

        output = line_profile.line_profile({
            'basename': 'fits_1',
            'height': 100,
            'width': 100,
            'x1': 25,
            'y1': 25,
            'x2': 75,
            'y2': 75,
            'source': 'archive'
        }, None)

        assert_almost_equal(output.get('line_profile').tolist(), self.test_line_profile_data, decimal=3)

    @mock.patch('datalab.datalab_session.analysis.source_catalog.FileCache')
    def test_source_catalog(self, mock_file_cache):
        mock_instance = mock_file_cache.return_value

        mock_instance.get_fits.return_value = self.analysis_fits_1_path
        
        output = source_catalog.source_catalog({
            'basename': 'fits_1',
            'height': 100,
            'width': 100,
            'source': 'archive'
            }, None)

        self.assertEqual(len(output), len(self.test_source_catalog_data))

        for result, expected in zip(output, self.test_source_catalog_data):
            self.assertEqual(result['x_win'], expected['x_win'])
            self.assertEqual(result['y_win'], expected['y_win'])
            self.assertEqual(result['x'], expected['x'])
            self.assertEqual(result['y'], expected['y'])
            self.assertEqual(result['flux'], expected['flux'])
            self.assertEqual(result['ra'], expected['ra'])
            self.assertEqual(result['dec'], expected['dec'])
            self.assertIn('mag', result)
            self.assertIn('magerr', result)

        with fits.open(self.analysis_fits_1_path) as hdul:
            expected_mag = hdul['CAT'].data['mag'][0]
            expected_magerr = hdul['CAT'].data['magerr'][0]

        self.assertAlmostEqual(output[0]['mag'], expected_mag)
        self.assertAlmostEqual(output[0]['magerr'], expected_magerr)

    @mock.patch('datalab.datalab_session.analysis.source_catalog.FileCache')
    def test_source_catalog_non_square_output(self, mock_file_cache):
        mock_file_cache.return_value.get_fits.return_value = self.analysis_fits_1_path

        # The fits is 100x100, so a 200 wide by 100 high output doubles x and leaves y alone
        output = source_catalog.source_catalog({
            'basename': 'fits_1',
            'height': 100,
            'width': 200,
            'source': 'archive'
            }, None)

        self.assertEqual(len(output), len(self.test_source_catalog_data))

        for result, expected in zip(output, self.test_source_catalog_data):
            self.assertAlmostEqual(result['x_win'], expected['x_win'] * 2)
            self.assertAlmostEqual(result['y_win'], expected['y_win'])
            self.assertAlmostEqual(result['x'], expected['x'] * 2)
            self.assertAlmostEqual(result['y'], expected['y'])

    @staticmethod
    def write_catalog_without_radec(path, ra, dec, celestial_wcs=True):
        """ Writes a fits whose CAT HDU has no ra/dec columns, so source_catalog has to derive
        them from the catalog x/y positions and the SCI WCS """
        wcs = WCS(naxis=2)
        if celestial_wcs:
            wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
            wcs.wcs.crval = [ra[0], dec[0]]
            wcs.wcs.crpix = [100.0, 100.0]
            wcs.wcs.cdelt = [-1.0 / 3600.0, 1.0 / 3600.0]
            x, y = wcs.all_world2pix(np.asarray(ra), np.asarray(dec), 1)
        else:
            x = y = np.full(len(ra), 50.0)

        sci_hdu = fits.ImageHDU(data=np.zeros((200, 200), dtype=np.float32), header=wcs.to_header(), name='SCI')
        cat_hdu = fits.BinTableHDU.from_columns([
            fits.Column(name='x', format='D', array=x),
            fits.Column(name='y', format='D', array=y),
            fits.Column(name='xwin', format='D', array=x),
            fits.Column(name='ywin', format='D', array=y),
            fits.Column(name='flux', format='D', array=np.full(len(x), 1000.0)),
            fits.Column(name='fluxerr', format='D', array=np.full(len(x), 10.0)),
        ], name='CAT')
        fits.HDUList([fits.PrimaryHDU(), sci_hdu, cat_hdu]).writeto(path, overwrite=True)

    @mock.patch('datalab.datalab_session.analysis.source_catalog.FileCache')
    def test_source_catalog_computes_ra_dec_from_wcs(self, mock_file_cache):
        ra = [150.0, 150.01]
        dec = [30.0, 30.005]

        with tempfile.TemporaryDirectory() as temp_dir:
            fits_path = os.path.join(temp_dir, 'no_radec.fits')
            self.write_catalog_without_radec(fits_path, ra, dec)
            mock_file_cache.return_value.get_fits.return_value = fits_path

            output = source_catalog.source_catalog({
                'basename': 'no_radec',
                'height': 200,
                'width': 200,
                'source': 'archive'
                }, None)

        self.assertEqual(len(output), 2)
        for result, expected_ra, expected_dec in zip(output, ra, dec):
            self.assertEqual(result['ra'], '%.6f' % expected_ra)
            self.assertEqual(result['dec'], '%.6f' % expected_dec)

    @mock.patch('datalab.datalab_session.analysis.source_catalog.FileCache')
    def test_source_catalog_without_wcs_omits_ra_dec(self, mock_file_cache):
        """ No ra/dec columns and no WCS to compute them still returns the x/y overlay """
        with tempfile.TemporaryDirectory() as temp_dir:
            fits_path = os.path.join(temp_dir, 'no_wcs.fits')
            self.write_catalog_without_radec(fits_path, [150.0, 150.01], [30.0, 30.005], celestial_wcs=False)
            mock_file_cache.return_value.get_fits.return_value = fits_path

            output = source_catalog.source_catalog({
                'basename': 'no_wcs',
                'height': 200,
                'width': 200,
                'source': 'archive'
                }, None)

        self.assertEqual(len(output), 2)
        for result in output:
            self.assertNotIn('ra', result)
            self.assertNotIn('dec', result)
            self.assertIn('x', result)

    @staticmethod
    def cat_hdu(ra, dec):
        columns = [
            fits.Column(name='ra', format='D', array=np.asarray(ra)),
            fits.Column(name='dec', format='D', array=np.asarray(dec)),
            fits.Column(name='mag', format='D', array=np.arange(len(ra), dtype=float) + 15.0),
            fits.Column(name='magerr', format='D', array=np.full(len(ra), 0.02)),
        ]
        return fits.BinTableHDU.from_columns(columns, name='CAT')

    def test_find_target_source_returns_nearest_source(self):
        # the 3 arcsec neighbour is listed first, the 0.2 arcsec target second
        cat_hdu = self.cat_hdu([150.0, 150.0], [30.0 + 3.0 / 3600.0, 30.0 + 0.2 / 3600.0])

        source = light_curve_module.find_target_source(cat_hdu, 150.0, 30.0)

        self.assertIsNotNone(source)
        self.assertAlmostEqual(source['mag'], 16.0)

    def test_find_target_source_outside_match_radius(self):
        cat_hdu = self.cat_hdu([150.0], [30.0 + 6.0 / 3600.0])

        self.assertIsNone(light_curve_module.find_target_source(cat_hdu, 150.0, 30.0))

    def test_find_target_source_without_ra_dec_columns(self):
        cat_hdu = fits.BinTableHDU.from_columns(
            [fits.Column(name='flux', format='D', array=np.array([1000.0]))], name='CAT')

        self.assertIsNone(light_curve_module.find_target_source(cat_hdu, 150.0, 30.0))

    @mock.patch('datalab.datalab_session.data_operations.light_curve.find_target_source')
    @mock.patch('datalab.datalab_session.data_operations.light_curve.get_hdu')
    @mock.patch('datalab.datalab_session.data_operations.light_curve.FileCache')
    def test_light_curve_uses_catalog_magnitude(self, mock_file_cache, mock_get_hdu, mock_find_target_source):
        mock_file_cache.return_value.get_fits.return_value = self.analysis_fits_1_path
        mock_get_hdu.return_value = SimpleNamespace()
        mock_find_target_source.return_value = {
            'mag': 15.2,
            'magerr': 0.03,
        }

        output = light_curve_module.light_curve({
            'target_coords': {'ra': 10.0, 'dec': 20.0},
            'images': [{
                'basename': 'fits_1',
                'observation_date': '2024-01-01T00:00:00',
            }],
            'source': 'archive',
        }, None)

        self.assertEqual(output['excluded_images'], [])
        self.assertFalse(output['flux_fallback'])
        self.assertEqual(len(output['light_curve']), 1)
        self.assertEqual(output['light_curve'][0]['mag'], 15.2)
        self.assertEqual(output['light_curve'][0]['magerr'], 0.03)

    @mock.patch('datalab.datalab_session.data_operations.light_curve.find_target_source')
    @mock.patch('datalab.datalab_session.data_operations.light_curve.get_hdu')
    @mock.patch('datalab.datalab_session.data_operations.light_curve.FileCache')
    def test_light_curve_falls_back_to_flux(self, mock_file_cache, mock_get_hdu, mock_find_target_source):
        mock_file_cache.return_value.get_fits.return_value = self.analysis_fits_1_path
        mock_get_hdu.return_value = SimpleNamespace()
        mock_find_target_source.return_value = {
            'flux': 100.0,
            'fluxerr': 5.0,
        }

        output = light_curve_module.light_curve({
            'target_coords': {'ra': 10.0, 'dec': 20.0},
            'images': [{
                'basename': 'fits_1',
                'observation_date': '2024-01-01T00:00:00',
            }],
            'source': 'archive',
        }, None)

        self.assertEqual(output['excluded_images'], [])
        self.assertTrue(output['flux_fallback'])
        self.assertEqual(len(output['light_curve']), 1)
        self.assertAlmostEqual(output['light_curve'][0]['mag'], -5.0)
        self.assertAlmostEqual(output['light_curve'][0]['magerr'], 0.05428681023790647)

    def test_centroid_finds_pixels_center(self):
        image = np.zeros((21, 21), dtype=float)
        image[10, 10] = 100.0

        result = centroiding.centroid(
            image,
            x_click=10.0,
            y_click=10.0,
            radius=3.0,
            r_back1=4.0,
            r_back2=5.0,
        )

        self.assertTrue(result.success)
        self.assertAlmostEqual(result.x, 10.5, places=9)
        self.assertAlmostEqual(result.y, 10.5, places=9)
        self.assertEqual(result.background_model.mean, 0.0)
        self.assertEqual(result.peak, 100.0)
        self.assertIsNotNone(result.background_model)
        self.assertGreater(result.background_model.effective_pixels, 0.0)
        self.assertEqual(result.message, 'Centroid calculation completed.')

    @mock.patch('datalab.datalab_session.analysis.centroiding.get_hdu')
    @mock.patch('datalab.datalab_session.analysis.centroiding.FileCache')
    def test_centroiding_scales_display_coordinates(self, mock_file_cache, mock_get_hdu):
        mock_instance = mock_file_cache.return_value
        mock_instance.get_fits.return_value = self.analysis_fits_1_path

        fits_image = np.zeros((80, 120), dtype=float)
        fits_image[48, 36] = 1200.0
        mock_get_hdu.return_value = SimpleNamespace(data=fits_image)
        input_data = {
            'basename': 'fits_1',
            'height': 160,
            'width': 240,
            'x': 72.0,
            'y': 96.0,
            'radius': 3.0,
            'r_back1': 4.0,
            'r_back2': 5.0,
            'source': 'archive',
        }

        output = centroiding.centroiding(input_data, None)

        self.assertTrue(output['success'])
        self.assertAlmostEqual(output['x'], 73.0, places=9)
        self.assertAlmostEqual(output['y'], 97.0, places=9)
        self.assertEqual(output['background'], 0.0)
        self.assertEqual(output['peak'], 1200.0)
        self.assertEqual(output['message'], 'Centroid calculation completed.')
        self.assertIsNone(output['ra'])
        self.assertIsNone(output['dec'])

    @mock.patch('datalab.datalab_session.analysis.centroiding.get_hdu')
    @mock.patch('datalab.datalab_session.analysis.centroiding.FileCache')
    def test_centroiding_returns_ra_dec(self, mock_file_cache, mock_get_hdu):
        mock_instance = mock_file_cache.return_value
        mock_instance.get_fits.return_value = self.analysis_fits_1_path

        fits_image = np.zeros((80, 120), dtype=float)
        fits_image[48, 36] = 1200.0
        header = fits.Header()
        header['CTYPE1'] = 'RA---TAN'
        header['CTYPE2'] = 'DEC--TAN'
        header['CRVAL1'] = 150.0
        header['CRVAL2'] = 2.0
        header['CRPIX1'] = 1.0
        header['CRPIX2'] = 1.0
        header['CD1_1'] = 0.01
        header['CD1_2'] = 0.0
        header['CD2_1'] = 0.0
        header['CD2_2'] = 0.01
        mock_get_hdu.return_value = SimpleNamespace(data=fits_image, header=header)
        input_data = {
            'basename': 'fits_1',
            'height': 160,
            'width': 240,
            'x': 72.0,
            'y': 96.0,
            'radius': 3.0,
            'r_back1': 4.0,
            'r_back2': 5.0,
            'source': 'archive',
        }

        output = centroiding.centroiding(input_data, None)

        self.assertTrue(output['success'])
        self.assertAlmostEqual(output['x'], 73.0, places=9)
        self.assertAlmostEqual(output['y'], 97.0, places=9)
        self.assertEqual(output['message'], 'Centroid calculation completed.')
        self.assertIsNotNone(output['ra'])
        self.assertIsNotNone(output['dec'])

    def test_centroid_returns_message_when_no_valid_pixels_in_box(self):
        image = np.full((21, 21), np.nan, dtype=float)

        result = centroiding.centroid(
            image,
            x_click=10.0,
            y_click=10.0,
            radius=3.0,
            r_back1=4.0,
            r_back2=5.0,
        )

        self.assertFalse(result.success)
        self.assertEqual(result.message, 'No valid pixels in centroid box.')

    def test_centroid_returns_message_when_zero_weight(self):
        image = np.zeros((21, 21), dtype=float)

        result = centroiding.centroid(
            image,
            x_click=10.0,
            y_click=10.0,
            radius=3.0,
            r_back1=4.0,
            r_back2=5.0,
        )

        self.assertFalse(result.success)
        self.assertEqual(result.message, 'Centroid calculation has zero weight in both dimensions.')
