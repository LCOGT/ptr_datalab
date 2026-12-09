from unittest import mock
import json

from django.test import SimpleTestCase
import numpy as np
from numpy.testing import assert_array_equal

from datalab.datalab_session.analysis import midtones_stretch, raw_data
from datalab.datalab_session.utils.file_utils import get_hdu

SKY = 100.0
NOISE = 5.0


def noisy_sky(shape=(380, 570)):
    return np.random.default_rng(0).normal(SKY, NOISE, shape)


def sky_with_star():
    data = noisy_sky()
    data[100, 200] = 60000
    return data


class TestMidtonesStretch(SimpleTestCase):
    fits_1_path = 'datalab/datalab_session/tests/test_files/fits_1.fits.fz'

    def test_estimate_noise_ignores_stars_and_gradients(self):
        data = sky_with_star() + np.linspace(0, 200, 380)[:, np.newaxis]

        self.assertAlmostEqual(midtones_stretch.estimate_noise(data), NOISE, delta=0.1)

    def test_dark_sky_level(self):
        data = noisy_sky()
        data[:, :285] += 1000  # bright nebulosity over half the image
        self.assertAlmostEqual(midtones_stretch.dark_sky_level(data), SKY, delta=NOISE)

        # An image smaller than one tile falls back to the median
        self.assertEqual(midtones_stretch.dark_sky_level(np.arange(25.0).reshape(5, 5)), 12.0)

    def test_block_average(self):
        averaged = midtones_stretch.block_average(np.arange(24.0).reshape(4, 6), max_size=3)
        assert_array_equal(averaged, [[3.5, 5.5, 7.5], [15.5, 17.5, 19.5]])

        # Rows and columns that do not fill a block are dropped
        self.assertEqual(midtones_stretch.block_average(np.ones((5, 7)), max_size=4).shape, (2, 3))

    def test_measure_midtones(self):
        measured = midtones_stretch.measure_midtones(sky_with_star())

        self.assertEqual(set(measured), {'noise', 'sky', 'max', 'whites', 'histograms'})
        self.assertAlmostEqual(measured['noise'], NOISE, delta=0.1)
        self.assertAlmostEqual(measured['sky'], SKY, delta=NOISE)
        self.assertEqual(measured['max'], 60000)
        # Keys are the percentiles as the frontend writes them
        self.assertEqual(list(measured['whites']), ['99.999', '99.99', '99.9', '99.5', '99'])
        whites = list(measured['whites'].values())
        self.assertEqual(whites, sorted(whites, reverse=True))
        json.dumps(measured)  # must be serializable

    def test_measure_midtones_fills_non_finite_pixels(self):
        data = noisy_sky()
        data[50:60, 50:60] = np.nan
        data[0, 0] = np.inf

        measured = midtones_stretch.measure_midtones(data)

        self.assertLess(measured['max'], SKY + 10 * NOISE)
        self.assertAlmostEqual(measured['noise'], NOISE, delta=0.1)

    def test_flat_image_has_no_histograms(self):
        self.assertIsNone(midtones_stretch.measure_midtones(np.full((100, 100), 7.0))['histograms'])

    def test_histograms(self):
        data = sky_with_star()
        measured = midtones_stretch.measure_midtones(data)
        shadows, log = measured['histograms']['shadows'], measured['histograms']['log']
        lower_limit = measured['sky'] - 10 * measured['noise']

        # shadows is linear in pixel value and covers the sky but not the star
        self.assertEqual(len(shadows['counts']), midtones_stretch.HISTOGRAM_BINS)
        self.assertAlmostEqual(shadows['lo'], lower_limit)
        self.assertLess(shadows['hi'], measured['max'])
        self.assertGreater(sum(shadows['counts']), 0.9 * data.size)
        # log covers every pixel, in log10 of sigmas above the lower limit
        self.assertEqual(len(log['counts']), midtones_stretch.HISTOGRAM_BINS)
        self.assertEqual(log['lo'], 0.0)
        self.assertAlmostEqual(log['hi'], np.log10((measured['max'] - lower_limit) / measured['noise']))
        self.assertEqual(sum(log['counts']), data.size)

    @mock.patch('datalab.datalab_session.analysis.raw_data.FileCache')
    def test_raw_data_returns_midtones_of_the_unmodified_image(self, mock_file_cache):
        mock_file_cache.return_value.get_fits.return_value = self.fits_1_path
        expected = midtones_stretch.measure_midtones(get_hdu(self.fits_1_path, 'SCI').data)

        output = raw_data.raw_data({'basename': 'fits_1', 'source': 'archive'}, None)

        self.assertEqual(output['midtones'], expected)
        self.assertIsNotNone(output['midtones']['histograms'])
