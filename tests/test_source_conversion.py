import csv
from io import StringIO
from unittest import TestCase

from experiments.prepare_kaggle import delivery


class SourceConversionTests(TestCase):
    def test_coordinates_share_kilometre_units_and_duplicate_orders_keep_their_weight(self):
        orders = csv.DictReader(StringIO(
            "customer_latitude,customer_longitude\n30,31\n30,31\n31,32\n"))
        origin, repeat, offset = list(delivery(orders))
        self.assertEqual(origin, (0.0, 0.0))
        self.assertEqual(origin, repeat)
        self.assertAlmostEqual(offset[0], 96.30, places=1)
        self.assertAlmostEqual(offset[1], 111.20, places=1)
