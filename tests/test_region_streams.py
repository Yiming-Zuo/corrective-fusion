import numpy as np
from corrective_fusion.runtime import random_stream


def test_region_substream_does_not_depend_on_other_region_consumption():
    c = random_stream(42, 1, 2, "production", batch=3, region=0)
    o = random_stream(42, 1, 2, "production", batch=3, region=1)
    expected = o.random(100)
    c.random(100000)
    actual = random_stream(42, 1, 2, "production", batch=3, region=1).random(100)
    np.testing.assert_array_equal(expected, actual)
    assert not np.array_equal(random_stream(42, 1, 2, "production", batch=3, region=0).random(100), expected)
