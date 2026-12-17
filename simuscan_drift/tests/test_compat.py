from simuscan_drift.compat import SerialPool


def test_serial_pool_maps_in_order():
    with SerialPool(4) as pool:
        assert pool.map(lambda value: value * 2, [1, 2, 3]) == [2, 4, 6]
        assert list(pool.imap(func=lambda value: value + 1, iterable=[1, 2])) == [2, 3]
