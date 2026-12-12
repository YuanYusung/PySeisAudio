#!/Users/yusong/miniforge3/bin/python
import numpy as np
import pytest
from obspy import Trace, UTCDateTime


@pytest.fixture
def mixed():
    """1,000 seismic seconds, a 50 s surface wave and a 2 Hz component."""
    t = np.arange(100_000) / 100
    data = np.sin(2 * np.pi * 2 * t) + 0.6 * np.sin(2 * np.pi * 0.02 * t)
    return Trace(
        data,
        header=dict(
            network="XX",
            station="A",
            channel="BHZ",
            starttime=UTCDateTime(2020, 1, 1),
            sampling_rate=100,
        ),
    )
