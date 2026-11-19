import numpy as np
import pandas as pd
import pytest

from study import classes_for, require_disjoint_patches, spectral


def test_nominal_ndvi_and_missing_spectra():
    bands = np.zeros((1, 10, 1, 2), dtype=np.int16)
    bands[0, [2, 6, 8], 0, 0] = [2000, 6000, 3000]
    result = spectral(bands)
    assert result[0, :, 0, 0] == pytest.approx([0.2, 0.6, 0.3, 0.5, 1 / 3])
    assert np.isnan(result[..., 1]).all()


def test_class_scope_and_spatial_boundaries():
    assert classes_for(pd.DataFrame({"truth": [1] * 5 + [2] * 4 + [3] * 6})) == [1, 3]
    a = {"id": 1, "bounds": [0, 0, 5, 5]}
    b = {"id": 2, "bounds": [5, 0, 10, 5]}
    require_disjoint_patches([a, b])
    with pytest.raises(ValueError, match="overlap"):
        require_disjoint_patches([a, b | {"bounds": [4, 4, 10, 9]}])
