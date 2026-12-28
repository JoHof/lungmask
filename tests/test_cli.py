import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk

from lungmask.__main__ import main


def test_main(tmp_path):
    testdata_path = os.path.join(os.path.dirname(__file__), "testdata")
    testdata_path_out = str(tmp_path / "testres.nii.gz")
    argv = ["__main__.py", testdata_path, testdata_path_out]
    with patch.object(sys, "argv", argv):
        main()

    assert os.path.exists(testdata_path_out)
    res = sitk.GetArrayFromImage(sitk.ReadImage(testdata_path_out))
    assert np.all(np.unique(res, return_counts=True)[1] == [423000, 64752, 36536])


def test_irregular_geometry(tmp_path: Path) -> None:
    """Verify that DICOM preserves irregular geometry and NIfTI triggers a warning.

    Args:
        tmp_path: Temporary directory for the source series and output masks.
    """
    import pydicom as pyd

    source = tmp_path / "input"
    source.mkdir()
    original = {}
    for i, z in enumerate([4, 0, 1]):
        ds = pyd.dcmread(os.path.join(os.path.dirname(__file__), "testdata", "0.dcm"))
        ds.ImagePositionPatient = [0.2 * z, 0, z]
        if z == 4:
            ds.ImageOrientationPatient = [0.8, 0.6, 0, -0.6, 0.8, 0]
            ds.PixelSpacing = [0.5, 0.7]
        ds.save_as(source / f"{i}.dcm")
        original[z] = ds

    output = tmp_path / "mask.dcm"
    with (
        patch("lungmask.__main__.LMInferer") as model,
        patch("lungmask.__main__.logger.warning") as warning,
    ):
        model.return_value.apply.return_value = np.zeros((3, 512, 512), np.uint8)
        with patch.object(sys, "argv", ["lungmask", str(source), str(output)]):
            main()
        warning.assert_not_called()
        with patch.object(
            sys, "argv", ["lungmask", str(source), str(tmp_path / "mask.nii")]
        ):
            main()
        warning.assert_called_once()

    result = pyd.dcmread(output)
    shared = result.SharedFunctionalGroupsSequence[0]
    assert "PixelMeasuresSequence" not in shared
    assert "PlaneOrientationSequence" not in shared
    for frame, z in zip(result.PerFrameFunctionalGroupsSequence, [0, 1, 4]):
        assert (
            frame.PlanePositionSequence[0].ImagePositionPatient
            == original[z].ImagePositionPatient
        )
        assert (
            frame.PlaneOrientationSequence[0].ImageOrientationPatient
            == original[z].ImageOrientationPatient
        )
        assert frame.PixelMeasuresSequence[0].PixelSpacing == original[z].PixelSpacing
        assert "SpacingBetweenSlices" not in frame.PixelMeasuresSequence[0]
