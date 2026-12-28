"""Preserve DICOM slice geometry that a single SimpleITK grid cannot express."""

from collections.abc import Sequence
from copy import deepcopy
from pathlib import Path

import numpy as np
import pydicom as pyd
import SimpleITK as sitk

GROUPS = {
    "PlanePositionSequence": ("ImagePositionPatient",),
    "PlaneOrientationSequence": ("ImageOrientationPatient",),
    "PixelMeasuresSequence": ("PixelSpacing", "SliceThickness"),
}
GEOMETRY_TAGS = [
    "FrameOfReferenceUID",
    "SharedFunctionalGroupsSequence",
    "PerFrameFunctionalGroupsSequence",
    *(key for keys in GROUPS.values() for key in keys),
]


def read_geometry(
    headers: Sequence[pyd.Dataset], image: sitk.Image
) -> list[pyd.Dataset]:
    """Extract frame geometry from the headers used to load a DICOM volume.

    Args:
        headers: DICOM headers in slice order, one per source file.
        image: The volume loaded from the corresponding files.

    Returns:
        One geometry dataset per frame in image slice order.

    Raises:
        ValueError: If the DICOM frame count differs from the image depth.
    """
    planes = []
    for ds in headers:
        shared = ds.get("SharedFunctionalGroupsSequence", [ds])[0]
        for frame in ds.get("PerFrameFunctionalGroupsSequence", [ds]):
            plane = pyd.Dataset()
            for group, keys in GROUPS.items():
                source = frame.get(group, shared.get(group, [ds]))[0]
                for key in keys:
                    if key in source:
                        plane.add(source[key])
            if "FrameOfReferenceUID" in ds:
                plane.add(ds["FrameOfReferenceUID"])
            planes.append(plane)
    if len(planes) != image.GetDepth():
        raise ValueError("DICOM frame count does not match image depth")
    return planes


def is_irregular(planes: Sequence[pyd.Dataset], image: sitk.Image) -> bool:
    """Check whether any source DICOM plane differs from the image grid.

    Args:
        planes: DICOM geometry datasets in image slice order.
        image: The loaded volume whose grid is being checked.

    Returns:
        True if any available position, orientation, or pixel spacing differs
        from the grid beyond rounding tolerance.
    """
    orientation = np.reshape(image.GetDirection(), (3, 3)).T[:2].ravel()
    for i, plane in enumerate(planes):
        for key, expected, tolerance in (
            (
                "ImagePositionPatient",
                image.TransformIndexToPhysicalPoint((0, 0, i)),
                1e-3,
            ),
            ("ImageOrientationPatient", orientation, 1e-5),
            ("PixelSpacing", image.GetSpacing()[1::-1], 1e-5),
        ):
            if key in plane and not np.allclose(
                plane.get(key), expected, atol=tolerance, rtol=0
            ):
                return True
    return False


def restore_geometry(
    path: str | Path,
    planes: Sequence[pyd.Dataset],
    keepmetadata: bool,
    irregular: bool,
) -> None:
    """Update a DICOM mask file in place with the source frame geometry.

    Args:
        path: Path to the DICOM mask written by SimpleITK.
        planes: One source geometry dataset per output frame, in frame order.
        keepmetadata: Whether to copy the source frame of reference UID.
        irregular: Whether to remove the uniform spacing between slices
            inferred by SimpleITK.

    Raises:
        ValueError: If the output frames do not match the source plane count.
    """
    ds = pyd.dcmread(path)
    if keepmetadata and "FrameOfReferenceUID" in planes[0]:
        ds.FrameOfReferenceUID = planes[0].FrameOfReferenceUID

    if "PerFrameFunctionalGroupsSequence" not in ds:
        if len(planes) != 1:
            raise ValueError("Expected a multi-frame DICOM output")
        for key in (
            "ImagePositionPatient",
            "ImageOrientationPatient",
            "PixelSpacing",
            "SliceThickness",
        ):
            if key in planes[0]:
                ds.add(planes[0][key])
    else:
        shared = ds.SharedFunctionalGroupsSequence[0]
        frames = ds.PerFrameFunctionalGroupsSequence
        if len(frames) != len(planes):
            raise ValueError("DICOM output frame count changed")
        for frame, plane in zip(frames, planes):
            if "ImagePositionPatient" in plane:
                frame.PlanePositionSequence[
                    0
                ].ImagePositionPatient = plane.ImagePositionPatient

        # A functional group must appear either once or separately on every frame.
        for group, keys in GROUPS.items():
            if group == "PlanePositionSequence":
                continue
            template = shared.get(group)[0]
            if irregular and "SpacingBetweenSlices" in template:
                del template.SpacingBetweenSlices
            items = []
            for plane in planes:
                item = deepcopy(template)
                for key in keys:
                    if key in plane:
                        item.add(plane[key])
                items.append(item)
            if all(item == items[0] for item in items):
                setattr(shared, group, [items[0]])
            else:
                del shared[group]
                for frame, item in zip(frames, items):
                    setattr(frame, group, [item])
    ds.save_as(path)
