import os
import sys
from typing import Tuple

import fill_voids
import numpy as np
import pydicom as pyd
import SimpleITK as sitk
import skimage.measure
import skimage.morphology
from scipy import ndimage
from tqdm import tqdm

from lungmask.geometry import GEOMETRY_TAGS, read_geometry
from lungmask.logger import logger

DICOM_METADATA_TO_KEEP = (
    "0008|0020",  # StudyDate
    "0008|0030",  # StudyTime
    "0008|0050",  # AccessionNumber
    "0008|0090",  # ReferringPhysicianName
    "0008|1030",  # StudyDescription
    "0010|0010",  # PatientName
    "0010|0020",  # PatientID
    "0010|0030",  # PatientBirthDate
    "0010|0040",  # PatientSex
    "0018|5100",  # Patient Position
    "0020|000d",  # StudyInstanceUID
    "0020|0010",  # StudyID
)


def preprocess(
    img: np.ndarray, resolution: list = [192, 192]
) -> Tuple[np.ndarray, np.ndarray]:
    """Preprocesses the image by clipping, cropping and resizing. Clipping at -1024 and 600 HU, cropping to the body

    Args:
        img (np.ndarray): Image to be preprocessed
        resolution (list, optional): Target size after preprocessing. Defaults to [192, 192].

    Returns:
        Tuple[np.ndarray, np.ndarray]: Preprocessed image and the cropping bounding box
    """
    imgmtx = np.copy(img)
    imgmtx = np.clip(imgmtx, -1024, 600)
    cip_xnew = []
    cip_box = []
    for imslice in imgmtx:
        im, box = crop_and_resize(imslice, width=resolution[0], height=resolution[1])
        cip_xnew.append(im)
        cip_box.append(box)
    return np.asarray(cip_xnew), cip_box


def simple_bodymask(img: np.ndarray) -> np.ndarray:
    """Computes a simple bodymask by thresholding the image at -500 HU and then filling holes and removing small objects

    Args:
        img (np.ndarray): CT image (single slice) in HU

    Returns:
        np.ndarray: Binary mask of the body
    """

    # Here are some heuristics to get a body mask
    maskthreshold = -500
    oshape = img.shape
    img = ndimage.zoom(img, 128 / np.asarray(img.shape), order=0)
    bodymask = img > maskthreshold
    bodymask = ndimage.binary_closing(bodymask)
    bodymask = ndimage.binary_fill_holes(bodymask, structure=np.ones((3, 3))).astype(
        int
    )
    bodymask = ndimage.binary_erosion(bodymask, iterations=2)
    bodymask = skimage.measure.label(bodymask.astype(int), connectivity=1)
    regions = skimage.measure.regionprops(bodymask.astype(int))
    if len(regions) > 0:
        max_region = np.argmax(list(map(lambda x: x.area, regions))) + 1
        bodymask = bodymask == max_region
        bodymask = ndimage.binary_dilation(bodymask, iterations=2)
    real_scaling = np.asarray(oshape) / 128
    return ndimage.zoom(bodymask, real_scaling, order=0)


def crop_and_resize(
    img: np.ndarray, width: int = 192, height: int = 192
) -> Tuple[np.ndarray, np.ndarray]:
    """Crops the image to the body and resizes it to the specified size

    Args:
        img (np.ndarray): Image to be cropped and resized
        width (int, optional): Target width to be resized to. Defaults to 192.
        height (int, optional): Target height to be resized to. Defaults to 192.

    Returns:
        Tuple[np.ndarray, np.ndarray]: resized image and the cropping bounding box
    """
    bmask = simple_bodymask(img)
    # img[bmask==0] = -1024 # this line removes background outside of the lung.
    # However, it has been shown problematic with narrow circular field of views that touch the lung.
    # Possibly doing more harm than help
    reg = skimage.measure.regionprops(skimage.measure.label(bmask))
    if len(reg) > 0:
        bbox = np.asarray(reg[0].bbox)
    else:
        bbox = (0, 0, bmask.shape[0], bmask.shape[1])
    img = img[bbox[0] : bbox[2], bbox[1] : bbox[3]]
    img = ndimage.zoom(
        img, np.asarray([width, height]) / np.asarray(img.shape), order=1
    )
    return img, bbox


def reshape_mask(mask: np.ndarray, tbox: np.ndarray, origsize: tuple) -> np.ndarray:
    """Reshapes the mask to the original size given bounding box and original size

    Args:
        mask (np.ndarray): Mask to be resampled (nearest neighbor)
        tbox (np.ndarray): Bounding box in original image covering field of view of the mask
        origsize (tuple): Original images size

    Returns:
        np.ndarray: Resampled mask in original image space
    """
    res = np.ones(origsize) * 0
    resize = [tbox[2] - tbox[0], tbox[3] - tbox[1]]
    imgres = ndimage.zoom(mask, resize / np.asarray(mask.shape), order=0)
    res[tbox[0] : tbox[2], tbox[1] : tbox[3]] = imgres
    return res


def _read_dicom_series(
    path: str | os.PathLike,
    primary: bool,
    original: bool,
    disable_tqdm: bool,
    read_metadata: bool,
) -> list[tuple[sitk.Image, list[pyd.FileDataset]]]:
    """Load DICOM volumes and keep their headers in the same order as the pixels.

    Args:
        path: Directory to search recursively.
        primary: Require PRIMARY images.
        original: Require ORIGINAL images.
        disable_tqdm: Hide the progress bar.
        read_metadata: Copy the first slice's metadata to each volume.

    Returns:
        Pairs of volumes and their spatially sorted source headers.
    """
    files = [
        os.path.join(root, name)
        for root, _, names in os.walk(path)
        for name in names
        if os.path.splitext(name)[0] != "DICOMDIR"
    ]
    tags = ["ImageType", "StudyInstanceUID", "SeriesInstanceUID", *GEOMETRY_TAGS]
    series: dict[str, list[pyd.FileDataset]] = {}
    seen = set()
    for filename in tqdm(files, disable=disable_tqdm):
        try:
            header = pyd.dcmread(
                filename, specific_tags=tags, stop_before_pixels=True, force=True
            )
            if "ImageType" not in header or "LOCALIZER" in header.ImageType:
                continue
            if primary and "PRIMARY" not in header.ImageType:
                continue
            if original and "ORIGINAL" not in header.ImageType:
                continue

            # Different filenames can refer to the same acquired plane.
            plane_key = (
                header.StudyInstanceUID,
                header.SeriesInstanceUID,
                tuple(header.ImagePositionPatient),
                tuple(header.get("ImageOrientationPatient", ())),
            )
            if plane_key not in seen:
                seen.add(plane_key)
                series.setdefault(header.SeriesInstanceUID, []).append(header)
        except Exception as exc:
            logger.warning("Skipping %s: %s", filename, exc)

    logger.info("Found %d DICOM volume(s)", len(series))
    volumes = []
    for uid in sorted(series):
        headers = series[uid]
        orientation = headers[0].get("ImageOrientationPatient", [1, 0, 0, 0, 1, 0])
        normal = np.cross(orientation[:3], orientation[3:])
        # Project onto the slice normal: z alone cannot order non-axial scans.
        headers.sort(key=lambda h: np.dot(h.ImagePositionPatient, normal))
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames([h.filename for h in headers])
        if read_metadata:
            reader.SetMetaDataDictionaryArrayUpdate(True)
            reader.LoadPrivateTagsOn()

        volume = reader.Execute()
        if read_metadata:
            for key in reader.GetMetaDataKeys(0):
                volume.SetMetaData(key, reader.GetMetaData(0, key))
        volumes.append((volume, headers))
    return volumes


def read_dicoms(
    path: str | os.PathLike,
    primary: bool = True,
    original: bool = True,
    disable_tqdm: bool = False,
    read_metadata: bool = False,
    return_files: bool = False,
) -> list[sitk.Image] | tuple[list[sitk.Image], list[np.ndarray]]:
    """Read DICOM volumes from a directory.

    Args:
        path: Directory to search recursively.
        primary: Require PRIMARY images.
        original: Require ORIGINAL images.
        disable_tqdm: Hide the progress bar.
        read_metadata: Copy the first slice's metadata to each volume.
        return_files: Also return source filenames in slice order.

    Returns:
        Volumes, optionally paired with one array of filenames per volume.
    """
    series = _read_dicom_series(path, primary, original, disable_tqdm, read_metadata)
    volumes = [volume for volume, _ in series]
    if return_files:
        files = [
            np.asarray([h.filename for h in headers], dtype=object)
            for _, headers in series
        ]
        return volumes, files
    return volumes


def load_input_image(
    path: str,
    disable_tqdm: bool = False,
    read_metadata: bool = False,
    return_geometry: bool = False,
) -> sitk.Image | tuple[sitk.Image, list[pyd.Dataset]]:
    """Load a single image or the DICOM series with the most voxels.

    Args:
        path: Image file or directory of DICOM series.
        disable_tqdm: Hide the progress bar.
        read_metadata: Copy source metadata to the loaded image.
        return_geometry: Also return per-frame DICOM geometry.

    Returns:
        The image, optionally paired with geometry in slice order. The geometry
        list is empty for non-DICOM files.
    """
    if os.path.isfile(path):
        logger.info(f"Read input: {path}")
        reader = sitk.ImageFileReader()
        reader.SetFileName(path)
        input_image = reader.Execute()

        if read_metadata:
            for key in reader.GetMetaDataKeys():
                input_image.SetMetaData(key, reader.GetMetaData(key))

        headers: list[pyd.FileDataset] = []
        # The SOP Class UID identifies DICOM without a separate file probe.
        if return_geometry and reader.HasMetaDataKey("0008|0016"):
            headers.append(
                pyd.dcmread(
                    path,
                    specific_tags=GEOMETRY_TAGS,
                    stop_before_pixels=True,
                    force=True,
                )
            )
    else:
        logger.info(f"Looking for dicoms in {path}")
        series = _read_dicom_series(
            path,
            original=False,
            primary=False,
            disable_tqdm=disable_tqdm,
            read_metadata=read_metadata,
        )
        if not series:
            sys.exit("No dicoms found!")
        if len(series) > 1:
            logger.warning(
                "There are more than one volume in the path, will take the largest one"
            )
        input_image, headers = max(series, key=lambda pair: np.prod(pair[0].GetSize()))

    if return_geometry:
        return input_image, read_geometry(headers, input_image) if headers else []
    return input_image


def postprocessing(
    label_image: np.ndarray,
    spare: list = [],
    disable_tqdm: bool = False,
    skip_below: int = 3,
) -> np.ndarray:
    """Some post-processing, mapping small label patches to the neighbor with which they share the
        largest border. Only the largest connected component (CC) for each label will be kept. If a label is a member of the spare list, it will be mapped to a neighboring label and will not be present in the final labeling.

    Args:
        label_image (np.ndarray): Label image (int) to be processed
        spare (list, optional): Labels that are used for mapping to neighbors but not considered for final labelling. This is used for label fusion with a filling model. Defaults to [].
        disable_tqdm (bool, optional): If true, tqdm will be disabled. Defaults to False.
        skip_below (int, optional): If a CC is smaller than this value, it will not be merged but removed. This is for performance optimization.

    Returns:
        np.ndarray: Postprocessed volume
    """
    logger.info("Postprocessing")

    # CC analysis
    regionmask = skimage.measure.label(label_image)
    origlabels = np.unique(label_image)
    origlabels_maxsub = np.zeros(
        (max(origlabels) + 1,), dtype=np.uint32
    )  # will hold the largest component for a label
    regions = skimage.measure.regionprops(regionmask, label_image)
    regions.sort(key=lambda x: x.area)
    regionlabels = [x.label for x in regions]
    # Neighbors use component IDs, whereas spare contains original label values.
    spare_regions = {r.label for r in regions if int(r.intensity_max) in spare}

    # will hold mapping from regionlabels to original labels
    region_to_lobemap = np.zeros((len(regionlabels) + 1,), dtype=np.uint8)
    for r in regions:
        r_max_intensity = int(r.intensity_max)
        if r.area > origlabels_maxsub[r_max_intensity]:
            origlabels_maxsub[r_max_intensity] = r.area
            region_to_lobemap[r.label] = r_max_intensity

    for r in tqdm(regions, disable=disable_tqdm):
        r_max_intensity = int(r.intensity_max)
        if (
            r.area < origlabels_maxsub[r_max_intensity] or r_max_intensity in spare
        ) and r.area >= skip_below:  # area>2 improves runtime because small areas 1 and 2 voxel will be ignored
            bb = bbox_3D(regionmask == r.label)
            sub = regionmask[bb[0] : bb[1], bb[2] : bb[3], bb[4] : bb[5]]
            dil = ndimage.binary_dilation(sub == r.label)
            neighbours, counts = np.unique(sub[dil], return_counts=True)
            mapto = r.label
            maxmap = 0
            myarea = 0
            for ix, n in enumerate(neighbours):
                if (
                    n != 0
                    and n != r.label
                    and counts[ix] > maxmap
                    and n not in spare_regions
                ):
                    maxmap = counts[ix]
                    mapto = n
                    myarea = r.area
            regionmask[regionmask == r.label] = mapto

            # print(str(region_to_lobemap[r.label]) + ' -> ' + str(region_to_lobemap[mapto])) # for debugging
            if (
                regions[regionlabels.index(mapto)].area
                == origlabels_maxsub[
                    int(regions[regionlabels.index(mapto)].intensity_max)
                ]
            ):
                origlabels_maxsub[
                    int(regions[regionlabels.index(mapto)].intensity_max)
                ] += myarea
            regions[regionlabels.index(mapto)].__dict__["_cache"]["area"] += myarea

    outmask_mapped = region_to_lobemap[regionmask]
    outmask_mapped[np.isin(outmask_mapped, spare)] = 0

    if outmask_mapped.shape[0] == 1:

        def holefiller(x):
            # Boolean closing preserves foreground even for images below 64 pixels.
            # Restrict additions to holes so exterior background stays background.
            return (
                skimage.morphology.area_closing(x[0], area_threshold=64)
                & ndimage.binary_fill_holes(x[0])
            )[None, :, :]
    else:
        holefiller = fill_voids.fill

    outmask = np.zeros(outmask_mapped.shape, dtype=np.uint8)
    for i in np.unique(outmask_mapped):
        if i == 0:
            continue
        outmask[holefiller(keep_largest_connected_component(outmask_mapped == i))] = i

    return outmask


def bbox_3D(labelmap, margin=2):
    """Compute bounding box of a 3D labelmap.

    Args:
        labelmap (np.ndarray): Input labelmap
        margin (int, optional): Margin to add to the bounding box. Defaults to 2.

    Returns:
        np.ndarray: Bounding box as [zmin, zmax, ymin, ymax, xmin, xmax]
    """
    shape = labelmap.shape
    dimensions = np.arange(len(shape))
    bmins = []
    bmaxs = []
    margin = [margin] * len(dimensions)
    for dim, dim_margin, dim_shape in zip(dimensions, margin, shape):
        margin_label = np.any(labelmap, axis=tuple(dimensions[dimensions != dim]))
        bmin, bmax = np.where(margin_label)[0][[0, -1]]
        bmin -= dim_margin
        bmax += dim_margin + 1
        bmin = max(bmin, 0)
        bmax = min(bmax, dim_shape)
        bmins.append(bmin)
        bmaxs.append(bmax)

    bbox = np.array(list(zip(bmins, bmaxs))).flatten()
    return bbox


def keep_largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Keeps largest connected component (CC)

    Args:
        mask (np.ndarray): Input label map

    Returns:
        np.ndarray: Binary label map with largest CC
    """
    mask = skimage.measure.label(mask)
    regions = skimage.measure.regionprops(mask)
    if not regions:
        return np.zeros(mask.shape, dtype=bool)
    resizes = np.asarray([x.area for x in regions])
    max_region = np.argsort(resizes)[-1] + 1
    mask = mask == max_region
    return mask


def get_DICOM_tags_to_keep():
    """Returns the DICOM metadata to keep

    Args:
        none

    Returns:
        Tuple with the DICOM tags to keep
    """
    return DICOM_METADATA_TO_KEEP
