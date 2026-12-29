# Brain imaging scan inspection

Project built with GitHub CoPilot

## Run

From the project directory:

```sh
uv run python inspection.py
```

The script reads DICOM files under `ADP02075008/IMAGES/DICOM/S0001`, then
writes `dicom_metadata_s0001.csv` and the self-contained
`scan_report_s0001.html`.

## Main flow

1. `dcmread()` loads each file as a pydicom `FileDataset`. File-meta elements
   and the main dataset elements are flattened into one metadata row.
2. Rows are collected into a Pandas dataframe. Unreadable files remain visible
   as error rows rather than disappearing from the scan inventory.
3. The CSV exports the extracted metadata. The HTML groups MR images by
   `SeriesInstanceUID`, counts slices, and shows fields that vary within each
   series.
4. `SourceImageSequence` in each Secondary Capture object contains a
   `ReferencedSOPInstanceUID`. The report matches that UID to an MR object's
   `SOPInstanceUID` and displays the referenced source beside the capture.
5. Accessing `pixel_array` decodes image `PixelData` through pydicom's transfer
   syntax handlers. Pillow encodes display-scaled PNGs as data URIs, so the
   report needs no separate image files or network resources.

## Metadata notes

- `SOPClassUID` distinguishes MR Image Storage slices from Secondary Capture
  screen saves. These object types are counted separately.
- `SeriesInstanceUID` is the grouping key. `SeriesNumber` and the `SERxxxx`
  folder names are labels, not guaranteed sequential identifiers.
- `InstanceNumber` orders images within a series. `NumberOfFrames` contributes
  to the slice count; when absent, an instance is treated as one frame.
- `ImagePositionPatient`, `ImageOrientationPatient`, `SliceLocation`,
  `SliceThickness`, `SpacingBetweenSlices`, and `PixelSpacing` describe image
  position and geometry. `Rows` and `Columns` describe pixel dimensions.
- `AcquisitionNumber`, `EchoTime`, `RepetitionTime`, and `ImageType` provide
  acquisition and image-kind context. The report lists these only when values
  differ within a series.
- `BitsAllocated` and `PixelRepresentation` describe the pixel array's storage
  width and signedness. Window/VOI attributes guide display when present;
  otherwise pixel values are percentile-scaled for viewing.

The HTML omits patient identifier fields from its metadata tables, but embedded
image pixels may contain visible identifying information. The CSV is a full
metadata export and may contain patient identifiers; protect it accordingly.
