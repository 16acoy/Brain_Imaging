import base64
import html
import io
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.pixels import apply_voi_lut
from pydicom.sequence import Sequence



# Resolve input and output paths from this script so it can be run from any
# working directory with `uv run python inspection.py`.
ROOT = Path(__file__).resolve().parent
DICOM_DIR = ROOT / "ADP02075008" / "IMAGES" / "DICOM" / "S0001"
OUTPUT_CSV = ROOT / "dicom_metadata_s0001.csv"
OUTPUT_HTML = ROOT / "scan_report_s0001.html"

# These are DICOM SOP Class UIDs, not SeriesNumber values or folder names.
# They distinguish MR slice images from screen-save Secondary Capture files.
MR_IMAGE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.4"
SECONDARY_CAPTURE_STORAGE_UID = "1.2.840.10008.5.1.4.1.1.7"

# The HTML report displays only these imaging fields and lists a field only
# when its value changes among images in the same DICOM series.
SLICE_METADATA_FIELDS = {
    "InstanceNumber": "Instance number",
    "ImagePositionPatient": "Image position",
    "ImageOrientationPatient": "Image orientation",
    "SliceLocation": "Slice location",
    "SliceThickness": "Slice thickness",
    "SpacingBetweenSlices": "Spacing between slices",
    "Rows": "Rows",
    "Columns": "Columns",
    "PixelSpacing": "Pixel spacing",
    "AcquisitionNumber": "Acquisition number",
    "EchoTime": "Echo time",
    "RepetitionTime": "Repetition time",
    "ImageType": "Image type",
}


def element_name(element) -> str:
    """Return a useful column name for a DICOM data element.

    Most standard DICOM elements have a keyword, such as "PatientName" or
    "SeriesInstanceUID". Unknown elements do not have a keyword, so their
    hexadecimal tag is used instead (for example "(0019,1010)") to keep each
    element identifiable in the dataframe.
    """
    if element.keyword:
        return element.keyword
    return str(element.tag)


def element_value(element):
    """Convert a DICOM element value into a Pandas/CSV-friendly value.

    DICOM values can be strings, numbers, sequences of nested datasets, byte
    strings, or NumPy arrays. Pandas cells work best with simple Python values,
    so nested sequence items become dictionaries, arrays become lists, and
    binary payloads become length summaries instead of raw bytes.
    """
    value = element.value

    # Sequences contain nested DICOM datasets, for example items in a
    # referenced image or study series sequence. Convert every child element
    # in each item into a dictionary so that the hierarchy remains inspectable.
    if isinstance(value, Sequence):
        item_dicts = []
        for index, item in enumerate(value):
            item_dicts.append(
                {element_name(child): element_value(child) for child in item}
            )
        return item_dicts

    # PixelData and other byte fields are potentially very large. Storing the
    # bytes themselves would make the CSV enormous, so use a compact text
    # summary. Raw pixel data can instead be obtained later with ds.pixel_array.
    if isinstance(value, bytes):
        if element.tag == (0x7FE0, 0x0010):
            return f"<{len(value)} bytes>"
        return f"<{len(value)} bytes>"

    # NumPy-style values may have a tolist() method. Converting them to a
    # regular Python list keeps them serializable and easier to inspect.
    if hasattr(value, "tolist"):
        return value.tolist()

    # Multi-value DICOM fields are commonly represented as lists or tuples.
    # Convert each item to text so the CSV contains predictable scalar values.
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]

    # All remaining values, including standard strings and numeric types, are
    # converted to text. This is also valid for values that Pandas itself could
    # infer as a column type when the CSV is reloaded.
    return str(value)


def flatten_dataset(dataset: Dataset, prefix: str = "") -> dict:
    """Flatten all elements in a DICOM dataset into a one-row dictionary.

    Every element becomes a dataframe column. If a prefix is supplied, it is
    added to the column name to distinguish nested sections or repeated
    metadata groups.
    """
    values = {}
    for element in dataset:
        name = element_name(element)
        column = f"{prefix}.{name}" if prefix else name
        values[column] = element_value(element)

    return values


def read_dicom_file(path: Path) -> dict:
    """Read one DICOM file and return one dictionary for one dataframe row.

    The file path is included explicitly because it provides the source series
    and image identity that may not be obvious from a few DICOM fields alone.
    File meta information and the main dataset are both included.
    """
    # dcmread() returns a FileDataset: file_meta describes the encoding, while
    # the main dataset holds the study, series, and image attributes.
    ds = dcmread(path)

    # These fields describe where the file came from and make later filtering
    # easy even if the DICOM fields themselves contain missing values.
    row = {
        "file_path": str(path),
        "file_name": path.name,
        "series_directory": path.parent.name,
        "_read_error": None,
    }

    # Keep transfer syntax and storage-class attributes distinguishable from
    # the main dataset when the metadata is exported.
    row.update(flatten_dataset(ds.file_meta))

    # This CSV is a full metadata export; the HTML report applies a narrower
    # display allowlist and omits patient identifier fields.
    row.update(flatten_dataset(ds))

    # PixelData is the encoded image payload. Header attributes are enough to
    # summarize its array shape and dtype without decompressing every slice.
    if "PixelData" in ds:
        try:
            rows = int(ds.Rows)
            columns = int(ds.Columns)
            frames = int(getattr(ds, "NumberOfFrames", 1))
            samples = int(getattr(ds, "SamplesPerPixel", 1))
            # Single-frame images omit NumberOfFrames; color images add a
            # trailing sample/channel dimension to the array shape.
            shape = ((frames,) if frames > 1 else ()) + (rows, columns)
            if samples > 1:
                shape += (samples,)
            row["PixelData_shape"] = shape

            # BitsAllocated gives the storage width; PixelRepresentation
            # distinguishes signed from unsigned integer pixels.
            bits_allocated = int(ds.BitsAllocated)
            if bits_allocated == 1:
                row["PixelData_dtype"] = "bool"
            else:
                signedness = "int" if int(getattr(ds, "PixelRepresentation", 0)) else "uint"
                row["PixelData_dtype"] = str(np.dtype(f"{signedness}{bits_allocated}"))
        except (AttributeError, TypeError, ValueError) as exc:
            # Keep metadata if required pixel shape fields are missing or invalid.
            row["PixelData_array_error"] = str(exc)

    return row


def display_value(value) -> str:
    """Format a metadata value for the HTML report.

    Absent DICOM attributes become Pandas NaN values after dataframe creation;
    render those as a dash rather than the string "nan".
    """
    if value is None:
        return "—"
    if not isinstance(value, (list, tuple, dict)) and pd.isna(value):
        return "—"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(str(item) for item in value) + "]"
    return str(value)


def ordered_slices(records: list[dict]) -> list[dict]:
    """Order images by DICOM InstanceNumber, using filename as a fallback."""
    def sort_key(record: dict) -> tuple:
        try:
            instance_number = float(record.get("InstanceNumber"))
            if math.isfinite(instance_number):
                return (0, instance_number, record.get("file_name", ""))
        except (TypeError, ValueError):
            pass
        return (1, 0, record.get("file_name", ""))

    return sorted(records, key=sort_key)


def frame_count(record: dict) -> int:
    """Return the frames represented by one instance (one when tag is absent)."""
    value = record.get("NumberOfFrames")
    if value is None or pd.isna(value):
        return 1
    count = int(value)
    if count < 1:
        raise ValueError(f"Invalid NumberOfFrames value: {value}")
    return count


def image_data_uri(record: dict, use_last_frame: bool = False) -> str:
    """Decode a DICOM frame and return it as an embedded PNG data URI.

    Accessing `pixel_array` asks pydicom to decode PixelData with the installed
    transfer-syntax plugin. VOI/window tags control display when present;
    otherwise percentile scaling makes the image viewable in a browser.
    """
    dataset = dcmread(record["file_path"])
    pixel_array = dataset.pixel_array
    if int(getattr(dataset, "NumberOfFrames", 1)) > 1:
        pixel_array = pixel_array[-1 if use_last_frame else 0]

    if pixel_array.ndim != 2:
        raise ValueError(
            f"Expected a 2D grayscale slice in {record['file_name']}, "
            f"got shape {pixel_array.shape}"
        )

    if "VOILUTSequence" in dataset or (
        "WindowCenter" in dataset and "WindowWidth" in dataset
    ):
        displayed = np.asarray(apply_voi_lut(pixel_array, dataset), dtype=float)
        low, high = float(np.min(displayed)), float(np.max(displayed))
    else:
        displayed = np.asarray(pixel_array, dtype=float)
        low, high = (float(value) for value in np.percentile(displayed, (1, 99)))

    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError(f"Non-finite pixel values in {record['file_name']}")
    if high <= low:
        grayscale = np.zeros(displayed.shape, dtype=np.uint8)
    else:
        grayscale = np.clip((displayed - low) * (255.0 / (high - low)), 0, 255)
        grayscale = grayscale.astype(np.uint8)

    if getattr(dataset, "PhotometricInterpretation", "") == "MONOCHROME1":
        grayscale = 255 - grayscale

    image = Image.fromarray(grayscale)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def source_image_uid(record: dict) -> str:
    """Read the metadata-only source link from a Secondary Capture image.

    SourceImageSequence contains referenced SOP Instance UIDs. The caller maps
    that UID to an image in this scan; no visual comparison is used.
    """
    dataset = dcmread(record["file_path"], stop_before_pixels=True)
    references = [
        str(item.ReferencedSOPInstanceUID)
        for item in getattr(dataset, "SourceImageSequence", [])
        if "ReferencedSOPInstanceUID" in item
    ]
    if len(references) != 1:
        raise ValueError(
            f"Expected one SourceImageSequence reference in {record['file_name']}, "
            f"found {len(references)}"
        )
    return references[0]


def build_html_report(dataframe: pd.DataFrame) -> None:
    """Build the self-contained HTML report from flattened DICOM metadata.

    MR slices are grouped by SeriesInstanceUID, while Secondary Capture images
    are kept separate and paired to sources through SourceImageSequence.
    """
    # SOPClassUID identifies the kind of DICOM object; SeriesNumber and folder
    # names do not reliably distinguish MR slices from screen captures.
    image_records = dataframe[
        (dataframe["SOPClassUID"] == MR_IMAGE_STORAGE_UID)
        & dataframe["SeriesInstanceUID"].notna()
    ].to_dict(orient="records")
    secondary_capture_records = dataframe[
        dataframe["SOPClassUID"] == SECONDARY_CAPTURE_STORAGE_UID
    ].to_dict(orient="records")

    # SourceImageSequence points to SOPInstanceUID, so index MR records by UID
    # to resolve each capture's source slice without comparing image pixels.
    source_records_by_uid = {
        record["SOPInstanceUID"]: record
        for record in image_records
        if record.get("SOPInstanceUID") is not None
        and not pd.isna(record["SOPInstanceUID"])
    }
    series_by_uid = defaultdict(list)
    for record in image_records:
        # SeriesInstanceUID is the unique DICOM grouping key; SeriesNumber is
        # retained for display, but need not be sequential or match folder names.
        series_by_uid[record["SeriesInstanceUID"]].append(record)

    secondary_capture_by_uid = defaultdict(list)
    for record in secondary_capture_records:
        uid = record.get("SeriesInstanceUID")
        key = uid if uid is not None and not pd.isna(uid) else record["SeriesNumber"]
        secondary_capture_by_uid[key].append(record)

    secondary_capture_series = []
    for records in secondary_capture_by_uid.values():
        first = records[0]
        secondary_capture_series.append(
            {
                "number": display_value(first.get("SeriesNumber")),
                "description": display_value(first.get("SeriesDescription")),
                "image_count": len(records),
                "images": ordered_slices(records),
            }
        )
    secondary_capture_series.sort(
        key=lambda item: (item["number"].zfill(10), item["description"])
    )

    series = []
    for uid, records in series_by_uid.items():
        slices = ordered_slices(records)
        # Compare values only within each series, so differences between
        # unrelated acquisitions are not presented as per-slice changes.
        varying_fields = [
            field
            for field in SLICE_METADATA_FIELDS
            if len({display_value(record.get(field)) for record in slices}) > 1
        ]
        first = slices[0]
        series.append(
            {
                "uid": uid,
                "number": display_value(first.get("SeriesNumber")),
                "description": display_value(first.get("SeriesDescription")),
                "slices": slices,
                "slice_count": sum(frame_count(record) for record in slices),
                "dimensions": (
                    f"{display_value(first.get('Rows'))} × "
                    f"{display_value(first.get('Columns'))}"
                ),
                "varying_fields": varying_fields,
                "image_type": display_value(first.get("ImageType")),
            }
        )
    series.sort(key=lambda item: (item["number"].zfill(10), item["description"]))

    if not series:
        raise ValueError("No MR image slices were found in the DICOM folder")

    # Choose examples from the largest original primary MR stack; derived
    # series and localizers still appear in the overview and metadata tables.
    primary_series = [
        item
        for item in series
        if "ORIGINAL" in item["image_type"] and "PRIMARY" in item["image_type"]
    ]
    example_series = max(
        primary_series or series,
        key=lambda item: (item["slice_count"], item["number"]),
    )

    total_slices = sum(item["slice_count"] for item in series)
    total_files = len(dataframe)
    read_error_count = int(dataframe["_read_error"].notna().sum())
    non_mr_files = total_files - len(image_records) - read_error_count

    summary_rows = []
    detail_sections = []
    secondary_capture_sections = []
    source_image_cache = {}
    for item in secondary_capture_series:
        comparisons = []
        for record in item["images"]:
            # Resolve the source strictly by its DICOM reference. A missing or
            # ambiguous link is an error rather than a guessed visual match.
            referenced_uid = source_image_uid(record)
            source_record = source_records_by_uid.get(referenced_uid)
            if source_record is None:
                raise ValueError(
                    f"Source image referenced by {record['file_name']} "
                    "was not found among the MR images in this scan"
                )
            if referenced_uid not in source_image_cache:
                # The same source slice may be referenced by multiple captures.
                source_image_cache[referenced_uid] = image_data_uri(source_record)

            source_series = html.escape(
                display_value(source_record.get("SeriesNumber"))
            )
            source_description = html.escape(
                display_value(source_record.get("SeriesDescription"))
            )
            source_instance = html.escape(
                display_value(source_record.get("InstanceNumber"))
            )
            capture_instance = html.escape(
                display_value(record.get("InstanceNumber"))
            )
            capture_image = image_data_uri(record)
            comparisons.append(
                "<article class='sc-comparison'>"
                f"<h4>Secondary Capture instance {capture_instance}</h4>"
                "<div class='sc-pair'>"
                "<figure>"
                f'<img src="{source_image_cache[referenced_uid]}" '
                f'alt="Referenced source image from series {source_series}, '
                f'instance {source_instance}">'
                f"<figcaption>Source · Series {source_series}: "
                f"{source_description} · Instance {source_instance}</figcaption>"
                "</figure>"
                "<figure>"
                f'<img src="{capture_image}" alt="Secondary Capture image '
                f'from series {html.escape(item["number"])}">'
                f"<figcaption>Secondary Capture · Series "
                f"{html.escape(item['number'])} · Instance {capture_instance}"
                "</figcaption></figure></div></article>"
            )
        secondary_capture_sections.append(
            "<article class='sc-series'>"
            f"<h3>Series {html.escape(item['number'])}</h3>"
            f"<p>{html.escape(item['description'])} · "
            f"{item['image_count']:,} images</p>"
            f"{''.join(comparisons)}"
            "</article>"
        )

    for item in series:
        fields = item["varying_fields"]
        differences = ", ".join(SLICE_METADATA_FIELDS[field] for field in fields)
        summary_rows.append(
            "<tr>"
            f"<td>{html.escape(item['number'])}</td>"
            f"<td>{html.escape(item['description'])}</td>"
            f"<td>{item['slice_count']:,}</td>"
            f"<td>{html.escape(item['dimensions'])}</td>"
            f"<td>{html.escape(differences) if differences else 'No varying fields'}</td>"
            "</tr>"
        )

        headers = "".join(
            f"<th>{html.escape(SLICE_METADATA_FIELDS[field])}</th>"
            for field in fields
        )
        table_rows = []
        for position, record in enumerate(item["slices"], start=1):
            frame_total = frame_count(record)
            values = "".join(
                f"<td>{html.escape(display_value(record.get(field)))}</td>"
                for field in fields
            )
            table_rows.append(
                f"<tr><td>{position}</td>"
                f"<td>{html.escape(record['file_name'])}</td>"
                f"{values}</tr>"
            )
            if frame_total > 1:
                table_rows.append(
                    "<tr class='frame-note'><td colspan='"
                    f"{2 + len(fields)}'>"
                    f"{frame_total} frames in this instance; listed metadata "
                    "applies to the full instance.</td></tr>"
                )

        detail_sections.append(
            "<details>"
            "<summary>"
            f"Series {html.escape(item['number'])}: "
            f"{item['slice_count']:,} slices · per-slice metadata"
            "</summary>"
            "<div class='table-scroll'><table><thead><tr>"
            "<th>Slice</th><th>File</th>"
            f"{headers}</tr></thead><tbody>"
            f"{''.join(table_rows)}"
            "</tbody></table></div></details>"
        )

    html_content = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DICOM scan report</title>
  <style>
    :root {{ color-scheme: light; --ink: #172a3a; --muted: #627588; --line: #dce5eb; --accent: #147d78; --paper: #fff; --canvas: #f2f6f7; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--canvas); color: var(--ink); font: 15px/1.55 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 48px 24px 72px; }}
    h1, h2, p {{ margin-top: 0; }}
    h1 {{ margin-bottom: 8px; font-size: clamp(2rem, 5vw, 3.2rem); letter-spacing: -.04em; }}
    h2 {{ margin: 0 0 16px; font-size: 1.3rem; }}
    .eyebrow {{ color: var(--accent); font-size: .75rem; font-weight: 750; letter-spacing: .14em; text-transform: uppercase; }}
    .intro, .card {{ background: var(--paper); border: 1px solid var(--line); border-radius: 16px; }}
    .intro {{ padding: 32px; margin-bottom: 20px; }}
    .intro p {{ margin: 0; color: var(--muted); }}
    .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 24px; }}
    .metric {{ padding: 18px 20px; background: #e4f2f0; border-radius: 12px; }}
    .metric strong {{ display: block; font-size: 1.8rem; line-height: 1.2; }}
    .metric span {{ color: #466568; font-size: .9rem; }}
    .card {{ padding: 24px; margin: 20px 0; }}
    .table-scroll {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; text-align: left; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }}
    th {{ color: var(--muted); font-size: .78rem; letter-spacing: .04em; text-transform: uppercase; }}
    td {{ overflow-wrap: anywhere; }}
    .examples {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; }}
    figure {{ margin: 0; padding: 14px; background: #101923; border-radius: 12px; color: #fff; }}
    figure img {{ display: block; width: 100%; height: auto; max-height: 420px; object-fit: contain; background: #05080b; }}
    figcaption {{ padding-top: 10px; font-size: .9rem; }}
    figcaption strong {{ display: block; }}
    details {{ margin: 10px 0; border: 1px solid var(--line); border-radius: 10px; background: #fbfdfd; }}
    summary {{ padding: 12px 14px; cursor: pointer; font-weight: 650; }}
    details .table-scroll {{ padding: 0 14px 14px; }}
    details table {{ font-size: .87rem; }}
    .sc-series {{ padding-top: 16px; border-top: 1px solid var(--line); }}
    .sc-series + .sc-series {{ margin-top: 24px; }}
    .sc-series h3 {{ margin: 0; font-size: 1.05rem; }}
    .sc-series > p {{ margin: 4px 0 12px; color: var(--muted); }}
    .sc-comparison {{ margin: 14px 0 18px; padding: 14px; border: 1px solid var(--line); border-radius: 12px; background: #fbfdfd; }}
    .sc-comparison h4 {{ margin: 0 0 10px; font-size: .95rem; }}
    .sc-pair {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
    .sc-pair img {{ max-height: 360px; }}
    .frame-note td {{ color: var(--muted); font-style: italic; }}
    .note {{ color: var(--muted); font-size: .9rem; }}
    @media (max-width: 640px) {{ .sc-pair {{ grid-template-columns: 1fr; }} }}
    @media print {{ body {{ background: white; }} main {{ max-width: none; padding: 0; }} .card, .intro {{ break-inside: avoid; }} details {{ break-inside: auto; }} details .table-scroll {{ overflow: visible; }} }}
  </style>
</head>
<body>
  <main>
    <header class="intro">
      <div class="eyebrow">Brain imaging · DICOM inspection</div>
      <h1>Scan report</h1>
      <p>Slice counts and per-slice metadata differences grouped by DICOM series. Patient identifiers are omitted from metadata tables; screen-capture pixels are included as supplied.</p>
    </header>
    <section class="metrics" aria-label="Scan totals">
      <div class="metric"><strong>{total_slices:,}</strong><span>MR image slices</span></div>
      <div class="metric"><strong>{len(series)}</strong><span>MR image series</span></div>
      <div class="metric"><strong>{total_files:,}</strong><span>Total DICOM files</span></div>
      <div class="metric"><strong>{non_mr_files:,}</strong><span>Non-MR image objects, excluded from slice count</span></div>
      <div class="metric"><strong>{read_error_count:,}</strong><span>Files that could not be read</span></div>
    </section>
    <section class="card">
      <h2>Series overview</h2>
      <p class="note">“Varying metadata” lists only fields whose values change between slices in that series. Expand a series below to inspect each slice.</p>
      <div class="table-scroll"><table>
        <thead><tr><th>Series</th><th>Description</th><th>Slices</th><th>Image size</th><th>Varying metadata</th></tr></thead>
        <tbody>{''.join(summary_rows)}</tbody>
      </table></div>
    </section>
    <section class="card">
      <h2>Secondary Capture images · {len(secondary_capture_records):,} images</h2>
      <p class="note">These screen-save images are stored as DICOM Secondary Capture objects, not MR slice stacks, so they are excluded from the MR slice total. They are grouped below by series. Image pixels may contain identifying information visible within the captured screen.</p>
      {''.join(secondary_capture_sections)}
    </section>
    <section class="card">
      <h2>Per-slice metadata</h2>
      {''.join(detail_sections)}
    </section>
    <p class="note">Image intensities are scaled for display only. This report is an inspection aid, not for diagnosis.</p>
  </main>
</body>
</html>
"""
    OUTPUT_HTML.write_text(html_content, encoding="utf-8")


def main() -> pd.DataFrame:
    """Discover DICOM files, build the dataframe, and write both outputs.

    .DS_Store is macOS-specific metadata rather than DICOM content, so it is
    excluded. The CSV preserves extracted metadata; the HTML presents slice
    comparisons and embedded images. Return the dataframe for interactive use.
    """
    # rglob() searches recursively through every series folder below S0001.
    # Sorting provides reproducible row and processing order.
    files = sorted(
        path for path in DICOM_DIR.rglob("*")
        if path.is_file() and path.name != ".DS_Store"
    )

    # rows is a list of dictionaries. Pandas automatically turns the union of
    # their keys into dataframe columns, including fields found in only one
    # DICOM file.
    rows = []
    read_errors = []

    # Process each file independently. One malformed file should not prevent
    # metadata from the remaining valid files from being collected.
    for path in files:
        try:
            rows.append(read_dicom_file(path))
        except Exception as exc:
            # Keep a row for failed files so that missing reads are visible in
            # the final dataset instead of silently disappearing.
            read_errors.append({"file_path": str(path), "error": str(exc)})
            rows.append(
                {
                    "file_path": str(path),
                    "file_name": path.name,
                    "series_directory": path.parent.name,
                    "_read_error": str(exc),
                }
            )

    # Construct the dataframe only after all file dictionaries have been
    # collected. Missing fields in a particular row become Pandas NaN values.
    dataframe = pd.DataFrame(rows)

    # index=False avoids writing an additional meaningless "0,1,2..." column
    # from Pandas's internal row index.
    dataframe.to_csv(OUTPUT_CSV, index=False)
    build_html_report(dataframe)

    # Summaries confirm both the dataframe size and whether any files failed.
    print(f"Created dataframe with {dataframe.shape[0]} rows and "
          f"{dataframe.shape[1]} columns")
    print(f"Saved metadata to: {OUTPUT_CSV}")
    print(f"Saved scan report to: {OUTPUT_HTML}")
    if read_errors:
        print(f"Could not read {len(read_errors)} files")

    # Returning the dataframe also makes the script useful in an interactive
    # Python session or in notebooks that import this module.
    return dataframe


# Run the script automatically when executed as a Python program. The variable
# dicom_dataframe remains available for interactive use after execution.
dicom_dataframe = main()