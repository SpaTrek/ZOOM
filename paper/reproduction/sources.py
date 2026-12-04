"""Download and read the source data supplied with the version of record."""
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

import pandas as pd

ARTICLE = "https://doi.org/10.1038/s41592-026-03348-8"
DATA_DOI = "https://doi.org/10.6084/m9.figshare.34697061"
MEDIA = (
    "https://static-content.springer.com/esm/"
    "art%3A10.1038%2Fs41592-026-03348-8/MediaObjects/"
)
SOURCE_FILES = {
    "supplementary": "41592_2026_3348_MOESM5_ESM.zip",
    "fig2": "41592_2026_3348_MOESM6_ESM.xlsx",
    "fig3": "41592_2026_3348_MOESM7_ESM.xlsx",
    "fig4": "41592_2026_3348_MOESM8_ESM.xlsx",
    "fig5": "41592_2026_3348_MOESM9_ESM.xlsx",
    **{f"ed{i}": f"41592_2026_3348_MOESM{i + 9}_ESM.xlsx" for i in range(1, 7)},
}


def download_sources(paths):
    """Cache the published statistical workbooks and record their checksums."""
    paths.sources.mkdir(parents=True, exist_ok=True)
    records = []
    for filename in SOURCE_FILES.values():
        target = paths.sources / filename
        if not target.exists():
            temporary = target.with_suffix(target.suffix + ".part")
            try:
                with urllib.request.urlopen(
                    MEDIA + filename, timeout=60
                ) as response, temporary.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
                if not zipfile.is_zipfile(temporary):
                    raise ValueError(
                        f"The response for {filename} is not an XLSX/ZIP archive."
                    )
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
        records.append(
            {
                "file": filename,
                "url": MEDIA + filename,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
    archive = paths.sources / SOURCE_FILES["supplementary"]
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            relative = Path(member.filename)
            if (
                "__MACOSX" in relative.parts
                or member.is_dir()
                or relative.is_absolute()
                or ".." in relative.parts
            ):
                continue
            if relative.suffix == ".xlsx":
                target = paths.sources / relative.name
                with handle.open(member) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
    (paths.sources / "download_manifest.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
    return records


def workbook(paths, figure):
    if figure.startswith("supp"):
        filename = f"Supplementary Fig{int(figure[4:])}.xlsx"
    else:
        filename = SOURCE_FILES[figure]
    path = paths.sources / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {filename}; run python paper/run.py download-sources."
        )
    return path


def table(paths, figure, sheet, header=1, index_col=0, **kwargs):
    """Keep the numerical precision and labels of the publisher's workbook."""
    return pd.read_excel(
        workbook(paths, figure),
        sheet_name=sheet,
        header=header,
        index_col=index_col,
        **kwargs,
    ).dropna(how="all")
